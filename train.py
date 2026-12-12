"""Train the SHL spoken grammar scorer on CPU or CUDA."""

import argparse
import csv
import json
import math
import os
import random
import shutil
import subprocess
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm
from transformers import AutoTokenizer, BertModel, Wav2Vec2Model
from transformers import WhisperForConditionalGeneration, WhisperProcessor

SAMPLE_RATE = 16_000
AUDIO_MODEL = "facebook/wav2vec2-base-960h"
AUDIO_REVISION = "22aad52d435eb6dbaf354bdad9b0da84ce7d6156"
TEXT_MODEL = "google-bert/bert-base-uncased"
TEXT_REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"
ASR_MODEL = "openai/whisper-tiny.en"
ASR_REVISION = "87c7102498dcde7456f24cfd30239ca606ed9063"
PREDICTION_COLUMNS = ("sample_id", "true_score", "predicted_score")


@dataclass(frozen=True)
class Recording:
    sample_id: str
    path: Path
    label: float | None
    transcript: str | None


def read_records(root, split, csv_path=None):
    csv_path = csv_path or root / "csvs" / f"{split}.csv"
    records = []
    seen = set()
    with csv_path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        id_field = next(
            (name for name in ("filename", "sample_id") if name in (reader.fieldnames or [])),
            None,
        )
        if id_field is None:
            raise ValueError(f"{csv_path} needs a filename or sample_id column.")
        for row in reader:
            sample_id = (row.get(id_field) or "").strip()
            if not sample_id or Path(sample_id).name != sample_id or sample_id in seen:
                raise ValueError(f"Invalid or duplicate sample ID in {csv_path}: {sample_id!r}")
            seen.add(sample_id)
            wav_name = sample_id if sample_id.lower().endswith(".wav") else f"{sample_id}.wav"
            path = root / "audios" / split / wav_name
            if not path.is_file():
                raise FileNotFoundError(path)

            label_text = (row.get("label") or row.get("true_score") or "").strip()
            label = float(label_text) if label_text else None
            if label is not None and not 1 <= label <= 5:
                raise ValueError(f"Label for {sample_id} must be between 1 and 5.")
            transcript = (row.get("transcript") or "").strip() or None
            records.append(Recording(sample_id, path, label, transcript))
    if not records:
        raise ValueError(f"No records in {csv_path}.")
    return records


def split_labeled(records, fraction, seed):
    """Hold out a seeded sample from below, at, and above the midpoint."""
    if not 0 < fraction < 1 or any(record.label is None for record in records):
        raise ValueError("Validation needs fully labeled data and a fraction between 0 and 1.")
    bands = (
        [i for i, record in enumerate(records) if record.label < 3],
        [i for i, record in enumerate(records) if record.label == 3],
        [i for i, record in enumerate(records) if record.label > 3],
    )
    rng = random.Random(seed)
    validation_indices = set()
    for band in bands:
        if len(band) >= 2:
            count = max(1, min(len(band) - 1, round(len(band) * fraction)))
            validation_indices.update(rng.sample(band, count))
    train = [record for i, record in enumerate(records) if i not in validation_indices]
    validation = [record for i, record in enumerate(records) if i in validation_indices]
    if len(validation) < 2:
        raise ValueError("Need at least two validation examples for Pearson correlation.")
    return train, validation


def read_audio(path, max_audio_sec):
    """Decode the first seconds to mono 16 kHz float PCM regardless of file extension."""
    max_samples = int(max_audio_sec * SAMPLE_RATE)
    result = subprocess.run(
        [
            "ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-i", str(path),
            "-map", "0:a:0", "-t", str(max_samples / SAMPLE_RATE),
            "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "pipe:1",
        ],
        capture_output=True,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(f"Could not decode {path}: {result.stderr.decode(errors='replace')}")
    audio = np.frombuffer(result.stdout, dtype="<f4")[:max_samples].copy()
    # The wav2vec 2.0 convolutional stack needs at least 400 input samples.
    if len(audio) < 400 or not np.isfinite(audio).all():
        raise ValueError(f"Expected at least 400 finite audio samples from {path}.")
    return audio


def augment_waveform(audio, gain_db, snr_db):
    gained = audio * (10.0 ** (gain_db / 20.0))
    noise = torch.randn_like(gained)
    signal_rms = gained.square().mean().sqrt()
    noise_rms = noise.square().mean().sqrt().clamp_min(1e-12)
    return gained + noise * (signal_rms / noise_rms) * (10.0 ** (-snr_db / 20.0))


def transcribe_missing(records, cache_path, max_audio_sec, device):
    """Generate clean transcripts once in the main process and reuse them on later runs."""
    if all(record.transcript is not None for record in records):
        return records
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    processor = model = None
    results = []
    with tqdm(records, desc="Preparing transcripts", unit="clip") as progress:
        for record in progress:
            if record.transcript is not None:
                results.append(record)
                continue

            stat = record.path.stat()
            key = json.dumps([
                ASR_MODEL, ASR_REVISION, int(max_audio_sec * SAMPLE_RATE),
                str(record.path.resolve()), stat.st_size, stat.st_mtime_ns,
            ])
            if key not in cache:
                if model is None:
                    processor = WhisperProcessor.from_pretrained(ASR_MODEL, revision=ASR_REVISION)
                    model = WhisperForConditionalGeneration.from_pretrained(
                        ASR_MODEL, revision=ASR_REVISION, use_safetensors=True,
                    ).to(device).eval()
                    # The English-only checkpoint needs no forced language/task IDs.
                    model.generation_config.forced_decoder_ids = None
                waveform = read_audio(record.path, max_audio_sec)
                long_form = len(waveform) > 30 * SAMPLE_RATE
                inputs = processor(
                    waveform,
                    sampling_rate=SAMPLE_RATE,
                    return_tensors="pt",
                    truncation=False,
                    padding="longest" if long_form else "max_length",
                    return_attention_mask=True,
                ).to(device)
                with torch.inference_mode():
                    tokens = model.generate(**inputs, return_timestamps=long_form, do_sample=False)
                cache[key] = processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                temp_path = cache_path.with_suffix(cache_path.suffix + f".{os.getpid()}.tmp")
                temp_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
                temp_path.replace(cache_path)
            results.append(replace(record, transcript=cache[key]))

    empty = sum(not record.transcript for record in results)
    if empty:
        print(f"Empty transcripts: {empty}. BERT will see only special tokens.", flush=True)
    return results


def make_tokenizer(settings):
    return AutoTokenizer.from_pretrained(
        settings["text_model"], revision=settings["text_revision"],
    )


class SpeechDataset(Dataset):
    def __init__(self, records, tokenizer, max_audio_sec, max_text_tokens, augment=False):
        if any(record.transcript is None for record in records):
            raise ValueError("Prepare missing transcripts before building the dataset.")
        self.records = records
        self.max_audio_sec = max_audio_sec
        self.augment = augment
        self.token_ids = tokenizer(
            [record.transcript for record in records],
            truncation=True,
            max_length=max_text_tokens,
            return_attention_mask=False,
        )["input_ids"]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        clean = torch.from_numpy(read_audio(record.path, self.max_audio_sec))
        waveform = clean
        if self.augment:
            # The DataLoader gives each worker a separate PyTorch RNG stream.
            gain_db = torch.empty(()).uniform_(-6.0, 6.0).item()
            snr_db = torch.empty(()).uniform_(15.0, 30.0).item()
            waveform = augment_waveform(clean, gain_db, snr_db)

        # Unit variance on clean inputs. Use the clean scale for augmented inputs
        # so the waveform normalization preserves the random change in gain.
        waveform = (waveform - waveform.mean()) * (clean.var(unbiased=False) + 1e-7).rsqrt()
        token_ids = torch.tensor(self.token_ids[index], dtype=torch.long)
        return waveform, token_ids, record.label, record.sample_id


@dataclass(frozen=True)
class CollateSpeech:
    pad_token_id: int

    def __call__(self, samples):
        audio, tokens, labels, sample_ids = zip(*samples)
        lengths = torch.tensor([len(ids) for ids in tokens], dtype=torch.long)
        input_ids = pad_sequence(tokens, batch_first=True, padding_value=self.pad_token_id)
        return {
            "audio": list(audio),
            "input_ids": input_ids,
            "text_lengths": lengths,
            "text_mask": torch.arange(input_ids.size(1)) < lengths[:, None],
            "labels": torch.tensor(
                [float("nan") if label is None else label for label in labels],
                dtype=torch.float32,
            ),
            "sample_ids": sample_ids,
        }


def make_loader(records, tokenizer, settings, batch_size, workers, seed, device, train=False,
                balance_scores=False):
    dataset = SpeechDataset(
        records, tokenizer, settings["max_audio_sec"], settings["max_text_tokens"],
        augment=train,
    )
    sampler = None
    if train and balance_scores:
        counts = Counter(record.label for record in records)
        weights = [1 / math.sqrt(counts[record.label]) for record in records]
        sampler = WeightedRandomSampler(
            weights, num_samples=len(records), replacement=True,
            generator=torch.Generator().manual_seed(seed),
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train and sampler is None,
        sampler=sampler,
        num_workers=workers,
        collate_fn=CollateSpeech(tokenizer.pad_token_id),
        generator=torch.Generator().manual_seed(seed),
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )


class LayerMix(nn.Module):
    def __init__(self, layer_count):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(layer_count))

    def forward(self, hidden_states):
        weights = self.logits.softmax(dim=0)
        return torch.stack(hidden_states, dim=-1) @ weights


def masked_mean(sequence, valid_mask):
    values = sequence.masked_fill(~valid_mask[..., None], 0.0)
    return values.sum(dim=1) / valid_mask.sum(dim=1, keepdim=True)


class GrammarScorer(nn.Module):
    def __init__(self, settings):
        super().__init__()
        d = settings["d"]
        self.audio_encoder = Wav2Vec2Model.from_pretrained(
            settings["audio_model"], revision=settings["audio_revision"],
            use_safetensors=True, apply_spec_augment=False,
            mask_time_prob=0.0, mask_feature_prob=0.0,
        ).requires_grad_(False)
        self.text_encoder = BertModel.from_pretrained(
            settings["text_model"], revision=settings["text_revision"],
            use_safetensors=True, add_pooling_layer=False,
        ).requires_grad_(False)
        self.audio_mixer = LayerMix(self.audio_encoder.config.num_hidden_layers + 1)
        self.text_mixer = LayerMix(self.text_encoder.config.num_hidden_layers + 1)
        self.audio_projection = nn.Linear(self.audio_encoder.config.hidden_size, d)
        self.text_projection = nn.Linear(self.text_encoder.config.hidden_size, d)
        self.audio_transformer = nn.TransformerEncoderLayer(
            d_model=d, nhead=4, dim_feedforward=4 * d, batch_first=True,
        )
        self.audio_attention_pool = nn.Linear(d, 1)
        self.text_gru = nn.GRU(d, d // 2, batch_first=True, bidirectional=True)
        self.text_pool_projection = nn.Linear(2 * d, d)
        self.cross_attention = nn.MultiheadAttention(d, 4, batch_first=True)
        self.cross_norm = nn.LayerNorm(d)
        self.gate = nn.Linear(3 * d, 3 * d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(0.1), nn.Linear(d, 1))
        self.train()

    def train(self, mode=True):
        super().train(mode)
        # Training the head must never re-enable encoder dropout or masking.
        self.audio_encoder.eval()
        self.text_encoder.eval()
        return self

    def encode_audio(self, waveforms):
        frame_sequences = []
        for waveform in waveforms:
            # The base encoder uses group normalization. Encode each real-length
            # clip separately so padding cannot change its frozen features.
            with torch.no_grad():
                hidden = self.audio_encoder(
                    waveform.unsqueeze(0), output_hidden_states=True,
                ).hidden_states
            frame_sequences.append(self.audio_mixer(hidden).squeeze(0))

        lengths = torch.tensor([len(frames) for frames in frame_sequences], device=waveforms[0].device)
        frames = pad_sequence(frame_sequences, batch_first=True)
        valid = torch.arange(frames.size(1), device=frames.device) < lengths[:, None]
        frames = self.audio_transformer(self.audio_projection(frames), src_key_padding_mask=~valid)
        pool_logits = self.audio_attention_pool(frames).squeeze(-1).masked_fill(~valid, -torch.inf)
        vector = (pool_logits.softmax(dim=1).unsqueeze(-1) * frames).sum(dim=1)
        return frames, valid, vector

    def encode_text(self, input_ids, text_mask, text_lengths):
        with torch.no_grad():
            hidden = self.text_encoder(
                input_ids=input_ids, attention_mask=text_mask, output_hidden_states=True,
            ).hidden_states
        tokens = self.text_projection(self.text_mixer(hidden))
        packed = pack_padded_sequence(tokens, text_lengths, batch_first=True, enforce_sorted=False)
        packed_output, _ = self.text_gru(packed)
        tokens, _ = pad_packed_sequence(
            packed_output, batch_first=True, total_length=input_ids.size(1),
        )
        text_mean = masked_mean(tokens, text_mask)
        text_max = tokens.masked_fill(~text_mask[..., None], -torch.inf).amax(dim=1)
        vector = self.text_pool_projection(torch.cat((text_mean, text_max), dim=1))
        return tokens, vector

    def fuse(self, audio_vector, text_vector, cross_vector):
        vectors = torch.stack((audio_vector, text_vector, cross_vector), dim=1)  # [B, 3, d]
        gate_weights = self.gate(vectors.flatten(1)).reshape_as(vectors).softmax(dim=1)
        return (gate_weights * vectors).sum(dim=1)

    def forward(self, waveforms, input_ids, text_mask, text_lengths):
        frames, audio_mask, audio_vector = self.encode_audio(waveforms)
        tokens, text_vector = self.encode_text(input_ids, text_mask, text_lengths)
        attended, _ = self.cross_attention(
            tokens, frames, frames, key_padding_mask=~audio_mask, need_weights=False,
        )
        cross_vector = masked_mean(self.cross_norm(tokens + attended), text_mask)
        fused = self.fuse(audio_vector, text_vector, cross_vector)
        return 1.0 + 4.0 * self.head(fused).squeeze(-1).sigmoid()


def predict_batch(model, batch, device):
    return model(
        [audio.to(device, non_blocking=True) for audio in batch["audio"]],
        batch["input_ids"].to(device, non_blocking=True),
        batch["text_mask"].to(device, non_blocking=True),
        batch["text_lengths"],  # pack_padded_sequence expects CPU lengths
    )


def load_trainable_state(model, checkpoint):
    expected = {name for name, param in model.named_parameters() if param.requires_grad}
    if checkpoint["trainable_state"].keys() != expected:
        raise ValueError("The checkpoint does not contain the expected trainable parameters.")
    model.load_state_dict(checkpoint["trainable_state"], strict=False)


def make_optimizer(model, sequence_lr, head_lr):
    high_rate = ("audio_mixer", "text_mixer", "gate", "head")
    norm_params = {
        id(param)
        for module in model.modules()
        if isinstance(module, nn.LayerNorm)
        for param in module.parameters(recurse=False)
    }
    grouped = {(tier, decay): [] for tier in ("sequence", "head") for decay in (0.01, 0.0)}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        root = name.split(".")[0]
        tier = "head" if root in high_rate else "sequence"
        no_decay = (
            "bias" in name.rsplit(".", 1)[-1]
            or id(param) in norm_params
            or root in ("audio_mixer", "text_mixer")
        )
        grouped[tier, 0.0 if no_decay else 0.01].append(param)
    return torch.optim.AdamW([
        {
            "name": f"{tier}/{'decay' if decay else 'no_decay'}",
            "params": params,
            "lr": sequence_lr if tier == "sequence" else head_lr,
            "weight_decay": decay,
        }
        for (tier, decay), params in grouped.items()
    ])


def make_schedule(optimizer, total_steps, warmup_fraction):
    warmup_steps = min(total_steps - 1, math.ceil(total_steps * warmup_fraction))

    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = min(1.0, (step - warmup_steps) / (total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor), warmup_steps


def train_epoch(model, loader, optimizer, scheduler, args, device, epoch):
    model.train()
    sums = dict(loss=0.0, l1=0.0, mse=0.0, grad_norm=0.0)
    count = 0
    with tqdm(loader, desc=f"Epoch {epoch}/{args.epochs}", unit="batch") as progress:
        for batch in progress:
            optimizer.zero_grad(set_to_none=True)
            labels = batch["labels"].to(device)
            predictions = predict_batch(model, batch, device)
            l1 = F.l1_loss(predictions, labels)
            mse = F.mse_loss(predictions, labels)
            loss = args.l1_weight * l1 + args.mse_weight * mse
            last_lrs = [group["lr"] for group in optimizer.param_groups]
            loss.backward()
            norm = nn.utils.clip_grad_norm_(
                (param for param in model.parameters() if param.requires_grad),
                max_norm=1.0, error_if_nonfinite=True,
            )
            optimizer.step()
            scheduler.step()

            batch_size = len(labels)
            sums["loss"] += loss.item() * batch_size
            sums["l1"] += l1.item() * batch_size
            sums["mse"] += mse.item() * batch_size
            sums["grad_norm"] += norm.item()
            count += batch_size
            progress.set_postfix(loss=f"{loss.item():.3f}", grad=f"{norm.item():.3f}")
    return {
        "train_loss": sums["loss"] / count,
        "train_l1": sums["l1"] / count,
        "train_mse": sums["mse"] / count,
        "grad_norm": sums["grad_norm"] / len(loader),
        "sequence_lr": last_lrs[0],
        "head_lr": last_lrs[2],
    }


@torch.inference_mode()
def collect_predictions(model, loader, device):
    model.eval()
    rows = []
    for batch in tqdm(loader, desc="Scoring", unit="batch"):
        predicted = predict_batch(model, batch, device).cpu().tolist()
        if not all(math.isfinite(score) and 1 <= score <= 5 for score in predicted):
            raise FloatingPointError("Expected finite predictions between 1 and 5.")
        for sample_id, target, score in zip(batch["sample_ids"], batch["labels"].tolist(), predicted):
            rows.append({
                "sample_id": sample_id,
                "true_score": None if math.isnan(target) else target,
                "predicted_score": score,
            })
    return rows


def score_metrics(rows):
    pairs = [(row["true_score"], row["predicted_score"]) for row in rows if row["true_score"] is not None]
    if not pairs:
        return {"rmse": float("nan"), "pearson": float("nan"), "labeled": 0}
    truth, prediction = np.asarray(pairs, dtype=np.float64).T
    rmse = float(np.sqrt(np.mean((truth - prediction) ** 2)))
    truth_centered = truth - truth.mean()
    prediction_centered = prediction - prediction.mean()
    pearson = float("nan")
    if np.ptp(truth) > 0 and np.ptp(prediction) > 0:
        norm = np.linalg.norm(truth_centered) * np.linalg.norm(prediction_centered)
        pearson = float(np.clip(np.dot(truth_centered, prediction_centered) / norm, -1, 1))
    return {"rmse": rmse, "pearson": pearson, "labeled": len(pairs)}


def prediction_diagnostics(rows):
    predictions = [row["predicted_score"] for row in rows]
    tail_errors = [
        abs(row["true_score"] - row["predicted_score"])
        for row in rows
        if row["true_score"] is not None and (row["true_score"] <= 2 or row["true_score"] >= 4)
    ]
    return {
        "pred_min": min(predictions), "pred_max": max(predictions),
        "tail_mae": float(np.mean(tail_errors)) if tail_errors else float("nan"),
        "tail_count": len(tail_errors),
    }


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def resolve_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu or enable a GPU.")
    return torch.device(name)


def setup_runtime(seed, cpu_threads):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(cpu_threads)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("Install FFmpeg and put ffmpeg on PATH to decode the supplied audio.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, default=Path("Data/dataset"))
    parser.add_argument("--output_dir", type=Path, default=Path("outputs"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--cpu_threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--max_audio_sec", type=float, default=60.0)
    parser.add_argument("--max_text_tokens", type=int, default=384)
    parser.add_argument("--val_fraction", type=float, default=0.2)
    parser.add_argument("--balance_scores", action="store_true",
                        help="Sample fit clips with inverse square-root rating frequency.")
    parser.add_argument("--init_checkpoint", type=Path,
                        help="Start from this checkpoint with a fresh optimizer and scheduler.")
    parser.add_argument("--d", type=int, default=128)
    parser.add_argument("--l1_weight", type=float, default=0.75)
    parser.add_argument("--mse_weight", type=float, default=0.25)
    parser.add_argument("--sequence_lr", type=float, default=3e-4)
    parser.add_argument("--head_lr", type=float, default=1e-3)
    parser.add_argument("--warmup_fraction", type=float, default=0.1)
    args = parser.parse_args()
    if not (math.isfinite(args.max_audio_sec) and args.max_audio_sec >= 0.025
            and args.epochs >= 1 and args.cpu_threads >= 1 and args.batch_size >= 1
            and args.num_workers >= 0 and args.d >= 4 and args.d % 4 == 0
            and 2 <= args.max_text_tokens <= 512 and 0 <= args.warmup_fraction < 1):
        parser.error("Check the clip length, model dimension, token limit and training sizes.")
    weights = (args.l1_weight, args.mse_weight)
    if any(not math.isfinite(w) or w < 0 for w in weights) or not any(weights):
        parser.error("Loss weights must be finite, nonnegative and not both zero.")
    if any(not math.isfinite(lr) or lr <= 0 for lr in (args.sequence_lr, args.head_lr)):
        parser.error("Learning rates must be finite and positive.")

    setup_runtime(args.seed, args.cpu_threads)
    device = resolve_device(args.device)
    settings = {
        "d": args.d, "max_audio_sec": args.max_audio_sec, "max_text_tokens": args.max_text_tokens,
        "audio_model": AUDIO_MODEL, "audio_revision": AUDIO_REVISION,
        "text_model": TEXT_MODEL, "text_revision": TEXT_REVISION,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = read_records(args.data_dir, "train")
    training, validation = split_labeled(records, args.val_fraction, args.seed)
    print(f"Device: {device} | training clips: {len(training)} | validation clips: {len(validation)}")
    model = GrammarScorer(settings)
    if args.init_checkpoint is not None:
        if args.init_checkpoint.resolve() == (args.output_dir / "checkpoint.pt").resolve():
            parser.error("Use a separate --output_dir when starting from a checkpoint.")
        initial = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
        if initial["settings"] != settings or initial["val_ids"] != [r.sample_id for r in validation]:
            parser.error("Match the initial checkpoint's model settings and validation split.")
        load_trainable_state(model, initial)
        print(f"Initialized from {args.init_checkpoint} (epoch {initial['epoch']}).")
    model.to(device)
    optimizer = make_optimizer(model, args.sequence_lr, args.head_lr)
    frozen = sum(param.numel() for param in model.parameters() if not param.requires_grad)
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    print(f"Frozen parameters: {frozen:,} | Trainable parameters: {trainable:,}")
    for group in optimizer.param_groups:
        size = sum(param.numel() for param in group["params"])
        print(f"  {group['name']:18s} lr={group['lr']:g} decay={group['weight_decay']:g} params={size:,}")

    print(f"Loss: {args.l1_weight:g} × L1 + {args.mse_weight:g} × MSE", flush=True)
    print(f"Training score counts: {dict(sorted(Counter(r.label for r in training).items()))}")
    print(f"Score-balanced sampling: {args.balance_scores}", flush=True)
    transcript_cache = args.output_dir / "transcripts.json"
    if args.init_checkpoint is not None and not transcript_cache.exists():
        previous_cache = args.init_checkpoint.parent / transcript_cache.name
        if previous_cache.is_file():
            shutil.copyfile(previous_cache, transcript_cache)
    prepared = transcribe_missing(
        training + validation, transcript_cache, args.max_audio_sec, device,
    )
    # Starting training with a populated transcript cache should use the same RNG state.
    torch.manual_seed(args.seed)
    training, validation = prepared[:len(training)], prepared[len(training):]
    tokenizer = make_tokenizer(settings)
    train_loader = make_loader(
        training, tokenizer, settings, args.batch_size, args.num_workers, args.seed, device, train=True,
        balance_scores=args.balance_scores,
    )
    val_loader = make_loader(
        validation, tokenizer, settings, args.batch_size, args.num_workers, args.seed + 1, device,
    )
    total_steps = args.epochs * len(train_loader)
    scheduler, warmup_steps = make_schedule(optimizer, total_steps, args.warmup_fraction)
    print(f"Optimizer steps: {total_steps} | Warmup steps: {warmup_steps}", flush=True)

    mean_label = sum(record.label for record in training) / len(training)
    baseline = score_metrics([
        {"true_score": record.label, "predicted_score": mean_label} for record in validation
    ])
    print(f"Training-mean baseline score={mean_label:.3f} | validation RMSE={baseline['rmse']:.4f}")

    history = []
    best_rmse = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_log = train_epoch(model, train_loader, optimizer, scheduler, args, device, epoch)
        rows = collect_predictions(model, val_loader, device)
        metrics = score_metrics(rows)
        diagnostics = prediction_diagnostics(rows)
        report = {
            "epoch": epoch, **train_log,
            "val_pearson": metrics["pearson"], "val_rmse": metrics["rmse"],
            "baseline_rmse": baseline["rmse"],
            "val_pred_min": diagnostics["pred_min"], "val_pred_max": diagnostics["pred_max"],
            "val_tail_mae": diagnostics["tail_mae"], "val_tail_count": diagnostics["tail_count"],
        }
        print(
            f"Epoch {epoch}/{args.epochs} | total={report['train_loss']:.4f} "
            f"L1={report['train_l1']:.4f} MSE={report['train_mse']:.4f} "
            f"grad_norm={report['grad_norm']:.4f} | "
            f"val Pearson={report['val_pearson']:.4f} RMSE={report['val_rmse']:.4f}",
            flush=True,
        )
        print(f"  Val prediction range {diagnostics['pred_min']:.3f}–{diagnostics['pred_max']:.3f} | "
              f"tail MAE={diagnostics['tail_mae']:.4f} on {diagnostics['tail_count']} clips", flush=True)
        history.append(report)
        write_csv(args.output_dir / "history.csv", history, list(report))
        if metrics["rmse"] < best_rmse:
            best_rmse = metrics["rmse"]
            checkpoint = {
                "settings": settings, "epoch": epoch, "seed": args.seed,
                "val_ids": [record.sample_id for record in validation],
                "trainable_state": {
                    name: param.detach().cpu() for name, param in model.named_parameters()
                    if param.requires_grad
                },
            }
            torch.save(checkpoint, args.output_dir / "checkpoint.pt")
            write_csv(args.output_dir / "val_preds.csv", rows, PREDICTION_COLUMNS)
            print(f"Saved best checkpoint (epoch {epoch}) to {args.output_dir / 'checkpoint.pt'}")


if __name__ == "__main__":
    main()
