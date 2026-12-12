"""Score recordings with a trained SHL checkpoint and preserve the CSV row order."""

import argparse
from pathlib import Path

import torch

from train import (
    GrammarScorer, PREDICTION_COLUMNS, collect_predictions, load_trainable_state, make_loader,
    make_tokenizer, prediction_diagnostics, read_records, resolve_device, score_metrics,
    setup_runtime, transcribe_missing, write_csv,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, default=Path("Data/dataset"))
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/checkpoint.pt"))
    parser.add_argument("--output", type=Path, default=Path("preds.csv"))
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--csv", type=Path, help="Optional alternate CSV for the selected split.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--cpu_threads", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=2)
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_workers < 0 or args.cpu_threads < 1:
        parser.error("Use a positive batch size and CPU thread count, and nonnegative workers.")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    settings = checkpoint["settings"]
    setup_runtime(checkpoint["seed"], args.cpu_threads)
    device = resolve_device(args.device)
    folder = "train" if args.split == "val" else "test"
    records = read_records(args.data_dir, folder, args.csv)
    if args.split == "val":
        validation_ids = set(checkpoint["val_ids"])
        records = [record for record in records if record.sample_id in validation_ids]
        if {record.sample_id for record in records} != validation_ids:
            raise ValueError("The training CSV is missing IDs from the checkpoint's validation split.")
    print(f"Device: {device} | split: {args.split} | clips: {len(records)} | epoch: {checkpoint['epoch']}")

    records = transcribe_missing(
        records, args.checkpoint.parent / "transcripts.json", settings["max_audio_sec"], device,
    )
    model = GrammarScorer(settings)
    load_trainable_state(model, checkpoint)
    model.to(device)
    tokenizer = make_tokenizer(settings)
    loader = make_loader(
        records, tokenizer, settings, args.batch_size, args.num_workers,
        checkpoint["seed"] + 1, device,
    )
    rows = collect_predictions(model, loader, device)
    metrics = score_metrics(rows)
    if metrics["labeled"]:
        pearson = metrics["pearson"]
        pearson_text = f"{pearson:.4f}" if pearson == pearson else "undefined (constant or too few scores)"
        print(f"Pearson={pearson_text} | RMSE={metrics['rmse']:.4f} | labeled={metrics['labeled']}/{len(rows)}")
    else:
        print("Pearson and RMSE unavailable: the input CSV has no true scores.")
    diagnostics = prediction_diagnostics(rows)
    print(f"Prediction range: {diagnostics['pred_min']:.3f}–{diagnostics['pred_max']:.3f}")
    if diagnostics["tail_count"]:
        print(f"Tail MAE: {diagnostics['tail_mae']:.4f} on {diagnostics['tail_count']} clips")
    write_csv(args.output, rows, PREDICTION_COLUMNS)
    print(f"Saved {len(rows)} predictions to {args.output}")


if __name__ == "__main__":
    main()
