# SHL spoken grammar scoring

This PyTorch pipeline predicts a continuous grammar score from 1 to 5 for a spoken English recording and its transcript. `train.py` trains the model and saves the checkpoint with the lowest validation RMSE. `test.py` reloads a checkpoint, reports Pearson and RMSE when labels are available, and exports predictions in the source CSV order.

## Run the CPU demonstration

Install Python 3.10 or newer and FFmpeg, including `ffprobe`. Extract the supplied dataset so that `Data/dataset/` contains `csvs/` and `audios/`. The first run downloads approximately 1 GB of pinned model weights to the Hugging Face cache.

```bash
python -m pip install -r requirements.txt
python -u train.py --device cpu --epochs 1 --max_audio_sec 8 --num_workers 2
python -u test.py --device cpu --split val --output val_replay.csv
python -u test.py --device cpu --split test --output preds.csv
```

The eight-second cap provides a quick demonstration of the first epoch. For the full-clip run, use the default clip cap and epoch count. The second command below continues training the unfrozen layers from the first checkpoint, with rarer ratings sampled more frequently.

```bash
python -u train.py --device cpu --output_dir outputs_full
python -u train.py --device cpu --epochs 3 --balance_scores \
  --init_checkpoint outputs_full/checkpoint.pt --output_dir outputs_balanced
python -u test.py --device cpu --checkpoint outputs_balanced/checkpoint.pt --split val
python -u test.py --device cpu --checkpoint outputs_balanced/checkpoint.pt --split test
```

Setting `--split val` replays the IDs held out by that checkpoint. The supplied test CSV has no ratings, so its `true_score` fields are blank. A labeled test CSV can be passed with `--csv`. The included [preds.csv](preds.csv) is the verified 32-row export from the CPU run.

## Model and training

- Frozen wav2vec 2.0 and BERT provide all hidden layers to separate trainable softmax mixers. The audio branch uses a four-head Transformer layer and masked attention pooling. The text branch uses a packed bidirectional GRU with masked mean and max pooling.
- Text tokens query audio frames, with audio padding masked. A residual connection and LayerNorm precede masked mean pooling. The gate computes a softmax over the audio, text, and cross-attention streams for each feature. The MLP maps its scalar output through `1 + 4 × sigmoid(logit)`.
- The dataset reads recordings on demand. FFmpeg decodes the selected prefix as 16 kHz mono, including audio in non-WAV containers. Training adds gain from −6 to +6 dB and Gaussian noise at 15 to 30 dB SNR. The loader gives each worker a separate random stream. A supplied `transcript` column is used directly. For missing transcripts, Whisper Tiny English transcribes the clean audio prefix before training.
- The defaults are 0.75 × L1 and 0.25 × MSE. The L1 term keeps single-clip errors proportional, and the MSE term increases the cost of larger misses. AdamW uses a learning rate of 0.0003 for the newly initialized sequence layers and 0.001 for the mixers, gate, and head. The higher rate lets those output-facing parameters adapt faster on the small dataset. Weight decay is 0.01 for eligible parameters and zero for biases, LayerNorm, and mixer logits. Linear warmup and cosine decay step after each optimizer update.

## Kaggle results and plot review

The [executed Kaggle notebook](notebooks/shl-kaggle.ipynb) records a Tesla T4 run with up to 60 seconds of audio per clip. The seed-42 split assigns 54 rated clips to training and 14 to validation. For comparison, the mean training rating gives a validation RMSE of 0.9383. Both configurations below use the same holdout.

| Validation metric | Original, 4 epochs | After 3 additional score-balanced epochs |
| --- | ---: | ---: |
| Pearson correlation | 0.7371 | 0.8936 |
| RMSE | 0.8493 | 0.4856 |
| Tail MAE on 6 clips rated ≤2 or ≥4 | 1.1440 | 0.5334 |
| Prediction range | 2.628–3.153 | 1.851–4.099 |

- **Data overview.** The fit split contains 20 clips rated 3, zero rated 1, and two rated 5. The broader dataset runs from about 24 to 61 seconds per clip, so a 60-second cap mainly affects the longest recordings. [Open the data overview](plots/01_data_overview.html)
- **Score range.** The score-balanced continuation reduced compression near 3. The clip rated 1 moved from 2.751 to 1.851, and the clip rated 5 moved from 3.153 to 4.099. [Open the score-range comparison](plots/02_score_range_comparison.html)
- **Learning curves.** Validation RMSE fell from 0.6740 to 0.5904 to 0.4856 across the three continuation epochs. The final epoch was selected by validation RMSE. [Open the learning curves](plots/03_learning_curves.html)
- **Residuals.** The bottom and top examples still move toward the center. These estimates are based on 14 held-out clips, including only one at each endpoint. Test labels were unavailable. The notebook verifies that all 32 test predictions were emitted in the original CSV order. [Open the residual plots](plots/04_validation_residuals.html)

The plots are interactive offline. Download or clone the folder and keep the HTML files next to the included Plotly JavaScript bundle.

## Verification and AI interaction

The original four epochs and the three score-balanced continuation epochs also completed on CPU with two loader workers. The tuned CPU checkpoint achieved Pearson 0.8170 and RMSE 0.6341. Checkpoint replay reproduced its stored validation predictions. The checks also covered SNR, independent worker draws, fixed-seed reproducibility, padding invariance, gradients through the mixers and gate, and optimizer grouping. [CPU run and check output](evidence/cpu_verification.txt)

Codex assisted with design, implementation, debugging, and verification. [Public Codex interaction](https://chatgpt.com/s/cx_6b1cd7a3b6088191b1d7e500ba4968a3)
