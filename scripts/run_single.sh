#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
METHOD=${1:?Usage: bash scripts/run_single.sh nomb|mb [seed] [data_seed] [gpu]}
SEED=${2:-101}
DATA_SEED=${3:-$SEED}
GPU=${4:-0}
MODEL_PATH=${MODEL_PATH:-"Qwen/Qwen2-Audio-7B-Instruct"}
case "$METHOD" in
  nomb) QUEUE=0 ;;
  mb) QUEUE=512 ;;
  *) echo "METHOD must be nomb or mb"; exit 2 ;;
esac
OUT="outputs/${METHOD}_init${SEED}_data${DATA_SEED}"
mkdir -p "$OUT" logs
python -u code/train_method_explore.py \
  --method enc_supcon --model_path "$MODEL_PATH" \
  --data_path data/train_audio.jsonl --meta_path data/train_meta.csv \
  --seed "$SEED" --data_seed "$DATA_SEED" \
  --batch_size 8 --n_real_per_batch 4 \
  --supcon_weight 0.01 --temperature 0.1 \
  --ema_decay 0.999 --supcon_warmup_frac 0.1 \
  --supcon_queue_size "$QUEUE" --epochs 6 \
  --output_dir "$OUT" --gpu "$GPU" 2>&1 | tee "logs/${METHOD}_init${SEED}_data${DATA_SEED}_train.log"
for DS in la itw cf; do
  case "$DS" in
    la) DATA=data/test_audio.jsonl; META=data/test_meta.csv ;;
    itw) DATA=data/itw_audio.jsonl; META=data/itw_meta.csv ;;
    cf) DATA=data/codecfake_audio.jsonl; META=data/codecfake_meta.csv ;;
  esac
  python -u code/infer_method_explore.py \
    --method enc_supcon --model_path "$MODEL_PATH" \
    --adapter_path "$OUT" --audio_tower_ckpt "$OUT/audio_tower_trainables.bin" \
    --data_path "$DATA" --meta_path "$META" \
    --out_path "$OUT/scores_${DS}.json" --gpu "$GPU"
  python code/analyze_results.py \
    --scores "$OUT/scores_${DS}.json" --meta "$META" \
    --out "$OUT/summary_${DS}.json"
done
echo "Completed $METHOD init=$SEED data=$DATA_SEED. Results: $OUT"
