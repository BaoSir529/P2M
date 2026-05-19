#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
GPU="${GPU:-0}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$GPU}"

cmd="${1:-help}"

case "$cmd" in
  smoke)
    "$PYTHON_BIN" train.py \
      --mode fit \
      --experiment_name smoke_p2m_meld \
      --accelerator gpu \
      --devices 1 \
      --batch_size 1 \
      --epochs 1 \
      --fast_dev_run
    (
      cd emotion_predict
      "$PYTHON_BIN" train.py \
        --mode fit \
        --experiment_name smoke_emotion_meld \
        --accelerator gpu \
        --devices 1 \
        --batch_size 1 \
        --epochs 1 \
        --fast_dev_run
    )
    ;;

  train_p2m_meld)
    "$PYTHON_BIN" train.py \
      --mode fit \
      --dataset_name meld \
      --experiment_name p2m_meld \
      --accelerator gpu \
      --devices 1 \
      --batch_size 6 \
      --epochs 8
    ;;

  train_p2m_iemocap)
    "$PYTHON_BIN" train.py \
      --mode fit \
      --dataset_name iemocap \
      --experiment_name p2m_iemocap \
      --accelerator gpu \
      --devices 1 \
      --batch_size 6 \
      --epochs 8
    ;;

  train_emotion_meld)
    (
      cd emotion_predict
      "$PYTHON_BIN" train.py \
        --mode fit \
        --dataset_name meld \
        --experiment_name emotion_meld \
        --accelerator gpu \
        --devices 1 \
        --batch_size 6 \
        --epochs 8
    )
    ;;

  train_emotion_iemocap)
    (
      cd emotion_predict
      "$PYTHON_BIN" train.py \
        --mode fit \
        --dataset_name iemocap \
        --experiment_name emotion_iemocap \
        --accelerator gpu \
        --devices 1 \
        --batch_size 6 \
        --epochs 8
    )
    ;;

  help|*)
    cat <<'EOF'
Usage:
  bash run.bash smoke
  bash run.bash train_p2m_meld
  bash run.bash train_p2m_iemocap
  bash run.bash train_emotion_meld
  bash run.bash train_emotion_iemocap

Environment:
  GPU=3 bash run.bash train_emotion_meld
  ROBERTA_CACHE_PATH=/path/to/roberta-base bash run.bash smoke
EOF
    ;;
esac

