#!/bin/bash
# Stage-3 Principled Latent-AdaY (Factorized, Multiplicative, with L_Hybrid) launcher.
# Mirrors run_train.sh's per-dataset config table and fixed AE checkpoint naming.

set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export WANDB_MODE="${WANDB_MODE:-disabled}"

# ============ User-tunable ============
dataset="${DATASET:-ETTh1}"
model="${MODEL:-DLinear}"
pred_len="${PRED_LEN:-96}"
forecaster_ckpt="${FORECASTER_CKPT:-}"

adapter_type="${ADAPTER_TYPE:-latent_aday}"      # latent_aday | obs_aday | latent_to_obs_aday
adapter_form="${ADAPTER_FORM:-mul}"              # mul | add_scaled | add
adapter_delta="${ADAPTER_DELTA:-0.1}"
adapter_rank="${ADAPTER_RANK:-32}"
obs_weight="${OBS_WEIGHT:-1.0}"
lambda_z="${LAMBDA_Z:-0.1}"
adapter_lr="${ADAPTER_LR:-0.0001}"
adapter_epochs="${ADAPTER_EPOCHS:-20}"
adapter_train_split="${ADAPTER_TRAIN_SPLIT:-train}"
# ======================================

declare -A data_path=(
  ["ETTh1"]="ETTh1.csv" ["ETTh2"]="ETTh2.csv"
  ["ETTm1"]="ETTm1.csv" ["ETTm2"]="ETTm2.csv"
  ["weather"]="weather.csv" ["exchange_rate"]="exchange_rate.csv"
  ["electricity"]="electricity.csv" ["traffic"]="traffic.csv"
  ["Solar"]="solar_AL.txt"
)

declare -A root_path=(
  ["ETTh1"]="./dataset/ETT-small/" ["ETTh2"]="./dataset/ETT-small/"
  ["ETTm1"]="./dataset/ETT-small/" ["ETTm2"]="./dataset/ETT-small/"
  ["weather"]="./dataset/weather/" ["exchange_rate"]="./dataset/exchange_rate/"
  ["electricity"]="./dataset/electricity/" ["traffic"]="./dataset/traffic/"
  ["Solar"]="./dataset/Solar/"
)

declare -A data_name=(
  ["ETTh1"]="ETTh1" ["ETTh2"]="ETTh2"
  ["ETTm1"]="ETTm1" ["ETTm2"]="ETTm2"
  ["weather"]="custom" ["exchange_rate"]="custom"
  ["electricity"]="custom" ["traffic"]="custom"
  ["Solar"]="Solar"
)

declare -A enc_in=(
  ["ETTh1"]=7 ["ETTh2"]=7 ["ETTm1"]=7 ["ETTm2"]=7
  ["weather"]=21 ["exchange_rate"]=8 ["electricity"]=321
  ["traffic"]=862 ["Solar"]=137
)

declare -A ae_d_model=(
  ["ETTh1"]=32 ["ETTh2"]=64 ["ETTm1"]=32 ["ETTm2"]=64
  ["weather"]=64 ["exchange_rate"]=128 ["electricity"]=512
  ["traffic"]=512 ["Solar"]=256
)

declare -A ae_d_ff=(
  ["ETTh1"]=64 ["ETTh2"]=128 ["ETTm1"]=64 ["ETTm2"]=128
  ["weather"]=128 ["exchange_rate"]=256 ["electricity"]=1024
  ["traffic"]=1024 ["Solar"]=512
)

declare -A ae_des=(
  ["ETTh1"]="Exp-sl24-lr0.0005-500-32bs" ["ETTh2"]="Exp-sl24-lr0.0005-500-32bs"
  ["ETTm1"]="Exp-sl24-lr0.0005-500-32bs" ["ETTm2"]="Exp-sl24-lr0.0005-500-32bs"
  ["weather"]="Exp-sl24-lr0.0005-500-32bs" ["exchange_rate"]="Exp-sl24-lr0.0005-500-32bs"
  ["electricity"]="Exp-lr0.0001-500-16bs" ["traffic"]="Exp-lr0.0001-500-16bs"
  ["Solar"]="Exp-sl24-lr0.0005-500-32bs"
)

declare -A batch_size=(
  ["ETTh1"]=256 ["ETTh2"]=256 ["ETTm1"]=256 ["ETTm2"]=256
  ["weather"]=256 ["exchange_rate"]=256 ["electricity"]=32
  ["traffic"]=32 ["Solar"]=32
)

declare -A step_size=(
  ["ETTh1"]=1 ["ETTh2"]=1 ["ETTm1"]=1 ["ETTm2"]=1
  ["weather"]=1 ["exchange_rate"]=1 ["electricity"]=60
  ["traffic"]=60 ["Solar"]=60
)

ae_seq_len=24
ae_path="./checkpoints/AutoEncoder_MLP_MAE_${dataset}_AE_${data_name[$dataset]}_ftM_sl${ae_seq_len}_dm${ae_d_model[$dataset]}_dff${ae_d_ff[$dataset]}_lradj0_${ae_des[$dataset]}_0/checkpoint.pth"

if [ ! -f "$ae_path" ]; then
  echo "ERROR: pretrained AE not found at: $ae_path"
  exit 1
fi

if [ -z "$forecaster_ckpt" ]; then
  # Auto-discover latest matching Stage-2 checkpoint from run_train.sh
  forecaster_ckpt=$(ls -td ./checkpoints/LatentV20_AE_MAE_long_term_forecast_Latent_${model}_${dataset}_pl${pred_len}_${model}_*/checkpoint.pth 2>/dev/null | head -n 1 || true)
fi

if [ -z "$forecaster_ckpt" ] || [ ! -f "$forecaster_ckpt" ]; then
  echo "ERROR: Stage-2 forecaster checkpoint not found. Run 'bash run_train.sh' first or set FORECASTER_CKPT=/path/to/checkpoint.pth"
  exit 1
fi

echo "Dataset         : $dataset"
echo "Model           : $model (pred_len=$pred_len)"
echo "AE checkpoint   : $ae_path"
echo "Stage-2 ckpt    : $forecaster_ckpt"
echo "Adapter         : $adapter_type ($adapter_form, delta=$adapter_delta, rank=$adapter_rank, obs_w=$obs_weight, lambda_z=$lambda_z)"
echo "----------------------------------------------------------------"

python -u my_train_adapter.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --model_id "LatentAdaY_${model}_${dataset}_pl${pred_len}" \
  --model "$model" \
  --data "${data_name[$dataset]}" \
  --root_path "${root_path[$dataset]}" \
  --data_path "${data_path[$dataset]}" \
  --features M \
  --use_norm 1 \
  --seq_len 720 \
  --label_len 0 \
  --pred_len "$pred_len" \
  --step "${step_size[$dataset]}" \
  --enc_in "${enc_in[$dataset]}" \
  --dec_in "${enc_in[$dataset]}" \
  --c_out "${enc_in[$dataset]}" \
  --d_model "${ae_d_model[$dataset]}" \
  --d_ff "${ae_d_ff[$dataset]}" \
  --e_layers 2 \
  --d_layers 1 \
  --n_heads 4 \
  --dropout 0.1 \
  --batch_size "${batch_size[$dataset]}" \
  --seed 42 \
  --use_latent \
  --encoder_type AE \
  --ae_type MLP \
  --ae_loss MAE \
  --autoencoder_path "$ae_path" \
  --forecaster_path "$forecaster_ckpt" \
  --adapter_type "$adapter_type" \
  --adapter_form "$adapter_form" \
  --adapter_delta "$adapter_delta" \
  --adapter_rank "$adapter_rank" \
  --obs_weight "$obs_weight" \
  --lambda_z "$lambda_z" \
  --adapter_lr "$adapter_lr" \
  --adapter_epochs "$adapter_epochs" \
  --adapter_train_split "$adapter_train_split" \
  --cache_latents \
  --pre_diagnostics \
  --online \
  --des Exp \
  "$@"
