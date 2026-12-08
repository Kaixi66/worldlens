#!/usr/bin/env bash
# pi0.5 (+ WorldLens) 训练（openpi JAX，单进程多卡）。RoboTwin 2.0 50 任务联合训练，只用 demo_clean（每任务 50 条）。
# 配方 = 基于 RoboTwin pi05_aloha_full_base 的低成本研究配置：全量微调，global batch 32，30k 步。
#
#   MODE=worldlens GPUS=0,1 bash scripts/robotwin/pi05/train/train.sh
#   MODE=baseline  GPUS=2,3 bash scripts/robotwin/pi05/train/train.sh
#
# 选项：BACKGROUND=true  RESUME=true  SMOKE=true（20 步测试，不保存）  FSDP_DEVICES=4（显存 < 80GB 时）
#       EXP_NAME=worldlens_v1_bs32_30k  --dry-run
#       其余参数传给 train_worldlens_jax.py，如 --lambda-worldlens 0.005
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"

DATA="${WORLDLENS_DATA:-${ROOT}/data}"
CKPT="${WORLDLENS_CKPT:-${ROOT}/checkpoints}"
RUNS="${WORLDLENS_RUNS:-${ROOT}/runs}"
PY="${PI05_PYTHON:-${ROOT}/pi05/.venv/bin/python}"
# Processed RoboTwin 2.0 clean-50 set (README 3.1): hf://datasets/AAyano/RoboTwin2.0-aloha-agilex-clean50-processed
PI05_DATA_DIR="${PI05_DATA_DIR:-${DATA}/robotwin50_clean}"
export DINO_MODEL="${DINO_MODEL:-${CKPT}/dinov3-vitl16-pretrain-lvd1689m}"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-${CKPT}/openpi}"
export PI05_BASE_PARAMS="${PI05_BASE_PARAMS:-gs://openpi-assets/checkpoints/pi05_base/params}"
export WORLDLENS_PI05_CKPT_DIR="${RUNS}/pi05"
MODE="${MODE:-worldlens}"         # worldlens | baseline
GPUS="${GPUS:-0,1}"
# Full FT: default two-device sharding, or one on a single GPU. Override for smaller cards.
DEFAULT_FSDP=2
[[ "${GPUS}" == *,* ]] || DEFAULT_FSDP=1
export FSDP_DEVICES="${FSDP_DEVICES:-${DEFAULT_FSDP}}"
# Separate the fixed Full SFT recipe from older checkpoints.
EXP_NAME="${EXP_NAME:-${MODE}_v1_bs32_30k}"
[[ "${LORA:-false}" != true ]] || { echo "LoRA is no longer supported for RoboTwin pi0.5; use Full SFT." >&2; exit 2; }
DRY_RUN=false; extra=()
for a in "$@"; do [[ "$a" == --dry-run ]] && DRY_RUN=true || extra+=("$a"); done

case "${MODE}" in
  worldlens) CONFIG=pi05_robotwin50_worldlens ;;
  baseline)  CONFIG=pi05_robotwin50 ;;
  *) echo "MODE must be worldlens or baseline" >&2; exit 2 ;;
esac

args=(--config "${CONFIG}" --exp-name "${EXP_NAME}" --data-dir "${PI05_DATA_DIR}" --task-set 50 --data-mode clean
      --num-workers "${NUM_WORKERS:-12}" --fsdp-devices "${FSDP_DEVICES}")
[[ "${RESUME:-false}" == true ]] && args+=(--resume)
[[ "${SMOKE:-false}" == true ]] && args+=(--max-steps-this-run 20 --log-interval 1 --overwrite --no-keep-eval-params --save-interval 1000000)
CMD=("${PY}" scripts/train_worldlens_jax.py "${args[@]}" "${extra[@]}")
printf '%q ' "${CMD[@]}"; echo
${DRY_RUN} && exit 0

for p in "${PY}" "${PI05_DATA_DIR}" "${ROOT}/pi05/assets/robotwin/robotwin50_clean/norm_stats.json"; do
  [[ -e "$p" ]] || { echo "Missing: $p (see README)" >&2; exit 1; }
done
[[ "${MODE}" == baseline || -f "${DINO_MODEL}/config.json" ]] || { echo "Missing: ${DINO_MODEL} (see README)" >&2; exit 1; }
mkdir -p "${RUNS}/pi05/logs"
LOG="${RUNS}/pi05/logs/${CONFIG}_${EXP_NAME}_$(date +%Y%m%d_%H%M%S).log"
git -C "${ROOT}" rev-parse HEAD > "${LOG%.log}.commit" 2>/dev/null || true
cd "${ROOT}/pi05"
export CUDA_VISIBLE_DEVICES="${GPUS}" XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export PYTHONUNBUFFERED=1 WANDB_MODE="${WANDB_MODE:-disabled}"
if [[ "${BACKGROUND:-false}" == true ]]; then
  nohup "${CMD[@]}" > "${LOG}" 2>&1 &
  echo "PID $! | log ${LOG} | progress: ${RUNS}/pi05/${CONFIG}/${EXP_NAME}/train_log.jsonl"
else
  "${CMD[@]}" 2>&1 | tee "${LOG}"
fi
