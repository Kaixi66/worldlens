#!/usr/bin/env bash
# LiLa-WAM (+ WorldLens) 训练。RoboTwin 2.0 50 任务联合训练，clean + randomized（每任务 50 + 200），单卡。
#
#   MODE=worldlens GPUS=0 bash scripts/robotwin/lila/train/train.sh
#   MODE=baseline  GPUS=1 bash scripts/robotwin/lila/train/train.sh
#
# 选项：BACKGROUND=true  STAGE=stage2  VERSION=v712  BATCH_SIZE=128  --dry-run
#       其余参数作为 OmegaConf 覆盖传给 train.py，如 training.lambda_worldlens=0.017
# 同一个 RUN_NAME 再次运行会从最新 checkpoint 续训。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"

DATA="${WORLDLENS_DATA:-${ROOT}/data}"
CKPT="${WORLDLENS_CKPT:-${ROOT}/checkpoints}"
RUNS="${WORLDLENS_RUNS:-${ROOT}/runs}"
PY="${LILA_PYTHON:-${ROOT}/lila/.venv/bin/python}"
VIEW="${DATA}/robotwin50_mix200"
ASSETS="${DATA}/robotwin50_mix200_assets"
DINO="${DINO_MODEL:-${CKPT}/dinov3-vitl16-pretrain-lvd1689m}"

MODE="${MODE:-worldlens}"         # worldlens | baseline
VERSION="${VERSION:-v712}"
STAGE="${STAGE:-stage1}"          # stage1（版本对比用）| stage2
GPUS="${GPUS:-0}"                # 单卡
DRY_RUN=false; overrides=()
for a in "$@"; do [[ "$a" == --dry-run ]] && DRY_RUN=true || overrides+=("$a"); done

case "${MODE}" in
  worldlens) CONFIG="${ROOT}/lila/configs/robotwin50_worldlens_${VERSION}.yaml"; RUN="${RUN_NAME:-robotwin50_worldlens_${VERSION}}" ;;
  baseline)  CONFIG="${ROOT}/lila/configs/robotwin50_baseline.yaml";             RUN="${RUN_NAME:-robotwin50_baseline}" ;;
  *) echo "MODE must be worldlens or baseline" >&2; exit 2 ;;
esac
case "${STAGE}" in
  stage1) EPOCHS=12; LR=2e-4; LR_MIN=5e-5 ;;
  stage2) EPOCHS=4;  LR=4e-5; LR_MIN=4e-5; overrides=(training.worldlens_warmup_ratio=0.0 "${overrides[@]}") ;;
  *) echo "STAGE must be stage1 or stage2" >&2; exit 2 ;;
esac
OUT="${RUNS}/lila/${STAGE}/${RUN}"

latest() {  # latest checkpoint_<RUN>_epoch_<n>.pt in $1 with n <= $2
  { ls "$1"/checkpoint_"${RUN}"_epoch_*.pt 2>/dev/null || true; } |
    awk -F'_epoch_' -v max="$2" '{n=$2; sub(/\.pt$/,"",n); if (n+0 <= max) print n+0, $0}' | sort -n | tail -1 | cut -d' ' -f2-
}
args=(--config "${CONFIG}" --norm_stats_path "${ASSETS}/stat-robotwin50-mix200.json" --save_dir "${OUT}")
resume="$(latest "${OUT}" "${EPOCHS}")"
if [[ -n "${resume}" ]]; then
  args+=(--resume "${resume}")
elif [[ "${STAGE}" == stage2 ]]; then
  init="$(latest "${RUNS}/lila/stage1/${RUN}" 12)"
  [[ "${init}" == *_epoch_12.pt ]] || { echo "Stage 2 needs ${RUNS}/lila/stage1/${RUN}/checkpoint_${RUN}_epoch_12.pt" >&2; ${DRY_RUN} || exit 2; }
  args+=(--init_from "${init}")
fi

CMD=("${PY}" train.py "${args[@]}" --set
  "dataset.dataset_dir=${VIEW}" "dataset.task_cond_dir=${ASSETS}/taskcond" "model.vision_encoder.checkpoint_path=${DINO}"
  "training.epochs=${EPOCHS}" "training.learning_rate=${LR}" "training.lr_min=${LR_MIN}"
  "training.batch_size=${BATCH_SIZE:-128}" "training.grad_accum_steps=${GRAD_ACCUM_STEPS:-1}" "training.seed=${SEED:-42}"
  "training.save_interval_epoch=2" "training.checkpoint_tag=${RUN}" "system.num_workers=${NUM_WORKERS:-16}" "${overrides[@]}")
printf '%q ' "${CMD[@]}"; echo
${DRY_RUN} && exit 0

for p in "${PY}" "${CONFIG}" "${VIEW}" "${ASSETS}/taskcond/meta.json" "${DINO}/config.json"; do
  [[ -e "$p" ]] || { echo "Missing: $p (see README)" >&2; exit 1; }
done
mkdir -p "${OUT}"
LOG="${OUT}/train_${STAGE}_$(date +%Y%m%d_%H%M%S).log"
git -C "${ROOT}" rev-parse HEAD > "${LOG%.log}.commit" 2>/dev/null || true
cd "${ROOT}/lila"
export CUDA_VISIBLE_DEVICES="${GPUS}" PYTHONPATH="${ROOT}/lila" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
if [[ "${BACKGROUND:-false}" == true ]]; then
  nohup "${CMD[@]}" > "${LOG}" 2>&1 &
  echo "PID $! | log ${LOG}"
else
  "${CMD[@]}" 2>&1 | tee "${LOG}"
fi
