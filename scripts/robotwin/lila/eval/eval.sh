#!/usr/bin/env bash
# LiLa-WAM (+ WorldLens) 的 RoboTwin 2.0 仿真评测。
# 默认：50 任务，demo_clean，unseen 指令，每任务 100 次，seed 0；Stage 1 epoch 12 的 checkpoint。
#
#   MODE=worldlens GPUS=0,1,2,3 bash scripts/robotwin/lila/eval/eval.sh
#   MODE=baseline  GPUS=4,5,6,7 bash scripts/robotwin/lila/eval/eval.sh
#
# 选项：BACKGROUND=true  TASKS="adjust_bottle stamp_seal"  TEST_NUM=100  TASK_CONFIG=demo_randomized  SAVE_VIDEOS=1
#       EPOCH=12  STAGE=stage1  CHECKPOINT=/path/to/checkpoint_xxx.pt
# GPUS 中每个 ID 起一个仿真 worker（可重复，如 0,0,1,1），任务按 round-robin 分配。结果：<OUT>/summary.txt
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"

DATA="${WORLDLENS_DATA:-${ROOT}/data}"
RUNS="${WORLDLENS_RUNS:-${ROOT}/runs}"
PY="${LILA_PYTHON:-${ROOT}/lila/.venv/bin/python}"
ROBOTWIN="${ROBOTWIN_ROOT:-${ROOT}/third_party/RoboTwin}"

MODE="${MODE:-worldlens}"
case "${MODE}" in
  worldlens) RUN="${RUN_NAME:-robotwin50_worldlens_${VERSION:-v712}}" ;;
  baseline)  RUN="${RUN_NAME:-robotwin50_baseline}" ;;
  *) echo "MODE must be worldlens or baseline" >&2; exit 2 ;;
esac
CHECKPOINT="${CHECKPOINT:-${RUNS}/lila/${STAGE:-stage1}/${RUN}/checkpoint_${RUN}_epoch_${EPOCH:-12}.pt}"
[[ -f "${CHECKPOINT}" ]] || { echo "No checkpoint: ${CHECKPOINT}" >&2; exit 2; }
NAME="${RUN}_$(basename "${CHECKPOINT}" .pt)"
TASK_CONFIG="${TASK_CONFIG:-demo_clean}"
OUT="${OUT_DIR:-${RUNS}/eval/lila/${NAME}/${TASK_CONFIG}/$(date +%Y%m%d_%H%M%S)}"
export GPUS="${GPUS:-0}" TASKS="${TASKS:-$(ls "${ROOT}/lila/data-500-taskcond" | grep -v '\.json$' | tr '\n' ' ')}"

run() {
  set -euo pipefail
  mkdir -p "${OUT}/logs"
  unset DISPLAY   # 不依赖 SSH/VS Code 的 X 转发，否则会话断开时 worker 会崩溃
  export MPLBACKEND=Agg OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 ROBOTWIN_ROOT="${ROBOTWIN}" EVAL_SAVE_VIDEOS="${SAVE_VIDEOS:-0}"
  export LD_LIBRARY_PATH="$("${PY}" -c 'import torch, os; print(os.path.dirname(torch.__file__))')/lib:${LD_LIBRARY_PATH:-}"
  local gpus tasks pids=() w i fail=0
  IFS=, read -r -a gpus <<< "${GPUS}"; read -r -a tasks <<< "${TASKS}"
  for ((w = 0; w < ${#gpus[@]}; w++)); do
    local shard=()
    for ((i = w; i < ${#tasks[@]}; i += ${#gpus[@]})); do shard+=("${tasks[i]}"); done
    (( ${#shard[@]} )) || continue
    echo "[worker ${w}] GPU ${gpus[w]}: ${shard[*]}"
    (cd "${ROBOTWIN}" && CUDA_VISIBLE_DEVICES="${gpus[w]}" PYTHONPATH="${ROBOTWIN}:${ROOT}/lila" "${PY}" "${ROOT}/lila/eval_vla_bridge.py" \
      --task_names "${shard[@]}" --task_config "${TASK_CONFIG}" --instruction_type "${INSTRUCTION_TYPE:-unseen}" \
      --ckpt_setting "${NAME}" --checkpoint_ep 0 --checkpoint_path "${CHECKPOINT}" \
      --config_path "$(dirname "${CHECKPOINT}")/config.yaml" --norm_stats_path "${DATA}/robotwin50_mix200_assets/stat-robotwin50-mix200.json" \
      --model_base_path "${ROOT}/lila" --vla_root "${ROOT}/lila" --save_root "${OUT}" --result_json "${OUT}/results_${w}.json" \
      --seed "${SEED:-0}" --test_num "${TEST_NUM:-100}" > "${OUT}/logs/worker_${w}.log" 2>&1) &
    pids+=("$!")
  done
  for i in "${!pids[@]}"; do wait "${pids[i]}" || { echo "worker ${i} failed: ${OUT}/logs/worker_${i}.log" >&2; fail=1; }; done
  "${PY}" "${ROOT}/lila/utils/summarize_eval.py" "${OUT}" "${NAME}"
  return "${fail}"
}

[[ -f "${ROBOTWIN}/task_config/${TASK_CONFIG}.yml" ]] || { echo "RoboTwin not found: ${ROBOTWIN} (see README)" >&2; exit 1; }
echo "checkpoint: ${CHECKPOINT}"; echo "output:     ${OUT}"
if [[ "${BACKGROUND:-false}" == true ]]; then
  mkdir -p "${OUT}"
  export -f run; export ROOT DATA PY ROBOTWIN CHECKPOINT NAME TASK_CONFIG OUT
  nohup bash -c run > "${OUT}/eval.log" 2>&1 &
  echo "PID $! | log ${OUT}/eval.log"
else
  run
fi
