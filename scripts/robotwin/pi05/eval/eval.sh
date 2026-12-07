#!/usr/bin/env bash
# pi0.5 (+ WorldLens) 的 RoboTwin 2.0 仿真评测，协议与 LiLa 完全相同。
# 默认：50 任务，demo_clean，unseen 指令，每任务 100 次，seed 0；最新的 eval/<step> 权重；每个动作 chunk 执行 50 步。
# 每张 GPU 起一个 openpi 策略服务（pi05 环境）+ 一个仿真 worker（lila 环境）。
#
#   MODE=worldlens GPUS=0,1,2,3 bash scripts/robotwin/pi05/eval/eval.sh
#   MODE=baseline  GPUS=4,5,6,7 bash scripts/robotwin/pi05/eval/eval.sh
#
# 选项：BACKGROUND=true  TASKS="adjust_bottle stamp_seal"  TEST_NUM=100  TASK_CONFIG=demo_randomized  SAVE_VIDEOS=1
#       EXP_NAME=worldlens_v1_bs32_30k  STEP=29999  LORA=true  CHECKPOINT=/path/to/eval/<step>
# 结果：<OUT>/summary.txt
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"

CKPT="${WORLDLENS_CKPT:-${ROOT}/checkpoints}"
RUNS="${WORLDLENS_RUNS:-${ROOT}/runs}"
PY="${PI05_PYTHON:-${ROOT}/pi05/.venv/bin/python}"      # 策略服务
SIM_PY="${LILA_PYTHON:-${ROOT}/lila/.venv/bin/python}"  # 仿真
ROBOTWIN="${ROBOTWIN_ROOT:-${ROOT}/third_party/RoboTwin}"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-${CKPT}/openpi}"

MODE="${MODE:-worldlens}"
case "${MODE}" in
  worldlens) CONFIG=pi05_robotwin50_worldlens ;;
  baseline)  CONFIG=pi05_robotwin50 ;;
  *) echo "MODE must be worldlens or baseline" >&2; exit 2 ;;
esac
[[ "${LORA:-false}" == true ]] && CONFIG="${CONFIG}_lora"
DEFAULT_EXP_NAME="${MODE}_v1_bs32_30k"
[[ "${LORA:-false}" != true ]] || DEFAULT_EXP_NAME="${MODE}_v1"
EXP_NAME="${EXP_NAME:-${DEFAULT_EXP_NAME}}"
if [[ -z "${CHECKPOINT:-}" ]]; then
  STEP="${STEP:-$({ ls "${RUNS}/pi05/${CONFIG}/${EXP_NAME}/eval" 2>/dev/null || true; } | sort -n | tail -1)}"
  CHECKPOINT="${RUNS}/pi05/${CONFIG}/${EXP_NAME}/eval/${STEP}"
fi
[[ -d "${CHECKPOINT}/params" ]] || { echo "No checkpoint: ${CHECKPOINT}" >&2; exit 2; }
NAME="${CONFIG}_${EXP_NAME}_step$(basename "${CHECKPOINT}")"
TASK_CONFIG="${TASK_CONFIG:-demo_clean}"
OUT="${OUT_DIR:-${RUNS}/eval/pi05/${NAME}/${TASK_CONFIG}/$(date +%Y%m%d_%H%M%S)}"
PORT="${PORT_BASE:-$((8100 + RANDOM % 500))}"
export GPUS="${GPUS:-0}" TASKS="${TASKS:-$(ls "${ROOT}/lila/data-500-taskcond" | grep -v '\.json$' | tr '\n' ' ')}"

run() {
  set -euo pipefail
  mkdir -p "${OUT}/logs"
  unset DISPLAY   # 不依赖 SSH/VS Code 的 X 转发，否则会话断开时 worker 会崩溃
  export MPLBACKEND=Agg OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 ROBOTWIN_ROOT="${ROBOTWIN}" EVAL_SAVE_VIDEOS="${SAVE_VIDEOS:-0}"
  export PI05_EXEC_STEPS="${EXEC_STEPS:-50}" XLA_PYTHON_CLIENT_PREALLOCATE=false
  local gpus tasks pids=() w i fail=0
  IFS=, read -r -a gpus <<< "${GPUS}"; read -r -a tasks <<< "${TASKS}"

  servers=()   # 全局：EXIT 时关闭
  trap 'kill "${servers[@]}" 2>/dev/null || true' EXIT
  for i in "${!gpus[@]}"; do
    (cd "${ROOT}/pi05" && CUDA_VISIBLE_DEVICES="${gpus[i]}" exec "${PY}" scripts/serve_policy.py --port $((PORT + i)) \
      policy:checkpoint --policy.config "${CONFIG}" --policy.dir "${CHECKPOINT}" > "${OUT}/logs/server_${i}.log" 2>&1) &
    servers+=("$!")
  done
  for i in "${!gpus[@]}"; do   # 等策略服务就绪（首次加载 1~2 分钟）
    until (exec 3<>"/dev/tcp/127.0.0.1/$((PORT + i))") 2>/dev/null; do
      kill -0 "${servers[i]}" 2>/dev/null || { echo "server ${i} died: ${OUT}/logs/server_${i}.log" >&2; return 1; }
      sleep 5
    done
  done

  for ((w = 0; w < ${#gpus[@]}; w++)); do
    local shard=()
    for ((i = w; i < ${#tasks[@]}; i += ${#gpus[@]})); do shard+=("${tasks[i]}"); done
    (( ${#shard[@]} )) || continue
    echo "[worker ${w}] GPU ${gpus[w]}: ${shard[*]}"
    # runpy：让 pi05/robotwin_client 排在 sys.path 最前，避免导入 lila/ 下 LiLa 自己的 robotwin_infer.py
    (cd "${ROBOTWIN}" && CUDA_VISIBLE_DEVICES="${gpus[w]}" PI05_SERVER_PORT=$((PORT + w)) PYTHONPATH="${ROBOTWIN}:${ROOT}/pi05/robotwin_client" \
      "${SIM_PY}" -c 'import runpy, sys; sys.path.insert(0, sys.argv[1]); b = sys.argv[2]; sys.argv = [b] + sys.argv[3:]; runpy.run_path(b, run_name="__main__")' \
      "${ROOT}/pi05/robotwin_client" "${ROOT}/lila/eval_vla_bridge.py" \
      --task_names "${shard[@]}" --task_config "${TASK_CONFIG}" --instruction_type "${INSTRUCTION_TYPE:-unseen}" \
      --ckpt_setting "${NAME}" --checkpoint_ep 0 --checkpoint_path "${CHECKPOINT}" --config_path none --norm_stats_path none \
      --model_base_path "${ROOT}/pi05/robotwin_client" --vla_root "${ROOT}/pi05/robotwin_client" --save_root "${OUT}" \
      --result_json "${OUT}/results_${w}.json" --seed "${SEED:-0}" --test_num "${TEST_NUM:-100}" > "${OUT}/logs/worker_${w}.log" 2>&1) &
    pids+=("$!")
  done
  for i in "${!pids[@]}"; do wait "${pids[i]}" || { echo "worker ${i} failed: ${OUT}/logs/worker_${i}.log" >&2; fail=1; }; done
  "${SIM_PY}" "${ROOT}/lila/utils/summarize_eval.py" "${OUT}" "${NAME}"
  return "${fail}"
}

[[ -f "${ROBOTWIN}/task_config/${TASK_CONFIG}.yml" ]] || { echo "RoboTwin not found: ${ROBOTWIN} (see README)" >&2; exit 1; }
echo "checkpoint: ${CHECKPOINT}"; echo "output:     ${OUT}"
if [[ "${BACKGROUND:-false}" == true ]]; then
  mkdir -p "${OUT}"
  export -f run; export ROOT PY SIM_PY ROBOTWIN CONFIG CHECKPOINT NAME TASK_CONFIG OUT PORT
  nohup bash -c run > "${OUT}/eval.log" 2>&1 &
  echo "PID $! | log ${OUT}/eval.log"
else
  run
fi
