#!/usr/bin/env bash

# ==============================================================================
# run_org_loop.sh — 面向 Seq2Exp 中文研究流程的 Codex 自动实验循环脚本
# ==============================================================================
#
# 设计目标：
# 1. 外层 bash 负责循环、时间限制、工作树隔离、结果汇总、keep/discard
# 2. Codex 每轮只负责做“一次实验循环”
# 3. 不再只靠 prompt 约束；关键流程由脚本显式控制
#
# 用法：
#   ./autoresearch/run_org_loop.sh <org> <model> <tag> [max_hours] [reasoning_effort] [verbosity]
#
# 示例：
#   ./autoresearch/run_org_loop.sh exp001 gpt-5.3-codex mar25 6 xhigh low
#   ./autoresearch/run_org_loop.sh exp002 gpt-5.3-codex anchorloop 8 high medium
#
# 输出：
#   autoresearch/loop_runs/<org>_<tag>/
#     timing.log            每轮耗时和决策
#     output.log            Codex 全量输出
#     results.tsv           循环过程中的累计结果
#     notes.md              循环过程中的累计笔记
#     last_message.txt      最近一轮 Codex 的最终消息
#     worktree/             独立 git worktree
# ==============================================================================

set -euo pipefail


# ==== 参数与基础路径 ====
usage() {
  cat <<'EOF'
用法：
  run_org_loop.sh <org> <model> <tag> [max_hours] [reasoning_effort] [verbosity]

参数：
  org         autoresearch org 名，例如 exp001 / exp002
  model       codex exec 使用的模型名，例如 gpt-5.3-codex
  tag         本次循环的唯一标签，会进入分支名和输出目录名
  max_hours   最长运行小时数，默认 6
  reasoning_effort
              Codex 推理强度，默认 xhigh
              常用取值：minimal / low / medium / high / xhigh
  verbosity   Codex 输出冗长度，默认 low
              常用取值：low / medium / high

示例：
  ./autoresearch/run_org_loop.sh exp001 gpt-5.3-codex mar25 6 xhigh low
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

ORG="${1:-}"
MODEL="${2:-}"
TAG="${3:-}"
MAX_HOURS="${4:-6}"
REASONING_EFFORT="${5:-${MODEL_REASONING_EFFORT:-xhigh}}"
MODEL_VERBOSITY="${6:-${MODEL_VERBOSITY:-low}}"

if [[ -z "$ORG" || -z "$MODEL" || -z "$TAG" ]]; then
  usage
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SEQ2EXP_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$SEQ2EXP_DIR/../.." && pwd)"
ORG_REL="OpenBio/Seq2Exp/autoresearch/orgs/${ORG}"
ORG_DIR="${SEQ2EXP_DIR}/autoresearch/orgs/${ORG}"

if [[ ! -d "$ORG_DIR" ]]; then
  echo "错误：找不到 org 目录：$ORG_DIR"
  exit 1
fi

if ! command -v codex >/dev/null 2>&1; then
  echo "错误：当前环境里没有 codex 命令。"
  exit 1
fi

MAX_SECONDS=$((MAX_HOURS * 3600))
BASE_COMMIT="${BASE_COMMIT:-$(git -C "$REPO_ROOT" rev-parse HEAD)}"
BASE_BRANCH="${BASE_BRANCH:-$(git -C "$REPO_ROOT" branch --show-current)}"
BRANCH_NAME="autoresearch/${ORG}/${TAG}"
LOOP_ROOT="${SEQ2EXP_DIR}/autoresearch/loop_runs/${ORG}_${TAG}"
WORKTREE_DIR="${LOOP_ROOT}/worktree"
TIMING_LOG="${LOOP_ROOT}/timing.log"
OUTPUT_LOG="${LOOP_ROOT}/output.log"
LOOP_RESULTS="${LOOP_ROOT}/results.tsv"
LOOP_NOTES="${LOOP_ROOT}/notes.md"
LAST_MESSAGE="${LOOP_ROOT}/last_message.txt"
WORKTREE_RESULTS="${WORKTREE_DIR}/${ORG_REL}/results.tsv"
WORKTREE_NOTES="${WORKTREE_DIR}/${ORG_REL}/notes.md"
WORKTREE_PROGRAM="${WORKTREE_DIR}/${ORG_REL}/program.md"
WORKTREE_TRAIN="${WORKTREE_DIR}/${ORG_REL}/train.py"

SPECIAL_PROMPT_NOTE=""
if [[ "$ORG" == "exp007" ]]; then
  SPECIAL_PROMPT_NOTE="$(cat <<'EOF'

exp007 特殊规则：
- `train.py` 一次实验会并行完整跑两个细胞系：`GM12878` 与 `K562` 各自占用一张 GPU。
- `results.tsv` 只会追加一行双细胞汇总结果，但不做算术平均。
- `val_mse / test_mse / test_mae` 写两个细胞中的较大值，`test_pearson` 写两个细胞中的较小值。
- 真正 keep 规则不是“平均变好”，而是 `GM12878` 与 `K562` 各自都要同时优于各自 baseline。
- `results.tsv` 会额外写 `gm12878_*`、`k562_*`、`dualcell_gate_*` 字段；外层脚本会按这些字段判定 keep / discard。
- 当前默认比较预算是每个细胞系 `5000 step`，默认 `val_check_interval=200`。
- 单细胞明细应写进各自的运行子目录和 `experiment_summary.json`，不要把 exp007 改回单细胞版本。
EOF
)"
elif [[ "$ORG" == "exp009" ]]; then
  SPECIAL_PROMPT_NOTE="$(cat <<'EOF'

exp009 特殊规则：
- `train.py` 一次实验会并行完整跑两个细胞系：`GM12878` 与 `K562` 各自占用一张 GPU。
- `results.tsv` 只会追加一行双细胞汇总结果，但不做算术平均。
- `val_mse / test_mse / test_mae` 写两个细胞中的较大值，`test_pearson` 写两个细胞中的较小值。
- 真正 keep 规则不是“平均变好”，而是 `GM12878` 与 `K562` 各自都要同时优于各自 baseline。
- `results.tsv` 会额外写 `gm12878_*`、`k562_*`、`dualcell_gate_*` 字段；外层脚本会按这些字段判定 keep / discard。
- 当前默认比较预算是每个细胞系 `1000 step`，但调度口径仍按 `50000 step` 组织。
- 单细胞明细应写进各自的运行子目录和 `experiment_summary.json`，不要把 exp009 改回单细胞版本。
EOF
)"
fi


# ==== 前置检查 ====
if [[ -n "$(git -C "$REPO_ROOT" status --porcelain --untracked-files=no)" ]]; then
  echo "错误：仓库当前有未提交修改。"
  echo "请先提交或清理当前工作区，再启动自动循环。"
  exit 1
fi

if git -C "$REPO_ROOT" rev-parse --verify "$BRANCH_NAME" >/dev/null 2>&1; then
  echo "错误：分支已存在：$BRANCH_NAME"
  echo "请换一个 tag，避免覆盖旧循环。"
  exit 1
fi

if [[ -e "$LOOP_ROOT" ]]; then
  echo "错误：输出目录已存在：$LOOP_ROOT"
  echo "请换一个 tag，避免覆盖旧循环。"
  exit 1
fi

mkdir -p "$LOOP_ROOT"


# ==== TSV / 日志辅助函数 ====
data_row_count() {
  python - "$1" <<'PY'
import csv
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
if not path.exists():
    print(0)
    raise SystemExit

with path.open("r", encoding="utf-8", newline="") as f:
    rows = list(csv.reader(f, delimiter="\t"))

print(max(len(rows) - 1, 0))
PY
}

best_row_json() {
  python - "$1" "$ORG" <<'PY'
import csv
import json
import math
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
org = sys.argv[2]
if not path.exists():
    print("{}")
    raise SystemExit

best_row = None
best_key = None
with path.open("r", encoding="utf-8", newline="") as f:
    reader = csv.DictReader(f, delimiter="\t")
    for row in reader:
        if row.get("status") != "ok":
            continue
        if org in {"exp007", "exp009"}:
            if str(row.get("dualcell_gate_pass", "")).lower() != "true":
                continue
            try:
                mse_ratio = float(row.get("dualcell_worst_mse_ratio", "nan"))
                mae_ratio = float(row.get("dualcell_worst_mae_ratio", "nan"))
                pearson_ratio = float(row.get("dualcell_worst_pearson_ratio", "nan"))
            except ValueError:
                continue
            if any(math.isnan(v) for v in (mse_ratio, mae_ratio, pearson_ratio)):
                continue
            key = (mse_ratio, mae_ratio, -pearson_ratio)
        else:
            raw = row.get("test_mse", "")
            try:
                value = float(raw)
            except (TypeError, ValueError):
                continue
            if math.isnan(value):
                continue
            key = (value,)
        if best_key is None or key < best_key:
            best_key = key
            best_row = row

print(json.dumps(best_row or {}, ensure_ascii=False))
PY
}

latest_row_json() {
  python - "$1" <<'PY'
import csv
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
if not path.exists():
    print("{}")
    raise SystemExit

with path.open("r", encoding="utf-8", newline="") as f:
    reader = list(csv.DictReader(f, delimiter="\t"))

print(json.dumps(reader[-1] if reader else {}, ensure_ascii=False))
PY
}

best_row_display() {
  python - "$1" "$ORG" <<'PY'
import json
import sys

row = json.loads(sys.argv[1])
org = sys.argv[2]
if not row:
    print("N/A")
    raise SystemExit
if org in {"exp007", "exp009"}:
    print(
        "gate_pass=true,worst_mse_ratio={:.6f},worst_mae_ratio={:.6f},worst_pearson_ratio={:.6f}".format(
            float(row["dualcell_worst_mse_ratio"]),
            float(row["dualcell_worst_mae_ratio"]),
            float(row["dualcell_worst_pearson_ratio"]),
        )
    )
else:
    print(row.get("test_mse", "N/A"))
PY
}

sync_runtime_files_into_worktree() {
  cp "$LOOP_RESULTS" "$WORKTREE_RESULTS"
  cp "$LOOP_NOTES" "$WORKTREE_NOTES"
}

sync_runtime_files_from_worktree() {
  cp "$WORKTREE_RESULTS" "$LOOP_RESULTS"
  cp "$WORKTREE_NOTES" "$LOOP_NOTES"
}


# ==== GPU 选择 ====
pick_gpus() {
  python - "$1" <<'PY'
import csv
import subprocess
import sys

required_count = int(sys.argv[1])
forbidden = {"2", "5", "6"}
preferred_order = ["1", "4", "7", "0", "3"]
allowed = set(preferred_order)

gpu_cmd = [
    "nvidia-smi",
    "--query-gpu=index,uuid,memory.used,utilization.gpu",
    "--format=csv,noheader,nounits",
]
proc_cmd = [
    "nvidia-smi",
    "--query-compute-apps=gpu_uuid,pid",
    "--format=csv,noheader,nounits",
]

try:
    gpu_out = subprocess.check_output(gpu_cmd, text=True, stderr=subprocess.DEVNULL)
except subprocess.CalledProcessError:
    print("")
    raise SystemExit

busy_uuids = set()
try:
    proc_out = subprocess.check_output(proc_cmd, text=True, stderr=subprocess.DEVNULL)
except subprocess.CalledProcessError:
    proc_out = ""

reader = csv.reader(line for line in proc_out.splitlines() if line.strip())
for row in reader:
    if not row:
        continue
    busy_uuids.add(row[0].strip())

inventory = {}
uuid_to_index = {}
reader = csv.reader(line for line in gpu_out.splitlines() if line.strip())
for row in reader:
    idx = row[0].strip()
    uuid = row[1].strip()
    mem = float(row[2].strip())
    util = float(row[3].strip())
    if idx in forbidden or idx not in allowed:
        continue
    inventory[idx] = {
        "mem": mem,
        "util": util,
        "busy": uuid in busy_uuids,
    }
    uuid_to_index[uuid] = idx

selected = []
for idx in preferred_order:
    info = inventory.get(idx)
    if info is None:
        continue
    if info["busy"]:
        continue
    if info["mem"] > 512:
        continue
    if info["util"] > 10:
        continue
    selected.append(idx)
    if len(selected) >= required_count:
        break

if len(selected) < required_count:
    print("")
else:
    print(",".join(selected))
PY
}


# ==== Prompt 构造 ====
build_prompt() {
  local iter="$1"
  cat <<EOF
你正在执行一个中文 Seq2Exp autoresearch 循环的第 ${iter} 轮。

工作根目录：${WORKTREE_DIR}
研究目录：OpenBio/Seq2Exp/autoresearch/orgs/${ORG}

你必须严格执行“一次完整实验循环”，然后停止，不要进入下一轮。

必须遵守的规则：
1. 先完整阅读：
   - OpenBio/Seq2Exp/autoresearch/orgs/${ORG}/program.md
   - OpenBio/Seq2Exp/autoresearch/orgs/${ORG}/train.py
   - OpenBio/Seq2Exp/autoresearch/orgs/${ORG}/results.tsv
   - OpenBio/Seq2Exp/autoresearch/orgs/${ORG}/notes.md
2. 你只允许修改：
   - OpenBio/Seq2Exp/autoresearch/orgs/${ORG}/train.py
   - OpenBio/Seq2Exp/autoresearch/orgs/${ORG}/notes.md（只用于记录实验想法与失败原因）
3. 禁止修改：
   - prepare.py
   - program.md
   - templates/
   - 其他 org
   - 主工程里无关文件
4. 优先改模型，不要把主要精力放在纯调参上。
5. 不要自行 git reset、不要切分支、不要删除文件。保留还是丢弃由外层脚本决定。
6. 不要提交 results.tsv。
7. 如果你修改了 train.py，请在运行前用中文提交一次 git commit。提交时只提交你实际改动的文件。

训练命令固定为：
cd OpenBio/Seq2Exp/autoresearch/orgs/${ORG} && python train.py > run.log 2>&1

${SPECIAL_PROMPT_NOTE}

检查结果时可用：
- grep "status=" run.log
- tail -n 80 run.log

如果 results.tsv 还没有真正的 baseline 结果，就先直接跑当前 baseline，不要改 train.py。
否则，只提出一个明确的模型想法，做一次实验，运行完，确认结果已经写入 results.tsv 后停止。

结束前请输出一小段中文总结：
- 这次是否改了模型
- 改了什么
- 结果如何
- 你认为下一轮最自然的方向是什么
EOF
}


# ==== 循环初始化 ====
cp "${ORG_DIR}/results.tsv" "$LOOP_RESULTS"
cp "${ORG_DIR}/notes.md" "$LOOP_NOTES"

git -C "$REPO_ROOT" worktree add -b "$BRANCH_NAME" "$WORKTREE_DIR" "$BASE_COMMIT" >/dev/null

sync_runtime_files_into_worktree

{
  echo "========================================"
  echo "Seq2Exp Autoresearch Loop - $(date -Iseconds)"
  echo "org: ${ORG}"
  echo "model: ${MODEL}"
  echo "reasoning_effort: ${REASONING_EFFORT}"
  echo "verbosity: ${MODEL_VERBOSITY}"
  echo "tag: ${TAG}"
  echo "base_branch: ${BASE_BRANCH}"
  echo "base_commit: ${BASE_COMMIT}"
  echo "branch: ${BRANCH_NAME}"
  echo "repo_root: ${REPO_ROOT}"
  echo "worktree: ${WORKTREE_DIR}"
  echo "max_hours: ${MAX_HOURS}"
  echo "========================================"
} | tee -a "$TIMING_LOG"


# ==== 主循环 ====
RUN_START="$(date +%s)"
ITER=0

while true; do
  NOW="$(date +%s)"
  ELAPSED_TOTAL=$((NOW - RUN_START))
  if [[ "$ELAPSED_TOTAL" -ge "$MAX_SECONDS" ]]; then
    echo "[${ORG}/${TAG}] 到达总时限 ${MAX_HOURS}h，停止循环。已完成 ${ITER} 轮。" | tee -a "$TIMING_LOG"
    break
  fi

  REQUIRED_GPU_COUNT=1
  if [[ "$ORG" == "exp007" || "$ORG" == "exp009" ]]; then
    REQUIRED_GPU_COUNT=2
  fi

  GPU_LIST="$(pick_gpus "$REQUIRED_GPU_COUNT")"
  if [[ -z "$GPU_LIST" ]]; then
    echo "[${ORG}/${TAG}] 当前没有足够的健康空闲 GPU（需要 ${REQUIRED_GPU_COUNT} 张，禁用 2/5/6）。60 秒后重试。" | tee -a "$TIMING_LOG"
    sleep 60
    continue
  fi

  ITER=$((ITER + 1))
  ITER_START="$(date +%s)"
  PRE_HEAD="$(git -C "$WORKTREE_DIR" rev-parse HEAD)"
  PRE_ROWS="$(data_row_count "$LOOP_RESULTS")"
  BEST_BEFORE_JSON="$(best_row_json "$LOOP_RESULTS")"
  BEST_BEFORE="$(best_row_display "$BEST_BEFORE_JSON")"
  REMAINING_MIN=$(( (MAX_SECONDS - ELAPSED_TOTAL) / 60 ))

  sync_runtime_files_into_worktree

  echo "[${ORG}/${TAG}] iter=${ITER} start=$(date -Iseconds) remaining=${REMAINING_MIN}min gpus=${GPU_LIST} best_before=${BEST_BEFORE}" | tee -a "$TIMING_LOG"

  PROMPT="$(build_prompt "$ITER")"

  (
    cd "$WORKTREE_DIR"
    CMD=(
      codex exec
      -m "$MODEL"
      -c "model_reasoning_effort=\"$REASONING_EFFORT\""
      -c "model_verbosity=\"$MODEL_VERBOSITY\""
      --dangerously-bypass-approvals-and-sandbox
      -C "$WORKTREE_DIR"
      -o "$LAST_MESSAGE"
      "$PROMPT"
    )
    CUDA_VISIBLE_DEVICES="$GPU_LIST" "${CMD[@]}"
  ) 2>&1 | tee -a "$OUTPUT_LOG" || true

  POST_HEAD="$(git -C "$WORKTREE_DIR" rev-parse HEAD)"
  sync_runtime_files_from_worktree
  POST_ROWS="$(data_row_count "$LOOP_RESULTS")"
  NEW_ROWS=$((POST_ROWS - PRE_ROWS))
  LATEST_JSON="$(latest_row_json "$LOOP_RESULTS")"

  DECISION="discard"
  LATEST_STATUS="no_result"
  LATEST_CASE="n/a"
  LATEST_TEST_MSE="N/A"
  LATEST_TEST_MAE="N/A"
  LATEST_TEST_PEARSON="N/A"
  LATEST_GATE_PASS="n/a"

  if [[ "$POST_ROWS" -gt "$PRE_ROWS" ]]; then
    mapfile -t PARSED < <(
      python - <<'PY' "$LATEST_JSON"
import json
import sys

row = json.loads(sys.argv[1])
print(row.get("case_name", "n/a"))
print(row.get("status", ""))
print(row.get("test_mse", ""))
print(row.get("test_mae", ""))
print(row.get("test_pearson", ""))
print(row.get("dualcell_gate_pass", ""))
PY
    )
    LATEST_CASE="${PARSED[0]}"
    LATEST_STATUS="${PARSED[1]}"
    LATEST_TEST_MSE="${PARSED[2]:-N/A}"
    LATEST_TEST_MAE="${PARSED[3]:-N/A}"
    LATEST_TEST_PEARSON="${PARSED[4]:-N/A}"
    LATEST_GATE_PASS="${PARSED[5]:-n/a}"

    if [[ "$ORG" == "exp007" || "$ORG" == "exp009" ]]; then
      DECISION="$(python - <<'PY' "$LATEST_JSON" "$BEST_BEFORE_JSON"
import json
import math
import sys

latest = json.loads(sys.argv[1])
best = json.loads(sys.argv[2])

if latest.get("status") != "ok":
    print("crash")
    raise SystemExit

if str(latest.get("dualcell_gate_pass", "")).lower() != "true":
    print("discard")
    raise SystemExit

try:
    latest_key = (
        float(latest["dualcell_worst_mse_ratio"]),
        float(latest["dualcell_worst_mae_ratio"]),
        -float(latest["dualcell_worst_pearson_ratio"]),
    )
except (KeyError, TypeError, ValueError):
    print("crash")
    raise SystemExit

if any(math.isnan(v) for v in latest_key):
    print("crash")
    raise SystemExit

if not best:
    print("keep")
    raise SystemExit

try:
    best_key = (
        float(best["dualcell_worst_mse_ratio"]),
        float(best["dualcell_worst_mae_ratio"]),
        -float(best["dualcell_worst_pearson_ratio"]),
    )
except (KeyError, TypeError, ValueError):
    print("keep")
    raise SystemExit

if any(math.isnan(v) for v in best_key):
    print("keep")
    raise SystemExit

print("keep" if latest_key < best_key else "discard")
PY
)"
    elif [[ "$LATEST_STATUS" == "ok" && -n "$LATEST_TEST_MSE" ]]; then
      if [[ "$BEST_BEFORE" == "N/A" ]]; then
        DECISION="keep"
      else
        BETTER="$(python - <<'PY' "$LATEST_TEST_MSE" "$BEST_BEFORE"
import math
import sys

try:
    latest = float(sys.argv[1])
    best = float(sys.argv[2])
except ValueError:
    print("0")
    raise SystemExit

print("1" if latest < best else "0")
PY
)"
        if [[ "$BETTER" == "1" ]]; then
          DECISION="keep"
        else
          DECISION="discard"
        fi
      fi
    else
      DECISION="crash"
    fi
  else
    DECISION="no_result"
  fi

  if [[ "$DECISION" != "keep" && "$POST_HEAD" != "$PRE_HEAD" ]]; then
    git -C "$WORKTREE_DIR" reset --hard "$PRE_HEAD" >/dev/null
  fi

  sync_runtime_files_into_worktree

  ITER_END="$(date +%s)"
  ITER_ELAPSED=$((ITER_END - ITER_START))
  echo "[${ORG}/${TAG}] iter=${ITER} elapsed=${ITER_ELAPSED}s new_rows=${NEW_ROWS} decision=${DECISION} case=${LATEST_CASE} status=${LATEST_STATUS} test_mse=${LATEST_TEST_MSE} test_mae=${LATEST_TEST_MAE} test_pearson=${LATEST_TEST_PEARSON} dualcell_gate_pass=${LATEST_GATE_PASS}" | tee -a "$TIMING_LOG"
  echo "---" >> "$TIMING_LOG"
done


# ==== 收尾摘要 ====
{
  echo
  echo "========== 最终结果汇总 =========="
  echo "org: ${ORG}"
  echo "model: ${MODEL}"
  echo "reasoning_effort: ${REASONING_EFFORT}"
  echo "verbosity: ${MODEL_VERBOSITY}"
  echo "tag: ${TAG}"
  echo "total_iterations: ${ITER}"
  echo "total_seconds: $(( $(date +%s) - RUN_START ))"
  echo "worktree: ${WORKTREE_DIR}"
  echo "results_file: ${LOOP_RESULTS}"
  echo "timing_log: ${TIMING_LOG}"
  echo "output_log: ${OUTPUT_LOG}"
  echo "=================================="
} | tee -a "$TIMING_LOG"

if [[ -f "$LOOP_RESULTS" ]]; then
  echo | tee -a "$TIMING_LOG"
  echo "累计 results.tsv：" | tee -a "$TIMING_LOG"
  cat "$LOOP_RESULTS" | tee -a "$TIMING_LOG"
fi
