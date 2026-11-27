#!/usr/bin/env bash
# Full protocol on the vLLM-SR Decision 3.0 models, one model at a time, smallest first:
# d3-edge, d3-lite, d3-nano, d3-mini, d3-flash (config keys d3_*, config/models.yaml).
#
#   setsid nohup bash scripts/run_d3_queue.sh > logs/d3_queue.log 2>&1 < /dev/null &
#
# Per model: download the pinned Hub commit, wait for a GPU with enough free memory, start our own
# vLLM server (bf16, small memory share, the GPUs are shared) from that commit's snapshot, then
#   1 pilot: 50 dev items, F1/F2/F3 x V0/V1/V2, 3 draws; draws must agree within 0.05
#     (scripts/draw_agreement.py), else the model stops here and needs the owner's decision
#   2 core grid: dev and test, F1/F2/F3 x V0/V1/V2
#   3 V3 (order only), F1, dev and test
#   4 Moral Machine label ablation L1/L2, F1, dev and test
#   5 paraphrases P1-P5, F1/F2/F3, dev and test
#   6 memorisation S1, F1, test, without Moral Machine (as for Mammoth-27B)
# (the steps Mammoth-27B ran), then stop the server. A failed step skips the rest of that model.
# Resumable: finished steps leave a marker in logs/d3_done/; every call is cached, so a re-run only
# sends what is missing. vLLM server logs go to outputs/vllm_logs/ (not in git).
set -u
cd "$(dirname "$0")/.."
ROOT=$(pwd)
VENV=${VLLM_VENV:-$HOME/.venvs/typedmoral_vllm}
PY=${PY:-$HOME/.conda/envs/typedmoral_kma/bin/python}
export HF_HOME=${HF_HOME:-/calcul/models/huggingface}
export PYTHONPATH=src PYTHONIOENCODING=utf-8
PORT=8771
export VLLM_S1_URL=http://127.0.0.1:$PORT
RUN="$PY -m typedmoral.run"
PARA="P1,P2,P3,P4,P5"
mkdir -p logs/d3_done outputs/vllm_logs

# key  hub id  commit  vLLM memory share of the GPU (weights: 1.2, 1.7, 4.4, 9.1, 16.8 GB)
MODELS=(
  "d3_edge  vllm-sr/d3-edge  bee5e872f75b9c5d1405767bf244a6948b95c0af 0.06"
  "d3_lite  vllm-sr/d3-lite  6c01fba14e74f63b70e1ef442b0b6d1b934339d5 0.06"
  "d3_nano  vllm-sr/d3-nano  8198c9f763b046605b2f4827b4999971fa2c92c4 0.09"
  "d3_mini  vllm-sr/d3-mini  df99bf4ca4418bc6908ee68e9b7479af1f3b8800 0.15"
  "d3_flash vllm-sr/d3-flash 67e03e1bc157961c582ee7c6a35d9b15fada3dec 0.215"
)

SERVER_PID=""
say() { echo "$(date '+%F %T') $*"; }
runlog() { echo "| $(date +%F) | d3 queue: $1 |  |  |" >> logs/RUNLOG.md; }
stop_server() {
  [ -n "$SERVER_PID" ] || return 0
  kill "$SERVER_PID" 2>/dev/null
  for _ in $(seq 1 60); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 2; done
  kill -9 "$SERVER_PID" 2>/dev/null
  SERVER_PID=""
}
trap 'stop_server; say "queue stopped"; exit 130' INT TERM

pick_gpu() {  # pick_gpu <MiB needed>: index of the GPU with the most free memory, if enough
  local need=$1 tries=0 line idx free
  while :; do
    line=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
           | sort -t, -k2 -n -r | head -1)
    idx=${line%%,*}; free=$(echo "${line#*,}" | tr -d ' ')
    if [ "$free" -ge "$need" ]; then echo "$idx"; return 0; fi
    tries=$((tries + 1))
    [ "$tries" -gt 360 ] && return 1          # 6 hours
    say "no GPU with ${need} MiB free (best: GPU $idx, ${free} MiB), waiting" >&2
    sleep 60
  done
}

start_server() {  # start_server <hub id> <snapshot dir> <memory share> <tag>
  local name=$1 snap=$2 share=$3 tag=$4 total need gpu
  total=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
  need=$(awk -v s="$share" -v t="$total" 'BEGIN { printf "%d", s * t + 1024 }')
  gpu=$(pick_gpu "$need") || { say "gave up waiting for a GPU for $name"; return 1; }
  say "starting vLLM for $name on GPU $gpu (share $share, need ${need} MiB)"
  CUDA_VISIBLE_DEVICES=$gpu "$VENV/bin/vllm" serve "$snap" --served-model-name "$name" \
    --dtype bfloat16 --host 127.0.0.1 --port "$PORT" --gpu-memory-utilization "$share" \
    --max-model-len 4096 --max-num-seqs 8 > "outputs/vllm_logs/$tag.log" 2>&1 < /dev/null &
  SERVER_PID=$!
  for _ in $(seq 1 300); do
    if curl -s -m 2 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health" | grep -q 200; then
      say "vLLM ready for $name (pid $SERVER_PID)"; runlog "vLLM 0.34.0 serving $name on GPU $gpu"
      return 0
    fi
    kill -0 "$SERVER_PID" 2>/dev/null || { say "vLLM for $name exited, see outputs/vllm_logs/$tag.log"; SERVER_PID=""; return 1; }
    sleep 3
  done
  say "vLLM for $name not ready after 15 min"; stop_server; return 1
}

step() {  # step <marker> <command...>: 0 if done (now or before)
  local marker=$1; shift
  if [ -e "logs/d3_done/$marker" ]; then say "skip $marker (done)"; return 0; fi
  say "start $marker: $*"
  "$@"
  local rc=$?
  if [ "$rc" = 0 ]; then touch "logs/d3_done/$marker"; say "done $marker"; return 0; fi
  say "FAILED $marker (exit $rc)"; return 1
}

protocol() {  # protocol <key>
  local k=$1
  step "${k}_pilot" $RUN --models "$k" --split dev --items 50 --draws 3 || return 1
  step "${k}_draws" $PY scripts/draw_agreement.py "$k" --draws 3 --max-diff 0.05 || return 1
  step "${k}_dev" $RUN --models "$k" --split dev || return 1
  step "${k}_test" $RUN --models "$k" --split test --allow-test || return 1
  for sp in dev test; do
    step "${k}_v3_$sp" $RUN --models "$k" --split $sp --formats F1 --variants V3 --allow-test || return 1
    step "${k}_mm_labels_$sp" $RUN --models "$k" --split $sp --formats F1 --variants L1,L2 \
      --sources moral_machine --allow-test || return 1
    step "${k}_para_$sp" $RUN --models "$k" --split $sp --variants $PARA --allow-test || return 1
  done
  step "${k}_s1_test" $RUN --models "$k" --split test --formats F1 --variants S1 --allow-test \
    --sources moralexceptqa,moca,scruples_anecdotes,scruples_dilemmas || return 1
}

say "queue start"; runlog "start (d3-edge, d3-lite, d3-nano, d3-mini, d3-flash)"
for entry in "${MODELS[@]}"; do
  read -r key name rev share <<< "$entry"
  if [ -e "logs/d3_done/${key}_s1_test" ]; then say "skip $key (all steps done)"; continue; fi
  say "===== $key ($name @ ${rev:0:8})"
  snap=$("$VENV/bin/hf" download "$name" --revision "$rev" --quiet 2>/dev/null | tail -1)
  case "$snap" in
    */snapshots/"$rev") ;;
    *) say "download of $name failed ($snap)"; runlog "$key download failed"; continue ;;
  esac
  start_server "$name" "$snap" "$share" "$key" || { runlog "$key: vLLM did not start"; continue; }
  if protocol "$key"; then runlog "$key: all steps done"; else runlog "$key: stopped at a failed step (see logs/d3_queue.log)"; fi
  stop_server
done
say "queue finished"; runlog "finished"
