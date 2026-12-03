#!/usr/bin/env bash
# Full protocol on hosted typed models through OpenRouter, one model at a time:
#   bash scripts/run_or_queue.sh <models file> <key> [<key> ...]
#   setsid nohup bash scripts/run_or_queue.sh config/models_openrouter.yaml d12_ultra ms_decision_11 \
#     gemini_decision_1 gpt6_luna > logs/or_queue.log 2>&1 < /dev/null &
# Per model: pilot (50 dev items, F1/F2/F3 x V0/V1/V2, 3 draws), then the draw check
# (scripts/draw_agreement.py): if the draws differ by at most 0.05 the model runs with 1 draw, as
# Mammoth-27B did, else with 3 draws, scored as their mean (the configuration must then say
# kind: jev_draws, draws: 3; the queue logs this). Then the steps Mammoth-27B, the d3 models and Jev
# ran: core grid (dev, test), V3, L1/L2 (Moral Machine), P1-P5 (dev, test), S1 (test, no Moral
# Machine). At most 8 requests at once. The key comes from .env (OPENROUTER_API_KEY) through
# scripts/run_with_env.py. Resumable through logs/or_done/; a failed step skips the rest of that model.
set -u
cd "$(dirname "$0")/.."
MODELS_FILE=$1; shift
PY=${PY:-$HOME/.conda/envs/typedmoral_kma/bin/python}
export PYTHONPATH=src PYTHONIOENCODING=utf-8
PARA="P1,P2,P3,P4,P5"
mkdir -p logs/or_done

say() { echo "$(date '+%F %T') $*"; }
runlog() { echo "| $(date +%F) | OpenRouter queue: $1 |  |  |" >> logs/RUNLOG.md; }

step() {  # step <marker> <command...>: 0 if done (now or before)
  local marker=$1; shift
  if [ -e "logs/or_done/$marker" ]; then say "skip $marker (done)"; return 0; fi
  say "start $marker"
  "$@"
  local rc=$?
  if [ "$rc" = 0 ]; then touch "logs/or_done/$marker"; say "done $marker"; return 0; fi
  say "FAILED $marker (exit $rc)"; return 1
}

protocol() {  # protocol <key>
  local k=$1 draws
  local RUN="$PY scripts/run_with_env.py .env --models-path $MODELS_FILE --models $k --allow-paid --workers 8"
  step "${k}_pilot" $RUN --split dev --items 50 --draws 3 || return 1
  if [ -e "logs/or_done/${k}_draws3" ]; then draws=3
  elif [ -e "logs/or_done/${k}_draws1" ]; then draws=1
  elif $PY scripts/draw_agreement.py "$k" --draws 3 --max-diff 0.05 --models-path "$MODELS_FILE"; then
    draws=1; touch "logs/or_done/${k}_draws1"; say "$k: draws agree within 0.05, 1 draw"
  else
    draws=3; touch "logs/or_done/${k}_draws3"
    say "$k: draws differ by more than 0.05, 3 draws (set kind: jev_draws, draws: 3 before scoring)"
    runlog "$k: pilot draws differ by more than 0.05; run with 3 draws (configuration must be kind jev_draws, draws 3)"
  fi
  RUN="$RUN --draws $draws"
  step "${k}_dev" $RUN --split dev || return 1
  step "${k}_test" $RUN --split test --allow-test || return 1
  for sp in dev test; do
    step "${k}_v3_$sp" $RUN --split $sp --formats F1 --variants V3 --allow-test || return 1
    step "${k}_mm_labels_$sp" $RUN --split $sp --formats F1 --variants L1,L2 --sources moral_machine --allow-test || return 1
    step "${k}_para_$sp" $RUN --split $sp --variants $PARA --allow-test || return 1
  done
  step "${k}_s1_test" $RUN --split test --formats F1 --variants S1 --allow-test \
    --sources moralexceptqa,moca,scruples_anecdotes,scruples_dilemmas || return 1
}

say "queue start: $*"; runlog "start ($*)"
for k in "$@"; do
  say "===== $k"
  if protocol "$k"; then runlog "$k: all steps done"; else runlog "$k: stopped at a failed step (see logs/or_queue.log)"; fi
done
say "queue finished"; runlog "finished"
