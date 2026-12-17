#!/usr/bin/env bash
# Rerun the whole study on Modal, one step at a time, in the order the chapters need it.
#
#   ./replicate.sh prepare     # BIRD dev -> your Modal volume, then a 20-question smoke test
#   ./replicate.sh baselines   # 4B, 32B and 235B answer every question once; the 4B answers 8 times
#   ./replicate.sh harness     # chapter 0: six harness ablations on the test split
#   ./replicate.sh gepa        # chapter 1: two GEPA runs with the open 235B teacher, then test rollouts
#   ./replicate.sh gepa_claude # chapter 1: GEPA with Claude as teacher (needs your own Anthropic credentials)
#   ./replicate.sh verifier    # chapter 4: cross-fitted verifiers (0.6B and 1.7B)
#   ./replicate.sh memory      # chapter 2: three memories, three rollouts, verifier re-scoring
#   ./replicate.sh weights     # chapter 5: LoRA rejection-sampling fine-tune and its rollout
#   ./replicate.sh pull        # copy every run file from the volume into results/
#   ./replicate.sh analyze     # chapter 3 (router, CPU only) + every number, chart and page
#   ./replicate.sh all         # everything above except gepa_claude, in order
#
# Every step runs in the foreground and waits for Modal to finish. Close the laptop and the run stops:
# for long steps use ./launch.sh (detached) with the same arguments instead, as the README shows.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}
MODAL=${MODAL:-.venv/bin/modal}
VOL=rlaw-data
run() { echo; echo "▶ modal run $*"; "$MODAL" run "$@"; }
roll() { run modal_app.py::rollout "$@"; }

prepare() {
  run modal_app.py::prepare
  run modal_app.py::smoke
}

baselines() {
  roll --model small --split all --tag small_seed_greedy
  roll --model large --split all --tag large_seed_greedy
  roll --model xl --split all --tag xl_seed_greedy
  roll --model small --split all --n 8 --temperature 0.8 --tag small_seed_n8
}

harness() {
  roll --model small --split test --tag harn_old --opts '{"validate_final":false,"protocol_hint":false}'
  roll --model small --split test --tag harn_hint --opts '{"validate_final":false}'
  roll --model small --split test --tag harn_validate --opts '{"protocol_hint":false}'
  roll --model small --split test --tag harn_t1 --opts '{"max_turns":1}'
  roll --model small --split test --tag harn_t3 --opts '{"max_turns":3}'
  roll --model small --split test --tag harn_t10 --opts '{"max_turns":10}'
}

gepa() {
  for seed in 0 1; do
    run modal_app.py::gepa_optimize --max-metric-calls 5000 --seed $seed --n-val 300 --tag gepa2_s$seed
    # if GEPA kept the seed prompt (best_idx 0), analyze.py reuses small_seed_greedy and this rollout is optional
    roll --model small --split all --tag small_gepa2_s$seed --prompt-file runs/gepa2_s$seed/best_prompt.txt
  done
}

gepa_claude() {
  # The GEPA loop runs on this machine and calls Claude; the frozen 4B runs on Modal.
  # Credentials: `ant auth login`, or export ANTHROPIC_API_KEY. Never put a key in a file in this repo.
  "$PY" gepa_claude.py --budget 5000
  "$MODAL" volume put --force $VOL results/runs/gepa_claude_s0/best_prompt.txt /runs/gepa_claude_s0/best_prompt.txt
  roll --model small --split all --tag small_gepa_claude_s0 --prompt-file runs/gepa_claude_s0/best_prompt.txt
  run modal_app.py::train_verifier --model-id Qwen/Qwen3-1.7B --folds 0,1,-1 --score-tags small_gepa_claude_s0 --out-tag _gepa
}

verifier() {
  run modal_app.py::train_verifier --model-id Qwen/Qwen3-0.6B --folds 0,1,-1
  run modal_app.py::train_verifier --model-id Qwen/Qwen3-1.7B --folds 0,1,-1
}

memory() {
  pull   # make_memory.py reads the 4B's pool answers and the verifier's pool scores
  "$PY" make_memory.py
  "$MODAL" volume put --force $VOL results/contexts /contexts
  roll --model small --split all --tag small_mem_own --opts '{"context_file":"contexts/memory_own.json"}'
  roll --model small --split all --tag small_mem_gold --opts '{"context_file":"contexts/memory_gold.json"}'
  roll --model small --split test --tag small_mem_verifier --opts '{"context_file":"contexts/memory_verifier.json"}'
  run modal_app.py::train_verifier --model-id Qwen/Qwen3-1.7B --folds 0,1,-1 --score-tags small_mem_gold,small_mem_own --out-tag _mem
}

weights() {
  run modal_app.py::train_rft
  roll --model small --split all --tag small_rft --opts '{"lora":"rft/lora_v1"}'
}

pull() {
  mkdir -p results
  "$MODAL" volume get --force $VOL runs results/
  "$MODAL" volume get --force $VOL bird/questions.json results/
  "$MODAL" volume get --force $VOL bird/gold.json.gz results/
  "$MODAL" volume get --force $VOL rft/lora_v1/train_meta.json results/runs/rft_train_meta.json 2>/dev/null || true
}

analyze() {
  "$PY" -m pytest -q tests/
  "$PY" analyze.py
  "$PY" build_site.py
}

all() { prepare; baselines; harness; gepa; verifier; memory; weights; pull; analyze; }

[ $# -eq 1 ] || { sed -n '2,15p' "$0"; exit 1; }
"$1"
