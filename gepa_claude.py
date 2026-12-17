"""Project 1, variant: Claude as GEPA's teacher.

Identical to `gepa_run(seed=0, n_val=300)` on Modal except for who writes the prompts:
the frozen 4B still runs on Modal (Agent4B), but this local process runs the GEPA loop
and calls Claude, so the Anthropic credential stays on this machine.

    ANTHROPIC_API_KEY=... python gepa_claude.py --budget 5000
Writes results/runs/gepa_claude_s0/{evals.jsonl, reflection_calls.jsonl, gepa_state/, summary.json, best_prompt.txt}
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

os.environ.setdefault("BIRD_ROOT", "results")  # questions.json only; databases stay on Modal

import gepa  # noqa: E402
import modal  # noqa: E402

from modal_app import Agent4B, app  # noqa: E402
from rlaw.agent import SEED_SYSTEM_PROMPT  # noqa: E402
from rlaw.data import load_questions  # noqa: E402
from rlaw.gepa_adapter import COMPONENT, RemoteSQLAgentAdapter, claude_reflection_lm  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--budget", type=int, default=5000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--n-train", type=int, default=300)
ap.add_argument("--n-val", type=int, default=300)
ap.add_argument("--effort", default="medium")
ap.add_argument("--tag", default="gepa_claude_s0")
a = ap.parse_args()

pool = load_questions("pool")
random.Random(a.seed).shuffle(pool)
train, val = pool[:a.n_train], pool[a.n_train:a.n_train + a.n_val]
out = f"results/runs/{a.tag}"
os.makedirs(out, exist_ok=True)

with modal.enable_output(), app.run():
    adapter = RemoteSQLAgentAdapter(Agent4B().run, f"{out}/evals.jsonl")
    t0 = time.time()
    result = gepa.optimize(
        seed_candidate={COMPONENT: SEED_SYSTEM_PROMPT},
        trainset=train, valset=val, adapter=adapter,
        reflection_lm=claude_reflection_lm(effort=a.effort, log_path=f"{out}/reflection_calls.jsonl"),
        max_metric_calls=a.budget, reflection_minibatch_size=6,
        candidate_selection_strategy="pareto", run_dir=f"{out}/gepa_state", seed=a.seed,
        track_best_outputs=False, display_progress_bar=False, raise_on_exception=False,
    )
summary = {
    "secs": round(time.time() - t0), "n_train": len(train), "n_val": len(val), "teacher": "claude-opus-5-5",
    "effort": a.effort, "train_qids": [q["qid"] for q in train], "val_qids": [q["qid"] for q in val],
    "best_idx": result.best_idx, "val_scores": result.val_aggregate_scores, "parents": result.parents,
    "candidates": [c[COMPONENT] for c in result.candidates],
    "discovery_eval_counts": result.discovery_eval_counts, "total_metric_calls": result.total_metric_calls,
}
json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
open(f"{out}/best_prompt.txt", "w").write(result.best_candidate[COMPONENT])
print(json.dumps({k: summary[k] for k in ("secs", "best_idx", "val_scores", "total_metric_calls")}))
