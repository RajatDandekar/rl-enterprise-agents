# Train the harness, not the model

**Reinforcement learning for enterprise agent workflows, with every experiment you need to replicate it.**

Most companies cannot retrain the model inside their agent. They can change everything around it: the prompt, the memory,
which model gets called, and which answer gets trusted. This repository asks how far that gets you, on one agent, with one
reward, measured on one held-out test set.

- **The agent:** Qwen3-4B-Instruct, frozen, answering questions by writing SQL against real databases.
- **The data:** BIRD dev, 1,532 questions over 11 databases. 599 are held out as the test set and never used for learning.
  The other 933 are the "pool" that every method may learn from.
- **The reward:** run the agent's final SQL and the expert's SQL; reward 1 if the two return the same set of rows, else 0.

📖 **Notes:** https://rl-enterprise-agents.vercel.app (the website from the class), and the same write-up as a
[PDF](site/report.pdf). This README is about running it yourself.

![overview](site/figures/overview.png)

## What we found

| Method | Test accuracy | Compute (1 = one 235B call) |
|---|---|---|
| Qwen3-4B, original harness | 26.2% | 0.15 |
| Qwen3-4B, fixed harness (the baseline for everything below) | 60.4% | 0.15 |
| Qwen3-235B, one answer | 67.8% | 1.05 |
| 4B + best GEPA prompt (Claude as teacher) | 63.1% | 0.42 |
| 4B + memory of expert-written examples | 62.8% | 0.18 |
| 4B × 8 samples, verifier-weighted vote | 63.6% | 1.25 |
| **Router: 4B first, escalate to 235B when the verifier doubts it** | **66.3%** | **0.51** |
| 4B + LoRA fine-tune on its own correct answers | 61.8% | 0.15 |
| Oracle router (upper bound) | 73.1% | 0.28 |

The full table, every method and every number, is in [RESULTS.md](RESULTS.md). It is written by `build_site.py` from the run
files, so it can never drift from the data.

## The six chapters, and where each lives in the code

| # | Question | What learns | Code |
|---|---|---|---|
| 0 | Why did the same agent score 26%, then 60%? | nothing: the harness | `rlaw/agent.py` (`run_agent`, `PROTOCOL_HINT`, final-answer validation) |
| 1 | Can a teacher model write a better prompt? | the system prompt | `rlaw/gepa_adapter.py`, `modal_app.py::gepa_run`, `gepa_claude.py` |
| 2 | Can an agent learn from experience without training? | a memory of solved cases | `make_memory.py`, rollout option `context_file` |
| 3 | When should a cheap agent ask an expensive one? | a router (LinUCB bandit, or a threshold) | `rlaw/router.py`, router section of `analyze.py` |
| 4 | How do we know which of eight answers to trust? | a verifier (Qwen3-0.6B / 1.7B) | `rlaw/verifier.py`, `modal_app.py::train_verifier_fn` |
| 5 | What if we could train the weights after all? | a LoRA adapter | `rlaw/rft.py`, `modal_app.py::train_rft_fn` |

```
rlaw/            the agent and the methods (plain Python, no Modal inside)
  agent.py         the SQL agent loop: <sql> to explore, <final> to answer, at most 6 turns
  sqlexec.py       read-only SQL execution with a timeout, and the reward (set-of-rows match)
  data.py          BIRD loading, the fixed test/pool split, gold rows
  gepa_adapter.py  plugs the agent into GEPA (prompt evolution)
  verifier.py      trains a small model to predict "is this answer right?"
  router.py        LinUCB contextual bandit
  rft.py           rejection-sampling fine-tuning with LoRA
modal_app.py     every GPU job (rollouts, GEPA, verifier, LoRA) as a Modal function
gepa_claude.py   GEPA with Claude as the teacher; loop runs on your machine, the 4B on Modal
make_memory.py   builds the three memories (own successes, verifier-approved, expert-written)
analyze.py       turns run files into every number and chart (the router experiments run here, on CPU)
build_site.py    turns those into the website, the PDF source and RESULTS.md (chapters/ holds the page text)
make_pdf.sh      prints site/report.html to site/report.pdf with headless Chrome
replicate.sh     the whole study, step by step
results/         OUR run files: every trajectory, score and prompt behind the numbers above
site/            the built website (open site/index.html)
tests/           unit tests: action parser, read-only SQL, timeouts, LinUCB
```

## Path A: check our numbers (no GPU, no accounts, about a minute)

All of our raw runs ship in `results/`: every question, every turn the agent took, every SQL query it ran, every verifier
score, every GEPA prompt. You can rebuild every number and chart from them.

```bash
git clone https://github.com/RajatDandekar/rl-enterprise-agents
cd rl-enterprise-agents
uv venv --python 3.12 && uv pip install -r requirements.txt
.venv/bin/pytest -q tests/
.venv/bin/python analyze.py      # writes site/data/results.json and site/figures/*.png
.venv/bin/python build_site.py   # writes site/*.html and RESULTS.md
open site/index.html
```

No uv? `python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt` works too.

This is also the best way to study the methods. The router (chapter 3) runs entirely inside `analyze.py`, so you can change
its features, its exploration constant or the price of compute (λ) and see the frontier move, with no GPU at all.

## Path B: rerun the experiments on Modal

The GPU work runs on [Modal](https://modal.com). You need a Modal account (`.venv/bin/modal setup` logs you in once).
Everything is written to a Modal volume called `rlaw-data` in your own workspace.

**Cost.** The full study is roughly 12 H100-hours including model loading. Most of that is the two GEPA runs, which keep a
4-GPU 235B teacher warm for about 40 minutes each. Every other step takes 1 to 25 minutes. Check Modal's current GPU prices
before you start, and start with `prepare` and `baselines`: those alone reproduce the 60.4% and 67.8% rows.

Run the steps in this order. Each line waits for Modal to finish.

```bash
./replicate.sh prepare     # download BIRD dev, fix the split, run every expert query once; then a 20-question smoke test
./replicate.sh baselines   # 4B, 32B and 235B answer every question once; the 4B answers 8 times (for chapters 4 and 5)
./replicate.sh harness     # chapter 0: six harness ablations, test split only (about 1 minute each)
./replicate.sh gepa        # chapter 1: two GEPA runs with Qwen3-235B as teacher, then each best prompt on all questions
./replicate.sh verifier    # chapter 4: verifiers trained with 2-fold cross-fitting, plus a full-pool model for test
./replicate.sh memory      # chapter 2: build three memories, run the 4B with each, re-score with the verifier
./replicate.sh weights     # chapter 5: LoRA fine-tune on the 4B's own correct pool answers, then a rollout with it
./replicate.sh pull        # copy your run files from the volume into results/ (this replaces ours)
./replicate.sh analyze     # chapter 3 and every number, chart and page, now from YOUR runs
```

`./replicate.sh all` does the same in one go. If your laptop may sleep, run a long step detached instead; `launch.sh` takes
the same `modal run` arguments and logs to `logs/`:

```bash
./launch.sh n8 modal_app.py::rollout --model small --split all --n 8 --temperature 0.8 --tag small_seed_n8
```

### Claude as the GEPA teacher (optional)

Chapter 1's best prompt was written by Claude. This run needs your own Anthropic API access. The GEPA loop runs on your
machine and only the 4B runs on Modal, so your credentials never leave your computer.

```bash
ant auth login                    # or: export ANTHROPIC_API_KEY=...   (never write a key into a file in this repo)
./replicate.sh gepa_claude        # about 45 minutes, up to 5,000 agent evaluations
```

### What to expect when you rerun

vLLM with temperature 0 is close to, but not exactly, deterministic across GPUs and library versions. Expect single
accuracies to move by about a point. GEPA moves more. Our two runs with the 235B teacher ended differently: with seed 1 no
rewrite beat the original prompt, and with seed 0 the winning rewrite scored lower on test (57.3%) than the original. The comparisons (which method beats which, and at what compute) are what should hold.

## Things to try

1. **Change the price of compute.** In `analyze.py` the router reward is `correct - λ × cost / C`. Try your own λ values and
   watch how often the router escalates.
2. **Give the router a new feature.** `casc_x` in `analyze.py` builds the 43 numbers the bandit sees. Add one (for example,
   how many SQL errors the 4B hit) and see if the bandit closes the gap to the verifier threshold.
3. **Shrink the verifier.** Train `Qwen/Qwen3-0.6B` with one epoch instead of two (`--epochs 1`) and see how far the AUC falls.
4. **Write your own harness rule.** Add a check to `run_agent` in `rlaw/agent.py`, run it with `--split test`, and compare
   with `small_seed_greedy`, question by question.
5. **Your own agent.** Replace BIRD with your own task: keep the reward a program (not a model), keep a held-out test set,
   and every method here carries over.

## Honest notes

- Each method was run once (GEPA twice with the open teacher). The website gives confidence intervals for the paired comparisons.
- The router's headline point (λ = 0.1) was picked by looking at test numbers. Its threshold τ was tuned on the pool only,
  and the neighbouring λ values give 66.1–66.8% at 0.51–0.58× compute, so the conclusion does not change.
- The verifier is trained on the 4B's own answers. On answers written with memory in the prompt it is less reliable
  (AUC 0.73–0.75 instead of 0.80), which is why the verifier-approved memory did not help.

## Data and licence

Code: MIT (see [LICENSE](LICENSE)). BIRD (Li et al., NeurIPS 2023) is CC BY-SA 4.0; `results/questions.json`,
`results/gold.json.gz` and the SQL inside the run files are derived from it under that licence. `prepare` downloads the
databases from the official BIRD site; they are not stored in this repository.

Built on BIRD, GEPA (Agrawal et al., 2025), LinUCB (Li et al., 2010), STaR (Zelikman et al., 2022), LoRA, Qwen3, Claude,
vLLM and Modal. Made by Vizuara AI Labs for the webinar *RL in agentic workflows*.
