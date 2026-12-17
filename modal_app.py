"""RL in agentic workflows: three ways to improve a frozen agent, all on Modal.

    modal run modal_app.py::prepare                      # BIRD dev -> volume, splits, gold results
    modal run modal_app.py::smoke                        # 20 questions, 4B, end-to-end check
    modal run --detach modal_app.py::rollout --model small --split all --tag small_seed_greedy
    modal run --detach modal_app.py::rollout --model large --split all --tag large_seed_greedy
    modal run --detach modal_app.py::rollout --model small --split all --n 8 --temperature 0.8 --tag small_seed_n8
    modal run --detach modal_app.py::gepa_optimize       # Project 1
    modal run --detach modal_app.py::train_verifier      # Project 3
Results land in the Modal volume "rlaw-data" under /runs; pull with
    modal volume get rlaw-data runs results/
"""
from __future__ import annotations

import json
import os
import time

import modal

app = modal.App("rl-agentic-workflows")
data_vol = modal.Volume.from_name("rlaw-data", create_if_missing=True)
hf_vol = modal.Volume.from_name("rlaw-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("unzip", "wget")
    .uv_pip_install("vllm", "gepa==0.1.4", "anthropic", "numpy", "pandas", "scikit-learn", "peft")
    .env({"HF_HOME": "/cache/hf", "BIRD_ROOT": "/data/bird", "VLLM_LOGGING_LEVEL": "WARNING", "VLLM_ALLREDUCE_USE_FLASHINFER": "0"})
    .add_local_python_source("rlaw")
)
VOLS = {"/data": data_vol, "/cache": hf_vol}

MODELS = {
    # key: (hf id, active params in billions, chat kwargs, tensor parallel)
    "small": ("Qwen/Qwen3-4B-Instruct-2507", 4.0, None, 1),
    "large": ("Qwen/Qwen3-32B", 32.8, {"enable_thinking": False}, 1),
    "xl": ("Qwen/Qwen3-235B-A22B-Instruct-2507-FP8", 22.0, None, 4),  # MoE: 22B active per token
}
BIRD_URL = "https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip"


@app.function(image=image, volumes=VOLS, timeout=60 * 60, cpu=8, memory=16384)
def prepare():
    """Download BIRD dev, assign splits, execute every gold query once."""
    import glob
    import subprocess
    from concurrent.futures import ThreadPoolExecutor

    from rlaw.data import assign_splits, db_path, save_gold
    from rlaw.sqlexec import run_sql

    root = "/data/bird"
    os.makedirs(root, exist_ok=True)
    if not os.path.exists(f"{root}/dev_databases"):
        subprocess.run(["wget", "-q", "-O", "/tmp/dev.zip", BIRD_URL], check=True)
        subprocess.run(["unzip", "-q", "-o", "/tmp/dev.zip", "-d", "/tmp/bird"], check=True)
        dev_json = glob.glob("/tmp/bird/**/dev.json", recursive=True)[0]
        base = os.path.dirname(dev_json)
        subprocess.run(["cp", dev_json, f"{root}/dev.json"], check=True)
        inner = glob.glob(f"{base}/dev_databases.zip")
        if inner:
            subprocess.run(["unzip", "-q", "-o", inner[0], "-d", root], check=True)
        else:
            subprocess.run(["cp", "-r", f"{base}/dev_databases", root], check=True)
        for junk in glob.glob(f"{root}/__MACOSX"):
            subprocess.run(["rm", "-rf", junk])
    raw = json.load(open(f"{root}/dev.json"))
    qs = assign_splits(raw)
    with ThreadPoolExecutor(16) as pool:
        res = list(pool.map(lambda q: run_sql(db_path(q["db_id"], root), q["gold_sql"], timeout=120), qs))
    gold, dropped = {}, []
    for q, r in zip(qs, res):
        if r.ok and not r.truncated:
            gold[q["qid"]] = r.rows
        else:
            dropped.append((q["qid"], r.error))
    qs = [q for q in qs if q["qid"] in gold]
    json.dump(qs, open(f"{root}/questions.json", "w"), indent=1)
    save_gold(gold, f"{root}/gold.json.gz")
    data_vol.commit()
    summary = {
        "n_raw": len(raw), "n_kept": len(qs), "dropped": dropped,
        "n_test": sum(q["split"] == "test" for q in qs), "n_pool": sum(q["split"] == "pool" for q in qs),
        "dbs": sorted({q["db_id"] for q in qs}),
    }
    print(json.dumps(summary, indent=1))
    return summary


def _load_llm(model_key: str, lora: bool = False):
    from vllm import LLM

    hf_id, _, _, tp = MODELS[model_key]
    extra = {"enable_lora": True, "max_lora_rank": 64} if lora else {}
    return LLM(model=hf_id, tensor_parallel_size=tp, max_model_len=32768, gpu_memory_utilization=0.90,
               enable_prefix_caching=True, seed=0, **extra)


def _harness_kwargs(opts: dict) -> dict:
    """Harness knobs for run_agent from a JSON options dict (see `rollout --opts`)."""
    kw = {k: opts[k] for k in ("max_turns", "validate_final", "protocol_hint") if k in opts}
    if opts.get("context_file"):
        kw["extra_context"] = {int(k): v for k, v in json.load(open(f"/data/{opts['context_file']}")).items()}
    if opts.get("lora"):
        from vllm.lora.request import LoRARequest

        kw["lora"] = LoRARequest("rft", 1, f"/data/{opts['lora']}")
    return kw


def _local_bird() -> str:
    """Copy databases to local disk once per container: volume reads are slower."""
    import shutil

    if not os.path.exists("/tmp/bird/dev_databases"):
        shutil.copytree("/data/bird/dev_databases", "/tmp/bird/dev_databases")
    return "/tmp/bird"


def _rollout_impl(model_key, split, n, temperature, tag, prompt_file, limit, opts="{}"):
    from rlaw.data import load_gold

    from rlaw.agent import SEED_SYSTEM_PROMPT, run_agent
    from rlaw.data import load_questions

    root = _local_bird()
    gold = load_gold("/data/bird/gold.json.gz")
    tasks = load_questions(split)
    if limit:
        tasks = tasks[:limit]
    prompt = open(f"/data/{prompt_file}").read() if prompt_file else SEED_SYSTEM_PROMPT
    opts = json.loads(opts or "{}")
    data_vol.reload()
    kw = _harness_kwargs(opts)
    llm = _load_llm(model_key, lora="lora" in kw)
    t0 = time.time()
    trajs = []
    for i in range(0, len(tasks), 256):
        trajs += run_agent(llm, tasks[i:i + 256], gold, prompt, n_samples=n, temperature=temperature,
                           chat_kwargs=MODELS[model_key][2], root=root, seed=i, **kw)
        print(f"{tag}: {min(i + 256, len(tasks))}/{len(tasks)} questions, {time.time() - t0:.0f}s", flush=True)
    os.makedirs("/data/runs", exist_ok=True)
    with open(f"/data/runs/{tag}.jsonl", "w") as f:
        for tr in trajs:
            tr.update(model=model_key, tag=tag, temperature=temperature)
            f.write(json.dumps(tr) + "\n")
    meta = {"tag": tag, "model": MODELS[model_key][0], "split": split, "n": n, "temperature": temperature,
            "n_questions": len(tasks), "acc": sum(t["correct"] for t in trajs) / len(trajs),
            "secs": round(time.time() - t0), "prompt": prompt, "opts": opts}
    json.dump(meta, open(f"/data/runs/{tag}.meta.json", "w"), indent=1)
    data_vol.commit()
    print(json.dumps({k: v for k, v in meta.items() if k != "prompt"}))
    return meta


@app.function(image=image, volumes=VOLS, gpu="H100", timeout=6 * 60 * 60)
def rollout_small(split="all", n=1, temperature=0.0, tag="small", prompt_file="", limit=0, opts="{}"):
    return _rollout_impl("small", split, n, temperature, tag, prompt_file, limit, opts)


@app.function(image=image, volumes=VOLS, gpu="H200", timeout=6 * 60 * 60)
def rollout_large(split="all", n=1, temperature=0.0, tag="large", prompt_file="", limit=0):
    return _rollout_impl("large", split, n, temperature, tag, prompt_file, limit)


@app.function(image=image, volumes=VOLS, gpu="H100:4", timeout=8 * 60 * 60)
def rollout_xl(split="all", n=1, temperature=0.0, tag="xl", prompt_file="", limit=0, opts="{}"):
    return _rollout_impl("xl", split, n, temperature, tag, prompt_file, limit, opts)


@app.local_entrypoint()
def rollout(model: str = "small", split: str = "all", n: int = 1, temperature: float = 0.0,
            tag: str = "", prompt_file: str = "", limit: int = 0, opts: str = "{}"):
    """opts (JSON): max_turns, validate_final, protocol_hint, context_file (qid -> text, under /data), lora (dir under /data)."""
    if model == "large":
        print(rollout_large.remote(split, n, temperature, tag or f"{model}_{split}", prompt_file, limit))
        return
    fn = {"small": rollout_small, "xl": rollout_xl}[model]
    print(fn.remote(split, n, temperature, tag or f"{model}_{split}", prompt_file, limit, opts))


@app.local_entrypoint()
def smoke():
    print(rollout_small.remote("test", 1, 0.0, "demo_small", "", 20))


REFLECTOR_ID = "Qwen/Qwen3-235B-A22B-Instruct-2507-FP8"


@app.cls(image=image, volumes=VOLS, gpu="H100:4", timeout=12 * 60 * 60, scaledown_window=20 * 60)
class Reflector:
    """GEPA's teacher: a large open model that reads failures and rewrites the prompt."""

    @modal.enter()
    def load(self):
        from vllm import LLM

        self.llm = LLM(model=REFLECTOR_ID, tensor_parallel_size=4, max_model_len=32768,
                       gpu_memory_utilization=0.90, seed=0)

    @modal.method()
    def generate(self, messages: list[dict], max_tokens: int = 4096) -> dict:
        from vllm import SamplingParams

        out = self.llm.chat([messages], SamplingParams(temperature=0.7, top_p=0.8, max_tokens=max_tokens),
                            use_tqdm=False)[0]
        return {"text": out.outputs[0].text, "in": len(out.prompt_token_ids), "out": len(out.outputs[0].token_ids)}


@app.local_entrypoint()
def check_reflector():
    r = Reflector().generate.remote([{"role": "user", "content": "Reply with the single word OK."}], 16)
    print("REFLECTOR_REPLY:", r)


@app.function(image=image, volumes=VOLS, gpu="H100", timeout=12 * 60 * 60)
def gepa_run(max_metric_calls: int = 2500, n_train: int = 300, n_val: int = 150, minibatch: int = 6, seed: int = 0, tag: str = ""):
    """Project 1: GEPA evolves the agent's system prompt; the 4B weights never change."""
    from rlaw.data import load_gold
    import random

    import gepa

    from rlaw.agent import SEED_SYSTEM_PROMPT
    from rlaw.data import load_questions
    from rlaw.gepa_adapter import COMPONENT, SQLAgentAdapter, open_reflection_lm

    root = _local_bird()
    gold = load_gold("/data/bird/gold.json.gz")
    pool = load_questions("pool")
    random.Random(seed).shuffle(pool)
    train, val = pool[:n_train], pool[n_train:n_train + n_val]
    out = f"/data/runs/{tag or f'gepa_s{seed}'}"
    if os.path.exists(f"{out}/gepa_state"):
        print(f"RESUMING existing GEPA state in {out}")
    os.makedirs(out, exist_ok=True)
    llm = _load_llm("small")
    adapter = SQLAgentAdapter(llm, gold, f"{out}/evals.jsonl", chat_kwargs=MODELS["small"][2], root=root)
    t0 = time.time()
    result = gepa.optimize(
        seed_candidate={COMPONENT: SEED_SYSTEM_PROMPT},
        trainset=train, valset=val, adapter=adapter,
        reflection_lm=open_reflection_lm(Reflector().generate, log_path=f"{out}/reflection_calls.jsonl"),
        max_metric_calls=max_metric_calls, reflection_minibatch_size=minibatch,
        candidate_selection_strategy="pareto", run_dir=f"{out}/gepa_state", seed=seed,
        track_best_outputs=False, display_progress_bar=False, raise_on_exception=False,
    )
    summary = {
        "secs": round(time.time() - t0), "n_train": len(train), "n_val": len(val),
        "train_qids": [q["qid"] for q in train], "val_qids": [q["qid"] for q in val],
        "best_idx": result.best_idx, "val_scores": result.val_aggregate_scores,
        "parents": result.parents, "candidates": [c[COMPONENT] for c in result.candidates],
        "discovery_eval_counts": result.discovery_eval_counts, "total_metric_calls": result.total_metric_calls,
    }
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
    open(f"{out}/best_prompt.txt", "w").write(result.best_candidate[COMPONENT])
    data_vol.commit()
    print(json.dumps({k: summary[k] for k in ("secs", "best_idx", "val_scores", "total_metric_calls")}))
    return summary


@app.local_entrypoint()
def gepa_optimize(max_metric_calls: int = 2500, seed: int = 0, n_val: int = 150, tag: str = ""):
    print(gepa_run.remote(max_metric_calls=max_metric_calls, seed=seed, n_val=n_val, tag=tag)["val_scores"])



@app.function(image=image, volumes=VOLS, gpu="H100", timeout=3 * 60 * 60)
def train_verifier_fn(model_id: str = "Qwen/Qwen3-0.6B", fold: int = -1, train_tag: str = "small_seed_n8",
                      score_tags: str = "small_seed_n8,small_seed_greedy", epochs: int = 2, out_tag: str = ""):
    """fold 0/1: train on the other pool fold, score this pool fold (cross-fitting).
    fold -1: train on the whole pool, score the TEST split."""
    from sklearn.metrics import roc_auc_score

    from rlaw.data import load_questions
    from rlaw.verifier import fold_of, train_and_score, verifier_text

    data_vol.reload()
    qs = {q["qid"]: q for q in load_questions("all")}
    load = lambda tag: [json.loads(l) for l in open(f"/data/runs/{tag}.jsonl")]
    in_train = (lambda q: q["split"] == "pool" and fold_of(q["qid"]) != fold) if fold >= 0 else (lambda q: q["split"] == "pool")
    in_score = (lambda q: q["split"] == "pool" and fold_of(q["qid"]) == fold) if fold >= 0 else (lambda q: q["split"] == "test")
    train = [(verifier_text(qs[t["qid"]], t), int(t["correct"])) for t in load(train_tag) if in_train(qs[t["qid"]])]
    to_score = [(tag, t) for tag in score_tags.split(",") for t in load(tag) if in_score(qs[t["qid"]])]
    print(f"train {len(train)} (pos {sum(y for _, y in train) / len(train):.2f}), score {len(to_score)}", flush=True)
    t0 = time.time()
    ps = train_and_score(model_id, train, [verifier_text(qs[t["qid"]], t) for _, t in to_score], epochs=epochs,
                         log=lambda m: print(m, flush=True))
    short = model_id.split("/")[-1]
    os.makedirs("/data/runs/verifier", exist_ok=True)
    with open(f"/data/runs/verifier/{short}{out_tag}_f{fold}.jsonl", "w") as f:
        for (tag, t), p in zip(to_score, ps):
            f.write(json.dumps({"tag": tag, "qid": t["qid"], "sample": t["sample"], "p": p, "correct": t["correct"]}) + "\n")
    auc = {tag: roc_auc_score([t["correct"] for tg, t in to_score if tg == tag], [p for (tg, _), p in zip(to_score, ps) if tg == tag])
           for tag in score_tags.split(",")}
    data_vol.commit()
    res = {"model": model_id, "fold": fold, "n_train": len(train), "auc": auc, "secs": round(time.time() - t0)}
    print(json.dumps(res))
    return res


@app.local_entrypoint()
def train_verifier(model_id: str = "Qwen/Qwen3-0.6B", folds: str = "0,1,-1", epochs: int = 2,
                   score_tags: str = "small_seed_n8,small_seed_greedy", out_tag: str = ""):
    fs = [int(f) for f in folds.split(",")]
    for r in train_verifier_fn.starmap([(model_id, f, "small_seed_n8", score_tags, epochs, out_tag) for f in fs]):
        print(r)


@app.function(image=image, volumes=VOLS, gpu="H100", timeout=4 * 60 * 60)
def train_rft_fn(per_question: int = 2, epochs: int = 2, rank: int = 32, lr: float = 1e-4, out: str = "rft/lora_v1"):
    """Weights reference: LoRA rejection-sampling fine-tuning on the 4B's own correct POOL trajectories."""
    from rlaw.data import load_questions
    from rlaw.rft import rebuild_conversation, select_trajectories, train_lora

    root = _local_bird()
    qs = {q["qid"]: q for q in load_questions("all")}
    trajs = [json.loads(l) for tag in ("small_seed_n8", "small_seed_greedy") for l in open(f"/data/runs/{tag}.jsonl")]
    trajs = [t for t in trajs if qs[t["qid"]]["split"] == "pool"]
    keep = select_trajectories(trajs, per_question=per_question)
    convs = [c for c in (rebuild_conversation(qs[t["qid"]], t, root) for t in keep) if c is not None]
    print(f"{len(keep)} correct trajectories from {len({t['qid'] for t in keep})} pool questions; {len(convs)} rebuilt", flush=True)
    res = train_lora(MODELS["small"][0], convs, f"/data/{out}", epochs=epochs, lr=lr, rank=rank, log=lambda m: print(m, flush=True))
    res.update(n_questions=len({t["qid"] for t in keep}), per_question=per_question, epochs=epochs, rank=rank, lr=lr)
    json.dump(res, open(f"/data/{out}/train_meta.json", "w"), indent=1)
    data_vol.commit()
    print(json.dumps(res))
    return res


@app.local_entrypoint()
def train_rft(per_question: int = 2, epochs: int = 2, rank: int = 32, out: str = "rft/lora_v1"):
    print(train_rft_fn.remote(per_question, epochs, rank, 1e-4, out))


@app.cls(image=image, volumes=VOLS, gpu="H100", timeout=12 * 60 * 60, scaledown_window=20 * 60)
class Agent4B:
    """A warm frozen 4B agent other processes can call: used by the local Claude-teacher GEPA loop,
    so the Anthropic key never leaves the machine that runs the loop."""

    @modal.enter()
    def load(self):
        from rlaw.data import load_gold
        from concurrent.futures import ThreadPoolExecutor

        from rlaw.data import load_questions

        self.root = _local_bird()
        self.gold = load_gold("/data/bird/gold.json.gz")
        self.qs = {q["qid"]: q for q in load_questions("all")}
        self.llm = _load_llm("small")
        self.pool = ThreadPoolExecutor(32)

    @modal.method()
    def run(self, qids: list[int], system_prompt: str, with_gold: bool = False) -> list[dict]:
        from rlaw.agent import run_agent
        from rlaw.data import db_path
        from rlaw.sqlexec import preview, run_sql

        tasks = [self.qs[q] for q in qids]
        trajs = run_agent(self.llm, tasks, self.gold, system_prompt, n_samples=1, temperature=0.0,
                          chat_kwargs=MODELS["small"][2], root=self.root, pool=self.pool)
        if with_gold:
            for t, tr in zip(tasks, trajs):
                tr["gold_preview"] = preview(run_sql(db_path(t["db_id"], self.root), t["gold_sql"]), n=5, max_chars=600)
        return trajs
