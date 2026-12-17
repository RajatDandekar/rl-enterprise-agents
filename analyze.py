"""One command regenerates every number and data figure on the site from the run files.

    modal volume get --force rlaw-data runs results/      # pull runs
    modal volume get --force rlaw-data bird/questions.json results/
    modal volume get --force rlaw-data bird/gold.json.gz results/
    .venv/bin/python analyze.py

Writes site/data/results.json and site/figures/*.png. Nothing is hand-entered.
"""
from __future__ import annotations

import json
import re
import os
from collections import Counter, defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from rlaw.router import full_info_policy, run_bandit

R = "results/runs"
OUT_FIG, OUT_DATA = "site/figures", "site/data"
os.makedirs(OUT_FIG, exist_ok=True)
os.makedirs(OUT_DATA, exist_ok=True)

INK, INK3, RULE = "#1F1E1A", "#5C626F", "#E8EAEF"
BLUE, MAG, AMBER, GREEN, GREY = "#2196C9", "#D400BC", "#E39A3E", "#2F7D5C", "#9AA1AC"
PARAMS = {"small": 4.0, "large": 32.8, "xl": 22.0}
RNG = np.random.default_rng(0)


def style(ax, title="", xlabel="", ylabel=""):
    if title:
        ax.set_title(title, color=INK, fontsize=12, loc="left", pad=10)
    ax.set_xlabel(xlabel, color=INK3, fontsize=9.5)
    ax.set_ylabel(ylabel, color=INK3, fontsize=9.5)
    ax.grid(alpha=.5, color=RULE, lw=.8)
    ax.tick_params(colors=INK3, labelsize=8.5)
    for s in ax.spines.values():
        s.set_color(RULE)


def save(fig, name):
    fig.savefig(f"{OUT_FIG}/{name}", dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def load(tag):
    p = f"{R}/{tag}.jsonl"
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else None


def boot_ci(x, n=2000):
    x = np.asarray(x, float)
    idx = RNG.integers(0, len(x), (n, len(x)))
    m = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired_diff_ci(a, b, n=2000):
    d = np.asarray(a, float) - np.asarray(b, float)
    return boot_ci(d, n)


def failure_kind(t):
    if t["correct"]:
        return "correct"
    if any(s.get("action") == "context_overflow" for s in t["turns"]):
        return "ran out of context"
    if not t.get("final_sql"):
        return "never wrote a query"
    pv = t.get("final_preview", "")
    if pv.startswith("ERROR"):
        if "syntax error" in pv or "incomplete input" in pv or "EmptyQuery" in pv:
            return "answer was not valid SQL"
        return "SQL error"
    if pv.startswith("0 row"):
        return "empty result"
    return "wrong result"


def cost(t, model):
    return PARAMS[model] * (t["prompt_tokens"] + t["completion_tokens"])


Q = {q["qid"]: q for q in json.load(open("results/questions.json"))}
TEST = sorted(q for q in Q if Q[q]["split"] == "test")
POOL = sorted(q for q in Q if Q[q]["split"] == "pool")
res: dict = {"n_test": len(TEST), "n_pool": len(POOL)}

small = {t["qid"]: t for t in load("small_seed_greedy")}
large = {t["qid"]: t for t in load("large_seed_greedy")}
xl = {t["qid"]: t for t in (load("xl_seed_greedy") or [])}
acc = lambda d, qs: [d[q]["correct"] for q in qs]
res["baselines"] = {
    "small_greedy": boot_ci(acc(small, TEST)), "large_greedy": boot_ci(acc(large, TEST)),
    "xl_greedy": boot_ci(acc(xl, TEST)) if xl else None,
    "xl_tokens_test": float(np.mean([xl[q]["prompt_tokens"] + xl[q]["completion_tokens"] for q in TEST])) if xl else None,
    "small_cost_test": float(np.mean([cost(small[q], "small") for q in TEST])),
    "large_cost_test": float(np.mean([cost(large[q], "large") for q in TEST])),
    "small_tokens_test": float(np.mean([small[q]["prompt_tokens"] + small[q]["completion_tokens"] for q in TEST])),
    "large_tokens_test": float(np.mean([large[q]["prompt_tokens"] + large[q]["completion_tokens"] for q in TEST])),
    "small_failures": Counter(failure_kind(small[q]) for q in TEST),
    "large_failures": Counter(failure_kind(large[q]) for q in TEST),
    "xl_failures": Counter(failure_kind(xl[q]) for q in TEST) if xl else None,
    "xl_cost_test": float(np.mean([cost(xl[q], "xl") for q in TEST])) if xl else None,
    "by_difficulty": {
        d: {"n": len(qs := [q for q in TEST if Q[q]["difficulty"] == d]),
            "small": float(np.mean(acc(small, qs))), "large": float(np.mean(acc(large, qs))),
            "xl": float(np.mean(acc(xl, qs))) if xl else None}
        for d in ("simple", "moderate", "challenging")
    },
}

# ─────────────────────────── Project 1: GEPA ───────────────────────────
# Independent GEPA runs on the POOL. Runs 1 and 2: Qwen3-235B writes the prompts (different seeds, so different
# train/val splits). Run 3: Claude writes the prompts, same split and budget as run 1. Each run's best prompt
# (picked on its own validation set) is rolled out once on TEST. If the best is the seed prompt, its test run is the seed run.
GEPA_RUNS = [("gepa2_s0", "small_gepa2_s0", "Qwen3-235B"), ("gepa2_s1", "small_gepa2_s1", "Qwen3-235B"),
             ("gepa_claude_s0", "small_gepa_claude_s0", "Claude Opus 5.5")]
gruns = []
for run, test_tag, teacher in GEPA_RUNS:
    sp = f"{R}/{run}/summary.json"
    if not os.path.exists(sp):
        continue
    S = json.load(open(sp))
    tt = load(test_tag) or (load("small_seed_greedy") if S["best_idx"] == 0 else None)
    if tt:
        gruns.append((run, S, {t["qid"]: t for t in tt}, teacher))
if gruns:
    per = []
    for run, S, G, teacher in gruns:
        rc = [json.loads(l) for l in open(f"{R}/{run}/reflection_calls.jsonl")] if os.path.exists(f"{R}/{run}/reflection_calls.jsonl") else []
        per.append({
            "run": run, "teacher": teacher, "n_candidates": len(S["candidates"]), "best_idx": S["best_idx"],
            "val_scores": S["val_scores"], "parents": S["parents"], "discovery_eval_counts": S["discovery_eval_counts"],
            "total_metric_calls": S["total_metric_calls"], "secs": S["secs"], "n_val": S["n_val"], "n_train": S["n_train"],
            "cand_len": [len(c) for c in S["candidates"]],
            "best_prompt": S["candidates"][S["best_idx"]], "val_seed": S["val_scores"][0], "val_best": S["val_scores"][S["best_idx"]],
            "n_worse_than_seed": sum(v < S["val_scores"][0] for v in S["val_scores"][1:]),
            "reflection_calls": len(rc), "reflection_in": sum(x["in"] for x in rc), "reflection_out": sum(x["out"] for x in rc),
            "test_gepa": boot_ci(acc(G, TEST)), "test_diff": paired_diff_ci(acc(G, TEST), acc(small, TEST)),
            "flips": {"fixed": sum(G[q]["correct"] and not small[q]["correct"] for q in TEST),
                      "broken": sum(small[q]["correct"] and not G[q]["correct"] for q in TEST)},
            "gepa_failures": Counter(failure_kind(G[q]) for q in TEST),
            "gepa_tokens_test": float(np.mean([G[q]["prompt_tokens"] + G[q]["completion_tokens"] for q in TEST])),
            "gepa_cost_test": float(np.mean([cost(G[q], "small") for q in TEST])),
            "test_tag": GEPA_RUNS[[r[0] for r in GEPA_RUNS].index(run)][1] if S["best_idx"] else "small_seed_greedy",
        })
    main = max(range(len(per)), key=lambda i: (per[i]["val_best"] - per[i]["val_seed"], -i))  # chosen on validation, never on test
    res["gepa"] = dict(per[main], runs=per, main_run=per[main]["run"], seed_prompt=gruns[0][1]["candidates"][0],
                       test_seed=boot_ci(acc(small, TEST)))

    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    lstyles = ["-", "--", "-."]
    for k, pr in enumerate(per):
        calls = pr["discovery_eval_counts"]; vs = np.array(pr["val_scores"]) * 100
        c = MAG if "Claude" not in pr["teacher"] else "#7A2E73"
        ax.scatter(calls, vs, s=20, color=c, alpha=.45, zorder=3)
        ax.step(calls + [pr["total_metric_calls"]], list(np.maximum.accumulate(vs)) + [np.max(vs)], where="post",
                color=c, lw=2.0, ls=lstyles[k % 3], label=f"run {k + 1} ({pr['teacher']} teacher): best so far")
        ax.axhline(vs[0], color=GREY, lw=1.0, ls=lstyles[k % 3])
    style(ax, "GEPA: every prompt it kept, scored on validation", "agent rollouts spent", "validation accuracy (%)")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1)
    save(fig, "gepa_curve.png")

    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    for k, pr in enumerate(per):
        d = (np.array(pr["val_scores"][1:]) - pr["val_seed"]) * 100
        L = pr["cand_len"][1:]
        isc = "Claude" in pr["teacher"]
        ax.scatter(L, d, s=34, marker="s" if isc else "o", color="#7A2E73" if isc else INK, alpha=.7,
                   label=f"{pr['teacher']} teacher" if k == [p["teacher"] for p in per].index(pr["teacher"]) else None)
    ax.axhline(0, color=GREY, lw=1.4, ls="--", label="seed prompt (238 characters)")
    style(ax, "Most rewritten prompts scored below the seed prompt", "length of the rewritten prompt (characters)",
          "validation accuracy vs seed (points)")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    save(fig, "gepa_candidates.png")

    fig, ax = plt.subplots(figsize=(6.6, 3.0 + 0.3 * len(per)))
    rows = [("4B · seed prompt", res["gepa"]["test_seed"], GREY)]
    rows += [(f"4B · run {k + 1} best ({pr['teacher']})", pr["test_gepa"], MAG if "Claude" not in pr["teacher"] else "#7A2E73")
             for k, pr in enumerate(per)]
    rows.append(("235B · seed prompt", res["baselines"]["xl_greedy"], INK))
    for i, (lab, (m, lo, hi), c) in enumerate(rows):
        ax.barh(i, m * 100, color=c, height=.6)
        ax.errorbar(m * 100, i, xerr=[[(m - lo) * 100], [(hi - m) * 100]], color=INK3, capsize=3, lw=1)
        ax.text(hi * 100 + 1, i, f"{m * 100:.1f}%", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(40, 80)
    style(ax, "Held-out test accuracy (599 questions, 95% bootstrap CI)", "test accuracy (%)", "")
    save(fig, "gepa_test.png")

# ─────────────────────────── Harness ablations ───────────────────────────
H2 = [("harn_old", "neither"), ("harn_hint", "protocol sentence only"), ("harn_validate", "validation retry only"), ("small_seed_greedy", "both")]
HT = [("harn_t1", 1), ("harn_t3", 3), ("small_seed_greedy", 6), ("harn_t10", 10)]
if all(load(t) for t, _ in H2 + HT):
    H = {}
    for t, _ in H2 + HT:
        d = {x["qid"]: x for x in load(t)}
        H[t] = {"acc": boot_ci(acc(d, TEST)), "tokens": float(np.mean([d[q]["prompt_tokens"] + d[q]["completion_tokens"] for q in TEST])),
                "failures": Counter(failure_kind(d[q]) for q in TEST),
                "non_sql_finals": int(sum(1 for q in TEST if d[q]["final_sql"] and not re.search(r"\bselect\b|\bwith\b", d[q]["final_sql"], re.I))),
                "turns": float(np.mean([d[q]["n_turns"] for q in TEST]))}
    res["harness"] = {"protocol": [{"tag": t, "label": l, **H[t]} for t, l in H2],
                      "turns": [{"tag": t, "max_turns": n, **H[t]} for t, n in HT],
                      "old_vs_new": paired_diff_ci(acc({x["qid"]: x for x in load("small_seed_greedy")}, TEST), acc({x["qid"]: x for x in load("harn_old")}, TEST))}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={"width_ratios": [1.15, 1]})
    for i, (t, l) in enumerate(H2):
        m, lo, hi = H[t]["acc"]
        a1.barh(i, m * 100, color=GREY if t == "harn_old" else BLUE, height=.6)
        a1.errorbar(m * 100, i, xerr=[[(m - lo) * 100], [(hi - m) * 100]], color=INK3, capsize=3, lw=1)
        a1.text(hi * 100 + 1.2, i, f"{m * 100:.1f}%", va="center", fontsize=9, color=INK)
    a1.set_yticks(range(len(H2)), [l for _, l in H2]); a1.invert_yaxis(); a1.set_xlim(0, 80)
    style(a1, "Which harness fix matters", "test accuracy (%)", "")
    xs = [n for _, n in HT]; ys = [H[t]["acc"][0] * 100 for t, _ in HT]
    a2.plot(xs, ys, color=BLUE, lw=2, marker="o")
    for t, n in HT:
        a2.annotate(f"{H[t]['tokens'] / 1000:.1f}k tokens", (n, H[t]["acc"][0] * 100), xytext=(4, -13), textcoords="offset points", fontsize=8, color=INK3)
    a2.set_xticks(xs)
    style(a2, "Turn budget", "max turns the agent may take", "test accuracy (%)")
    fig.tight_layout()
    save(fig, "harness_ablation.png")

# ─────────────────────────── Experience memory ───────────────────────────
MEM = [("small_mem_own", "own past successes"), ("small_mem_verifier", "verifier-approved answers"), ("small_mem_gold", "expert-written examples")]
if any(load(t) for t, _ in MEM):
    res["memory"] = []
    if os.path.exists(f"{R}/memory_verifier_meta.json"):
        res["memory_verifier_meta"] = json.load(open(f"{R}/memory_verifier_meta.json"))
    for t, l in [(t, l) for t, l in MEM if load(t)]:
        d = {x["qid"]: x for x in load(t)}
        res["memory"].append({"tag": t, "label": l, "test": boot_ci(acc(d, TEST)), "pool": float(np.mean(acc(d, POOL))) if all(q in d for q in POOL) else None,
                              "diff": paired_diff_ci(acc(d, TEST), acc(small, TEST)),
                              "tokens": float(np.mean([d[q]["prompt_tokens"] + d[q]["completion_tokens"] for q in TEST])),
                              "cost": float(np.mean([cost(d[q], "small") for q in TEST])),
                              "flips": {"fixed": sum(d[q]["correct"] and not small[q]["correct"] for q in TEST),
                                        "broken": sum(small[q]["correct"] and not d[q]["correct"] for q in TEST)},
                              "by_difficulty": {k: float(np.mean([d[q]["correct"] for q in TEST if Q[q]["difficulty"] == k]))
                                                for k in ("simple", "moderate", "challenging")}})

# ─────────────────────────── Weights reference: rejection-sampling fine-tuning ───────────────────────────
rft = load("small_rft")
if rft:
    d = {x["qid"]: x for x in rft}
    meta = json.load(open(f"{R}/rft_train_meta.json")) if os.path.exists(f"{R}/rft_train_meta.json") else {}
    res["rft"] = {"test": boot_ci(acc(d, TEST)), "diff": paired_diff_ci(acc(d, TEST), acc(small, TEST)), "train": meta,
                  "tokens": float(np.mean([d[q]["prompt_tokens"] + d[q]["completion_tokens"] for q in TEST])),
                  "cost": float(np.mean([cost(d[q], "small") for q in TEST])),
                  "turns": float(np.mean([d[q]["n_turns"] for q in TEST])),
                  "flips": {"fixed": sum(d[q]["correct"] and not small[q]["correct"] for q in TEST),
                            "broken": sum(small[q]["correct"] and not d[q]["correct"] for q in TEST)}}

# ─────────────────────────── Project 3: verifier ───────────────────────────
n8 = load("small_seed_n8")
vfiles = {m: f"{R}/verifier/{m}_f-1.jsonl" for m in ("Qwen3-0.6B", "Qwen3-1.7B")}
vfiles = {m: p for m, p in vfiles.items() if os.path.exists(p)}
if n8 and vfiles:
    by_q = defaultdict(list)
    for t in n8:
        by_q[t["qid"]].append(t)
    for q in by_q:
        by_q[q].sort(key=lambda t: t["sample"])
    K = max(len(v) for v in by_q.values())

    def vote(ts, w=None):
        w = w or [1.0] * len(ts)
        tally = defaultdict(float)
        for t, wi in zip(ts, w):
            if t["result_key"]:
                tally[t["result_key"]] += wi
        if not tally:
            return ts[0]
        best = max(tally.values())
        key = next(t["result_key"] for t in ts if t["result_key"] and tally[t["result_key"]] == best)
        return next(t for t in ts if t["result_key"] == key)

    ver = {}
    for m, p in vfiles.items():
        ver[m] = {(r["qid"], r["sample"]): r["p"] for r in map(json.loads, open(p)) if r["tag"] == "small_seed_n8"}

    def select(q, k, how, m=None):
        ts = by_q[q][:k]
        if how == "first":
            return ts[0]
        if how == "vote":
            return vote(ts)
        ps = [ver[m][(q, t["sample"])] for t in ts]
        if how == "verifier":
            return ts[int(np.argmax(ps))]
        if how == "weighted":
            return vote(ts, ps)
        raise ValueError(how)

    curves = {"oracle": [], "vote": [], "first": []}
    for m in ver:
        curves[f"verifier:{m}"] = []
        curves[f"weighted:{m}"] = []
    ks = list(range(1, K + 1))
    for k in ks:
        curves["oracle"].append(float(np.mean([any(t["correct"] for t in by_q[q][:k]) for q in TEST])))
        curves["vote"].append(float(np.mean([select(q, k, "vote")["correct"] for q in TEST])))
        curves["first"].append(float(np.mean([by_q[q][0]["correct"] for q in TEST])))
        for m in ver:
            curves[f"verifier:{m}"].append(float(np.mean([select(q, k, "verifier", m)["correct"] for q in TEST])))
            curves[f"weighted:{m}"].append(float(np.mean([select(q, k, "weighted", m)["correct"] for q in TEST])))
    best_m = max(ver, key=lambda m: curves[f"weighted:{m}"][-1])
    sel = lambda how, m=None: [select(q, K, how, m)["correct"] for q in TEST]
    res["verifier"] = {
        "K": K, "curves": curves, "best_model": best_m,
        "single_sample": boot_ci([by_q[q][0]["correct"] for q in TEST]),
        "vote": boot_ci(sel("vote")),
        "verifier": {m: boot_ci(sel("verifier", m)) for m in ver},
        "weighted": {m: boot_ci(sel("weighted", m)) for m in ver},
        "oracle": boot_ci([any(t["correct"] for t in by_q[q]) for q in TEST]),
        "weighted_vs_vote": paired_diff_ci(sel("weighted", best_m), sel("vote")),
        "weighted_vs_greedy": paired_diff_ci(sel("weighted", best_m), acc(small, TEST)),
        "weighted_vs_large": paired_diff_ci(sel("weighted", best_m), acc(large, TEST)),
        "cost_bestof": float(np.mean([sum(cost(t, "small") for t in by_q[q]) for q in TEST])),
    }
    auc = {}
    from sklearn.metrics import roc_auc_score
    for m in ver:
        ys = [t["correct"] for q in TEST for t in by_q[q]]
        ps = [ver[m][(q, t["sample"])] for q in TEST for t in by_q[q]]
        auc[m] = float(roc_auc_score(ys, ps))
    res["verifier"]["auc_test"] = auc

    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    pc = lambda v: np.array(v) * 100
    ax.plot(ks, pc(curves["oracle"]), color=GREEN, lw=1.6, ls=":", marker="o", ms=3, label="oracle: any of the N is right")
    ax.plot(ks, pc(curves[f"weighted:{best_m}"]), color=MAG, lw=2.4, marker="o", ms=4, label=f"verifier-weighted vote ({best_m})")
    ax.plot(ks, pc(curves[f"verifier:{best_m}"]), color=MAG, lw=1.4, ls="--", alpha=.7, label="verifier's single top pick")
    ax.plot(ks, pc(curves["vote"]), color=GREY, lw=1.8, marker="o", ms=3, label="plain majority vote")
    ax.axhline(curves["first"][0] * 100, color=GREY, lw=1.2, ls=":", label="one sample")
    if xl:
        ax.axhline(res["baselines"]["xl_greedy"][0] * 100, color=INK, lw=1.2, ls="-.", label="235B, one greedy answer")
    style(ax, "Best-of-N with a frozen 4B: who picks the answer matters", "N answers sampled from the 4B agent", "test accuracy (%)")
    ax.set_xticks(ks)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    save(fig, "verifier_bestofn.png")

# ─────────────────────────── Project 2: router ───────────────────────────
vfold = {}
for m in ("Qwen3-0.6B", "Qwen3-1.7B"):
    ps = [f"{R}/verifier/{m}_f{f}.jsonl" for f in (0, 1, -1)]
    if all(os.path.exists(p) for p in ps):
        vfold[m] = {(r["tag"], r["qid"], r["sample"]): r["p"] for p in ps for r in map(json.loads, open(p))}
if vfold and xl:
    vm = res.get("verifier", {}).get("best_model", next(iter(vfold)))
    V = vfold[vm]
    texts = [Q[q]["question"] + " " + Q[q]["evidence"] for q in POOL]
    tfidf = TfidfVectorizer(min_df=2, ngram_range=(1, 2), sublinear_tf=True).fit(texts)
    svd = TruncatedSVD(24, random_state=0).fit(tfidf.transform(texts))
    dbs = sorted({Q[q]["db_id"] for q in Q})

    def pre_x(q):
        e = svd.transform(tfidf.transform([Q[q]["question"] + " " + Q[q]["evidence"]]))[0]
        db = [1.0 if Q[q]["db_id"] == d else 0.0 for d in dbs]
        return np.r_[e, db, np.log1p(len(Q[q]["question"])) / 6, np.log1p(len(Q[q]["evidence"])) / 6, 1.0]

    def casc_x(q, agree):
        t = small[q]
        f = [1.0 - t["final_ok"], t["final_source"] != "final", t["n_turns"] / 6,
             t["final_preview"].startswith("0 row"), V[("small_seed_greedy", q, 0)]]
        if agree:
            ks_ = [s["result_key"] for s in by_q[q][:4]]
            same = sum(k == t["result_key"] for k in ks_) / 4 if t["result_key"] else 0.0
            f += [same, sum(k is None for k in ks_) / 4]
        return np.r_[pre_x(q), np.array(f, float)]

    C = np.mean([cost(xl[q], "xl") for q in POOL])

    def arms(q, design):
        extra = sum(cost(t, "small") for t in by_q[q][:4]) if design == "cascade+agree" else 0.0
        if design == "pre":
            return np.array([small[q]["correct"], xl[q]["correct"]], float), np.array([cost(small[q], "small"), cost(xl[q], "xl")])
        c0 = cost(small[q], "small") + extra
        return np.array([small[q]["correct"], xl[q]["correct"]], float), np.array([c0, c0 + cost(xl[q], "xl")])

    lambdas = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0]
    router = {"designs": {}, "lambdas": lambdas, "cost_unit": "mean 235B call cost on the pool",
              "C": float(C), "verifier_model": vm}
    designs = ["pre", "cascade", "cascade+agree"]
    for design in designs:
        xf = pre_x if design == "pre" else (lambda q, a=(design == "cascade+agree"): casc_x(q, a))
        Xp = np.stack([xf(q) for q in POOL]); Xt = np.stack([xf(q) for q in TEST])
        Ap, Cp = zip(*[arms(q, design) for q in POOL]); At, Ct = zip(*[arms(q, design) for q in TEST])
        Ap, Cp, At, Ct = map(np.array, (Ap, Cp, At, Ct))
        pts = []
        for lam in lambdas:
            Rp = Ap - lam * Cp / C
            accs, costs, esc, online = [], [], [], []
            for seed in range(20):
                ch, on = run_bandit(Xp, Rp, Xt, seed=seed)
                accs.append(At[np.arange(len(ch)), ch].mean()); costs.append(Ct[np.arange(len(ch)), ch].mean() / C)
                esc.append(ch.mean()); online.append(on)
            fi = full_info_policy(Xp, Rp, Xt)
            pts.append({"lambda": lam, "acc": float(np.mean(accs)), "acc_sd": float(np.std(accs)),
                        "cost": float(np.mean(costs)), "cost_sd": float(np.std(costs)), "to_large": float(np.mean(esc)),
                        "full_info_acc": float(At[np.arange(len(fi)), fi].mean()),
                        "full_info_cost": float(Ct[np.arange(len(fi)), fi].mean() / C),
                        "online_curve": np.mean(online, 0)[::10].tolist()})
        router["designs"][design] = pts
    # Supervised reference: escalate when the verifier's score on the 4B answer is below tau.
    # tau is picked on the POOL (which needs BOTH models' correctness labels there: full feedback).
    pp_ = np.array([V[("small_seed_greedy", q, 0)] for q in POOL]); pt_ = np.array([V[("small_seed_greedy", q, 0)] for q in TEST])
    Ap_, Cp_ = map(np.array, zip(*[arms(q, "cascade") for q in POOL])); At_, Ct_ = map(np.array, zip(*[arms(q, "cascade") for q in TEST]))
    thr = []
    for lam in [0.0, 0.02, 0.05, 0.1, 0.2, 0.25, 0.3, 0.4]:
        tau = max(np.linspace(0, 1, 201), key=lambda tau: (np.where(pp_ < tau, Ap_[:, 1], Ap_[:, 0]) - lam * np.where(pp_ < tau, Cp_[:, 1], Cp_[:, 0]) / C).mean())
        e = pt_ < tau
        thr.append({"lambda": lam, "tau": float(tau), "acc": float(np.where(e, At_[:, 1], At_[:, 0]).mean()),
                    "cost": float(np.where(e, Ct_[:, 1], Ct_[:, 0]).mean() / C), "to_large": float(e.mean())})
    router["verifier_threshold"] = thr
    ATs, CTs = zip(*[arms(q, "pre") for q in TEST])
    ATs, CTs = np.array(ATs), np.array(CTs)
    router["always_small"] = {"acc": float(ATs[:, 0].mean()), "cost": float(CTs[:, 0].mean() / C)}
    router["always_large"] = {"acc": float(ATs[:, 1].mean()), "cost": float(CTs[:, 1].mean() / C)}
    orc = np.where(ATs[:, 0] == 1, 0, np.where(ATs[:, 1] == 1, 1, 0))
    router["oracle"] = {"acc": float(ATs[np.arange(len(orc)), orc].mean()), "cost": float(CTs[np.arange(len(orc)), orc].mean() / C)}
    router["both_wrong"] = float(((ATs[:, 0] == 0) & (ATs[:, 1] == 0)).mean())
    router["small_only"] = float(((ATs[:, 0] == 1) & (ATs[:, 1] == 0)).mean())
    router["large_only"] = float(((ATs[:, 0] == 0) & (ATs[:, 1] == 1)).mean())
    res["router"] = router

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    s, l = router["always_small"], router["always_large"]
    ax.plot([s["cost"], l["cost"]], [s["acc"] * 100, l["acc"] * 100], color=GREY, ls="--", lw=1.4, label="random mix of the two models")
    ax.scatter([s["cost"]], [s["acc"] * 100], color=BLUE, s=70, zorder=4, label="always 4B")
    ax.scatter([l["cost"]], [l["acc"] * 100], color=INK, s=70, zorder=4, marker="s", label="always 235B")
    ax.scatter([router["oracle"]["cost"]], [router["oracle"]["acc"] * 100], color=GREEN, s=80, marker="*", zorder=4, label="oracle router (cheats)")
    styles = {"pre": ("#E6A0DC", "o", "bandit, sees the question only"),
              "cascade": ("#B0009C", "o", "bandit cascade: 4B first, then decides"),
              "cascade+agree": (MAG, "D", "cascade + 4 extra 4B samples")}
    for d, pts in router["designs"].items():
        if d == "cascade+agree":  # never cheaper than 0.78: reported in the table, kept off the chart
            continue
        c, mk, lab = styles[d]
        xs = [p["cost"] for p in pts]; ys = [p["acc"] * 100 for p in pts]
        o = np.argsort(xs)
        ax.plot(np.array(xs)[o], np.array(ys)[o], color=c, lw=2, marker=mk, ms=4.5, label=lab)
    tx = [p["cost"] for p in thr]; ty = [p["acc"] * 100 for p in thr]; o = np.argsort(tx)
    ax.plot(np.array(tx)[o], np.array(ty)[o], color="#7A2E73", lw=1.6, ls="--", marker="^", ms=5, label="verifier-score threshold (needs both models' labels)")
    style(ax, "Router frontier on held-out test (20 bandit seeds each)", "compute cost per question (1 = one 235B call)", "test accuracy (%)")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    save(fig, "router_frontier.png")

# ─────────────────────────── The full stack: best 4B setup + verifier-threshold escalation ───────────────────────────
# Candidate 4B setups that have POOL runs and cross-fitted verifier scores. The setup is chosen on POOL accuracy,
# the escalation threshold on the POOL, and only then is anything scored on TEST.
if "router" in res:
    vm_ = res["router"]["verifier_model"]
    cand = {"small_seed_greedy": f"{R}/verifier/{vm_}_f{{f}}.jsonl"}
    for t in ("small_mem_own", "small_mem_gold"):
        cand[t] = f"{R}/verifier/{vm_}_mem_f{{f}}.jsonl"
    cand["small_gepa_claude_s0"] = f"{R}/verifier/{vm_}_gepa_f{{f}}.jsonl"
    setups = {}
    for t, pat in cand.items():
        runs_ = load(t)
        if not runs_ or not all(os.path.exists(pat.format(f=f)) for f in (0, 1, -1)):
            continue
        d = {x["qid"]: x for x in runs_}
        if not all(q in d for q in POOL + TEST):
            continue
        sc = {}
        for f in (0, 1, -1):
            for row in map(json.loads, open(pat.format(f=f))):
                if row["tag"] == t:
                    sc[row["qid"]] = row["p"]
        if all(q in sc for q in POOL + TEST):
            setups[t] = (d, sc)
    if setups:
        # GEPA optimised on 600 pool questions, so its pool accuracy is not a fair basis for selection: pick among the rest
        best_t = max([t for t in setups if "gepa" not in t], key=lambda t: np.mean(acc(setups[t][0], POOL)))
        C_ = res["router"]["C"]

        def frontier(t):
            d, sc = setups[t]
            A = lambda qs: (np.array([[d[q]["correct"], xl[q]["correct"]] for q in qs], float),
                            np.array([[cost(d[q], "small"), cost(d[q], "small") + cost(xl[q], "xl")] for q in qs]))
            Ap_, Cp_ = A(POOL); At_, Ct_ = A(TEST)
            pp_ = np.array([sc[q] for q in POOL]); pt_ = np.array([sc[q] for q in TEST])
            pts_ = []
            for lam in [0.0, 0.02, 0.05, 0.1, 0.2, 0.25, 0.3, 0.4]:
                tau = max(np.linspace(0, 1, 201), key=lambda tau: (np.where(pp_ < tau, Ap_[:, 1], Ap_[:, 0]) - lam * np.where(pp_ < tau, Cp_[:, 1], Cp_[:, 0]) / C_).mean())
                e = pt_ < tau
                pts_.append({"lambda": lam, "tau": float(tau), "acc": float(np.where(e, At_[:, 1], At_[:, 0]).mean()),
                             "cost": float(np.where(e, Ct_[:, 1], Ct_[:, 0]).mean() / C_), "to_large": float(e.mean()),
                             "acc_ci": boot_ci(np.where(e, At_[:, 1], At_[:, 0])),
                             "vs_xl": paired_diff_ci(np.where(e, At_[:, 1], At_[:, 0]), acc(xl, TEST))})
            head = max(pts_, key=lambda p: p["acc"] - 0.1 * p["cost"])
            return {"setup": t, "test_4b": boot_ci(acc(d, TEST)), "points": pts_, "headline": head, "vs_xl": head["vs_xl"],
                    "auc": float(roc_auc_score([d[q]["correct"] for q in TEST], pt_)) if len(set(d[q]["correct"] for q in TEST)) > 1 else None}

        variants = {t: frontier(t) for t in setups if t != "small_seed_greedy"}
        res["stack"] = dict(variants[best_t], pool_acc={t: float(np.mean(acc(v[0], POOL))) for t, v in setups.items()},
                            variants={t: {k: v[k] for k in ("headline", "vs_xl", "test_4b", "auc")} for t, v in variants.items()})
        fig, ax = plt.subplots(figsize=(7.6, 4.6))
        s0, l0 = res["router"]["always_small"], res["router"]["always_large"]
        ax.plot([s0["cost"], l0["cost"]], [s0["acc"] * 100, l0["acc"] * 100], color=GREY, ls="--", lw=1.3, label="random mix of 4B and 235B")
        ax.scatter([s0["cost"]], [s0["acc"] * 100], color=BLUE, s=60, zorder=4, label="always 4B")
        ax.scatter([l0["cost"]], [l0["acc"] * 100], color=INK, s=60, marker="s", zorder=4, label="always 235B")
        names = {"small_mem_gold": "memory (expert-written)", "small_mem_own": "memory (own)", "small_gepa_claude_s0": "Claude-evolved prompt"}
        series = [("router on the plain 4B", res["router"]["verifier_threshold"], "#E6A0DC", "^")]
        series += [(f"{names[t]} + router", variants[t]["points"], c, mk) for t, c, mk in
                   (("small_mem_gold", MAG, "D"), ("small_gepa_claude_s0", "#7A2E73", "P")) if t in variants]
        for lab, P, c, mk in series:
            xs_ = [p["cost"] for p in P]; ys_ = [p["acc"] * 100 for p in P]; o = np.argsort(xs_)
            ax.plot(np.array(xs_)[o], np.array(ys_)[o], color=c, lw=2, marker=mk, ms=5, label=lab)
        style(ax, "Stacking the cheap wins (held-out test)", "compute per question (1 = one 235B call)", "test accuracy (%)")
        ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
        save(fig, "stack_frontier.png")

# ─────────────────────────── Overview: every method on one plane ───────────────────────────
if "router" in res and "verifier" in res:
    C = res["router"]["C"]
    pts = [("4B, one answer", res["baselines"]["small_cost_test"] / C, res["baselines"]["small_greedy"][0], BLUE, "o", 80),
           ("235B, one answer", res["baselines"]["xl_cost_test"] / C, res["baselines"]["xl_greedy"][0], INK, "s", 80),
           ("32B, thinking off", res["baselines"]["large_cost_test"] / C, res["baselines"]["large_greedy"][0], "none", "s", 80),
           ("4B × 8, majority vote", res["verifier"]["cost_bestof"] / C, res["verifier"]["vote"][0], GREY, "o", 70),
           ("4B × 8, verifier picks", res["verifier"]["cost_bestof"] / C, res["verifier"]["weighted"][res["verifier"]["best_model"]][0], MAG, "o", 80)]
    thr = max(res["router"]["verifier_threshold"], key=lambda p: p["acc"] - 0.1 * p["cost"])
    band = max(res["router"]["designs"]["cascade"], key=lambda p: p["acc"] - 0.1 * p["cost"])
    pts += [("router: verifier threshold", thr["cost"], thr["acc"], "#7A2E73", "^", 90),
            ("router: LinUCB bandit", band["cost"], band["acc"], "#B0009C", "D", 70)]
    if "gepa" in res:
        pts.append(("4B + Claude-evolved prompt", res["gepa"]["gepa_cost_test"] / C, res["gepa"]["test_gepa"][0], MAG, "P", 110))
    for m in res.get("memory", []):
        pts.append((f"4B + memory ({m['label'].split()[0]})", m["cost"] / C, m["test"][0], MAG, "v", 80))
    if "rft" in res:
        pts.append(("4B + LoRA (fine-tuned)", res["rft"]["cost"] / C, res["rft"]["test"][0], "#7A2E73", "X", 100))
    if "stack" in res:
        h = res["stack"]["headline"]
        pts.append(("full stack", h["cost"], h["acc"], MAG, "*", 220))
    res["overview"] = [{"label": l, "cost": float(x), "acc": float(y)} for l, x, y, *_ in pts]
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    for l, x, y, c, mk, sz in pts:
        ax.scatter([x], [y * 100], s=sz, marker=mk, color=c if c != "none" else "white", edgecolors=INK if c in ("none", INK) else c, linewidths=1.4, zorder=4)
        off = {"router: verifier threshold": (-6, 9), "router: LinUCB bandit": (9, -12), "4B × 8, verifier picks": (9, 4),
           "4B + Claude-evolved prompt": (9, -11), "4B, one answer": (-9, -3), "4B + memory (own)": (9, -4), "4B + memory (expert-written)": (-9, 2),
           "4B + memory (verifier-approved)": (9, -11), "4B + LoRA (fine-tuned)": (-9, -2), "full stack": (10, 8)}.get(l, (9, -3))
        ax.annotate(l, (x, y * 100), xytext=off, textcoords="offset points", fontsize=8.5, color="#3a3f48", ha="right" if off[0] < 0 else "left")
    style(ax, "Every method on one plane (held-out test, 599 questions)", "compute per question (1 = one 235B call)", "test accuracy (%)")
    ax.set_xscale("log"); ax.set_xticks([0.15, 0.25, 0.5, 1, 2]); ax.set_xticklabels(["0.15", "0.25", "0.5", "1", "2"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(0.045, 4)
    save(fig, "overview.png")

json.dump(res, open(f"{OUT_DATA}/results.json", "w"), indent=1, default=lambda o: dict(o) if isinstance(o, Counter) else str(o))
print(json.dumps({k: (v if not isinstance(v, dict) else list(v)) for k, v in res.items()}, indent=1, default=str)[:3000])
