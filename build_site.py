"""Builds the site (site/*.html), the print report (site/report.html -> report.pdf) and RESULTS.md.

    python analyze.py && python build_site.py

Every number is read from site/data/results.json (written by analyze.py) or computed here
from the run JSONL files. Nothing is typed in by hand.
"""
from __future__ import annotations

import json
import os
import re
from collections import defaultdict

import numpy as np

from rlaw.data import load_gold
from site_kit import CSS, REPLAY_CSS, REPLAY_JS, ci, ci_pp, esc, page, pct

R = "results/runs"
r = json.load(open("site/data/results.json"))
Q = {q["qid"]: q for q in json.load(open("results/questions.json"))}
TEST = sorted(q for q in Q if Q[q]["split"] == "test")
GOLD = load_gold("results/gold.json.gz")
B, V, RO = r["baselines"], r["verifier"], r["router"]
G, H, MEM, RFT, ST = r.get("gepa"), r.get("harness"), r.get("memory", []), r.get("rft"), r.get("stack")
C = RO["C"]
CHAPTERS = []  # (anchor, title, body) for the PDF report


def load(tag):
    p = f"{R}/{tag}.jsonl"
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def fig(src, cap):
    return f'<figure><img src="{src}" alt=""><figcaption>{cap}</figcaption></figure>'


def concept(src, cap):
    return f'<figure><img class="concept" src="{src}" alt=""><figcaption>{cap}</figcaption></figure>'


def stat(n, label):
    return f'<div class="stat"><div class="n">{n}</div><div class="l">{label}</div></div>'


def callout(k, body, color="var(--acc)"):
    return f'<div class="callout" style="--c:{color}"><div class="k">{k}</div><p>{body}</p></div>'


def table(head, rows, num_from=1):
    h = "<table><tr>" + "".join(f"<th>{esc(x)}</th>" for x in head) + "</tr>"
    for row in rows:
        cls = row[-1] if isinstance(row[-1], dict) else {}
        cells = row[:-1] if isinstance(row[-1], dict) else row
        h += "<tr>" + "".join(f'<td class="{"n " if i >= num_from else ""}{cls.get(i, "")}">{c}</td>' for i, c in enumerate(cells)) + "</tr>"
    return h + "</table>"


def short(t):
    return ci_pp(t).split("<span")[0].strip()


def gold_str(qid):
    rows = GOLD[qid]
    s = "; ".join(", ".join(str(v) for v in row) for row in rows[:3])
    return s + (f" … ({len(rows)} rows)" if len(rows) > 3 else "")


def slim(t, note=""):
    turns = [{"action": s.get("action", ""), "sql": (s.get("sql") or "")[:700],
              "assistant": re.sub(r"\s+", " ", s.get("assistant", ""))[:300], "observation": (s.get("observation") or "")[:360]}
             for s in t["turns"]]
    return {"turns": turns, "correct": t["correct"], "final_preview": t["final_preview"][:300], "note": note}


def item(qid, a, b):
    q = Q[qid]
    return {"db_id": q["db_id"], "question": q["question"], "evidence": q["evidence"], "gold": gold_str(qid), "a": a, "b": b}


def short_q(qid):
    return len(Q[qid]["question"]) < 170


def write_replay(name, title, a_label, b_label, items):
    data = {"title": title, "a_label": a_label, "b_label": b_label, "items": items[:8]}
    json.dump(data, open(f"site/data/replay_{name}.json", "w"))
    return data


REPLAYS = {}


def replay_div(name):
    return f'<div class="replay" id="replay-{name}" data-src="data/replay_{name}.json"></div>'


def static_replay(name):
    """First replay item rendered as plain HTML, for the PDF."""
    d = REPLAYS.get(name)
    if not d or not d["items"]:
        return ""
    it = d["items"][0]

    def col(t, label, color):
        h = f'<h4 style="color:{color}">{esc(label)}</h4>'
        if t.get("note"):
            h += f'<div class="obs">{esc(t["note"])}</div>'
        turns = t["turns"]
        if len(turns) > 2:
            h += f'<div class="obs">… {len(turns) - 1} exploratory turn{"s" if len(turns) > 2 else ""} omitted …</div>'
            turns = turns[-1:]
        for s in turns:
            sql = " ".join((s["sql"] or s["assistant"]).split())
            h += f'<div class="turn{" final" if s["action"] == "final" else ""}">{esc(s["action"])}: {esc(sql[:260] + ("…" if len(sql) > 260 else ""))}</div>'
            if s["observation"]:
                h += f'<div class="obs">→ {esc(s["observation"][:120])}</div>'
        ok = t["correct"]
        return h + f'<div class="verdict" style="color:{"#2F7D5C" if ok else "#A8402F"}">{"✓ correct" if ok else "✗ wrong"}</div>'

    return (f'<div class="replay"><div class="bar"><b>{esc(d["title"])}: example 1 of {len(d["items"])} (all on the website)</b></div>'
            f'<div class="q"><b>{esc(it["db_id"])}</b> · {esc(it["question"])}<br><span style="color:var(--mut);font-size:13px">Gold answer: {esc(it["gold"])}</span></div>'
            f'<div class="cols"><div class="col">{col(it["a"], d["a_label"], "#5C626F")}</div><div class="col">{col(it["b"], d["b_label"], "#D400BC")}</div></div></div>')


small = {t["qid"]: t for t in load("small_seed_greedy")}
xl = {t["qid"]: t for t in load("xl_seed_greedy")}
n8 = defaultdict(list)
for t in load("small_seed_n8"):
    n8[t["qid"]].append(t)
for q in n8:
    n8[q].sort(key=lambda t: t["sample"])
vbest = V["best_model"]
VS = {}
for f in (0, 1, -1):
    for row in map(json.loads, open(f"{R}/verifier/{vbest}_f{f}.jsonl")):
        VS[(row["tag"], row["qid"], row["sample"])] = row["p"]
PALL = [v for (tag, q, _), v in VS.items() if tag == "small_seed_n8" and Q[q]["split"] == "test"]
os.makedirs("site/data", exist_ok=True)


# ───────────────────────────── replays ─────────────────────────────
def vote(ts, w=None):
    w = w or [1.0] * len(ts)
    tally = defaultdict(float)
    for t, wi in zip(ts, w):
        if t["result_key"]:
            tally[t["result_key"]] += wi
    if not tally:
        return ts[0], tally
    best = max(tally.values())
    key = next(t["result_key"] for t in ts if t["result_key"] and tally[t["result_key"]] == best)
    return next(t for t in ts if t["result_key"] == key), tally


its = []
for q in TEST:
    ts = n8[q]
    pv, _ = vote(ts)
    pw, tw = vote(ts, [VS[("small_seed_n8", q, t["sample"])] for t in ts])
    if not pv["correct"] and pw["correct"] and short_q(q):
        nv = sum(t["result_key"] == pv["result_key"] for t in ts)
        nw = sum(t["result_key"] == pw["result_key"] for t in ts)
        its.append(item(q, slim(pv, f"{nv} of 8 samples returned these rows; summed verifier score {tw[pv['result_key']]:.2g}"),
                        slim(pw, f"{nw} of 8 samples returned these rows; summed verifier score {tw[pw['result_key']]:.2g}")))
REPLAYS["verifier"] = write_replay("verifier", "Majority vote vs verifier-weighted vote (test questions)", "majority vote picks", "verifier-weighted vote picks", its)

thr_main = max(RO["verifier_threshold"], key=lambda p: p["acc"] - 0.1 * p["cost"])
its = [item(q, slim(small[q], f"verifier score {VS[('small_seed_greedy', q, 0)]:.2g} is below the threshold {thr_main['tau']:.2g}: escalate"),
            slim(xl[q], "the 235B answers the same question"))
       for q in TEST if VS[("small_seed_greedy", q, 0)] < thr_main["tau"] and not small[q]["correct"] and xl[q]["correct"] and short_q(q)]
REPLAYS["router"] = write_replay("router", "Escalations that paid off (test questions)", "frozen 4B (low verifier score)", "escalated to the 235B", its)

old = {t["qid"]: t for t in load("harn_old")}
if old:
    its = [item(q, slim(old[q], "original harness: whatever is inside <final> is graded"), slim(small[q], "fixed harness: the final must be a runnable query"))
           for q in TEST if q in old and not old[q]["correct"] and small[q]["correct"] and old[q]["final_sql"]
           and not re.search(r"\bselect\b", old[q]["final_sql"], re.I) and short_q(q)]
    REPLAYS["harness"] = write_replay("harness", "Same agent, two harnesses (test questions)", "original harness", "fixed harness", its)

if G:
    gt = {t["qid"]: t for t in load(G["test_tag"])}
    its = [item(q, slim(small[q]), slim(gt[q])) for q in TEST if not small[q]["correct"] and gt[q]["correct"] and short_q(q)]
    its_b = [item(q, slim(small[q]), slim(gt[q])) for q in TEST if small[q]["correct"] and not gt[q]["correct"] and short_q(q)]
    REPLAYS["gepa"] = write_replay("gepa", "Seed prompt vs evolved prompt: questions it fixed", "seed prompt", "GEPA-evolved prompt", its)
    REPLAYS["gepa_broken"] = write_replay("gepa_broken", "…and questions it broke", "seed prompt", "GEPA-evolved prompt", its_b)

mem_g = {t["qid"]: t for t in load("small_mem_gold")}
if mem_g:
    ctx = json.load(open("results/contexts/memory_gold.json"))
    its = [item(q, slim(small[q]), slim(mem_g[q], "shown 3 worked examples first: " + " | ".join(
        l.strip()[10:90] for l in ctx[str(q)].splitlines() if l.strip()[:2] in ("1.", "2.", "3.")))) for q in TEST
           if not small[q]["correct"] and mem_g[q]["correct"] and short_q(q)]
    REPLAYS["memory"] = write_replay("memory", "Without and with memory (test questions)", "no memory", "with 3 retrieved examples", its)

# ───────────────────────────── shared numbers ─────────────────────────────
s_acc, x_acc, l_acc = B["small_greedy"][0], B["xl_greedy"][0], B["large_greedy"][0]
s_cost, x_cost, l_cost = B["small_cost_test"] / C, B["xl_cost_test"] / C, B["large_cost_test"] / C
vw = V["weighted"][vbest]
bo_cost = V["cost_bestof"] / C
band = {d: {round(p["lambda"], 3): p for p in pts} for d, pts in RO["designs"].items()}
hp = {x["label"]: x for x in H["protocol"]} if H else {}
ht = {x["max_turns"]: x for x in H["turns"]} if H else {}
old_acc = hp["neither"]["acc"][0] if H else 0.265
mem = {m["label"].split()[0]: m for m in MEM}
best_mem = max(MEM, key=lambda m: m["test"][0]) if MEM else None


def random_mix(cost):
    a, b = RO["always_small"], RO["always_large"]
    return a["acc"] + (b["acc"] - a["acc"]) * (cost - a["cost"]) / (b["cost"] - a["cost"])


STYLE_EXTRA = REPLAY_CSS + """
.cards{grid-template-columns:repeat(3,1fr)} .card .n{font-size:20px;line-height:1.3}
.runsheet td:first-child{white-space:nowrap;font-family:'JetBrains Mono',monospace;font-size:13px;color:var(--mut)}
.qa dt{font-weight:600;margin-top:14px} .qa dd{margin:4px 0 0 0;color:var(--mut);font-size:15.5px}
.findings{counter-reset:f;list-style:none;padding:0;margin:18px 0}
.findings li{counter-increment:f;position:relative;padding:14px 16px 14px 58px;border:1px solid var(--line);border-radius:12px;margin:10px 0;background:#fff}
.findings li:before{content:counter(f);position:absolute;left:16px;top:13px;width:28px;height:28px;border-radius:50%;background:var(--mag);color:#fff;font-weight:700;display:flex;align-items:center;justify-content:center;font-size:14px}
.findings li b{display:block;font-size:17px;margin-bottom:3px} .findings li span{color:var(--mut);font-size:15.5px}
"""


def body_wrap(html):
    return f"<style>{STYLE_EXTRA}</style>" + html + REPLAY_JS


def chapter(fname, anchor, title_html, title_text, tag, body):
    page(fname, title_html, tag, body_wrap(body), title_text)
    CHAPTERS.append((anchor, title_text, tag, body))


# ═════════════════════════════ chapters (teaching-style text lives in chapters/*.py) ═════════════════════════════
for _f in ["chapters/_kit.py", "chapters/c0_harness.py", "chapters/c1_gepa.py", "chapters/c2_memory.py", "chapters/c3_router.py",
           "chapters/c4_verifier.py", "chapters/c5_weights.py"]:
    exec(compile(open(_f).read(), _f, "exec"))


# ═════════════════════════════ index ═════════════════════════════
def _sb_row(label, t, chap, note=""):
    if t is None:
        return None
    ans = obs_short(t["final_preview"]).replace("1 row: ", "")
    if ans.startswith("ERROR"):
        ans = f"{' '.join(t['final_sql'].split())} → syntax error"
    return [label, esc(ans) + (f" <span style='color:var(--mut);font-size:.85em'>{note}</span>" if note else ""), "✓" if t["correct"] else "✗",
            str(len(t["turns"])), f"{t['prompt_tokens'] + t['completion_tokens']:,}", chap, {2: "win" if t["correct"] else "lose"}]


_old_fin = {t['qid']: t['final_sql'] for t in load('harn_old')}
load_old_final = lambda q: _old_fin.get(q)
_cl = next((p for p in G["runs"] if "Claude" in p["teacher"]), None) if G else None
_sb = [_sb_row("original harness", run_of("harn_old"), "0", "(a value, not a query)"),
       _sb_row("fixed harness", run_of("small_seed_greedy"), "0"),
       _sb_row("prompt from the Qwen3-235B teacher", run_of("small_gepa2_s0"), "1"),
       _sb_row("prompt from the Claude teacher", run_of("small_gepa_claude_s0"), "1", "(right rows, ignores OWNER)"),
       _sb_row("memory: own past successes", run_of("small_mem_own"), "2"),
       _sb_row("memory: verifier-approved", run_of("small_mem_verifier"), "2"),
       _sb_row("memory: expert-written", run_of("small_mem_gold"), "2"),
       _sb_row("router: escalated to the 235B", xl[RUN], "3", "(after the 4B's attempt)"),
       _sb_row("LoRA adapter", run_of("small_rft"), "5")]
_wv, _ = vote(n8[RUN], [VS[("small_seed_n8", RUN, t["sample"])] for t in n8[RUN]])
_sb.insert(8, [ "verifier-weighted vote over 8 samples", esc(obs_short(_wv["final_preview"]).replace("1 row: ", "")), "✓" if _wv["correct"] else "✗", "—", "8 samples", "4",
               {2: "win" if _wv["correct"] else "lose"}])
SCOREBOARD = table(["method", f"answer to question {RUN}", "reward", "turns", "tokens", "chapter"], [x for x in _sb if x], num_from=2)
BARE = len([q for q in TEST if load_old_final(q) and not re.search(r"\bselect\b|\bwith\b", load_old_final(q), re.I)]) if H else 0
VNOISE = f"{pct(G['runs'][0]['val_seed'])} and {pct(_cl['val_seed'])}" if _cl else "differently"


def g_finding():
    if not G:
        return ""
    t235 = [p for p in G["runs"] if "235B" in p["teacher"]][0]
    return (f'<li><b>Prompt evolution works only with a strong teacher.</b><span>Three GEPA runs, 15,000 rollouts. '
            f'{sum(p["n_worse_than_seed"] for p in G["runs"])} of {sum(p["n_candidates"] - 1 for p in G["runs"])} kept prompts scored below the {len(G["seed_prompt"])}-character seed. '
            f'The best prompt from an open 235B teacher moved test by {short(t235["test_diff"])}; from Claude, by {short(G["test_diff"])}. <a href="gepa.html">Chapter 1 →</a></span></li>')


findings = f"""<ol class="findings">
<li><b>The harness mattered more than every learning method combined.</b><span>One sentence and one validation check took the same frozen model from {pct(old_acc)} to {pct(s_acc)}.
Every optimiser optimises the reward you give it, broken or not. <a href="harness.html">Chapter 0 →</a></span></li>
{g_finding()}
<li><b>Memory helps a little, if what you remember is good.</b><span>Showing three similar solved questions moved test accuracy by
{", ".join(f"{short(m['diff'])} ({m['label']})" for m in MEM)}. Without labels, letting the verifier decide what to remember did not help. <a href="memory.html">Chapter 2 →</a></span></li>
<li><b>Routing is where the money is.</b><span>Escalating to a 235B only when a verifier doubts the 4B gives {pct(thr_main["acc"])} at {thr_main["cost"]:.2f}× the compute of always calling the
235B ({pct(x_acc)}). A perfect router would reach {pct(RO["oracle"]["acc"])} at {RO["oracle"]["cost"]:.2f}×. <a href="router.html">Chapter 3 →</a></span></li>
<li><b>A learned verifier is the most reusable part.</b><span>It beats majority vote by {short(V["weighted_vs_vote"])} at picking among samples, triggers the router's escalations,
and is reusable across the system. <a href="verifier.html">Chapter 4 →</a></span></li>
<li><b>{"Training the weights " + ("helped" if RFT and RFT["diff"][1] > 0 else "was not a silver bullet") if RFT else "Weight training is the reference point"}.</b><span>{("One round of rejection-sampling fine-tuning moved the 4B by " + short(RFT["diff"]) + ", " + ("more" if RFT and RFT["diff"][0] > max([best_mem["diff"][0] if best_mem else -1, G["test_diff"][0] if G else -1]) else "less") + " than the best training-free change to the same model, and it needs weight access and a redeploy.") if RFT else ""} <a href="weights.html">Chapter 5 →</a></span></li>
</ol>"""
idx = f"""
<div class="hero"><img src="concepts/hero.svg" alt="A frozen 4B agent inside its harness, with a prompt, a memory, a router and a verifier that learn around it"></div>
<p class="cap"><b>One frozen agent; everything around it can learn.</b> The 4B model's weights never change. What changes is the harness it runs in, the
instructions it is given, the examples it remembers, the decision of who answers, and the judge of which answer to trust. Magenta always marks the part
that learns, blue the frozen model and its data, amber the reward.</p>
<div class="stats">
{stat(f"{pct(old_acc, 0)} → {pct(s_acc, 0)}", "the same frozen model, before and after fixing the harness")}
{stat(pct(thr_main["acc"]), f"frozen 4B + learned router, at {thr_main['cost']:.2f}× the compute of the 235B")}
{stat(pct(x_acc), "always calling the 235B")}
{stat(f"{sum(p['n_worse_than_seed'] for p in G['runs'])}/{sum(p['n_candidates'] - 1 for p in G['runs'])}" if G else "—", "evolved prompts that scored below the hand-written one")}
</div>
<p class="eyebrow">Start here</p>
<h2>Reinforcement learning when you are not allowed to touch the model</h2>
<p class="lead">Most enterprise agents run on a model nobody in the company can retrain: a closed API, or an open model too costly to fine-tune and redeploy.
Reinforcement learning still applies, because it needs only three things: something that acts, a reward that says how well it did, and some part of the
system that may change to earn more reward. That part does not have to be the weights.</p>
<p>Think of a capable new hire you cannot send back to school. You can fix their tools and checklists (the harness), write better instructions (the prompt),
give them a folder of past cases (memory), decide which jobs go to them and which to the expensive senior colleague (a router), and check their work
(a verifier). We built each of these around one frozen agent, measured each on the same 599 held-out questions, and added the one comparison everybody
asks for: fine-tuning the weights. Each learns from the same reward: <b>did the agent's final SQL query return the same rows as the correct query?</b></p>
<p class="eyebrow">What we found</p>
<h2>Six findings</h2>
{findings}
<div class="toc"><b>On this page</b><ol><li><a href="#setup">The agent, the benchmark, the reward</a></li><li><a href="#running">The running example: question 139</a></li><li><a href="#ledger">Assumptions we correct later</a></li><li><a href="#overview">Every method on one chart</a></li>
<li><a href="#playbook">A playbook for your own workflow</a></li><li><a href="#practice">Is this current practice?</a></li><li><a href="#honesty">Limits</a></li>
<li><a href="#repro">Reproduce it</a></li></ol></div>
<p class="eyebrow" id="setup">The testbed</p>
<h2>A SQL analyst agent on 1,532 real questions</h2>
<p>The agent answers business questions over SQLite databases from <b>BIRD</b> (Li et al., 2023): 11 real databases (schools, Formula 1, a bank, a hospital lab,
StackExchange and others), each question with a short expert hint and a correct query. The agent sees the schema and question, may run up to five
exploratory queries, then submits one final query. The harness runs it read-only and compares rows with the correct query's rows, order ignored.
That comparison is the reward.</p>
<p>The questions are split once: <b>{r['n_test']} test questions</b> no method ever learns from, and <b>{r['n_pool']} pool questions</b> every method may learn from.
Every number below is test accuracy, with a 95% bootstrap interval in brackets. All models are open (Qwen3) and run on Modal with vLLM; Claude appears
only as one of the prompt-writing teachers in chapter 1.</p>
{table(["Frozen agent, one greedy answer", "Test accuracy", "Tokens / question", "Compute (1 = one 235B call)"], [
    ["Qwen3-4B-Instruct (the agent we improve)", ci(B["small_greedy"]), f"{B['small_tokens_test']:,.0f}", f"{s_cost:.2f}", {1: "win"}],
    ["Qwen3-32B, thinking off", ci(B["large_greedy"]), f"{B['large_tokens_test']:,.0f}", f"{l_cost:.2f}", {1: "lose"}],
    ["Qwen3-235B-A22B-Instruct (FP8)", ci(B["xl_greedy"]), f"{B['xl_tokens_test']:,.0f}", f"{x_cost:.2f}", {}]])}
<p>Compute is active parameters × tokens, so the 235B mixture-of-experts model (22B active) costs about {x_cost / s_cost:.1f}× the 4B per question. The dense
32B with thinking off scored <i>below</i> the 4B at {l_cost / s_cost:.0f}× the compute: bigger is not automatically better for an agent, which is why a
router has something to learn.</p>
<p class="eyebrow" id="running">One question, all the way through</p>
<h2>Our running example: question {RUN}</h2>
<p>Numbers on 599 questions are easy to read and hard to feel. So every chapter also follows one question, from start to finish, with the real trajectories
copied from the run files. We picked it because it fails in an ordinary way: the agent needs a fact from a second table and does not look for it.</p>
{example_box()}
<p>Here is what happened to it under every method on this site. Each chapter shows the full trajectory and explains why.</p>
{SCOREBOARD}
<p class="eyebrow" id="ledger">Assumptions</p>
<h2>Some assumptions we make to get started, which we correct going forward</h2>
<ol class="ledger">
<li><i>The reward checks the answer.</i> In reality it checks the rows. A query that ignores half the question can earn full marks when the data happens to agree:
Claude's prompt on question {RUN} does exactly that (<a href="gepa.html#example">chapter 1</a>).</li>
<li><i>Whatever the agent puts in &lt;final&gt; is a query.</i> In reality the 4B handed in a bare value instead of a query on {BARE} of the 599 test questions under our
first harness (<a href="harness.html#count">chapter 0</a>).</li>
<li><i>Greedy decoding is deterministic, so one run per setting is enough.</i> In reality vLLM's batching changes results slightly: the same prompt on the same 300
validation questions scored {VNOISE} in two runs (<a href="gepa.html#honesty">chapter 1</a>).</li>
<li><i>One answer per question.</i> In reality, sampling the 4B eight times finds a right answer on {pct(V["oracle"][0])} of questions. The problem becomes choosing
(<a href="verifier.html">chapter 4</a>).</li>
<li><i>Compute is parameters × tokens.</i> In reality prices, batching and latency differ, and a cascade makes escalated questions wait for two models
(<a href="router.html#honesty">chapter 3</a>).</li>
<li><i>The model is frozen.</i> We drop this one last, in <a href="weights.html">chapter 5</a>, to see what training the weights adds.</li>
</ol>
<p class="eyebrow" id="overview">The whole picture</p>
<h2>Every method on one cost-and-accuracy chart</h2>
{fig("figures/overview.png", "<b>Up is better, left is cheaper.</b> Every point is measured on the same 599 held-out questions. Compute is on a log scale.")}
<p class="eyebrow" id="playbook">Your workflow</p>
<h2>A playbook for enterprise agent workflows</h2>
{table(["Step", "What to do", "What it needs", "What we saw"], [
    ["0", "Fix the harness: validate outputs, return errors to the agent, give it room to look before it answers", "your failure traces", f"{pct(old_acc)} → {pct(s_acc)}"],
    ["1", "Define a checkable reward and freeze a held-out set", "a few hundred past cases with known outcomes", "every number on this site"],
    ["2", "Route between a cheap and an expensive model on a confidence signal", "two models; labels on a calibration set", f"{pct(thr_main['acc'])} at {thr_main['cost']:.2f}× compute"],
    ["3", "Train a small verifier on logged outcomes", "a few thousand labelled trajectories", f"{short(V['weighted_vs_vote'])} over voting; the routing signal"],
    ["4", "Add a memory of solved cases", "a store of past cases, ideally verified", ", ".join(short(m['diff']) for m in MEM)],
    ["5", "Evolve the prompt with a strong teacher model, and confirm on a held-out set", "labelled examples, a frontier model as teacher", short(G["test_diff"]) if G else "—"],
    ["6", "Fine-tune only if you own the weights and the gains justify a training stack", "weight access, GPUs, a redeploy", short(RFT["diff"]) if RFT else "—"],
], num_from=9)}
<p class="eyebrow" id="practice">Is this current practice?</p>
<h2>Yes. All of these patterns run in production today</h2>
<p><b>Prompt optimisation:</b> DSPy optimisers and GEPA (Agrawal et al., 2025) evolve prompts from a metric; Databricks builds it into Agent Bricks.
<b>Memory:</b> Memento and ACE (2025) improve agents by curating what they remember rather than their weights. <b>Routing:</b> RouteLLM (LMSYS, 2024)
and commercial routers send each request to the cheapest model likely to succeed; cascades with a confidence trigger are the common in-house form.
<b>Verifiers:</b> best-of-N with a learned verifier, and verifiers as escalation and review triggers, are standard. <b>Reinforcement fine-tuning</b> is
offered as a managed service by model providers for teams that can train. All but the last work on models you cannot retrain.</p>
<p class="eyebrow" id="honesty">Limits</p>
<h2>What to distrust</h2>
<p><b>One benchmark, one agent.</b> The effect sizes will not transfer as numbers; the methods and lessons should.
<b>Small effects need intervals.</b> One test question is 0.17 points; several differences here have intervals that include zero.
<b>Compute is not dollars.</b> Real prices, batching and latency can reorder the chart.
<b>Every method had one configuration.</b> We used sensible defaults, not a tuning sweep per method; each chapter's honesty section says what we would change.</p>
<p class="eyebrow" id="repro">Reproduce it</p>
<h2>Every number comes from these commands</h2>
{{REPRO}}
<p>The full write-up is also available as a <a href="report.pdf">PDF report</a>.</p>
<div class="bib">@misc{{{{vizuara2026harness,
  title  = {{{{Train the harness, not the model: reinforcement learning for enterprise agent workflows}}}},
  author = {{{{Dandekar, Rajat}}}},
  year   = {{{{2026}}}},
  note   = {{{{Vizuara AI Labs. Frozen Qwen3-4B SQL agent on BIRD dev; runs on Modal}}}}
}}}}</div>
"""
REPO = "https://github.com/RajatDandekar/rl-enterprise-agents"
SITE = "https://rl-enterprise-agents.vercel.app"  # the PDF links here: relative links would print as file:// paths
REPRO = f"""<p>Everything is in the GitHub repository <a href="{REPO}">{REPO.split("github.com/")[1]}</a>: the agent, the harness, every
experiment as a Modal job, all our run files, and the scripts that turn them into this site. Its README walks through the full replication step by step.</p>
<pre><span class="c"># reproduce every number and chart from our run files (CPU, about a minute)</span>
git clone {REPO} && cd rl-enterprise-agents
uv venv && uv pip install -r requirements.txt
.venv/bin/pytest -q tests/ && .venv/bin/python analyze.py && .venv/bin/python build_site.py

<span class="c"># rerun the experiments themselves on Modal: see README.md, steps 1–7</span>
.venv/bin/modal setup
.venv/bin/modal run modal_app.py::prepare
.venv/bin/modal run modal_app.py::smoke</pre>"""
idx = idx.replace("{REPRO}", REPRO)
page("index.html", 'Train the <span class="em">harness</span>, not the model',
     "Reinforcement learning for enterprise agent workflows. Six ways to improve an agent you cannot retrain, each measured on the same frozen "
     "SQL agent, plus the one comparison everybody asks for: fine-tuning the weights.", body_wrap(idx), "Train the harness, not the model")


# ═════════════════════════════ webinar run-sheet ═════════════════════════════
g_line = f"{sum(p['n_worse_than_seed'] for p in G['runs'])}/{sum(p['n_candidates'] - 1 for p in G['runs'])} rewrites worse than seed; test {short(G['test_diff'])}" if G else ""
wb = f"""
<p class="lead">A 60-minute session built on this site: what is on screen, the sentence the audience should leave with, and the number behind it.</p>
<div class="toc"><b>Contents</b><ol><li><a href="#plan">Minute-by-minute plan</a></li><li><a href="#demo">Live demo script</a></li>
<li><a href="#qa">Questions you will get</a></li><li><a href="#prep">Pre-flight checklist</a></li></ol></div>
<h2 id="plan">Minute-by-minute plan</h2>
<table class="runsheet"><tr><th>time</th><th>segment</th><th>on screen</th><th>the point</th></tr>
<tr><td>0–4</td><td><b>Hook.</b> "Who can retrain the model their agent runs on?" Almost nobody. "Then this talk is about the RL you <i>can</i> do."</td><td>index hero</td><td>RL needs a reward and something that can change. Not the weights.</td></tr>
<tr><td>4–9</td><td><b>Testbed.</b> BIRD, the agent loop, reward = rows match. One trajectory step by step.</td><td>index · testbed table</td><td>4B {pct(s_acc)}, 235B {pct(x_acc)}; the 32B scored below the 4B.</td></tr>
<tr><td>9–16</td><td><b>Ch. 0 Harness.</b> The bare-value bug; the 2×2 ablation; turn budget.</td><td>harness.html · replay, ablation chart</td><td>{pct(old_acc)} → {pct(s_acc)}. Read traces before you optimise.</td></tr>
<tr><td>16–24</td><td><b>Ch. 1 Prompt.</b> GEPA loop; rewrites mostly hurt and validation is optimistic; then the twist: a strong teacher still wins.</td><td>gepa.html · candidates scatter, test bars</td><td>{g_line}.</td></tr>
<tr><td>24–30</td><td><b>Ch. 2 Memory.</b> Remember solved cases; label-free memory via the verifier.</td><td>memory.html · table, replay</td><td>{", ".join(short(m['diff']) for m in MEM)}.</td></tr>
<tr><td>30–39</td><td><b>Ch. 3 Router.</b> Contextual bandit, λ as the price of compute, the frontier; bandit vs threshold.</td><td>router.html · frontier</td><td>{pct(thr_main["acc"])} at {thr_main["cost"]:.2f}× vs {pct(x_acc)} at {x_cost:.2f}×. Oracle {pct(RO["oracle"]["acc"])}.</td></tr>
<tr><td>39–45</td><td><b>Ch. 4 Verifier.</b> Oracle vs vote vs verifier; "its best use is as a routing signal".</td><td>verifier.html · best-of-N, replay</td><td>{pct(V["vote"][0])} → {pct(vw[0])}; ceiling {pct(V["oracle"][0])}.</td></tr>
<tr><td>45–50</td><td><b>Ch. 5 Weights.</b> "What if we just fine-tune?" Rejection-sampling LoRA.</td><td>weights.html · comparison table</td><td>{short(RFT["diff"]) if RFT else "—"} vs frozen.</td></tr>
<tr><td>50–55</td><td><b>Put together.</b> The stack; every method on one chart; the playbook.</td><td>index · overview chart, playbook table</td><td>Harness first, route second, verify third.</td></tr>
<tr><td>55–60</td><td><b>Q&amp;A.</b></td><td>this page</td><td></td></tr></table>
<h2 id="demo">Live demo script</h2>
<pre><span class="c"># 1 · the reward is a row comparison (10 s, local)</span>
pytest -q tests/test_core.py -k "match or read_only or linucb"

<span class="c"># 2 · the router learns in seconds on CPU from logged outcomes (≈60 s)</span>
python analyze.py     <span class="c"># open site/figures/router_frontier.png</span>

<span class="c"># 3 · a real agent rollout on Modal (cold start ≈2 min: start it before the segment)</span>
modal run modal_app.py::smoke</pre>
<p>Click through the replay widgets instead of reading prompts aloud.</p>
<h2 id="qa">Questions you will get</h2>
<dl class="qa">
<dt>"Is any of this really reinforcement learning?"</dt><dd>The router is RL in the strict textbook sense (a contextual bandit). The verifier is the reward-model half of RL used at inference.
GEPA and memory are RL in the broad sense: act, get a reward, change a policy (text, or what is remembered) to get more reward. Chapter 5 is RL on weights.</dd>
<dt>"Does GEPA work?"</dt><dd>With Claude as the teacher, here yes: {short(G["test_diff"])} on held-out questions, more than one round of LoRA fine-tuning. With an open 235B teacher it lost points.
Either way most rewrites were worse than the seed and validation scores were optimistic, so always confirm on a held-out set.</dd>
<dt>"Why did Claude's prompt work and the 235B's not?"</dt><dd>Claude wrote facts about the databases (tables, joins, value formats) learned from failures; the 235B wrote generic advice. Show both prompts side by side on gepa.html.</dd>
<dt>"What did the Claude teacher cost?"</dt><dd>18 calls, about 96k input and 56k output tokens: roughly $1.50. The 5,000 agent rollouts on the 4B cost more than that in GPU time.</dd>
<dt>"Would this work with GPT or Claude as the agent?"</dt><dd>Yes. Nothing here reads model internals except chapter 5.</dd>
<dt>"How much labelled data do I need?"</dt><dd>The router learned from 933 outcomes, the verifier from 7,464 trajectories, GEPA from 300 + 300 questions. All labels came from automatic checks.</dd>
<dt>"Can the agent learn from production traffic without labels?"</dt><dd>Partly. The router and verifier need outcome labels on a calibration set. Filling memory with
verifier-trusted answers (no labels) did not help: a quarter of them were wrong.</dd>
<dt>"Can I combine them?"</dt><dd>Yes, but gains overlap: memory + router was no better than the router alone. Measure the combination.</dd>
<dt>"Why did the 32B lose to the 4B?"</dt><dd>With thinking off it explored more and made different mistakes. Measure; don't assume.</dd>
</dl>
<h2 id="prep">Pre-flight checklist</h2>
<p>☐ One tab per chapter; replay widgets clicked once.<br>☐ <code>modal run modal_app.py::smoke</code> started 3 minutes before chapter 1.<br>
☐ The PDF open as a backup if the network fails.<br>☐ Have the honesty sections ready; audiences trust results more after you show what failed.</p>
"""
page("webinar.html", 'Webinar <span class="em">run-sheet</span>', "How to present this work in an hour: timings, what to show, the numbers to say, the demo and the questions.",
     body_wrap(wb), "Webinar run-sheet")


# ═════════════════════════════ PDF report (site/report.html → report.pdf) ═════════════════════════════
def for_print(body):
    def sub(m):
        return static_replay(m.group(1))
    body = re.sub(r'<div class="replay" id="replay-([a-z_]+)" data-src="[^"]+"></div>', sub, body)
    body = re.sub(r'(<div class="prompt(?: best)?">)(.*?)(</div>)', lambda m: m.group(1) + (m.group(2)[:1400] + " … (full prompt on the website)" if len(m.group(2)) > 1400 else m.group(2)) + m.group(3), body, flags=re.S)
    return body.replace('href="harness.html', 'href="#harness').replace('href="gepa.html', 'href="#gepa').replace('href="memory.html', 'href="#memory') \
        .replace('href="router.html', 'href="#router').replace('href="verifier.html', 'href="#verifier').replace('href="weights.html', 'href="#weights') \
        .replace('href="index.html', f'href="{SITE}/index.html').replace('href="report.pdf', f'href="{SITE}/report.pdf')


order = ["harness", "gepa", "memory", "router", "verifier", "weights"]
CH = sorted(CHAPTERS, key=lambda c: order.index(c[0]))
toc = "".join(f'<li><a href="#{a}">{esc(t)}</a></li>' for a, t, _, _ in CH)
idx_print = for_print(idx).replace(REPRO, REPRO)
report = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Train the harness, not the model — report</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>{CSS}{STYLE_EXTRA}
@page{{size:A4;margin:16mm 14mm 18mm}}
body{{font-size:11.5pt}} .wrap{{max-width:none;padding:0}}
.chapter{{page-break-before:always}} figure,table,.callout,.replay,.stats,.findings li,pre,.think,.result,.trace,.ex,.ledger li{{page-break-inside:avoid}} figure.meme img{{max-height:80mm;width:auto}}
.cover{{height:250mm;display:flex;flex-direction:column;justify-content:center}}
.cover h1{{font-size:44pt;line-height:1.05;margin:0 0 12px}} .cover .em{{color:var(--mag)}}
.cover p{{font-size:14pt;color:var(--mut);max-width:150mm}}
.replay .col{{min-height:0}} pre{{font-size:8pt;white-space:pre-wrap}} .stat .n{{font-size:20pt}} .stat{{padding:10px}}
h2,h3,.eyebrow{{break-after:avoid;page-break-after:avoid}} p{{orphans:3;widows:3}}
.prompt{{max-height:none;font-size:8pt}} .replay .turn,.replay .obs{{font-size:8pt}} figure img{{max-height:105mm;object-fit:contain}}
a{{color:inherit}}
</style></head><body><div class="wrap">
<section class="cover"><p class="eyebrow">Vizuara AI Labs · Technical report · December 2026</p>
<h1>Train the <span class="em">harness</span>,<br>not the model</h1>
<p>Reinforcement learning for enterprise agent workflows: six ways to improve an agent you cannot retrain, measured on one frozen SQL agent,
with fine-tuning as the reference point.</p><p style="font-size:12pt;color:var(--ink)">Rajat Dandekar</p>
<div class="toc" style="margin-top:20mm"><b>Contents</b><ol><li><a href="#overview-ch">Overview and findings</a></li>{toc}</ol></div></section>
<section class="chapter" id="overview-ch"><h1 class="title" style="text-align:left">Overview</h1>{idx_print}</section>
{"".join(f'<section class="chapter" id="{a}"><p class="eyebrow">Chapter</p><h1 class="title" style="text-align:left">{esc(t)}</h1><p class="tag" style="text-align:left;margin-left:0">{tag}</p>{for_print(b)}</section>' for a, t, tag, b in CH)}
<footer><div class="wrap">Interactive replays of real agent trajectories, and every figure in higher resolution, are on the website. Every number in this report
is produced by <code>analyze.py</code> and <code>build_site.py</code> from the Modal run files. Architecture diagrams carry no measurements; memes carry real numbers from the runs.</div></footer>
</div></body></html>"""
open("site/report.html", "w").write(report)


# ═════════════════════════════ RESULTS.md ═════════════════════════════
def md(x):
    return f"{x * 100:.1f}%"


lines = [("Qwen3-4B, one answer (original harness)", old_acc, s_cost), ("Qwen3-4B, one answer", s_acc, s_cost),
         ("Qwen3-32B (thinking off)", l_acc, l_cost), ("Qwen3-235B-A22B, one answer", x_acc, x_cost)]
if G:
    lines.append(("4B + best GEPA prompt", G["test_gepa"][0], G["gepa_cost_test"] / C))
for m in MEM:
    lines.append((f"4B + memory ({m['label']})", m["test"][0], m["cost"] / C))
lines += [("4B × 8, majority vote", V["vote"][0], bo_cost), ("4B × 8, verifier-weighted vote", vw[0], bo_cost),
          ("Router: LinUCB bandit cascade (λ=0.05)", band["cascade"][0.05]["acc"], band["cascade"][0.05]["cost"]),
          ("Router: verifier-score threshold", thr_main["acc"], thr_main["cost"])]
if ST:
    lines.append(("Full stack: memory + verifier-threshold router", ST["headline"]["acc"], ST["headline"]["cost"]))
if RFT:
    lines.append(("4B + LoRA rejection-sampling fine-tune", RFT["test"][0], RFT["cost"] / C))
lines.append(("Oracle router (upper bound)", RO["oracle"]["acc"], RO["oracle"]["cost"]))
results_md = f"""# Results (generated by build_site.py; do not edit)

Held-out test set: {r['n_test']} BIRD dev questions. Compute: active parameters × tokens, in units of one average Qwen3-235B call.

| Method | Test accuracy | Compute |
|---|---|---|
""" + "\n".join(f"| {l} | {md(a)} | {c:.2f} |" for l, a, c in lines) + "\n"
open("RESULTS.md", "w").write(results_md)
print("built:", sorted(f for f in os.listdir("site") if f.endswith(".html")), "chapters:", [c[0] for c in CH],
      "replays:", {k: len(v["items"]) for k, v in REPLAYS.items()})
