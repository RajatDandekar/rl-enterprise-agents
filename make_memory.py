"""Experience memory: retrieve the agent's own past successes as in-context examples.

For every question, find the k most similar POOL questions on the same database
(TF-IDF over question + evidence) and show them with a query that worked.
  own  : the 4B's own final query from its greedy pool run, kept only if it was correct
         (the reward decides what is remembered; no human labels beyond the reward)
  gold : the expert-written query (labelled few-shot, an upper reference)
  verifier : the 4B's own final query, kept if the cross-fitted verifier trusts it (score >= TAU); no labels at all.
             Needs results/runs/verifier/Qwen3-1.7B_f{0,1}.jsonl (chapter 4), so run it after train_verifier.
A pool question never retrieves itself. Test questions are never retrieved.
"""
import json
import os
from collections import defaultdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

K = 3
Q = {q["qid"]: q for q in json.load(open("results/questions.json"))}
own = {t["qid"]: t for t in map(json.loads, open("results/runs/small_seed_greedy.jsonl"))}
pool = [q for q in Q if Q[q]["split"] == "pool"]
txt = lambda q: Q[q]["question"] + " " + Q[q]["evidence"]
vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1).fit([txt(q) for q in Q])
by_db = defaultdict(list)
for q in pool:
    by_db[Q[q]["db_id"]].append(q)


def neighbours(q, candidates):
    cands = [c for c in candidates if c != q]
    if not cands:
        return []
    sims = (vec.transform([txt(c) for c in cands]) @ vec.transform([txt(q)]).T).toarray().ravel()
    return [cands[i] for i in np.argsort(-sims)[:K]]


def block(q, kind):
    db = Q[q]["db_id"]
    if kind == "verifier":
        cands = [c for c in by_db[db] if trusted.get(c)]
        ex = [(c, own[c]["final_sql"]) for c in neighbours(q, cands)]
        head = ("Notes from your own past work on this database: similar questions you answered before, "
                "with the final query you used. Reuse what helps; the new question may differ.")
    elif kind == "own":
        cands = [c for c in by_db[db] if own[c]["correct"]]
        ex = [(c, own[c]["final_sql"]) for c in neighbours(q, cands)]
        head = ("Notes from your own past work on this database: similar questions you answered correctly before, "
                "with the final query that worked. Reuse what helps; the new question may differ.")
    else:
        ex = [(c, Q[c]["gold_sql"]) for c in neighbours(q, by_db[db])]
        head = "Worked examples on this database: similar questions with a correct query. Reuse what helps; the new question may differ."
    lines = [head]
    for i, (c, sql) in enumerate(ex, 1):
        lines.append(f"{i}. Question: {Q[c]['question']}\n   Evidence: {Q[c]['evidence'] or '(none)'}\n   Query: {' '.join(sql.split())}")
    return "\n".join(lines)


TAU = 0.5
VFILES = [f"results/runs/verifier/Qwen3-1.7B_f{f}.jsonl" for f in (0, 1)]
trusted = {}
if all(os.path.exists(f) for f in VFILES):
    for f in VFILES:  # cross-fitted pool scores: each from a verifier that never trained on that question
        for row in map(json.loads, open(f)):
            if row["tag"] == "small_seed_greedy" and Q[row["qid"]]["split"] == "pool":
                trusted[row["qid"]] = row["p"] >= TAU
    kept = [q for q in pool if trusted.get(q)]
    right = sum(own[q]["correct"] for q in kept)
    meta = {"tau": TAU, "n_trusted": len(kept), "n_pool": len(pool), "precision": right / len(kept),
            "recall": right / sum(own[q]["correct"] for q in pool)}
    json.dump(meta, open("results/runs/memory_verifier_meta.json", "w"))
    print("verifier memory:", meta)

for kind in ("own", "gold") + (("verifier",) if trusted else ()):
    ctx = {str(q): block(q, kind) for q in Q}
    json.dump(ctx, open(f"results/contexts/memory_{kind}.json", "w"))
    print(kind, len(ctx), "example:\n", ctx[str(sorted(q for q in Q if Q[q]["split"] == "test")[0])][:700], "\n")
