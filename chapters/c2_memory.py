# Chapter 2 · Memory. exec'd inside build_site.py
if MEM:
    from sklearn.feature_extraction.text import TfidfVectorizer
    N = r["n_test"]
    mrows = [["no memory (seed prompt)", ci(B["small_greedy"]), "—", f"{B['small_tokens_test']:,.0f}", "—", {}]]
    for m in MEM:
        mrows.append([m["label"], ci(m["test"]), ci_pp(m["diff"]), f"{m['tokens']:,.0f}", f"{m['flips']['fixed']} / {m['flips']['broken']}",
                      {2: "win" if m["diff"][1] > 0 else ""}])
    vm = r.get("memory_verifier_meta", {})
    # retrieval for the running question, recomputed exactly as make_memory.py does it
    txt = lambda q: Q[q]["question"] + " " + Q[q]["evidence"]
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1).fit([txt(q) for q in Q])
    db = Q[RUN]["db_id"]
    pool_db = [q for q in Q if Q[q]["split"] == "pool" and Q[q]["db_id"] == db]
    a = vec.transform([txt(RUN)])
    sims = (vec.transform([txt(c) for c in pool_db]) @ a.T).toarray().ravel()
    top = [(pool_db[i], float(sims[i])) for i in np.argsort(-sims)[:3]]
    n1 = top[0][0]
    qa, nb = a.toarray().ravel(), vec.transform([txt(n1)]).toarray().ravel()
    fn = vec.get_feature_names_out()
    shared = sorted([(fn[i], qa[i], nb[i], qa[i] * nb[i], vec.idf_[i]) for i in np.where((qa > 0) & (nb > 0))[0]], key=lambda x: -x[3])
    big, small_terms = shared[:8], shared[8:]
    term_rows = [[f"“{t}”", f"{idf:.2f}", f"{x:.3f}", f"{y:.3f}", f"{x:.3f} × {y:.3f} = {p:.4f}"] for t, x, y, p, idf in big]
    term_rows.append([f"{len(small_terms)} common words ({', '.join(t for t, *_ in small_terms[:6])})", "≈ 1.2–2.5", "", "", f"{sum(p for *_, p, _ in small_terms):.4f}"])
    term_rows.append(["<b>cosine similarity = sum of the column</b>", "", "", "", f"<b>{sum(p for *_, p, _ in shared):.3f}</b>"])
    the_idf = vec.idf_[list(fn).index("the")]
    hl_idf = vec.idf_[list(fn).index("high level")]
    ctx_gold = json.load(open("results/contexts/memory_gold.json"))[str(RUN)]
    seed_t = run_of("small_seed_greedy")
    mg_t, mo_t, mv_t = run_of("small_mem_gold"), run_of("small_mem_own"), run_of("small_mem_verifier")
    own_pool = sum(small[q]["correct"] for q in small if Q[q]["split"] == "pool")
    n_pool = r["n_pool"]
    mm = {m["label"]: m for m in MEM}
    gold_m, own_m, ver_m = mm.get("expert-written examples"), mm.get("own past successes"), mm.get("verifier-approved answers")
    n_right = round(vm["n_trusted"] * vm["precision"]) if vm else 0
    mbody = f"""
<div class="stats">
{stat(pct(s_acc), "no memory (test)")}
{"".join(stat(pct(m["test"][0]), f"memory: {m['label']}") for m in MEM)}
</div>
{parts_box(["The architecture: a notebook in front of a frozen model", f"Finding the neighbours of question {RUN}, by hand", f"Question {RUN} with memory",
            "The numbers on all 599 questions", "Memory without labels", "More examples, side by side", "What this does not show"])}

{part(1, "A notebook in front of a frozen model", "arch")}
<p class="lead">People get better at a job partly by remembering what worked last time. An agent can do the same without any training: keep solved cases,
find the ones most like the new question, and show them as worked examples.</p>
<p>Systems such as Memento and ACE (2025) frame this as reinforcement learning over a memory instead of over weights. The reward decides what gets written into
memory; retrieval decides what the agent reads. The model's weights never change. Its notebook does. Here is ours, box by box.</p>
{concept("concepts/arch_memory.svg", "<b>Memory, built once, read before every question.</b> Grey is plain code, amber is the decision about what to keep (driven by the reward), "
          "magenta is the memory that learns, blue the frozen 4B.")}
{qline("What goes into the memory?")}
<p>Only the {n_pool} pool questions. Never a test question. For each kept pool question we store its text (question plus evidence) and a query that answers it.
We compare three rules for deciding what to keep:</p>
<p><span class="lbl">own</span> the 4B's own final query, kept only if the reward said it was right. {own_pool} of the {n_pool} pool questions qualify. This is the
honest RL version: the only label is the reward we already compute.<br>
<span class="lbl">verifier</span> the 4B's own final query, kept if the verifier from <a href="verifier.html">chapter 4</a> trusts it (score ≥ {vm.get("tau", 0.5)}). No labels at all,
which is what production usually looks like.<br>
<span class="lbl">expert</span> the correct query written by the benchmark's authors, for all {n_pool} questions. This is the upper reference: a memory with no
mistakes in it.</p>
{qline("How do we find similar questions?")}
<p>With TF-IDF, which needs no model at all. Every question becomes a long vector with one number per word and per pair of words. A word gets a high number
when it appears in this question (TF, term frequency) <i>and</i> is rare across all questions (IDF, inverse document frequency). Two questions are similar
when they share rare words. We search only questions from the same database and keep the top 3.</p>
{qline("What does the agent see?")}
<p>The 3 retrieved cases, written as worked examples, are placed in front of the usual user message. Everything else, the harness, the system prompt, the
turn budget, stays exactly as in chapter 0.</p>
{STARS}

{part(2, f"Finding the neighbours of question {RUN}, by hand", "tfidf")}
<p>Let us take our question and find its nearest neighbour among the {len(pool_db)} pool questions on the bank database.</p>
<div class="ex"><b>Question {RUN}:</b> {esc(txt(RUN))}<br><b>Pool question {n1}:</b> {esc(txt(n1))}</div>
<p>First, the IDF part. "the" appears in most questions, so its weight is low: idf = {the_idf:.2f}. "high level" appears in very few, so idf = {hl_idf:.2f}.
That is the whole trick: rare words count, common words hardly do. Both vectors are scaled to length 1, so the cosine similarity is simply the sum, over shared
words, of the two weights multiplied:</p>
{calc(term_rows, head=("shared term", "idf", f"weight in Q{RUN}", f"weight in Q{n1}", "product"))}
<p>"High level", "credit", "gold" and "owner" carry most of the similarity. The three nearest pool questions are:</p>
{calc([[f"question {q}: {esc(Q[q]['question'][:95])}", f"cosine {s:.3f}"] for q, s in top], head=("neighbour", "similarity"))}
<p>Now look at what neighbour 1 carries with it: its evidence says <code>card.type = 'gold'</code> and <code>disp.type = 'OWNER'</code>, exactly the two facts our
question needs, and its correct query joins <code>disp</code> to <code>card</code> on <code>disp_id</code>, exactly the join the 4B kept missing.</p>
{key(f"Simple word counting found, among {len(pool_db)} questions, the one that contains the missing join!")}
{STARS}

{part(3, f"Question {RUN} with memory", "example")}
<p>This is the block the agent reads before the question (expert memory):</p>
<pre style="white-space:pre-wrap;font-size:12px">{esc(ctx_gold)}</pre>
{trace(seed_t, "No memory (chapter 0)")}
{trace(mg_t, "Memory: expert-written examples")}
{trace(mo_t, "Memory: own past successes")}
{trace(mv_t, "Memory: verifier-approved answers")}
<p>All three memories turn the question around. The own and verifier memories do not even contain question {n1} (the 4B got it wrong, so it never entered
them), but each still holds at least one query joining <code>card</code> to <code>disp</code> on <code>disp_id</code>, and that is enough.</p>
{calc([[f"no memory: {seed_t['prompt_tokens']:,} + {seed_t['completion_tokens']} tokens, {len(seed_t['turns'])} turns", "reward 0"],
       [f"expert memory: {mg_t['prompt_tokens']:,} + {mg_t['completion_tokens']} tokens, {len(mg_t['turns'])} turns", "reward 1"],
       [f"tokens saved on this question: 1 − {mg_t['prompt_tokens'] + mg_t['completion_tokens']:,} / {seed_t['prompt_tokens'] + seed_t['completion_tokens']:,}",
        pct(1 - (mg_t['prompt_tokens'] + mg_t['completion_tokens']) / (seed_t['prompt_tokens'] + seed_t['completion_tokens']), 0)]])}
{key(f"Three worked examples turned a wrong answer in {len(seed_t['turns'])} turns into a right one in {len(mg_t['turns'])}!")}
{analogy("A new analyst who finds last month's report on the same table in the shared drive copies the join instead of guessing it.")}
{STARS}

{part(4, "The numbers on all 599 questions", "numbers")}
<p>One question is a story. Let us count.</p>
{table(["memory", "test accuracy", "vs no memory", "tokens / question", "fixed / broken"], mrows)}
{calc([[f"{m['label']}: {m['flips']['fixed']} fixed − {m['flips']['broken']} broken = {m['flips']['fixed'] - m['flips']['broken']}, / {N}",
        f"{(m['flips']['fixed'] - m['flips']['broken']) / N * 100:+.1f} points"] for m in MEM]
      + [[f"extra tokens, expert memory: {gold_m['tokens']:,.0f} / {B['small_tokens_test']:,.0f}", f"+{(gold_m['tokens'] / B['small_tokens_test'] - 1) * 100:.0f}%"]] if gold_m else [])}
<p>Look at the fixed and broken columns. Memory is not a gentle nudge. The expert memory changes the outcome of {gold_m['flips']['fixed'] + gold_m['flips']['broken']} questions to gain
{gold_m['flips']['fixed'] - gold_m['flips']['broken']}. Examples help when the neighbour really needs the same query, and can mislead when it only shares words with
the new question: the agent then copies a query of the wrong shape.</p>
{result(f"<p>Expert-written memory: <span class='key'>{ci_pp(gold_m['diff'])}</span>. The agent's own successes: <span class='key'>{ci_pp(own_m['diff'])}</span>. "
        "All three intervals include zero: memory helps a little, and how good the notes are decides how much.</p>")}
{STARS}

{part(5, "Memory without labels", "labelfree")}
<p>In production we rarely know which past answers were right. So, can the agent fill its notebook using only the verifier's opinion?</p>
<p>The verifier from chapter 4 scored all {vm["n_pool"]} pool answers. We kept every answer it trusted (score ≥ {vm["tau"]}).</p>
{calc([["answers the verifier trusted", f"{vm['n_trusted']}"], [f"of those, actually correct: {vm['n_trusted']} × {vm['precision']:.3f}", f"{n_right}"],
       [f"actually wrong: {vm['n_trusted']} − {n_right}", f"{vm['n_trusted'] - n_right}"],
       [f"wrong notes per note: {vm['n_trusted'] - n_right} / {vm['n_trusted']}", pct((vm['n_trusted'] - n_right) / vm['n_trusted'], 0)],
       [f"test: {ver_m['flips']['fixed']} fixed − {ver_m['flips']['broken']} broken", f"{(ver_m['flips']['fixed'] - ver_m['flips']['broken']) / N * 100:+.1f} points"]] if ver_m else [])}
{key(f"One note in four was wrong, and the memory taught mistakes as often as fixes!")}
{meme("meme_notes", "A notebook of notes to self, 393 right and 137 wrong")}
{analogy("A notebook of “things that worked” is only as good as whoever decided what worked; if a quarter of the entries are wrong, the new hire copies the wrong ones too.")}
<p>Question {RUN} was lucky: the verifier-approved memory still got it right. On average it did not help. Memory without labels needs a better judge than ours.</p>
{STARS}

{part(6, "More examples, side by side", "replay")}
<p>Test questions the agent got wrong without memory and right with the expert memory. The note on the right shows the three examples it was shown.</p>
{replay_div("memory")}

{part(7, "What this does not show", "honesty")}
<p><b>Our retrieval is the simplest possible.</b> Word overlap within the same database. Embedding retrieval, retrieving by SQL pattern, or writing lessons instead of
raw examples (as ACE does) may do better.<br>
<b>The memory is frozen at the pool.</b> A production memory grows with every answered question. Our test questions never write to it, so this understates a live
system and overstates nothing.<br>
<b>Gains do not add up with routing.</b> See the <a href="router.html#stack">full stack</a>: the questions memory fixes are mostly ones the 235B also fixes.</p>
{think(f"<p>So far every method tried to make the 4B itself better. But we also have a 235B model that gets {pct(x_acc)} on its own. What if, instead of improving the "
       "4B, we learned <i>when to ask the bigger model</i>? That is chapter 3.</p>", "Next")}
"""
    chapter("memory.html", "memory", 'Can an agent learn from <span class="em">experience</span> without training?',
            "2 · Memory: Can an agent learn from experience without training?",
            "Chapter 2. An experience memory: before each question, show the frozen agent its most similar past cases. "
            "Three ways of deciding what to remember, including one that needs no labels.", mbody)
