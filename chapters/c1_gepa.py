# Chapter 1 · Prompt (GEPA). exec'd inside build_site.py
if G:
    N = r["n_test"]
    runs = G["runs"]
    r1 = next(p for p in runs if p["run"] == "gepa2_s0")
    r2 = next(p for p in runs if p["run"] == "gepa2_s1")
    claude = next((p for p in runs if "Claude" in p["teacher"]), None)
    kept = sum(p["n_candidates"] - 1 for p in runs)
    worse = sum(p["n_worse_than_seed"] for p in runs)
    better = sum(sum(v > p["val_scores"][0] + 1e-9 for v in p["val_scores"][1:]) for p in runs)
    ties = kept - worse - better
    rows = []
    for k, pr in enumerate(runs):
        rows.append([f"run {k + 1}", pr["teacher"], f"{pr['n_candidates'] - 1}", f"{pr['n_worse_than_seed']}", str(pr["reflection_calls"]),
                     pct(pr["val_seed"]), pct(pr["val_best"]), ci(pr["test_gepa"]), ci_pp(pr["test_diff"]),
                     {8: "lose" if pr["test_diff"][2] < 0 else ("win" if pr["test_diff"][1] > 0 else "")}])
    seed_t, q235_t, qc_t = run_of("small_seed_greedy"), run_of(r1["test_tag"]), run_of(claude["test_tag"]) if claude else None
    # the record the teacher would read for question RUN (built exactly as rlaw/gepa_adapter.py builds it)
    steps = "\n".join(f"Turn {k} [{s['action']}]: {' '.join((s.get('sql') or s['assistant'][:400]).split())}\n  -> {' / '.join((s.get('observation') or '').splitlines()[:2])}"
                      for k, s in enumerate(seed_t["turns"], 1))
    record = (f"Inputs: database={Q[RUN]['db_id']}; question={Q[RUN]['question']}; evidence={Q[RUN]['evidence']}\n\nGenerated Outputs:\n{steps}\n\n"
              f"Feedback: Incorrect.\nAgent's final query (final): {' '.join(seed_t['final_sql'].split())}\nAgent's final result: {' / '.join(seed_t['final_preview'].splitlines()[:2])}\n"
              f"Gold query: {' '.join(Q[RUN]['gold_sql'].split())}\nGold result: 1 row(s). Columns: COUNT(T1.card_id) / {gold_str(RUN)}\n"
              "Explain to yourself which general habit would have produced the gold result, not a fact about this one question.")
    gold_only = int(re.search(r"\n(\d+)", qc_t["turns"][0]["observation"]).group(1))  # all gold cards, from the trace itself
    covered = re.findall(r"^- \*\*([a-z_0-9]+):\*\*", claude["best_prompt"], re.M) if claude else []
    all_db = sorted({Q[q]["db_id"] for q in Q})
    missing = [d for d in all_db if d not in covered]
    budget_val = len(claude["val_scores"]) * claude["n_val"] if claude else 0
    budget_mini = claude["total_metric_calls"] - budget_val if claude else 0
    cf = claude["flips"] if claude else {"fixed": 0, "broken": 0}
    gbody = f"""
<div class="stats">
{stat(pct(G["test_seed"][0]), "seed prompt, frozen 4B (test)")}
{stat(pct(claude["test_gepa"][0]) if claude else "—", "best prompt written by Claude as teacher (test)")}
{stat(pct(r1["test_gepa"][0]), "best prompt written by Qwen3-235B as teacher (test)")}
{stat(f"{worse}/{kept}", "kept prompts that scored below the seed on validation")}
</div>
{parts_box(["What GEPA is: one iteration, box by box", f"What the teacher reads, using question {RUN}", "The rollout bill, worked out by hand",
            "Three runs, two teachers: the numbers", f"Question {RUN} under three prompts", "What the better teacher wrote", "More examples, side by side",
            "What this does not show"])}

{part(1, "What GEPA is", "arch")}
<p class="lead">A prompt is the cheapest thing in an agent to change, and the reward tells us whether a change helped. GEPA (Agrawal et al., 2025) turns that into
a search: let a teacher model read the agent's failures, write a new prompt, test it, and keep it if it is better.</p>
<p>It is reinforcement learning in the broad sense: the agent acts, gets a reward, and the policy changes to earn more reward. Only here the policy is a
paragraph of text, and the update is written by another language model instead of computed by a gradient. DSPy and Databricks Agent Bricks ship versions of it,
so it is also the method an enterprise team is most likely to try first. Let us open one iteration.</p>
{concept("concepts/arch_gepa.svg", "<b>One GEPA iteration.</b> Magenta is what learns (the pool of prompts and the teacher's rewrite), blue is the frozen 4B running on questions, "
          "amber is the reward turned into text. Green numbers are the rollouts each step costs.")}
{qline("① Which prompt do we try to improve?")}
<p>GEPA keeps a pool of every prompt that has passed the gate so far. It does not always pick the one with the best average. It picks among the prompts that are
the best on <i>at least one</i> validation question (the Pareto front), so a prompt that is worse on average but uniquely good at, say, date questions still gets
improved. At the start the pool holds only our {len(G["seed_prompt"])}-character seed prompt.</p>
{qline("② and ③ What evidence does the teacher get?")}
<p>The chosen prompt runs on a <b>minibatch of 6 training questions</b>. For each, the adapter we wrote builds a record: the question, every turn the agent took with
the result it saw, and, if the answer was wrong, the agent's final query, the correct query, and the correct result. The reward is turned from a number into
text the teacher can reason about.</p>
{qline("④ What does the teacher do?")}
<p>It reads all 6 records and writes a complete new system prompt. That is the only call to the teacher model in the iteration. We tried two teachers:
Qwen3-235B (the same open model the router escalates to in chapter 3) and Claude Opus 5.5.</p>
{qline("⑤ and ⑥ How do we know the new prompt is better?")}
<p>The new prompt runs on <b>the same 6 questions</b>. If it gets more of them right than the old prompt did, it passes the gate. If not, it is thrown away
and the iteration ends.</p>
{qline("⑦ What happens to a prompt that passes?")}
<p>It is scored on all <b>300 validation questions</b> and added to the pool. At the end of the run, the prompt with the best validation score is the answer.
Validation and training questions both come from the pool; the 599 test questions are never used.</p>
{STARS}

{part(2, "What the teacher reads", "record")}
<p>Let us take an example. Question {RUN} is a test question, so GEPA never saw it. But if it had been in a minibatch with the seed prompt, this is exactly the
record the teacher would have read, built by the same code from the real run file:</p>
<pre style="white-space:pre-wrap;font-size:12px">{esc(record)}</pre>
<p>Look at the last line. We asked the teacher for a <i>general habit</i> rather than a fact about one question, because a prompt that memorises answers
to training questions helps nobody on new ones. Keep this instruction in mind; one of the two teachers ignored it, and that turned out to matter.</p>
{STARS}

{part(3, "The rollout bill, worked out by hand", "bill")}
<p>Every arrow in the picture that runs the 4B costs rollouts, and we gave each run a budget of about 5,000. So, where does the budget go? Let us count for the
Claude run, which made {claude["reflection_calls"]} teacher calls and kept {claude["n_candidates"] - 1} prompts:</p>
{calc([["seed prompt on validation: 1 × 300", "300"],
       [f"{claude['reflection_calls']} iterations × (6 old + 6 new) on minibatches", f"{claude['reflection_calls'] * 12}"],
       [f"{claude['n_candidates'] - 1} prompts passed the gate, each validated: {claude['n_candidates'] - 1} × 300", f"{(claude['n_candidates'] - 1) * 300:,}"],
       ["total", f"{claude['total_metric_calls']:,}"],
       [f"share spent on validation: {budget_val:,} / {claude['total_metric_calls']:,}", pct(budget_val / claude["total_metric_calls"])]])}
<p>The {claude['reflection_calls'] * 12} minibatch rollouts are the only ones where the teacher learns anything. The rest only <i>grade</i> prompts that already
passed the gate.</p>
{key(f"{pct(budget_val / claude['total_metric_calls'])} of the budget went to grading, and {pct(budget_mini / claude['total_metric_calls'])} to learning!")}
{qline("Why does the gate let so many prompts through?")}
<p>Because 6 questions is a tiny exam. Let us see what one question is worth on each set:</p>
{calc([["one question on the 6-question gate: 1 / 6", "16.7 points"], ["one question on validation: 1 / 300", "0.33 points"],
       [f"one question on test: 1 / {N}", f"{100 / N:.2f} points"]])}
<p>On the gate, a single lucky flip is a 16.7-point "improvement". A prompt that is no better at all passes whenever chance breaks its way, and then costs
300 rollouts to find out. Across all three runs:</p>
{key(f"{kept} prompts passed the 6-question gate. On 300 questions, {better} of them beat the seed, {ties} tied, and {worse} were worse!")}
{meme("meme_gate", "45 prompts passed a 6-question gate; 5 beat the seed on 300 questions")}
{analogy("It is like hiring on the strength of a six-question quiz: many candidates ace it by luck, and you then pay for a full month of probation to find out.")}
{STARS}

{part(4, "Three runs, two teachers: the numbers", "numbers")}
{table(["", "teacher", "kept", "worse than seed", "teacher calls", "val: seed", "val: best", "test: best prompt", "test vs seed"], rows)}
{fig("figures/gepa_candidates.png", "<b>Every prompt GEPA kept, against the seed prompt on the same validation questions.</b> Points below the dashed line are worse than the "
     f"{len(G['seed_prompt'])}-character prompt we started from.")}
{qline("Why is the best validation score not the real score?")}
<p>Run 1's winner scored {pct(r1["val_best"])} on validation against the seed's {pct(r1["val_seed"])}. On test it lost {abs(r1["test_diff"][0]) * 100:.1f} points. Nothing went
wrong; this is what picking a maximum does. If you score 15 prompts that are all about as good as the seed, the luckiest of them will look better than the
seed on validation by construction. The test set is where that luck runs out.</p>
{calc([[f"run 1, validation: {pct(r1['val_best'])} − {pct(r1['val_seed'])}", f"{(r1['val_best'] - r1['val_seed']) * 100:+.1f} points"],
       [f"run 1, test: {r1['flips']['fixed']} fixed − {r1['flips']['broken']} broken = {r1['flips']['fixed'] - r1['flips']['broken']}, / {N}", f"{(r1['flips']['fixed'] - r1['flips']['broken']) / N * 100:+.1f} points"],
       [f"run 2: no kept prompt beat the seed on validation", "kept the seed"],
       [f"Claude, validation: {pct(claude['val_best'])} − {pct(claude['val_seed'])}", f"{(claude['val_best'] - claude['val_seed']) * 100:+.1f} points"],
       [f"Claude, test: {cf['fixed']} fixed − {cf['broken']} broken = {cf['fixed'] - cf['broken']}, / {N}", f"{(cf['fixed'] - cf['broken']) / N * 100:+.1f} points"]])}
{result(f"<p>Same loop, same budget, same questions. With the open 235B as teacher the best prompt lost <span class='key'>{abs(r1['test_diff'][0]) * 100:.1f} points</span> on test. "
        f"With Claude as teacher it gained <span class='key'>{claude['test_diff'][0] * 100:.1f} points</span> ({ci_pp(claude['test_diff'])}), the largest single change to the "
        "frozen 4B on this site!</p>")}
{fig("figures/gepa_test.png", "<b>Held-out test accuracy, 95% bootstrap intervals.</b> Same frozen 4B weights in every 4B bar; only the system prompt differs.")}
<p>The interval for Claude's prompt only just reaches below zero, so treat the gain as likely, not certain. The Claude teacher cost about $1.50 in API calls
({claude["reflection_in"] / 1000:.0f}k tokens in, {claude["reflection_out"] / 1000:.0f}k out). The longer prompt is paid on every question instead: the 4B now reads
{claude["gepa_tokens_test"]:,.0f} tokens per question against {B["small_tokens_test"]:,.0f} with the seed, {claude["gepa_tokens_test"] / B["small_tokens_test"]:.1f}× as many.</p>
{STARS}

{part(5, f"Question {RUN} under three prompts", "example")}
<p>Now let us go back to our running question and run it with each run's best prompt.</p>
{trace(seed_t, "Seed prompt (written by us)")}
{trace(q235_t, "Best prompt from the Qwen3-235B teacher")}
{trace(qc_t, "Best prompt from the Claude teacher")}
<p>The 235B's prompt makes the agent repeat the same impossible filter for six turns, reading {q235_t["prompt_tokens"]:,} prompt tokens along the way. Claude's prompt gets a
reward of 1 in two turns. But look at the query: <code>SELECT COUNT(*) FROM card WHERE type = 'gold'</code>. It never looks at dispositions at all. It
counts every gold card, owner or not.</p>
{qline("So why does it score 1?")}
{calc([["gold cards with an OWNER disposition (the correct query)", gold_str(RUN)], ["all gold cards (the Claude-prompt query, turn 1)", f"{gold_only}"],
       [f"gold cards whose holder is not an OWNER: {gold_only} − {gold_str(RUN)}", "0"]])}
<p>In this bank every gold card happens to belong to an account owner, so the OWNER filter removes nothing. The reward compares rows, the rows are equal,
and a query that ignores half the question earns full marks.</p>
{think(f"<p>This is the first assumption from the overview, caught in the act: the reward checks the rows, not the reasoning. Claude's prompt has no section about "
       f"the bank database ({', '.join(missing)} are the {len(missing)} databases it never mentions), so this is not knowledge. One plausible reason it skipped the join "
       f"is its own rule 5: <i>join only the tables you need</i>. On this question that rule was lucky. Some of the {cf['fixed']} questions it fixed may be lucky in the same way; "
       "a stricter reward (comparing query structure, or testing on a second copy of the data with different values) would tell.</p>")}
{STARS}

{part(6, "What the better teacher wrote", "prompts")}
<p>Both winning prompts are long numbered lists. The 235B's is {len(r1["best_prompt"]):,} characters, Claude's {len(claude["best_prompt"]):,}. But they contain different
kinds of sentences. The 235B wrote general advice: <i>understand the question fully, use correct join logic, prefer simplicity and precision</i>. It names no
database. Claude ignored our "general habit" instruction for part of its prompt and added a section it titled <b>Known database facts</b>: for
{len(covered)} of the 11 databases, which table holds which column, how tables join, and how values are stored.</p>
{meme("meme_teachers", "Two blackboards: generic advice from the 235B teacher, database facts from Claude")}
{analogy("One mentor tells the new hire to “be careful with joins”; the other hands them a sheet saying which key joins which table.")}
<p>That is the same kind of thing the memory in <a href="memory.html">chapter 2</a> provides, written once by a teacher instead of retrieved per question. Here are
the prompts in full:</p>
<div class="grid2"><div><p class="eyebrow">Seed prompt (written by us)</p><div class="prompt seed">{esc(G["seed_prompt"])}</div>
<p class="eyebrow">Best prompt, Qwen3-235B teacher (run 1)</p><div class="prompt">{esc(r1["best_prompt"])}</div></div>
<div><p class="eyebrow">Best prompt, Claude teacher (run 3)</p><div class="prompt best">{esc(claude["best_prompt"])}</div></div></div>
{STARS}

{part(7, "More examples, side by side", "replay")}
<p>A prompt change moves questions in both directions. Here are test questions Claude's prompt fixed, then ones it broke.</p>
{replay_div("gepa")}
{replay_div("gepa_broken")}

{part(8, "What this does not show", "honesty")}
<p><b>One run per teacher.</b> Claude's gain comes from a single 5,000-rollout run, and the two 235B runs disagree with each other. A second Claude seed would tell
us how much of the gain is the teacher and how much is luck.<br>
<b>Some fixes may be lucky.</b> Question {RUN} shows that a right answer can come from a wrong query. We did not check how many of the {cf["fixed"]} fixes are like it.<br>
<b>Our agent was already well instructed.</b> After the harness fix the 4B's failures are about meaning (which column, which join), not format, so there is less for a
prompt to fix than in GEPA's published tasks.<br>
<b>Settings matter.</b> A larger gate minibatch, a smaller validation set, or a cap on prompt length would each change the result. We used the library defaults
except a 6-question minibatch and a 300-question validation set.<br>
<b>Noise is real.</b> vLLM's greedy decoding is not bit-identical across batches: the same seed prompt on the same 300 validation questions scored {pct(r1["val_seed"])}
in run 1 and {pct(claude["val_seed"])} in run 3 ({abs(claude["val_seed"] - r1["val_seed"]) * 300:.0f} questions apart). Run 2 used a different random split.<br>
<b>We wasted a first run.</b> Our adapter was missing an attribute GEPA expects; every proposal failed silently and 1,350 rollouts re-scored the seed prompt. We
discarded it. Check that new candidates appear in the first few iterations.</p>
{think(f"<p>So, a teacher can write knowledge into a prompt, once, for everyone. But the knowledge was distilled from 300 training questions and compressed into "
       f"{len(claude['best_prompt']):,} characters. What if, instead, the agent simply looked up the past questions most like the one in front of it? That is chapter 2.</p>", "Next")}
"""
    chapter("gepa.html", "gepa", 'Can a teacher model write a better <span class="em">prompt</span> for our agent?',
            "1 · Prompt: Can a teacher model write a better prompt for our agent?",
            "Chapter 1. GEPA rewrites the agent's system prompt from its own failure traces. Three runs, two teacher models, 15,000 rollouts: "
            "most rewrites hurt, and the teacher decided whether the best one survived the test set.", gbody)
