# Chapter 0 · Harness. exec'd inside build_site.py
if H:
    N = r["n_test"]
    cnt = lambda a: round(a * N)
    trows = [[f"{n} turn{'s' if n > 1 else ''}", ci(x["acc"]), f"{x['tokens']:,.0f}", f"{x['turns']:.2f}", {1: "win"} if n == 6 else {}] for n, x in sorted(ht.items())]
    prow = [[x["label"], ci(x["acc"]), f"{x['tokens']:,.0f}", f"{x['turns']:.2f}", str(x["failures"].get("answer was not valid SQL", 0)),
             {1: "lose" if x["label"] == "neither" else ""}] for x in H["protocol"]]
    fo = hp["neither"]["failures"]
    old_t, new_t = run_of("harn_old"), run_of("small_seed_greedy")
    old_all = {t["qid"]: t for t in load("harn_old")}
    bare = [q for q in TEST if old_all[q]["final_sql"] and not re.search(r"\bselect\b|\bwith\b", old_all[q]["final_sql"], re.I)]
    bare_fixed = sum(small[q]["correct"] for q in bare)
    c_old, c_new = cnt(old_acc), cnt(s_acc)
    c_hint, c_val = cnt(hp["protocol sentence only"]["acc"][0]), cnt(hp["validation retry only"]["acc"][0])
    t1, t3, t6, t10 = (ht[k] for k in (1, 3, 6, 10))
    c1, c3, c6, c10 = (cnt(x["acc"][0]) for x in (t1, t3, t6, t10))
    hbody = f"""
<div class="stats">
{stat(pct(old_acc), "original harness: anything inside &lt;final&gt; is graded")}
{stat(pct(s_acc), "fixed harness: same frozen model, same prompt")}
{stat(f"{fo['answer was not valid SQL']}", f"of {N} final answers could not even run as SQL")}
{stat(short(H["old_vs_new"]), "paired difference on the same 599 questions")}
</div>
{parts_box(["What is a harness? The architecture, box by box", f"Question {RUN} under the original harness", "Counting the damage on all 599 questions",
            "How many turns should the agent get?", "More examples, side by side", "What this does not show"])}

{part(1, "What is a harness?", "arch")}
<p class="lead">A harness is all the code between the model and the world. The model only ever writes text. The harness decides what that text is
allowed to mean, runs it, shows the model what happened, and at the end decides whether the job was done.</p>
<p>In an enterprise workflow this is the part you fully own, even when the model is a closed API you will never retrain. So before we learn anything,
let us open the harness of our agent and look at every box.</p>
{concept("concepts/arch_harness.svg", "<b>One question, one loop.</b> Blue boxes are the frozen model and the database, grey boxes are plain harness code, amber is the reward. "
          "Nothing in this picture learns. Everything in it shapes what the learning methods in later chapters are rewarded for.")}
{qline("What does the model see when a question arrives?")}
<p>One user message, built once. It holds the name of the database, the full schema written as <code>CREATE TABLE</code> statements (for the bank
database that is 8 tables: <code>account</code>, <code>card</code>, <code>client</code>, <code>disp</code>, <code>district</code>, <code>loan</code>,
<code>order</code>, <code>trans</code>), the question, a one-line hint from the benchmark called the <i>evidence</i>, and the rules of the game: one action per
turn, at most 6 turns. The system prompt on top is {len(G["seed_prompt"]) if G else 238} characters long. Chapter 1 is about rewriting it.</p>
{qline("What can the model do on a turn?")}
<p>Exactly one of two things. It can <b>look</b>: write a query inside <code>&lt;sql&gt;…&lt;/sql&gt;</code> and see what it returns. Or it can
<b>commit</b>: write its answer inside <code>&lt;final&gt;…&lt;/final&gt;</code>, which ends the episode. If it writes neither, the harness replies with a
one-line reminder of the format and the turn is spent. If it writes both, the final wins.</p>
{qline("What does it get back after a look?")}
<p>The harness runs the query on SQLite in read-only mode, with a 30 second timeout, so the agent can neither change the data nor hang the loop. Then it
sends back a short preview: the row count, the column names and the first 10 rows, cut at 2,000 characters. The model never sees a full table. It sees
what an analyst sees in a query console.</p>
{qline("When does the episode end, and how is it graded?")}
<p>When the agent writes a final answer, or after 6 turns. If it never commits, the last query it ran is graded instead. Grading runs the agent's query
and the correct query from the benchmark, turns each result into a <b>set of rows</b>, and compares the sets. Equal sets give a reward of 1, anything
else gives 0. Row order and duplicate rows are ignored.</p>
{think("<p>Notice what the reward does <b>not</b> look at: the reasoning, the query text, the number of turns. Only the rows. A wrong query that happens to "
       "return the right rows earns a 1. We will meet exactly that case in chapter 1.</p>")}
{STARS}

{part(2, f"Question {RUN} under the original harness", "example")}
<p>Our first harness had one small difference from the picture above: its instructions said <i>put your final answer inside &lt;final&gt;</i>, and the grader
ran whatever was inside as SQL. Let us take an example:</p>
{example_box()}
<p>Two facts are needed. "Gold" is a value of <code>card.type</code>. "OWNER" is a value of <code>disp.type</code>, a different table: a disposition records
which client may use which account, as owner or as a second user. So the query has to connect cards to dispositions through <code>disp_id</code>. Here is
what the frozen 4B did, turn by turn, copied from the run file:</p>
{trace(old_t, "Frozen Qwen3-4B · original harness")}
<p>Turn 1 puts both values on the same column: <code>type = 'gold' AND type = 'OWNER'</code>. No card can be both, so it returns 0. Turn 2 drops the
OWNER part and gets 88. Turn 3 repeats turn 1. Then on turn 4 the agent finds a correct query: it filters cards by gold and keeps only those whose
<code>disp_id</code> belongs to an OWNER disposition. 88 rows, the right number. Turn 5 checks it again. And on turn 6 it writes
<code>&lt;final&gt;88&lt;/final&gt;</code>.</p>
<p>So, the grader runs <code>88</code> as a SQL statement. SQLite answers <code>near "88": syntax error</code>, and the reward is 0.</p>
{key("The agent found the right query on turn 4, and still scored 0!")}
{qline("Whose fault is it?")}
<p>The instruction said <i>answer</i>. To a model that has just watched a query return 88, the answer <i>is</i> 88. The harness meant <i>the query that
produces the answer</i>. The model did what it was told; the contract between model and harness was ambiguous. The fix has two switches, and we can turn
each on separately:</p>
<p>① <b>One sentence</b> added to the protocol: <i>"Put the SQL query itself inside &lt;final&gt;, never the value it returned."</i><br>
② <b>One check</b>: before grading, try to run the final. If it cannot run, do not grade it; send the error back and let the agent try again
(not on the last turn).</p>
<p>Now let us run question {RUN} again with both switches on:</p>
{trace(new_t, "Frozen Qwen3-4B · fixed harness")}
<p>Now the final is a real query. But it is the turn-1 query, with both values on one column, and it returns 0. Because the prompt has one extra sentence,
even greedy decoding takes a different path after turn 3, and this time the agent never finds the join.</p>
{think(f"<p>So the fix does not rescue question {RUN}. It changes <i>how</i> the agent fails: from a <b>format failure</b> (the wrong kind of answer) to a "
       "<b>meaning failure</b> (the wrong query). Format failures are the harness's job, and it is cheap to fix them. Meaning failures are what the five "
       f"learning methods in the next chapters go after. We will follow question {RUN} through every one of them.</p>")}
{STARS}

{part(3, "Counting the damage on all 599 questions", "count")}
<p>One question is a story. Let us count. Under the original harness the 599 test answers fall into four groups:</p>
{table(["original harness, 599 test questions", "count"], [["correct", str(fo["correct"]), {}], ["final could not run as SQL", str(fo["answer was not valid SQL"]), {1: "lose"}],
                                                          ["ran, wrong rows", str(fo["wrong result"]), {}], ["ran, no rows", str(fo["empty result"]), {}]])}
{calc([[f"{fo['correct']} / {N}", pct(old_acc)],
       [f"{fo['answer was not valid SQL']} / {N}", f"{fo['answer was not valid SQL'] / N * 100:.1f}% of answers never ran"],
       [f"finals with no SELECT or WITH at all (a bare value like 88)", f"{len(bare)}"],
       [f"of those {len(bare)}, right once the harness was fixed", f"{bare_fixed}"],
       [f"fixed harness: {c_new} / {N}", pct(s_acc)],
       [f"({c_new} − {c_old}) / {N} = {c_new - c_old} / {N}", f"+{(c_new - c_old) / N * 100:.1f} points"]])}
<p>More than half of all answers died before they were compared with anything. And {bare_fixed} of the {len(bare)} bare values belonged to questions the agent
could answer correctly once it was told to hand in the query.</p>
{result(f"<p>One sentence and one check took the same frozen model from <span class='key'>{pct(old_acc)}</span> to <span class='key'>{pct(s_acc)}</span>: "
        f"{c_new - c_old} more questions out of {N}, +{(c_new - c_old) / N * 100:.1f} points!</p>")}
{qline("Do we need both switches?")}
<p>Let us turn them on one at a time.</p>
{table(["harness", "test accuracy", "tokens / question", "turns used", "finals that could not run"], prow)}
{fig("figures/harness_ablation.png", "<b>Left: the two switches, alone and together. Right: the turn budget.</b> Held-out test, 599 questions, frozen 4B, seed prompt. "
     "Error bars are 95% bootstrap intervals.")}
{calc([[f"sentence only: {c_hint} / {N}", pct(hp["protocol sentence only"]["acc"][0])],
       [f"check only: {c_val} / {N}", pct(hp["validation retry only"]["acc"][0])],
       [f"tokens, check only vs sentence only: {hp['validation retry only']['tokens']:,.0f} / {hp['protocol sentence only']['tokens']:,.0f}",
        f"{hp['validation retry only']['tokens'] / hp['protocol sentence only']['tokens']:.2f}×"]])}
<p>Either switch alone recovers everything; together they do no better. Hence they fix the same failure from two sides. The sentence <b>prevents</b> the
mistake. The check <b>catches</b> it and lets the agent repair it, which is why it costs {(hp['validation retry only']['tokens'] / hp['protocol sentence only']['tokens'] - 1) * 100:.0f}% more tokens:
the agent first makes the mistake, reads the error, and spends an extra turn. In production you want both, because the check also catches the
mistakes no sentence anticipated.</p>
{analogy("Imagine a student who solves the problem correctly on rough paper, then writes only “88” in the box where the examiner expected the formula.")}
{meme("meme_88", "A robot hands in an exam with 88 circled and a SYNTAX ERROR stamp")}
{STARS}

{part(4, "How many turns should the agent get?", "turns")}
<p>Turns are how the agent looks at the data before it commits. So, first thing which comes to mind: why not let it answer in one shot? That is the
cheapest possible agent. Let us measure it, and three larger budgets:</p>
{table(["turn budget", "test accuracy", "tokens / question", "turns actually used"], trows)}
{calc([[f"1 turn: {c1} / {N}", pct(t1["acc"][0])], [f"6 turns: {c6} / {N}", pct(t6["acc"][0])],
       [f"1 → 6 turns: ({c6} − {c1}) / {N}", f"+{(c6 - c1) / N * 100:.1f} points"],
       [f"tokens, 6 turns vs 1: {t6['tokens']:,.0f} / {t1['tokens']:,.0f}", f"{t6['tokens'] / t1['tokens']:.2f}×"],
       [f"6 → 10 turns: ({c10} − {c6}) / {N}", f"+{(c10 - c6) / N * 100:.1f} points"]])}
<p>With one turn the agent must guess column names and values it has never seen: {t1["failures"].get("SQL error", 0)} of its answers do not run and
{t1["failures"].get("empty result", 0)} return no rows. With room to look, those mostly disappear.</p>
{key(f"Looking before answering is worth {(c6 - c1) / N * 100:.1f} points, for {t6['tokens'] / t1['tokens']:.1f}× the tokens!")}
<p>But the gain flattens fast. Under a 6-turn budget the agent uses {t6["turns"]:.2f} turns on average, under 10 turns {t10["turns"]:.2f}. It stops by itself
long before the limit, so a bigger budget changes almost nothing (+{c10 - c6} questions, well inside the noise). We keep 6 turns for every chapter.</p>
{analogy("A new analyst who opens the table before writing the report makes fewer mistakes than one who writes the report from memory; opening it ten times does not help further.")}
{STARS}

{part(5, "More examples, side by side", "replay")}
<p>Here are real test questions that the original harness lost and the fixed harness won. Step through them: in almost every case the agent ran a good query,
read the number, and handed in the number.</p>
{replay_div("harness")}

{part(6, "What this does not show", "honesty")}
<p><b>Nothing here is learned.</b> We include it because it sets the baseline every other chapter improves on, and because in our experience it is where most
enterprise agent failures actually live.<br>
<b>Every optimiser would have optimised the broken reward.</b> A prompt optimiser would have written prompts that dodge the bug; a verifier would have learned
that bare numbers are always wrong. Neither would have told us the harness was broken. Read failure traces before you optimise anything.<br>
<b>The fixed harness can still be gamed.</b> The reward checks rows, not reasoning. Chapter 1 shows a prompt that gets question {RUN} "right" with a query that
ignores half the question.</p>
{think(f"<p>So, now the contract is fixed and the agent is at {pct(s_acc)}. Question {RUN} is still wrong, and so are {N - c_new} others. The cheapest thing left "
       "to change is the instructions themselves. Can a teacher model read the agent's failures and write it a better prompt? That is chapter 1.</p>", "Next")}
"""
    chapter("harness.html", "harness", f'Why did the same agent score <span class="em">{pct(old_acc, 0)}</span>, then {pct(s_acc, 0)}?',
            "0 · Harness: Why did the same agent score 26%, then 60%?",
            "Chapter 0. Before any learning, the code around the model decides what the reward measures. One sentence and one check took the same frozen agent from "
            f"{pct(old_acc)} to {pct(s_acc)}.", hbody)
