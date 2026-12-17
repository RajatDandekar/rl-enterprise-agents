# Chapter 5 · Weights (rejection-sampling fine-tuning with LoRA). exec'd inside build_site.py
if RFT:
    N = r["n_test"]
    tr = RFT["train"]
    comp = [["4B, seed prompt (frozen)", ci(B["small_greedy"]), "—", f"{B['small_tokens_test']:,.0f}", "—", {}],
            ["4B + LoRA, rejection-sampling fine-tuned", ci(RFT["test"]), ci_pp(RFT["diff"]), f"{RFT['tokens']:,.0f}", f"{RFT['flips']['fixed']} / {RFT['flips']['broken']}",
             {2: "win" if RFT["diff"][1] > 0 else ""}]]
    if G:
        cl = next((p for p in G["runs"] if "Claude" in p["teacher"]), None)
        if cl:
            comp.append(["4B + Claude-evolved prompt (no weights)", ci(cl["test_gepa"]), ci_pp(cl["test_diff"]), f"{cl['gepa_tokens_test']:,.0f}",
                         f"{cl['flips']['fixed']} / {cl['flips']['broken']}", {}])
    if best_mem:
        comp.append([f"4B + memory, {best_mem['label']} (no weights)", ci(best_mem["test"]), ci_pp(best_mem["diff"]), f"{best_mem['tokens']:,.0f}",
                     f"{best_mem['flips']['fixed']} / {best_mem['flips']['broken']}", {}])
    pool_q = [q for q in Q if Q[q]["split"] == "pool"]
    any_right = sum(any(t["correct"] for t in n8[q]) or small[q]["correct"] for q in pool_q)
    # LoRA parameter count for Qwen3-4B: hidden 2560, 32 query heads and 8 KV heads of 128, MLP 9728, 36 layers, rank 32
    hid, qd, kvd, mlp, L, rk = 2560, 32 * 128, 8 * 128, 9728, 36, tr.get("rank", 32)
    mats = [("q_proj", hid, qd), ("k_proj", hid, kvd), ("v_proj", hid, kvd), ("o_proj", qd, hid), ("gate_proj", hid, mlp), ("up_proj", hid, mlp), ("down_proj", mlp, hid)]
    per_layer = sum(rk * (i + o) for _, i, o in mats)
    total = per_layer * L
    rft_t = run_of("small_rft")
    small_turns = np.mean([len(small[q]["turns"]) for q in TEST])
    nb = 194  # pool question 194: the running question's nearest neighbour (chapter 2)
    nb_right = sum(t["correct"] for t in n8[nb]) + int(small[nb]["correct"])
    fin_join = sum(1 for q in pool_q if Q[q]["db_id"] == Q[RUN]["db_id"] and any(t["correct"] and "card" in t["final_sql"] and "disp" in t["final_sql"] for t in n8[q]))
    wbody = f"""
<div class="stats">
{stat(pct(RFT["test"][0]), "4B + LoRA trained on its own rewarded attempts (test)")}
{stat(short(RFT["diff"]), "vs the frozen 4B, same harness and prompt")}
{stat(f"{total / 1e6:.1f}M", "new weights trained, 1.6% of the model")}
{stat(f"{tr.get('secs', 0) / 60:.0f} min", "training time on one H100")}
</div>
{parts_box(["The idea: train only on what the reward approved", "The data funnel, counted", "LoRA by hand: how many weights do we train?",
            f"Question {RUN} with the adapter", "The numbers on all 599 questions", "What this does not show"])}

{part(1, "Train only on what the reward approved", "idea")}
<p class="lead">Every chapter so far kept the model frozen. The obvious question from any audience: how does all of that compare with just training the model? This
chapter answers it with the simplest form of reinforcement learning on weights.</p>
<p>The idea fits in one sentence: sample the agent many times, keep only the attempts the reward approved, and fine-tune the model to imitate them. It is called
<b>rejection-sampling fine-tuning</b> or expert iteration (STaR and ReST are versions of it). It is policy improvement with a 0/1 reward and no value function, and it is
close to what managed "reinforcement fine-tuning" services do.</p>
{concept("concepts/arch_lora.svg", "<b>Rejection-sampling fine-tuning with LoRA.</b> Amber is the filter the reward applies, magenta the small adapter that learns, blue the frozen weights "
          "underneath. The adapter is added on top of every attention and MLP matrix of the 4B.")}
{STARS}

{part(2, "The data funnel, counted", "data")}
<p>We already have 8 samples per pool question from chapter 4, plus the greedy answer from chapter 0. So, no new rollouts are needed. Let us count what survives the filter:</p>
{calc([[f"pool questions × attempts: {len(pool_q)} × 9", f"{len(pool_q) * 9:,} attempts"],
       ["questions with at least one rewarded attempt", f"{any_right}"],
       [f"share of the pool we can learn from: {any_right} / {len(pool_q)}", pct(any_right / len(pool_q))],
       [f"questions with no rewarded attempt: {len(pool_q)} − {any_right}", f"{len(pool_q) - any_right}"],
       [f"keep at most {tr.get('per_question', 2)} distinct correct queries per question", f"{tr.get('n_examples', 0):,} conversations"]])}
<p>Two things are worth noticing. The {len(pool_q) - any_right} questions the agent never solved contribute nothing: rejection sampling can only sharpen what the agent
already does sometimes. And we cap each question at 2 examples, so the easy questions (solved 9 times out of 9) do not drown out the rest.</p>
<p>Each kept conversation is replayed exactly: system prompt, schema, question, every query, every result, the final. The loss counts only the tokens the agent
wrote. The schema and the results are context the model reads but is not trained to produce.</p>
{STARS}

{part(3, "LoRA by hand: how many weights do we train?", "lora")}
<p>Fine-tuning all 4 billion weights would need several GPUs and a new 8 GB checkpoint per update. LoRA (Hu et al., 2021) freezes every original matrix <code>W</code>
and learns a small correction next to it: two thin matrices <code>B</code> and <code>A</code> whose product has the same shape as <code>W</code>.</p>
<p style="text-align:center"><code>y = W·x + B·(A·x)</code>, where <code>A</code> is r × (input size) and <code>B</code> is (output size) × r, with rank r = {rk}.</p>
<p>Let us take an example: the query projection of one attention layer. It maps the hidden size {hid:,} to 32 heads × 128 = {qd:,}.</p>
{calc([[f"W: {qd:,} × {hid:,}", f"{qd * hid:,} frozen weights"], [f"A: {rk} × {hid:,}", f"{rk * hid:,}"], [f"B: {qd:,} × {rk}", f"{qd * rk:,}"],
       [f"new weights in this matrix: {rk} × ({hid:,} + {qd:,})", f"{rk * (hid + qd):,}"],
       [f"as a share of W: {rk * (hid + qd):,} / {qd * hid:,}", pct(rk * (hid + qd) / (qd * hid))]])}
<p>Now all seven matrices of one layer. Keys and values are smaller (8 heads × 128 = {kvd:,}); the MLP matrices are larger ({mlp:,}).</p>
{calc([[f"{n}: {rk} × ({i:,} + {o:,})", f"{rk * (i + o):,}"] for n, i, o in mats]
      + [["one layer", f"{per_layer:,}"], [f"all {L} layers: {L} × {per_layer:,}", f"{total:,}"], [f"share of the model: {total / 1e6:.1f}M / 4,022M", pct(total / 4.022e9)]])}
{key(f"We train {total / 1e6:.1f} million weights, {pct(total / 4.022e9)} of the model, and the other {100 - total / 4.022e9 * 100:.1f}% never move!")}
<p>Training: {tr.get('n_examples', 0)} conversations × {tr.get('epochs', 2)} epochs / 16 per step = {tr.get('n_examples', 0) * tr.get('epochs', 2) / 16:.1f} → {tr.get('steps', 0)} steps,
learning rate {tr.get('lr', 1e-4)}, {tr.get('secs', 0)} seconds ({tr.get('secs', 0) / 60:.1f} minutes) on one H100. vLLM serves the adapter on top of the unchanged base model,
so the harness does not change at all.</p>
{STARS}

{part(4, f"Question {RUN} with the adapter", "example")}
<p>Let us take our running question one last time.</p>
{trace(run_of("small_seed_greedy"), "Frozen 4B (chapter 0)")}
{trace(rft_t, "4B + LoRA adapter")}
<p>Turn 1 is the same impossible filter as before, and returns 0. But now the agent does what the 235B did in chapter 3: it looks at <code>card</code>, then at
<code>disp</code>, sees the shared <code>disp_id</code>, and joins. 88, correct, at the cost of {len(rft_t["turns"])} turns and {rft_t["prompt_tokens"] + rft_t["completion_tokens"]:,} tokens.</p>
{qline("Did it learn this question's answer?")}
<p>No. Its nearest pool neighbour, question {nb}, had {nb_right} rewarded attempts out of 9, so it is not in the training data at all. What the training data does
contain is {fin_join} bank-database pool questions with a rewarded query touching both <code>card</code> and <code>disp</code>. The adapter learned a <i>habit</i>
(look at both tables, then join on the shared key), from the agent's own successes.</p>
{think("<p>Compare with chapter 2. Memory handed the agent the answer pattern for this question and it finished in 2 turns. The adapter learned a general habit and "
       "needed 5. Memory knows more; the adapter generalises more cautiously.</p>")}
{STARS}

{part(5, "The numbers on all 599 questions", "numbers")}
{table(["same 4B base", "test accuracy", "vs frozen", "tokens / question", "fixed / broken"], comp)}
{calc([[f"adapter: {RFT['flips']['fixed']} fixed − {RFT['flips']['broken']} broken = {RFT['flips']['fixed'] - RFT['flips']['broken']}, / {N}", f"{(RFT['flips']['fixed'] - RFT['flips']['broken']) / N * 100:+.1f} points"],
       [f"questions it changed: {RFT['flips']['fixed']} + {RFT['flips']['broken']}", f"{RFT['flips']['fixed'] + RFT['flips']['broken']}"],
       [f"questions memory (expert) changed: {best_mem['flips']['fixed']} + {best_mem['flips']['broken']}", f"{best_mem['flips']['fixed'] + best_mem['flips']['broken']}"] if best_mem else ["", ""],
       [f"turns per question: frozen {small_turns:.2f}, adapter {RFT['turns']:.2f}", "about the same"]])}
<p>The adapter is the most conservative change on this site. It moved {RFT["flips"]["fixed"] + RFT["flips"]["broken"]} questions, mostly in the right direction. Training on its own
successes makes the agent more consistent at what it already does. It sees nothing it had not already produced, so we would not expect it to learn new facts about
the databases, and it did not jump past the training-free methods.</p>
{result(f"<p>One round of training on {total / 1e6:.0f} million weights: <span class='key'>{short(RFT['diff'])}</span>. One sentence in the harness, chapter 0: "
        f"<span class='key'>+{(s_acc - old_acc) * 100:.1f} points</span>. Both are real; one needed a GPU, a training stack and a redeploy!</p>")}
{meme("meme_weights", "Fine-tuning 66 million weights: +1.3 points. One sentence in the harness: +34.2 points")}
{analogy("Sending a new hire on a course built from their own best work makes them more consistent; it does not teach them the database.")}
{STARS}

{part(6, "What this does not show", "honesty")}
<p><b>One round, small data.</b> {tr.get('n_examples', 0):,} conversations, one iteration. Real reinforcement fine-tuning runs many rounds, or uses GRPO-style updates that also
learn from failures. This is a floor for weight training, not a ceiling.<br>
<b>It needs what the other methods do not.</b> Weight access, a training stack, and a redeploy for every update. With an API model you cannot do it at all, which is
why the other chapters exist.<br>
<b>It stacks.</b> Nothing stops you from routing, verifying and remembering on top of a fine-tuned model. We did not measure that combination.</p>
{think('<p>That completes the tour. Go back to the <a href="index.html#overview">overview</a> to see every method on one cost-and-accuracy chart, and how question '
       f'{RUN} fared under each.</p>', "Next")}
"""
    chapter("weights.html", "weights", 'What if we could train the <span class="em">weights</span> after all?',
            "5 · Weights: What if we could train the weights after all?",
            "Chapter 5. The reference point: fine-tune a LoRA adapter on the agent's own rewarded attempts, and compare with the training-free methods.", wbody)
