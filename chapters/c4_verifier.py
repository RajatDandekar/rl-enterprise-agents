# Chapter 4 · Verifier. exec'd inside build_site.py
N = r["n_test"]
cntv = lambda a: round(a * N)
vrows = [["one sample (temperature 0.8)", ci(V["single_sample"]), f"{bo_cost / 8:.2f}", {}], ["majority vote over 8 samples", ci(V["vote"]), f"{bo_cost:.2f}", {}]]
for m in V["verifier"]:
    vrows.append([f"{m} verifier: its top pick", ci(V["verifier"][m]), f"{bo_cost:.2f}", {}])
    vrows.append([f"{m} verifier: weighted vote", ci(V["weighted"][m]), f"{bo_cost:.2f}", {1: "win"} if m == vbest else {}])
vrows += [["oracle: any of the 8 is right", ci(V["oracle"]), "—", {}], ["235B, one greedy answer", ci(B["xl_greedy"]), f"{x_cost:.2f}", {}]]
pool_pos = np.mean([t["correct"] for q in n8 if Q[q]["split"] == "pool" for t in n8[q]])
n_pool_traj = sum(len(n8[q]) for q in n8 if Q[q]["split"] == "pool")
# the eight samples of the running question
s8 = n8[RUN]
sc = {t["sample"]: VS[("small_seed_n8", RUN, t["sample"])] for t in s8}
val = lambda t: obs_short(t["final_preview"]).replace("1 row: ", "")
samp_rows = []
for t in s8:
    how = ("JOIN on disp_id" if re.search(r"disp_id\s*=\s*(d|disp)\.disp_id|c\.disp_id\s*=\s*d\.disp_id", t["final_sql"]) else
           "JOIN on card_id = disp_id (wrong key)" if "card_id = disp.disp_id" in t["final_sql"] else
           "EXISTS subquery" if "EXISTS" in t["final_sql"] else "type = 'gold' AND type = 'OWNER'" if t["final_sql"].count("type") >= 2 and "disp" not in t["final_sql"] else "other")
    samp_rows.append([str(t["sample"]), how, val(t), "✓" if t["correct"] else "✗", f"{sc[t['sample']]:.2f}" if sc[t["sample"]] > 0.005 else f"{sc[t['sample']]:.1e}"])
tally_v, tally_w = defaultdict(int), defaultdict(float)
for t in s8:
    tally_v[val(t)] += 1
    tally_w[val(t)] += sc[t["sample"]]
right = [sc[t["sample"]] for t in s8 if t["correct"]]
wrong = [sc[t["sample"]] for t in s8 if not t["correct"]]
pairs = [(a, b) for a in right for b in wrong]
auc139 = sum(1.0 if a > b else 0.5 if a == b else 0.0 for a, b in pairs) / len(pairs)
over = next(t for t in s8 if not t["correct"] and sc[t["sample"]] > 0.5)
exq = next(t for t in s8 if "EXISTS" in t["final_sql"])
vbody = f"""
<div class="stats">
{stat(pct(V["vote"][0]), "majority vote over 8 samples (test)")}
{stat(pct(vw[0]), f"verifier-weighted vote over the same 8 ({vbest})")}
{stat(f"{V['auc_test'][vbest]:.2f}", "verifier AUC on test trajectories (0.5 = chance)")}
{stat(pct(V["oracle"][0]), "ceiling: one of the 8 samples is right")}
</div>
{parts_box(["Why sample eight times?", "The architecture: a judge with one output", f"Question {RUN}: eight answers, eight scores", "Measuring a judge: AUC by hand",
            "The numbers on all 599 questions", "More examples", "What this does not show"])}

{part(1, "Why sample eight times?", "why")}
<p class="lead">Ask the 4B the same question eight times, with a little randomness (temperature 0.8), and on {pct(V["oracle"][0])} of test questions at least one of the eight answers is
right. That is more often than the 235B gets it right on its first try ({pct(x_acc)}). The problem is knowing which one.</p>
<p>So, first thing which comes to mind: take a vote. The answer most samples agree on wins. That helps a little, from {pct(V["single_sample"][0])} for one sample to
{pct(V["vote"][0])}. But a small model is often confidently wrong in the same way several times, and then the crowd is wrong together.</p>
<p>The fix is to learn a judge. A <b>verifier</b> reads one finished trajectory and predicts the probability that it is correct. In reinforcement-learning terms it is a
<b>learned reward model</b>: a model of the reward that can be evaluated without the correct answer. Here we use it at inference time, never to train the 4B.</p>
{STARS}

{part(2, "A judge with one output", "arch")}
{concept("concepts/arch_verifier.svg", "<b>The verifier.</b> Magenta is what learns: a Qwen3 model whose final layer is replaced by a single number. Amber is the training data, "
          "which comes for free from the reward. The cross-fitting scheme on the right makes sure no trajectory is ever scored by a model that trained on it.")}
{qline("What does the verifier read?")}
<p>One trajectory, written as plain text: the question, the evidence, the database name, the agent's final SQL (and whether it came from a real final or the fallback),
the result preview it got, and how many turns it took. At most 1,024 tokens.</p>
{qline("What is inside?")}
<p>Qwen3-1.7B (we also tried 0.6B). A language model normally ends in a layer that scores every word in its vocabulary. We replace that layer with a single linear unit
that reads the last token's 2,048 numbers and outputs one number. A sigmoid turns it into a probability between 0 and 1. All weights are fine-tuned.</p>
{qline("Where do the labels come from?")}
<p>From the reward we already compute. We sampled the 4B 8 times on each of the 933 pool questions: {n_pool_traj:,} trajectories, each labelled 1 or 0 by the row
comparison. No human labels anything.</p>
{calc([[f"right answers in the training data", pct(pool_pos)], [f"positive weight = wrong share / right share = {1 - pool_pos:.3f} / {pool_pos:.3f}", f"{(1 - pool_pos) / pool_pos:.2f}"]])}
<p>Right answers are slightly more common than wrong ones, so each right answer counts {(1 - pool_pos) / pool_pos:.2f} in the loss (binary cross-entropy) and each wrong one 1.
That keeps the verifier from learning "say yes" as a shortcut. Two epochs, learning rate 2e-5, batch 16.</p>
{qline("How do we score pool trajectories without cheating?")}
<p>By cross-fitting. Split the pool questions into two folds. A model trained on fold B scores fold A, a model trained on fold A scores fold B. So every pool score
comes from a model that never saw that question. A third model, trained on the whole pool, scores the test questions. This matters because the router in chapter 3
tuned its threshold on pool scores: if those scores came from a model that had memorised the answers, the threshold would be far too trusting.</p>
{STARS}

{part(3, f"Question {RUN}: eight answers, eight scores", "example")}
<p>Let us take our running question and look at all eight samples, with the score the verifier gave each:</p>
{calc(samp_rows, head=("sample", "how it joined", "answer", "right?", "verifier score"))}
<p>Five samples find a correct query (four joins and one <code>EXISTS</code>), two repeat the impossible filter from chapter 0, and one joins on the wrong key,
<code>card_id = disp_id</code>, which happens to produce {val(over)} rows.</p>
{calc([[f"majority vote: “{k}”", f"{v} vote{'s' if v > 1 else ''}"] for k, v in sorted(tally_v.items(), key=lambda kv: -kv[1])]
      + [[f"weighted vote: “{k}”: sum of scores", f"{v:.2f}"] for k, v in sorted(tally_w.items(), key=lambda kv: -kv[1])], head=("rule", "tally"))}
<p>Both rules pick 88 here. On this question the crowd was already right. But look at sample {over["sample"]}: a wrong answer, a wrong join, and a score of
{sc[over["sample"]]:.2f}. And sample {exq["sample"]}, a correct <code>EXISTS</code> query, gets only {sc[exq["sample"]]:.2f}: the verifier has seen far more joins than <code>EXISTS</code> clauses.</p>
{key(f"The verifier was {sc[over['sample']] * 100:.0f}% sure about an answer that was off by {int(gold_str(RUN)) - int(val(over))}!")}
{meme("meme_judge", "A judge holds up a 1.00 score card for a wrong answer of 68")}
{analogy("A reviewer who has read thousands of reports learns what a correct one usually looks like, and is fooled by one that looks right but used the wrong key.")}
{STARS}

{part(4, "Measuring a judge: AUC by hand", "auc")}
<p>How do we say how good a judge is, with one number? The usual answer is AUC: the probability that a random right answer gets a higher score than a random wrong one.
0.5 is a coin flip, 1.0 is perfect. Let us compute it for question {RUN}'s eight samples.</p>
{calc([[f"right answers × wrong answers: {len(right)} × {len(wrong)}", f"{len(pairs)} pairs"],
       ["pairs where the right answer scores higher (ties count ½)", f"{auc139 * len(pairs):.0f}"],
       [f"AUC on question {RUN}: {auc139 * len(pairs):.0f} / {len(pairs)}", f"{auc139:.2f}"],
       [f"AUC over all test trajectories ({vbest})", f"{V['auc_test'][vbest]:.2f}"]])}
<p>Every right answer beats the two impossible-filter answers (scores near 0). Against the wrong-key answer, most right answers lose or tie. That one confident
mistake costs this question its perfect score, and over the whole test set the story is the same: a good judge, fooled by answers that look right.</p>
{STARS}

{part(5, "The numbers on all 599 questions", "numbers")}
{fig("figures/verifier_bestofn.png", "<b>The green dots are the ceiling, the grey line the plain vote.</b> Same 8 samples per question in every curve; only the picking rule differs.")}
{table(["picking rule", "test accuracy", "compute (1 = one 235B call)"], vrows)}
{calc([[f"one sample: {cntv(V['single_sample'][0])} / {N}", pct(V["single_sample"][0])], [f"majority vote: {cntv(V['vote'][0])} / {N}", pct(V["vote"][0])],
       [f"verifier-weighted vote: {cntv(vw[0])} / {N}", pct(vw[0])], [f"weighted − vote: ({cntv(vw[0])} − {cntv(V['vote'][0])}) / {N}", f"+{(cntv(vw[0]) - cntv(V['vote'][0])) / N * 100:.1f} points"],
       [f"ceiling: {cntv(V['oracle'][0])} / {N}", pct(V["oracle"][0])], [f"compute of 8 samples: {bo_cost * C:,.0f} / {C:,.0f}", f"{bo_cost:.2f} C"]])}
{result(f"<p>On the same 8 samples, the verifier-weighted vote beats the plain vote by <span class='key'>{ci_pp(V['weighted_vs_vote'])}</span>. Both verifier sizes rank "
        f"trajectories almost equally well (test AUC {', '.join(f'{m} {a:.3f}' for m, a in V['auc_test'].items())}).</p>")}
{qline("So should we always sample eight times?")}
<p>No. Eight 4B samples cost {bo_cost:.2f}× a 235B call and still score below the 235B. Best-of-N makes sense when a bigger model is not an option, for instance when data must
stay on a small on-premise model. The verifier's best use on this site was elsewhere: judging <i>one</i> answer is far cheaper than producing eight, and as the
router's escalation trigger it gave {pct(thr_main["acc"])} at {thr_main["cost"]:.2f}× compute (<a href="router.html">chapter 3</a>). As a filter for what to remember it was
not good enough (<a href="memory.html">chapter 2</a>).</p>
{STARS}

{part(6, "More examples", "replay")}
<p>Test questions where the majority was wrong and the verifier-weighted vote was right. The note under each column says how many samples agreed and how much
verifier score they collected.</p>
{replay_div("verifier")}

{part(7, "What this does not show", "honesty")}
<p><b>The scores are overconfident.</b> Most trajectories score near 0 or 1 (median {np.median(PALL):.2f}). Read them as a ranking; calibrate them before treating them as
probabilities.<br>
<b>It degrades off-distribution.</b> Trained on plain-4B answers, it ranks memory-assisted answers less well (AUC 0.73–0.75). Retrain it when the agent changes.<br>
<b>It judges looks, not truth.</b> Sample {over["sample"]} shows it: a well-formed join on the wrong key scores like a correct one. A verifier that could run a second,
independent query would catch more of these.</p>
{think("<p>So far the 4B's weights never changed. Every chapter improved the system around it. Now the obvious question from any audience: what if we simply "
       "trained the 4B on its own good answers? That is chapter 5.</p>", "Next")}
"""
chapter("verifier.html", "verifier", 'How do we know which of eight answers to <span class="em">trust</span>?',
        "4 · Verifier: How do we know which of eight answers to trust?",
        "Chapter 4. A small model trained on the agent's own past trajectories learns to predict which answers are correct: a learned reward model used at inference.",
        vbody)
