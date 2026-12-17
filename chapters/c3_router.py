# Chapter 3 · Router. exec'd inside build_site.py
N = r["n_test"]
P_SMALL, P_XL = 4.0, 22.0
tok = lambda t: t["prompt_tokens"] + t["completion_tokens"]


def rrow(label, p, extra_cls=None):
    return [label, pct(p["acc"]), f"{p['cost']:.2f}", pct(p.get("to_large", 0), 0), f"{(p['acc'] - random_mix(p['cost'])) * 100:+.1f} pts", {1: extra_cls} if extra_cls else {}]


rt_rows = [["always the 4B", pct(RO["always_small"]["acc"]), f"{RO['always_small']['cost']:.2f}", "0%", "—", {}],
           ["always the 235B", pct(RO["always_large"]["acc"]), f"{RO['always_large']['cost']:.2f}", "100%", "—", {}],
           rrow("bandit, sees the question only (λ = 0.05)", band["pre"][0.05]),
           rrow("bandit cascade: 4B first, then decides (λ = 0.05)", band["cascade"][0.05], "win"),
           rrow("bandit cascade (λ = 0.1)", band["cascade"][0.1]),
           rrow("cascade + 4 extra 4B samples as a signal (λ = 0.05)", band["cascade+agree"][0.05], "lose"),
           rrow(f"verifier threshold (λ = {thr_main['lambda']}, needs full labels)", thr_main, "win")]
if ST:
    rt_rows.append(rrow(f"full stack: {ST['setup'].replace('small_mem_gold', 'memory').replace('small_', '')} + verifier threshold", ST["headline"], "win"))
rt_rows.append(["oracle router (knows the answers)", pct(RO["oracle"]["acc"]), f"{RO['oracle']['cost']:.2f}", "—",
                f"{(RO['oracle']['acc'] - random_mix(RO['oracle']['cost'])) * 100:+.1f} pts", {}])

# agreement between the two models on test
both = sum(small[q]["correct"] and xl[q]["correct"] for q in TEST)
s_only = sum(small[q]["correct"] and not xl[q]["correct"] for q in TEST)
x_only = sum(xl[q]["correct"] and not small[q]["correct"] for q in TEST)
neither = N - both - s_only - x_only
# the threshold router, question by question
tau = thr_main["tau"]
escd = [q for q in TEST if VS[("small_seed_greedy", q, 0)] < tau]
keptq = [q for q in TEST if q not in set(escd)]
e_s = sum(small[q]["correct"] for q in escd)
e_x = sum(xl[q]["correct"] for q in escd)
k_s = sum(small[q]["correct"] for q in keptq)
cs_all = sum(P_SMALL * tok(small[q]) for q in TEST) / C / N
cx_esc = sum(P_XL * tok(xl[q]) for q in escd) / C / N
# the running question through the cascade
s139, x139 = small[RUN], xl[RUN]
v139 = VS[("small_seed_greedy", RUN, 0)]
c_s = P_SMALL * tok(s139)
c_x = P_XL * tok(x139)
lam = thr_main["lambda"]
r_keep = int(s139["correct"]) - lam * c_s / C
r_esc = int(x139["correct"]) - lam * (c_s + c_x) / C
# LinUCB by hand, two features [1, verifier score]
alpha = 0.5
A_k = np.eye(2) + np.outer([1, 1], [1, 1]) + np.outer([1, 0], [1, 0])
rk1, rk2 = 1 - lam * 0.15, 0 - lam * 0.15
b_k = rk1 * np.array([1, 1]) + rk2 * np.array([1, 0])
Ai_k = np.linalg.inv(A_k)
th_k = Ai_k @ b_k
x0 = np.array([1, 0.0])
est_k, bon_k = th_k @ x0, alpha * np.sqrt(x0 @ Ai_k @ x0)
re1 = 1 - lam * 1.49
A_e = np.eye(2) + np.outer([1, 0], [1, 0])
th_e = np.linalg.inv(A_e) @ (re1 * np.array([1, 0]))
est_e, bon_e = th_e @ x0, alpha * np.sqrt(x0 @ np.linalg.inv(A_e) @ x0)

stack_html = ""
if ST:
    h = ST["headline"]
    stack_html = f"""{part(6, "Stacking: memory and prompt under the router", "stack")}
<p>The natural question after four chapters: put the pieces together. We pick the best 4B setup by <i>pool</i> accuracy (memory with expert-written examples,
{pct(ST['pool_acc'][ST['setup']])} on the pool), score its answers with the verifier, tune the escalation threshold on the pool, and only then look at test.</p>
{fig("figures/stack_frontier.png", "<b>Stacking memory and the Claude-evolved prompt under the router.</b> Each point is a different price on compute (λ); thresholds are chosen on the pool.")}
<p>The stack reaches {pct(h["acc"])} at {h["cost"]:.2f}× the 235B's compute, sending {pct(h["to_large"], 0)} of questions to it. Against always calling the 235B
({pct(x_acc)}) the difference is {ci_pp(ST["vs_xl"])}: indistinguishable at this sample size, for half the compute. But it is not better than routing the plain 4B.</p>
{qline("Why do the gains not add up?")}
<p>Because they fix the same questions. Memory mostly fixes questions where the 4B lacked a join or a value format, and those are exactly the questions where the
235B already succeeds and the router already escalates. And the verifier, trained on plain-4B answers, ranks memory-assisted answers less well (AUC 0.73–0.75
against 0.80), so the trigger itself gets worse.</p>""" + (
        f"""<p><b>The same holds for the Claude-evolved prompt.</b> On its own it is the best 4B setup ({pct(ST['variants']['small_gepa_claude_s0']['test_4b'][0])}); under the router it reaches
{pct(ST['variants']['small_gepa_claude_s0']['headline']['acc'])} at {ST['variants']['small_gepa_claude_s0']['headline']['cost']:.2f}× compute
({ci_pp(ST['variants']['small_gepa_claude_s0']['vs_xl'])} against always calling the 235B), and its long prompt makes every 4B call more expensive. We did not pick it by pool accuracy,
because GEPA tuned it on 600 of the 933 pool questions.</p>""" if "small_gepa_claude_s0" in ST.get("variants", {}) else "") + \
        key("Cheap wins overlap. Measure the combination; do not add up the parts!")

rbody = f"""
<div class="stats">
{stat(pct(thr_main["acc"]), f"router at {thr_main['cost']:.2f}× the 235B's compute")}
{stat(pct(x_acc), f"always the 235B, at {x_cost:.2f}× compute")}
{stat(pct(band["cascade"][0.05]["acc"]), f"LinUCB bandit at {band['cascade'][0.05]['cost']:.2f}× compute (partial feedback only)")}
{stat(pct(RO["oracle"]["acc"]), f"a perfect router, at {RO['oracle']['cost']:.2f}× compute: the headroom")}
</div>
{parts_box(["Why route at all? Two models that disagree", "The architecture: a cascade and a bandit", f"Question {RUN} through the cascade, with its bill",
            "How the bandit learns, by hand", "The numbers on all 599 questions", "Stacking: memory and prompt under the router", "More examples", "What this does not show"])}

{part(1, "Why route at all?", "why")}
<p class="lead">We have two models. A 4B that is cheap and right {pct(s_acc)} of the time, and a 235B that is right {pct(x_acc)} of the time at about
{x_cost / s_cost:.0f}× the compute. Every question is a small bet: pay more for a better chance, or save the money. A router learns to place that bet question by question.</p>
<p>So, first thing which comes to mind: if the 235B is better, why not always use it? Let us look at where the two models disagree on the 599 test questions.</p>
{calc([["both right", f"{both}"], ["only the 4B right", f"{s_only}"], ["only the 235B right", f"{x_only}"], ["both wrong", f"{neither}"],
       [f"a perfect router: ({both} + {s_only} + {x_only}) / {N}", pct((both + s_only + x_only) / N)]], head=("on the 599 test questions", "count"))}
<p>On {s_only} questions the cheap model is right and the expensive one wrong. A router that always knew which model to trust would score
{pct((both + s_only + x_only) / N)}, above both models, and it would call the 235B only on the {x_only} questions where it is needed.</p>
{key(f"A perfect router beats the 235B by {((both + s_only + x_only) / N - x_acc) * 100:.1f} points at {RO['oracle']['cost']:.2f}× its compute!")}
<p>No real router knows the answers. But that number is the headroom: how much there is to learn.</p>
{STARS}

{part(2, "The architecture: a cascade and a bandit", "arch")}
{concept("concepts/arch_router.svg", "<b>The cascade router.</b> Blue is the frozen 4B, the dashed box the 235B, grey the features, magenta the bandit that learns, amber the reward. "
          "The dashed amber arrows carry the reward back to the arm that was chosen, and only to it.")}
{qline("What does compute mean here?")}
<p>We count compute as active parameters × tokens: 4.0 billion for the 4B, 22 billion for the 235B (a mixture of experts uses 22B of its 235B per token). We
measure everything in units of <code>C</code> = {C:,.0f}, the average cost of one 235B answer on the pool. So "0.51× compute" means half of what always calling the
235B would cost.</p>
{qline("What does the router see?")}
<p>In the simplest design, only the question: 24 numbers summarising its words (TF-IDF squeezed to 24 dimensions with an SVD), 11 for which database, 2 for the
lengths of question and evidence, and a constant. In the <b>cascade</b> design the 4B answers first, and the router also sees 5 numbers about that attempt: did the
final fail, did the harness fall back to the last query, how many turns, were there zero rows, and the verifier's score from chapter 4. 43 numbers in all.</p>
{qline("What is it rewarded for?")}
<p><code>reward = correct − λ × compute / C</code>. λ is the price we put on compute. At λ = 0 only accuracy counts, so the router learns to escalate whenever the 235B
might help. At large λ every token hurts, and it learns to keep the 4B. Sweeping λ draws the whole cost-accuracy frontier.</p>
{qline("Who decides: a threshold or a bandit?")}
<p>We compare two deciders. The <b>threshold</b> is one number: escalate when the verifier's score is below τ, with τ chosen on the pool. The <b>bandit</b> is
LinUCB (Li et al., 2010): it learns from all 43 features, one question at a time, seeing only the reward of the arm it chose. That is the situation in production:
once a request went to the 4B, we do not also know what the 235B would have said. Learning under that restriction is what makes it reinforcement learning (a contextual
bandit, the one-step case) rather than plain classification.</p>
{STARS}

{part(3, f"Question {RUN} through the cascade", "example")}
<p>Let us take our running question. The 4B answers first, exactly as in chapter 0, and gets it wrong. Then the verifier reads that trajectory:</p>
{calc([[f"verifier score of the 4B's answer", f"{v139:.1e}"], [f"threshold τ at λ = {lam} (chosen on the pool)", f"{tau}"],
       [f"{v139:.1e} &lt; {tau}", "escalate"]])}
{trace(x139, "Qwen3-235B, after escalation")}
<p>The 235B does what a careful analyst does: it looks at <code>card</code>, then at <code>disp</code>, sees that they share <code>disp_id</code>, and joins them. 88, correct.
Now the bill:</p>
{calc([[f"4B: {P_SMALL:.1f} × {tok(s139):,} tokens", f"{c_s:,.0f}"], [f"235B: {P_XL:.0f} × {tok(x139):,} tokens", f"{c_x:,.0f}"],
       [f"cascade: ({c_s:,.0f} + {c_x:,.0f}) / {C:,.0f}", f"{(c_s + c_x) / C:.2f} C"],
       [f"reward if we had kept the 4B: 0 − {lam} × {c_s / C:.3f}", f"{r_keep:.3f}"],
       [f"reward for escalating: 1 − {lam} × {(c_s + c_x) / C:.2f}", f"{r_esc:.3f}"]])}
{key(f"Escalating question {RUN} cost {(c_s + c_x) / C:.2f}× an average 235B call, and was still worth {r_esc - r_keep:.2f} reward more than keeping the wrong answer!")}
<p>On this question the 235B used more tokens than its average, so the cascade cost more than calling the 235B directly. A router only pays off on average, when
most questions stay with the cheap model.</p>
{STARS}

{part(4, "How the bandit learns, by hand", "linucb")}
<p>The threshold needs both models' answers labelled on every pool question to choose τ. The bandit does not. So how does it learn from one arm at a time? Let us shrink
it to something we can do on paper: two features, <code>x = [1, s]</code>, a constant and the verifier score <code>s</code>. Each arm keeps a 2 × 2 matrix
<code>A</code> (starting at the identity) and a vector <code>b</code> (starting at zero). Its estimate is <code>θ = A⁻¹ b</code>, and its score for a new question is the
estimate plus an uncertainty bonus:</p>
<p style="text-align:center"><code>score = θ · x + α √(xᵀ A⁻¹ x)</code>, with α = {alpha}</p>
<h3 class="phase">Step 1: the keep arm sees two questions</h3>
<p>Say the router kept the 4B on two questions. Keeping costs about 0.15 C, the 4B's average. One question had <code>s = 1</code> and was right (reward 1 − {lam} × 0.15 = {rk1:.3f}), the other had <code>s = 0</code> and was wrong
(reward −{lam * 0.15:.3f}).</p>
{calc([["A = I + [1,1][1,1]ᵀ + [1,0][1,0]ᵀ", "[[3, 1], [1, 2]]"], ["b = 0.985·[1, 1] − 0.015·[1, 0]", f"[{b_k[0]:.3f}, {b_k[1]:.3f}]"],
       ["A⁻¹ = (1/5)·[[2, −1], [−1, 3]]", "[[0.4, −0.2], [−0.2, 0.6]]"], ["θ = A⁻¹ b", f"[{th_k[0]:.3f}, {th_k[1]:.3f}]"]])}
<h3 class="phase">Step 2: question {RUN} arrives, with s ≈ 0</h3>
{calc([[f"keep: estimate θ · [1, 0]", f"{est_k:.3f}"], ["keep: bonus 0.5 × √0.4", f"{bon_k:.3f}"], ["keep: score", f"{est_k + bon_k:.3f}"],
       ["escalate (never tried): estimate 0, bonus 0.5 × √1", f"{est_e * 0 + alpha:.3f}"]])}
<p>After two questions the bandit would <i>keep</i> the wrong answer, by a hair: {est_k + bon_k:.3f} against {alpha:.3f}. With only two points, the identity in
<code>A</code> still pulls the estimate towards zero, so it has not yet learned that low scores mean wrong answers.</p>
<h3 class="phase">Step 3: one escalation teaches the other arm</h3>
<p>Suppose the next low-score question is escalated and the 235B gets it right, with the same bill as question {RUN}: reward 1 − {lam} × 1.49 = {re1:.3f}.</p>
{calc([["escalate: A = I + [1,0][1,0]ᵀ", "[[2, 0], [0, 1]]"], [f"escalate: θ = A⁻¹ · {re1:.3f}·[1, 0]", f"[{th_e[0]:.3f}, 0]"],
       [f"escalate: score at s = 0: {est_e:.3f} + 0.5 × √0.5", f"{est_e + bon_e:.3f}"], ["keep: score at s = 0 (unchanged)", f"{est_k + bon_k:.3f}"]])}
{key(f"One observation later, escalating scores {est_e + bon_e:.3f} against {est_k + bon_k:.3f}: the bandit now sends low-score questions up!")}
<p>The bonus is what makes it explore: an arm that has seen few questions like this one gets a large bonus and is tried, and the bonus shrinks as <code>A</code> fills up.
The real router does exactly this with 43 features, over the 933 pool questions in 20 random orders, and is then frozen and scored on test.</p>
{STARS}

{part(5, "The numbers on all 599 questions", "numbers")}
<p>Let us start with the simple decider, the verifier threshold at λ = {lam} (τ = {tau}), and follow every question.</p>
{calc([[f"escalated (score &lt; {tau})", f"{len(escd)} questions"], ["  of those, the 4B was already right", f"{e_s}"], ["  of those, the 235B is right", f"{e_x}"],
       ["kept with the 4B", f"{len(keptq)} questions"], ["  of those, the 4B is right", f"{k_s}"],
       [f"accuracy: ({k_s} + {e_x}) / {N}", pct((k_s + e_x) / N)],
       [f"same thing as a change: {e_x} gained − {e_s} given up = {e_x - e_s}", f"{s_acc * 100:.1f}% + {(e_x - e_s) / N * 100:.1f} points"],
       [f"compute: 4B on all {cs_all:.3f} + 235B on {len(escd)} {cx_esc:.3f}", f"{cs_all + cx_esc:.2f} C"]])}
{result(f"<p>The router scores <span class='key'>{pct(thr_main['acc'])}</span> at <span class='key'>{thr_main['cost']:.2f}×</span> the compute of always calling the 235B, "
        f"which scores {pct(x_acc)} at {x_cost:.2f}×. Within {(x_acc - thr_main['acc']) * 100:.1f} points of the big model, for half its compute!</p>")}
{meme("meme_escalate", "The 4B sent 167 questions to the 235B and had already solved 44 of them")}
{analogy("An intern who asks the senior colleague whenever they feel unsure gets most hard cases right, but sometimes interrupts the senior with a case they had already solved.")}
{fig("figures/router_frontier.png", "<b>Each line is one router design; each dot one value of λ.</b> The grey dashed line is a random split between the models; any curve above it "
     "is learning something. Bandit points average 20 runs over different orders of the 933 pool questions.")}
{table(["router", "test accuracy", "compute", "sent to 235B", "vs random mix at same compute"], rt_rows)}
{qline("Why does the simple threshold beat the bandit?")}
<p>The bandit reaches {pct(band["cascade"][0.05]["acc"])} at {band["cascade"][0.05]["cost"]:.2f}×; the threshold gets {pct(thr_main["acc"])} at {thr_main["cost"]:.2f}×. But the
threshold was tuned with <i>both</i> models' answers labelled on every pool question. The bandit only ever saw the arm it chose. The gap is the price of partial
feedback, and it tells us something practical: if you can afford to label both arms on a few hundred calibration questions, do it.</p>
<p>And the router is only as good as what it can see. A ridge regression that sees every arm's reward (full information) does no better than the bandit. The single
most useful feature is the verifier's score, which is why chapter 4 is about building that verifier.</p>
{STARS}

{stack_html}

{part(7, "More examples", "replay")}
<p>Test questions where the verifier doubted the 4B, the router escalated, and the 235B got it right.</p>
{replay_div("router")}

{part(8, "What this does not show", "honesty")}
<p><b>Compute is not dollars.</b> Real prices, batching and latency can reorder the chart. A cascade also adds latency: the escalated questions wait for two models.<br>
<b>Extra samples did not pay.</b> Four more 4B samples to measure agreement cost 0.6× a 235B call before any routing happens, and the router did worse.<br>
<b>Two arms only.</b> LinUCB extends to many models and tools directly; we did not test it.<br>
<b>Offline, not online.</b> Our bandit learned from logged outcomes replayed in random orders. A live router learns while it serves, so early mistakes cost real users.</p>
{think("<p>So, the single most useful signal for routing was a learned judge of the 4B's answer. Where does that judge come from, and how good is it? That is chapter 4.</p>", "Next")}
"""
chapter("router.html", "router", 'When should a cheap agent <span class="em">ask</span> an expensive one?',
        "3 · Router: When should a cheap agent ask an expensive one?",
        "Chapter 3. A contextual bandit decides, per question, whether the frozen 4B's answer is good enough or the question should go to a 235B model, "
        "trading accuracy against compute with one reward.", rbody)
