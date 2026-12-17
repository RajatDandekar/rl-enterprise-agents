"""Architecture diagrams, one per chapter (site/concepts/arch_*.svg). Design facts only, no measurements.

    python make_arch.py

Colour code (same as every figure on the site):
  blue #2196C9 = frozen model, database, environment     magenta #D400BC = the part that learns
  amber #E39A3E = reward                                 green #2F7D5C = labels / correct      grey = neutral plumbing
"""
import os

os.makedirs("site/concepts", exist_ok=True)
INK, MUT, BLUE, MAG, AMB, GRN, GREY = "#1F1E1A", "#5C626F", "#2196C9", "#D400BC", "#E39A3E", "#2F7D5C", "#9AA1AC"
FILL = {"blue": ("#EAF5FB", BLUE), "mag": ("#FDF0FB", MAG), "amb": ("#FDF3E6", AMB), "grey": ("#F6F7F9", GREY),
        "white": ("#FFFFFF", INK), "green": ("#EEF7F2", GRN)}


def head(w, h):
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}"><defs>
{"".join(f'<marker id="a{k}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>' for k, c in (("k", INK), ("m", MAG), ("a", AMB), ("b", BLUE), ("g", GRN), ("r", "#A8402F")))}
<style>text{{font-family:Inter,-apple-system,Helvetica,Arial,sans-serif;fill:{INK}}}.s{{font-size:13px}}.xs{{font-size:11.5px;fill:{MUT}}}
.b{{font-weight:650}}.t{{font-size:15px;font-weight:700}}.mono{{font-family:"JetBrains Mono",Menlo,monospace;font-size:11.5px}}.g{{fill:{GRN}}}.m{{fill:{MAG}}}.am{{fill:#B07220}}.bl{{fill:#1B7AA5}}</style></defs>
<rect width="{w}" height="{h}" fill="#fff"/>'''


def box(x, y, w, h, title="", lines=(), kind="white", dash=False, title_cls="s b", r=9, mono_lines=False, align="middle", top=False):
    f, s = FILL[kind]
    out = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{f}" stroke="{s}" stroke-width="1.7"{" stroke-dasharray=\"5 4\"" if dash else ""}/>'
    cx = x + w / 2 if align == "middle" else x + 12
    ty = y + 22 if (lines or top) else y + h / 2 + 5
    if title:
        cls = title_cls + (" m" if kind == "mag" else "")
        out += f'<text x="{cx}" y="{ty}" text-anchor="{align if align == "middle" else "start"}" class="{cls}">{title}</text>'
    for i, l in enumerate(lines):
        out += f'<text x="{cx}" y="{ty + 18 + i * 16}" text-anchor="{align if align == "middle" else "start"}" class="{"mono" if mono_lines else "xs"}">{l}</text>'
    return out


def arrow(pts, color="k", dash=False, w=1.6):
    c = {"k": INK, "m": MAG, "a": AMB, "b": BLUE, "g": GRN, "r": "#A8402F"}[color]
    d = "M" + " L".join(f"{x} {y}" for x, y in pts)
    return f'<path d="{d}" fill="none" stroke="{c}" stroke-width="{w}"{" stroke-dasharray=\"2 5\" stroke-linecap=\"round\"" if dash else ""} marker-end="url(#a{color})"/>'


def txt(x, y, s, cls="xs", anchor="start"):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" class="{cls}">{s}</text>'


def write(name, w, h, body):
    open(f"site/concepts/{name}.svg", "w").write(head(w, h) + body + "</svg>")
    print("wrote", name)


# ─────────── 0 · harness: one turn of the loop ───────────
write("arch_harness", 960, 470, "".join([
    txt(24, 30, "One question, up to 6 turns. Every turn the model writes exactly one action; the harness does everything else.", "s b"),
    box(24, 60, 250, 150, "User message (built once)", ["Database: financial", "Schema: CREATE TABLE card(…),", "  disp(…), client(…), … (8 tables)", "Question + Evidence", "Protocol: one action per turn", "Turn budget: at most 6"], "grey"),
    arrow([(276, 135), (330, 135)]),
    box(334, 95, 170, 80, "Frozen Qwen3-4B", ["reads the whole conversation,", "writes one reply"], "blue"),
    arrow([(506, 135), (560, 135)]),
    box(564, 95, 150, 80, "Parse the reply", ["&lt;sql&gt;…&lt;/sql&gt;  or", "&lt;final&gt;…&lt;/final&gt;?"], "grey"),
    # sql branch
    arrow([(640, 95), (640, 70), (720, 70)]), txt(650, 62, "&lt;sql&gt;", "s b"),
    box(724, 40, 214, 64, "Run on SQLite", ["read-only, 30 s timeout"], "blue"),
    arrow([(830, 106), (830, 128)]),
    box(724, 130, 214, 52, "Preview the result", ["row count, columns, first 10 rows"], "grey"),
    arrow([(830, 184), (830, 214), (440, 214), (440, 179)], "b"), txt(452, 230, "sent back as “Result: …”, next turn", "xs"),
    # final branch
    arrow([(640, 177), (640, 300)]), txt(650, 262, "&lt;final&gt;", "s b"),
    box(560, 304, 160, 60, "Can it run?", ["validation check"], "grey"),
    arrow([(560, 334), (380, 334), (380, 179)], "r"), txt(392, 326, "no: show the error, try again", "xs"),
    arrow([(722, 334), (770, 334)], "g"), txt(726, 326, "yes", "xs"),
    box(774, 296, 170, 80, "Reward", ["set(agent rows)", "== set(gold rows) ?", "1 or 0"], "amb"),
    txt(24, 400, "Two switches we ablate in chapter 0:", "s b"),
    txt(24, 420, "① the protocol sentence “Put the SQL query itself inside &lt;final&gt;, never the value it returned.” (in the user message)", "xs"),
    txt(24, 438, "② the validation check (if the final cannot run, show the error instead of grading it). And ③ the turn budget: 1, 3, 6 or 10 turns.", "xs"),
    txt(24, 456, "If the agent never writes &lt;final&gt;, the last query it ran is graded.", "xs"),
]))

# ─────────── 1 · GEPA: one iteration and its rollout bill ───────────
write("arch_gepa", 960, 470, "".join([
    txt(24, 30, "One GEPA iteration. Every arrow that runs the 4B costs rollouts; the bill for each step is in green.", "s b"),
    box(24, 60, 170, 92, "① Pick a prompt", ["from the Pareto pool:", "prompts that are best on", "at least one val question"], "mag"),
    arrow([(196, 106), (240, 106)]),
    box(244, 60, 170, 92, "② Run it on 6", ["training questions,", "keep full traces"], "blue"),
    txt(329, 168, "6 rollouts", "s b g", "middle"),
    arrow([(416, 106), (460, 106)]),
    box(464, 50, 220, 112, "③ Reflective dataset", ["per question: question, evidence,", "every turn + result,", "and if wrong: the gold query", "and the gold rows"], "amb"),
    arrow([(686, 106), (730, 106)]),
    box(734, 60, 200, 92, "④ Teacher rewrites", ["Qwen3-235B or Claude reads", "the 6 traces and writes", "a whole new prompt"], "mag"),
    arrow([(834, 154), (834, 210), (600, 210)]),
    box(410, 186, 186, 60, "⑤ Run the new prompt", ["on the same 6 questions"], "blue"),
    txt(503, 264, "6 rollouts", "s b g", "middle"),
    arrow([(410, 216), (330, 216)]),
    box(180, 186, 148, 60, "⑥ More of the 6", ["right than before?"], "grey"),
    arrow([(254, 248), (254, 300)], "g"), txt(262, 282, "yes", "xs"),
    arrow([(180, 216), (110, 216), (110, 156)], "r"), txt(60, 236, "no: discard", "xs"),
    box(150, 304, 230, 66, "⑦ Score on 300 validation", ["questions, add to the pool"], "blue"),
    txt(265, 388, "300 rollouts", "s b g", "middle"),
    arrow([(150, 337), (60, 337), (60, 156)], "m"),
    box(470, 300, 466, 150, "", [], "white"),
    txt(486, 324, "The bill, worked out for the Claude run", "s b"),
    txt(486, 348, "seed prompt on validation:              1 × 300 = 300", "mono"),
    txt(486, 366, "18 iterations × (6 + 6) on minibatches:  18 × 12 = 216", "mono"),
    txt(486, 384, "15 prompts passed ⑥, each validated:      15 × 300 = 4,500", "mono"),
    txt(486, 406, "total                                      5,016 rollouts", "mono"),
    txt(486, 430, "4,800 / 5,016 = 95.7% of the budget went to step ⑦.", "s b m"),
]))

# ─────────── 2 · memory: store and retrieve ───────────
write("arch_memory", 960, 400, "".join([
    txt(24, 30, "Built once from the pool. Used before every new question. The model never changes; only its notes do.", "s b"),
    box(24, 60, 190, 80, "933 pool questions", ["each with a query", "and its reward"], "grey"),
    arrow([(216, 100), (262, 100)]),
    box(266, 60, 180, 80, "Filter: what to keep", ["own: reward = 1", "verifier: score ≥ 0.5", "expert: gold query"], "amb"),
    arrow([(448, 100), (494, 100)]),
    box(498, 50, 230, 100, "Memory store", ["one entry per kept question:", "text = question + evidence", "→ TF-IDF vector (words, pairs)", "+ the query that worked"], "mag"),
    box(24, 230, 190, 70, "New question", ["“How many high-level credit", "cards have OWNER …?”"], "white"),
    arrow([(216, 265), (262, 265)]),
    box(266, 225, 180, 80, "Embed it", ["same TF-IDF vectorizer"], "grey"),
    arrow([(448, 265), (494, 265)]),
    box(498, 210, 230, 110, "Retrieve", ["only entries from the same", "database (financial: 67)", "cosine similarity, keep top 3", "never the question itself"], "mag"),
    arrow([(613, 152), (613, 206)], "m"),
    arrow([(730, 265), (776, 265)], "m"),
    box(780, 200, 160, 130, "Frozen 4B", ["user message =", "3 worked examples", "+ the usual schema,", "question, protocol"], "blue"),
    txt(24, 360, "Retrieval uses no model at all: TF-IDF scores a word by how often it appears in this question and how rare it is across all questions.", "xs"),
    txt(24, 378, "Two questions are similar when they share rare words (“gold”, “OWNER”, “disposition”).", "xs"),
]))

# ─────────── 3 · router: the cascade and LinUCB ───────────
write("arch_router", 960, 470, "".join([
    txt(24, 30, "The cascade router. The 4B always answers first; a bandit decides whether to keep that answer or pay for the 235B.", "s b"),
    box(24, 60, 140, 70, "Question", ["text + evidence"], "white"),
    arrow([(166, 95), (200, 95)]),
    box(204, 60, 160, 70, "Frozen 4B answers", ["≈ 0.15 of a 235B call"], "blue"),
    arrow([(366, 95), (392, 95)]),
    box(396, 44, 306, 190, "Context vector x (43 numbers)", [], "grey", top=True),
    txt(410, 90, "24  topic of the question (TF-IDF → SVD)", "mono"),
    txt(410, 108, "11  which database (one-hot)", "mono"),
    txt(410, 126, " 2  length of question, of evidence", "mono"),
    txt(410, 144, " 1  constant (bias)", "mono"),
    txt(410, 162, " 5  about the 4B's attempt:", "mono"),
    txt(410, 180, "    final failed? used the fallback query?", "mono"),
    txt(410, 198, "    turns used / 6? zero rows? verifier score", "mono"),
    arrow([(704, 140), (720, 140)]),
    box(724, 74, 216, 132, "LinUCB (2 arms)", ["for each arm a:", "estimate  θₐ · x", "+ bonus  α √(xᵀ Aₐ⁻¹ x)", "pick the larger score", "(α = 0.5)"], "mag"),
    arrow([(780, 208), (780, 280)], "k"), txt(790, 250, "keep", "s b"),
    arrow([(880, 208), (880, 280)], "k"), txt(890, 250, "escalate", "s b"),
    box(690, 284, 130, 70, "Use the 4B's", ["answer"], "blue"),
    box(840, 284, 110, 70, "Ask the 235B", ["cost ≈ 1.05"], "white", dash=True),
    box(424, 290, 230, 80, "Reward for the chosen arm only", ["r = correct − λ · cost / C", "C = mean cost of one 235B call"], "amb"),
    arrow([(688, 330), (658, 330)], "a", True),
    arrow([(540, 288), (540, 250), (830, 250), (830, 210)], "a", True),
    txt(24, 170, "λ is the price of compute.", "s b"),
    txt(24, 188, "λ = 0: accuracy is all that matters.", "xs"),
    txt(24, 206, "Large λ: every token hurts.", "xs"),
    txt(24, 224, "Sweeping λ draws the frontier.", "xs"),
    txt(24, 404, "Update after each question, for the chosen arm only:  Aₐ ← Aₐ + x xᵀ,   bₐ ← bₐ + r x,   θₐ = Aₐ⁻¹ bₐ.", "s"),
    txt(24, 426, "The bonus is large for contexts unlike anything that arm has seen, so the bandit tries an arm until it knows it. That is the exploration.", "xs"),
    txt(24, 446, "Trained online on the 933 pool questions (20 random orders), then frozen and scored on test.", "xs"),
]))

# ─────────── 4 · verifier: model and cross-fitting ───────────
write("arch_verifier", 960, 450, "".join([
    txt(24, 30, "A small language model with its vocabulary head replaced by one number: how likely is this finished trajectory to be correct?", "s b"),
    box(24, 56, 300, 170, "Input text (one trajectory)", [], "grey", top=True),
    txt(40, 98, "Question: How many high-level …", "mono"), txt(40, 116, "Evidence: … the gold type.", "mono"),
    txt(40, 134, "Database: financial", "mono"), txt(40, 152, "Final SQL (final): SELECT COUNT(*) …", "mono"),
    txt(40, 170, "Result: 1 row(s). COUNT(*) / 88", "mono"), txt(40, 188, "Turns used: 4", "mono"),
    txt(40, 212, "≤ 1,024 tokens", "xs"),
    arrow([(326, 140), (370, 140)]),
    box(374, 76, 200, 128, "Qwen3-1.7B", ["28 transformer layers", "hidden size 2,048", "all weights fine-tuned", "(also tried: Qwen3-0.6B)"], "mag"),
    arrow([(576, 140), (620, 140)]),
    box(624, 96, 140, 88, "Linear head", ["last token's 2,048", "numbers → 1 number"], "mag"),
    arrow([(766, 140), (810, 140)]),
    box(814, 100, 126, 80, "sigmoid", ["→ p(correct)", "between 0 and 1"], "mag"),
    box(24, 262, 420, 168, "Training data: free, from the reward", [], "amb", top=True),
    txt(40, 300, "933 pool questions × 8 samples = 7,464 trajectories", "s"),
    txt(40, 320, "label = 1 if the final rows match the gold rows, else 0", "xs"),
    txt(40, 340, "loss = binary cross-entropy, positives re-weighted so", "xs"),
    txt(40, 356, "right and wrong answers count equally", "xs"),
    txt(40, 376, "2 epochs, learning rate 2e-5, batch 16", "xs"),
    txt(40, 410, "Test questions are never trained on.", "s b"),
    box(480, 262, 460, 168, "Cross-fitting: no score from a model that saw that question", [], "white", top=True),
    box(500, 300, 130, 44, "fold A questions", [], "grey"), box(500, 360, 130, 44, "fold B questions", [], "grey"),
    box(680, 300, 120, 44, "model trained on B", [], "mag"), box(680, 360, 120, 44, "model trained on A", [], "mag"),
    arrow([(632, 322), (676, 322)], "k"), arrow([(632, 382), (676, 382)], "k"),
    txt(812, 326, "scores fold A", "xs"), txt(812, 386, "scores fold B", "xs"),
    txt(500, 422, "A third model, trained on all 933, scores the 599 test questions.", "xs"),
]))

# ─────────── 5 · weights: LoRA and the data funnel ───────────
write("arch_lora", 960, 430, "".join([
    txt(24, 30, "Rejection-sampling fine-tuning: keep only rewarded attempts, then train a thin adapter on them.", "s b"),
    box(24, 60, 170, 70, "933 pool questions", ["× 9 attempts each", "(8 sampled + 1 greedy)"], "grey"),
    arrow([(196, 95), (240, 95)]),
    box(244, 60, 170, 70, "Keep reward = 1", ["614 questions had at", "least one right attempt"], "amb"),
    arrow([(416, 95), (460, 95)]),
    box(464, 60, 180, 70, "At most 2 per question", ["distinct queries", "→ 941 conversations"], "amb"),
    arrow([(646, 95), (690, 95)]),
    box(694, 52, 246, 86, "Train only the agent's turns", ["the schema, question and results", "are context; the loss counts only", "tokens the agent wrote"], "mag"),
    txt(24, 180, "Inside every attention and MLP matrix of the 4B (7 per layer × 36 layers):", "s b"),
    box(24, 200, 150, 150, "W", ["frozen", "4,096 × 2,560", "(q_proj, layer 1)"], "blue", title_cls="t"),
    txt(190, 282, "+", "t"),
    box(214, 200, 34, 150, "B", [], "mag", title_cls="t"),
    txt(231, 366, "4,096 × 32", "xs", "middle"),
    txt(258, 282, "×", "t"),
    box(276, 258, 150, 34, "A", [], "mag", title_cls="t"),
    txt(351, 312, "32 × 2,560", "xs", "middle"),
    txt(460, 236, "Output = W·x + (B·A)·x. Only A and B learn. Rank r = 32.", "s"),
    txt(460, 262, "New weights in one q_proj: 4,096 × 32 + 32 × 2,560 = 212,992", "mono"),
    txt(460, 280, "One layer (q, k, v, o, gate, up, down):           1,835,008", "mono"),
    txt(460, 298, "All 36 layers: 36 × 1,835,008 =                 66,060,288", "mono"),
    txt(460, 324, "66.1 million / 4,022 million = 1.6% of the model.", "s b m"),
    txt(460, 352, "2 epochs, 941 × 2 / 16 per step = 118 steps, 14 minutes on one H100.", "xs"),
    txt(460, 372, "Served with vLLM's LoRA support: the base 4B stays loaded, the adapter rides on top.", "xs"),
]))
