"""Original memes for the site: one per key point, drawn as SVG and rendered to 1600x1000 PNG by headless Chrome.

    python make_memes.py        # writes site/memes/<name>.png

Every number in a caption comes from the run files (see the chapter that uses the meme).
"""
import os
import subprocess
import sys
import tempfile

CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" if sys.platform == "darwin" else "google-chrome")
OUT = "site/memes"
TMP = tempfile.mkdtemp(prefix="memes-")
os.makedirs(OUT, exist_ok=True)
os.makedirs(TMP, exist_ok=True)

W, H = 1600, 1000
FONT = "Impact, 'Anton', 'Arial Black', sans-serif"


def cap(text, y, size=74):
    return (f'<text x="{W/2}" y="{y}" text-anchor="middle" font-family="{FONT}" font-size="{size}" fill="#fff" '
            f'stroke="#000" stroke-width="7" paint-order="stroke" letter-spacing="1">{text}</text>')


def label(x, y, text, size=34, fill="#e9ecf1", anchor="middle", weight=600, family="Inter, Helvetica, Arial, sans-serif"):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="{family}" font-size="{size}" font-weight="{weight}" fill="{fill}">{text}</text>'


def robot(x, y, s=1.0, mood="proud"):
    """A small agent: box head, antenna, eyes. (x, y) is the top-left of the head."""
    mouth = (f'<path d="M{x+40*s} {y+95*s} q{40*s} {28*s} {80*s} 0" stroke="#14161b" stroke-width="{6*s}" fill="none"/>' if mood == "proud"
             else f'<line x1="{x+45*s}" y1="{y+105*s}" x2="{x+115*s}" y2="{y+105*s}" stroke="#14161b" stroke-width="{6*s}"/>')
    return f'''<g>
<line x1="{x+80*s}" y1="{y}" x2="{x+80*s}" y2="{y-40*s}" stroke="#2196C9" stroke-width="{6*s}"/><circle cx="{x+80*s}" cy="{y-46*s}" r="{10*s}" fill="#D400BC"/>
<rect x="{x}" y="{y}" width="{160*s}" height="{140*s}" rx="{22*s}" fill="#BFE3F4" stroke="#2196C9" stroke-width="{6*s}"/>
<circle cx="{x+50*s}" cy="{y+55*s}" r="{14*s}" fill="#14161b"/><circle cx="{x+110*s}" cy="{y+55*s}" r="{14*s}" fill="#14161b"/>
{mouth}
<rect x="{x+20*s}" y="{y+150*s}" width="{120*s}" height="{120*s}" rx="{16*s}" fill="#BFE3F4" stroke="#2196C9" stroke-width="{6*s}"/>
<text x="{x+80*s}" y="{y+225*s}" text-anchor="middle" font-family="Inter, Arial" font-weight="800" font-size="{38*s}" fill="#2196C9">4B</text></g>'''


def frame(body, top, bottom, top_size=74, bottom_size=74):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
            f'<rect width="{W}" height="{H}" fill="#14161b"/>{body}{cap(top, 110, top_size)}{cap(bottom, H - 50, bottom_size)}</svg>')


MEMES = {}

# ── harness: the agent found the query, then handed in the number ──
MEMES["meme_88"] = frame(f'''
<g transform="rotate(-4 800 520)">
<rect x="520" y="200" width="620" height="640" rx="8" fill="#fbfaf5" stroke="#c9c4b5" stroke-width="3"/>
{"".join(f'<line x1="560" y1="{y}" x2="1100" y2="{y}" stroke="#d9e6f2" stroke-width="3"/>' for y in range(300, 820, 46))}
{label(560, 262, "Q: Gold cards with OWNER disposition?", 25, "#14161b", "start", 700)}
{label(560, 350, "Turn 4: SELECT COUNT(*) FROM card", 24, "#5c626f", "start", 500, "Menlo, monospace")}
{label(560, 384, "  WHERE type='gold' AND disp_id IN", 24, "#5c626f", "start", 500, "Menlo, monospace")}
{label(560, 418, "  (... disp WHERE type='OWNER')", 24, "#5c626f", "start", 500, "Menlo, monospace")}
{label(560, 452, "  → 88  ✓", 24, "#2F7D5C", "start", 700, "Menlo, monospace")}
{label(560, 505, "Final answer:", 34, "#14161b", "start", 700)}
<text x="820" y="712" text-anchor="middle" font-family="'Comic Sans MS', 'Marker Felt', cursive" font-size="210" fill="#14161b">88</text>
<ellipse cx="820" cy="640" rx="170" ry="112" fill="none" stroke="#D400BC" stroke-width="8"/>
<g transform="rotate(-14 900 740)"><rect x="700" y="700" width="420" height="86" rx="10" fill="none" stroke="#C0392B" stroke-width="8"/>
<text x="910" y="762" text-anchor="middle" font-family="{FONT}" font-size="54" fill="#C0392B">SYNTAX ERROR</text></g>
</g>
{robot(170, 470, 1.25)}
''', "FOUND THE RIGHT QUERY ON TURN 4", "THEN HANDED IN JUST &#8216;88&#8217;")

# ── prompt: two teachers, same failures ──
def board(x, lines, mono=False):
    fam = "Menlo, monospace" if mono else "'Marker Felt', 'Comic Sans MS', cursive"
    t = "".join(label(x + 30, 330 + i * 62, l, 34 if not mono else 29, "#f2f2ea", "start", 500, fam) for i, l in enumerate(lines))
    return f'<rect x="{x}" y="230" width="640" height="420" rx="10" fill="#2c4a3a" stroke="#8a6a3d" stroke-width="16"/>{t}'


MEMES["meme_teachers"] = frame(f'''
{board(90, ["Understand the question fully.", "Use correct join logic.", "Avoid redundant joins.", "Prefer simplicity and precision.", "Return exactly what is asked."])}
{board(870, ["superhero has no race column.", "cards.setCode = sets.code", "satscores.cds = schools.CDSCode", "bond_type '#' is triple", "C3 is not in Examination."], mono=True)}
{label(410, 705, "Qwen3-235B as teacher", 40, "#cfd3da")}
{label(1190, 705, "Claude as teacher", 40, "#cfd3da")}
{label(410, 800, "test: −2.3 points", 64, "#ff8a8a", weight=800)}
{label(1190, 800, "test: +2.7 points", 64, "#7fe0b0", weight=800)}
''', "SAME FAILURES, TWO TEACHERS", "ADVICE VS. FACTS ABOUT THE DATABASE", 74, 64)

# ── prompt: the 6-question gate ──
MEMES["meme_gate"] = frame(f'''
<rect x="200" y="260" width="520" height="440" rx="18" fill="#1f2a36" stroke="#2196C9" stroke-width="5"/>
{label(460, 330, "The 6-question gate", 42, "#BFE3F4", weight=800)}
{"".join(f'<rect x="{250 + (i % 3) * 145}" y="{380 + (i // 3) * 140}" width="120" height="110" rx="12" fill="#2c3a48"/>' + label(310 + (i % 3) * 145, 452 + (i // 3) * 140, "✓", 64, "#7fe0b0", weight=800) for i in range(6))}
{label(460, 750, "45 prompts got through", 46, "#fff", weight=800)}
<line x1="760" y1="480" x2="880" y2="480" stroke="#fff" stroke-width="8"/><path d="M880 455 L920 480 L880 505 Z" fill="#fff"/>
<rect x="950" y="260" width="460" height="440" rx="18" fill="#1f2a36" stroke="#D400BC" stroke-width="5"/>
{label(1180, 330, "300 validation questions", 34, "#f3b8ea", weight=800)}
{label(1180, 450, "39 worse than", 58, "#ff8a8a", weight=800)}
{label(1180, 520, "the seed prompt", 46, "#ff8a8a", weight=700)}
{label(1180, 620, "5 better · 1 tie", 46, "#7fe0b0", weight=700)}
''', "PASSED A 6-QUESTION TEST: 45 PROMPTS", "BEAT THE SEED ON 300 QUESTIONS: 5")

# ── memory: label-free notes ──
notes = []
for i in range(8):
    y = 300 + i * 66
    bad = i in (2, 5)
    notes.append(label(560, y, f"Q{i + 1}: … → SELECT … ", 30, "#14161b", "start", 500, "Menlo, monospace"))
    notes.append(label(1060, y + 4, "✗" if bad else "✓", 46, "#C0392B" if bad else "#2F7D5C", weight=800))
MEMES["meme_notes"] = frame(f'''
<rect x="500" y="190" width="640" height="660" rx="12" fill="#fbfaf5" stroke="#c9c4b5" stroke-width="3"/>
<rect x="500" y="190" width="40" height="660" fill="#D400BC" opacity=".85"/>
{label(820, 250, "NOTES TO SELF (trust me)", 38, "#14161b", weight=800)}
{"".join(notes)}
{robot(190, 470, 1.15)}
{label(1360, 430, "393 right", 54, "#7fe0b0", weight=800)}
{label(1360, 520, "137 wrong", 54, "#ff8a8a", weight=800)}
''', "LABEL-FREE MEMORY: 530 NOTES TO SELF", "137 OF THEM CONFIDENTLY WRONG")

# ── router: escalations ──
MEMES["meme_escalate"] = frame(f'''
<rect x="140" y="560" width="560" height="260" rx="14" fill="#1f2a36" stroke="#2196C9" stroke-width="5"/>
{label(420, 620, "Intern (4B) · 0.15× cost", 38, "#BFE3F4", weight=800)}
{label(420, 700, "already right on 44", 40, "#7fe0b0", weight=700)}
{label(420, 760, "of the 167 it sent up", 34, "#cfd3da", weight=500)}
<rect x="900" y="220" width="560" height="260" rx="14" fill="#2a2a2a" stroke="#cfd3da" stroke-width="5" stroke-dasharray="16 10"/>
{label(1180, 285, "Senior (235B) · 1.05× cost", 38, "#fff", weight=800)}
{label(1180, 365, "fixed 79 of the 167", 40, "#7fe0b0", weight=700)}
{label(1180, 425, "net gain: 79 − 44 = 35", 36, "#f3b8ea", weight=700)}
<path d="M710 640 C 820 640, 820 400, 890 380" stroke="#fff" stroke-width="8" fill="none"/><path d="M880 355 L920 375 L885 405 Z" fill="#fff"/>
{label(640, 500, "167 questions", 36, "#fff", weight=700)}
''', "SENT 167 QUESTIONS UPSTAIRS", "THE INTERN HAD ALREADY SOLVED 44 OF THEM")

# ── verifier: confidently wrong ──
MEMES["meme_judge"] = frame(f'''
<rect x="200" y="300" width="560" height="380" rx="16" fill="#fbfaf5"/>
{label(480, 370, "Sample 4's answer", 40, "#14161b", weight=800)}
<text x="480" y="560" text-anchor="middle" font-family="Inter, Arial" font-weight="900" font-size="170" fill="#C0392B">68</text>
{label(480, 640, "joined card_id to disp_id (wrong key)", 28, "#5c626f", weight=600)}
<rect x="940" y="250" width="440" height="300" rx="16" fill="#fff" stroke="#D400BC" stroke-width="10"/>
<text x="1160" y="470" text-anchor="middle" font-family="Inter, Arial" font-weight="900" font-size="170" fill="#D400BC">1.00</text>
<rect x="1135" y="550" width="50" height="190" fill="#8a6a3d"/>
{label(1160, 800, "verifier's score", 40, "#f3b8ea", weight=700)}
''', "CORRECT ANSWER: 88", "VERIFIER: 100% SURE ABOUT 68")

# ── weights vs harness ──
MEMES["meme_weights"] = frame(f'''
<rect x="110" y="230" width="640" height="520" rx="18" fill="#1f2a36" stroke="#7A2E73" stroke-width="6"/>
{"".join(f'<rect x="{150 + (i % 16) * 35}" y="{280 + (i // 16) * 35}" width="26" height="26" rx="4" fill="#D400BC" opacity="{0.35 + 0.6 * ((i * 37) % 11) / 10:.2f}"/>' for i in range(16 * 8))}
{label(430, 620, "66,060,288 new weights", 42, "#fff", weight=800)}
{label(430, 680, "14 minutes on an H100", 36, "#cfd3da", weight=600)}
<rect x="880" y="300" width="600" height="300" rx="6" fill="#FFE98A" transform="rotate(3 1180 450)"/>
<g transform="rotate(3 1180 450)">{label(1180, 400, "Put the SQL query inside", 40, "#14161b", weight=700, family="'Marker Felt', 'Comic Sans MS', cursive")}
{label(1180, 460, "&lt;final&gt;, never the value", 40, "#14161b", weight=700, family="'Marker Felt', 'Comic Sans MS', cursive")}
{label(1180, 520, "it returned.", 40, "#14161b", weight=700, family="'Marker Felt', 'Comic Sans MS', cursive")}</g>
{label(1180, 690, "one sentence in the harness", 38, "#cfd3da", weight=600)}
''', "FINE-TUNING 66 MILLION WEIGHTS: +1.3 POINTS", "ONE SENTENCE IN THE HARNESS: +34.2 POINTS", 66, 66)


for name, svg in MEMES.items():
    src = f"{TMP}/{name}.html"
    open(src, "w").write(f'<!doctype html><html><body style="margin:0;background:#14161b">{svg}</body></html>')
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--window-size={W},{H}",
                    f"--screenshot={OUT}/{name}.png", src], check=True, capture_output=True)
    print("wrote", f"{OUT}/{name}.png")
