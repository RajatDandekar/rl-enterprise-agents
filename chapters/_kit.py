# Teaching-style helpers, exec'd inside build_site.py's namespace (so Q, GOLD, load, esc, pct ... are in scope).
# Colour code, the same as on Rajat's board:
#   magenta .key / .result  = the result, the number to remember
#   blue    .think / .analogy = the insight, the analogy, the caveat
#   green   .lbl            = labels on drawings and traces

STYLE_EXTRA += """
h2.part{font-size:28px;margin:72px 0 10px;text-decoration:underline wavy rgba(212,0,188,.55);text-decoration-thickness:1.5px;text-underline-offset:8px}
h3.phase{font-size:19px;margin:30px 0 6px}
.qline{font-weight:650;margin:26px 0 4px;font-size:17.5px}
.key{color:var(--mag);font-weight:650;text-decoration:underline wavy rgba(212,0,188,.45);text-decoration-thickness:1px;text-underline-offset:5px}
p.key{font-size:18.5px;margin:18px 0}
.think,.result{border-radius:10px;padding:13px 18px;margin:18px 0}
.think{border-left:4px solid var(--blue);background:#EEF7FC;color:#14587A}
.result{border-left:4px solid var(--mag);background:#FDF0FB}
.think .k,.result .k{display:block;font-family:'JetBrains Mono',monospace;font-size:11.5px;letter-spacing:.16em;text-transform:uppercase;margin-bottom:4px}
.think .k{color:var(--blue)} .result .k{color:var(--mag)}
.result p,.think p{margin:6px 0}
.analogy{color:#1B7AA5;font-size:17.5px;margin:22px 0 10px}
.analogy:before{content:"Analogy. ";font-weight:700}
.stars{text-align:center;letter-spacing:.7em;color:var(--grey);margin:46px 0 10px;font-size:20px}
figure.meme{margin:12px auto 0;text-align:center} figure.meme img{max-width:640px;width:100%;border-radius:12px;border:none;box-shadow:var(--shadow)}
table.calc td:first-child{font-family:'JetBrains Mono',monospace;font-size:13.5px}
table.calc td.n{white-space:nowrap}
.lbl{color:var(--green);font-weight:600}
.trace{border:1px solid var(--line);border-radius:12px;padding:12px 16px 8px;margin:14px 0;background:#fff}
.trace .th{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;font-size:14px;margin-bottom:6px}
.trace .th b{font-size:15px}
.trace ol{margin:0;padding-left:0;list-style:none;counter-reset:t}
.trace li{counter-increment:t;position:relative;padding:5px 0 5px 64px;border-top:1px dashed var(--line);font-size:13px}
.trace li:before{content:"turn " counter(t);position:absolute;left:0;top:6px;font-family:'JetBrains Mono',monospace;font-size:11.5px;color:var(--green)}
.trace code{background:none;border:none;padding:0;font-size:12.5px;white-space:pre-wrap;word-break:break-word}
.trace .obs{color:var(--mut);font-family:'JetBrains Mono',monospace;font-size:12px}
.trace li.final code{color:var(--mag)}
.trace .v{font-weight:700} .trace .v.ok{color:var(--green)} .trace .v.no{color:#A8402F}
.ledger{counter-reset:l;list-style:none;padding:0}
.ledger li{counter-increment:l;position:relative;padding:10px 14px 10px 50px;margin:8px 0;border:1px solid #CFE6F3;background:#F5FAFD;border-radius:10px}
.ledger li:before{content:counter(l);position:absolute;left:14px;top:10px;width:24px;height:24px;border-radius:50%;background:var(--blue);color:#fff;font-size:13px;font-weight:700;display:flex;align-items:center;justify-content:center}
.ledger li i{color:#1B7AA5;font-style:normal;font-weight:600}
.parts{border:1px solid var(--line);border-radius:12px;padding:12px 18px;margin:22px 0;background:var(--soft);font-size:15.5px}
.parts ol{margin:6px 0 0;padding-left:20px}
.ex{border:1px solid var(--line);border-left:4px solid var(--amber);border-radius:10px;padding:12px 16px;margin:16px 0;background:#FFFBF4;font-size:15.5px}
.ex code{font-size:12.5px}
"""

RUN = 139  # the running example: one question, followed through every chapter


def run_of(tag, q=RUN, sample=None):
    for t in load(tag):
        if t["qid"] == q and (sample is None or t["sample"] == sample):
            return t
    return None


def part(n, title, anchor=""):
    return f'<h2 class="part"{f" id={chr(34)}{anchor}{chr(34)}" if anchor else ""}>Part {n}: {title}</h2>'


def qline(text):
    return f'<p class="qline">{text}</p>'


def key(text):
    return f'<p class="key">{text}</p>'


def think(body, k="Think about it"):
    return f'<div class="think"><span class="k">{k}</span>{body}</div>'


def result(body, k="The result"):
    return f'<div class="result"><span class="k">{k}</span>{body}</div>'


def analogy(text):
    return f'<p class="analogy">{text}</p>'


def meme(name, alt):
    return f'<figure class="meme"><img src="memes/{name}.png" alt="{esc(alt)}"></figure>'


STARS = '<div class="stars">* * * * *</div>'


def calc(rows, head=("Calculation", "Result")):
    h = '<table class="calc"><tr>' + "".join(f"<th>{x}</th>" for x in head) + "</tr>"
    for row in rows:
        h += "<tr>" + "".join(f'<td class="{"n" if i == len(row) - 1 else ""}">{c}</td>' for i, c in enumerate(row)) + "</tr>"
    return h + "</table>"


def parts_box(items):
    return '<div class="parts"><b>In this chapter</b><ol>' + "".join(f"<li>{x}</li>" for x in items) + "</ol></div>"


def one_line(s, n=230):
    s = " ".join((s or "").split())
    return s if len(s) <= n else s[:n] + " …"


def obs_short(o):
    """'1 row(s). Columns: COUNT(*)\\n88' -> '1 row: 88'."""
    o = o or ""
    if o.startswith("ERROR"):
        return one_line(o, 90)
    m = re.match(r"(\d+) row\(s\)\. Columns: ([^\n]*)\n?(.*)", o, re.S)
    if not m:
        return one_line(o, 90)
    n, cols, rest = m.groups()
    first = rest.strip().splitlines()[0] if rest.strip() else ""
    if n == "1" and "|" not in first:
        return f"1 row: {first}"
    return f"{n} rows, columns {one_line(cols, 50)}"


def trace(t, label, note="", tokens=True):
    """One real trajectory, rendered from the run file."""
    if t is None:
        return ""
    lis = ""
    for s in t["turns"]:
        body = s.get("sql") or s.get("assistant", "")
        cls = ' class="final"' if s.get("action") == "final" else ""
        tag = "final" if s.get("action") == "final" else s.get("action", "")
        lis += f'<li{cls}><code>{esc(tag)}: {esc(one_line(body))}</code><br><span class="obs">→ {esc(obs_short(s.get("observation")))}</span></li>'
    ok = t["correct"]
    tok = f' · {t["prompt_tokens"] + t["completion_tokens"]:,} tokens' if tokens else ""
    return (f'<div class="trace"><div class="th"><b>{label}</b><span>{len(t["turns"])} turn{"s" if len(t["turns"]) > 1 else ""}{tok} · '
            f'<span class="v {"ok" if ok else "no"}">{"✓ reward 1" if ok else "✗ reward 0"}</span></span></div>'
            + (f'<div class="obs" style="margin-bottom:6px">{note}</div>' if note else "") + f"<ol>{lis}</ol></div>")


def example_box():
    q = Q[RUN]
    return (f'<div class="ex"><b>Question {RUN}</b> (database <code>{q["db_id"]}</code>, a Czech bank): {esc(q["question"])}<br>'
            f'<b>Evidence:</b> {esc(q["evidence"])}<br><b>Correct query:</b> <code>{esc(" ".join(q["gold_sql"].split()))}</code> → <b>{gold_str(RUN)}</b></div>')


def cost_units(t, params):
    return params * (t["prompt_tokens"] + t["completion_tokens"])
