"""Shared page shell for the webinar site (Vizuara white editorial register)."""
from __future__ import annotations

import html

CSS = open("site/_style.css").read()
SITE = "Train the harness, not the model"
PAGES = [("index.html", "Overview"), ("harness.html", "0 · Harness"), ("gepa.html", "1 · Prompt"), ("memory.html", "2 · Memory"),
         ("router.html", "3 · Router"), ("verifier.html", "4 · Verifier"), ("weights.html", "5 · Weights"),
         ("webinar.html", "Webinar"), ("report.pdf", "PDF")]


def esc(s) -> str:
    return html.escape(str(s))


def pct(x, d=1) -> str:
    return f"{x * 100:.{d}f}%"


def pp(x, d=1) -> str:
    return f"{x * 100:+.{d}f} pts"


def ci(t, d=1) -> str:
    m, lo, hi = t
    return f"{m * 100:.{d}f}% <span style='color:var(--mut);font-size:.85em'>[{lo * 100:.{d}f}, {hi * 100:.{d}f}]</span>"


def ci_pp(t, d=1) -> str:
    m, lo, hi = t
    return f"{m * 100:+.{d}f} pts <span style='color:var(--mut);font-size:.85em'>[{lo * 100:+.{d}f}, {hi * 100:+.{d}f}]</span>"


def nav(current: str) -> str:
    return '<nav class="nav">' + "".join(
        f'<a href="{f}"{" class=on" if f == current else ""}>{esc(t)}</a>' for f, t in PAGES) + "</nav>"


def page(fname: str, title_html: str, tag: str, body: str, title_text: str) -> None:
    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(title_text)} — {SITE} · Vizuara AI Labs</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>{CSS}</style></head><body>
{nav(fname)}
<header><div class="wrap">
<h1 class="title">{title_html}</h1>
<p class="tag">{tag}</p>
<p class="authors">Rajat Dandekar</p>
<p class="aff">Vizuara AI Labs · Reinforcement learning for enterprise agent workflows</p>
</div></header>
<div class="wrap">
{body}
</div>
<footer><div class="wrap">Vizuara AI Labs · 2026 · Every number and chart on this site is produced by <code>analyze.py</code> from the Modal run files. Architecture diagrams carry no measurements; memes and traces carry real numbers from the runs.
Built on: BIRD (Li et al., NeurIPS 2023) · GEPA (Agrawal et al., 2025) · LinUCB (Li et al., WWW 2010) · STaR (Zelikman et al., 2022) · LoRA (Hu et al., 2021) · Qwen3 (Qwen team, 2025) · Claude (Anthropic) · vLLM · Modal.</div></footer>
</body></html>"""
    open(f"site/{fname}", "w").write(doc)


REPLAY_CSS = """
.replay{border:1px solid var(--line);border-radius:14px;overflow:hidden;box-shadow:var(--shadow);margin:18px 0}
.replay .bar{display:flex;gap:8px;align-items:center;padding:10px 14px;border-bottom:1px solid var(--line);background:var(--soft);font-size:13.5px;flex-wrap:wrap}
.replay .bar b{margin-right:auto}
.replay button{font:inherit;font-size:13px;border:1px solid var(--line);background:#fff;border-radius:8px;padding:5px 11px;cursor:pointer}
.replay button.on{border-color:var(--mag);color:var(--mag);font-weight:600}
.replay .q{padding:12px 16px;font-size:14.5px;border-bottom:1px solid var(--line)}
.replay .cols{display:grid;grid-template-columns:1fr 1fr}
.replay .col{padding:10px 14px;min-height:260px}
.replay .col + .col{border-left:1px solid var(--line)}
.replay .col h4{margin:2px 0 8px;font-size:13px;letter-spacing:.04em;text-transform:uppercase}
.replay .turn{font-family:'JetBrains Mono',monospace;font-size:12px;white-space:pre-wrap;margin:0 0 8px;padding:8px 10px;border-radius:8px;background:#f6f7f9;border-left:3px solid var(--blue)}
.replay .turn.final{border-left-color:var(--mag)}
.replay .obs{font-family:'JetBrains Mono',monospace;font-size:11.5px;white-space:pre-wrap;color:var(--mut);margin:-4px 0 10px 12px}
.replay .verdict{font-weight:700;font-size:14px;margin-top:6px}
@media(max-width:820px){.replay .cols{grid-template-columns:1fr}.replay .col + .col{border-left:0;border-top:1px solid var(--line)}}
"""

REPLAY_JS = """
<script>
document.querySelectorAll('.replay[data-src]').forEach(async function(el){
  const data=await (await fetch(el.dataset.src)).json();
  let i=0;
  const esc=s=>String(s??'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
  function col(t,label,color){
    let h=`<h4 style="color:${color}">${label}</h4>`;
    if(t.note) h+=`<div class="obs" style="margin:0 0 8px">${esc(t.note)}</div>`;
    t.turns.forEach((s,k)=>{
      const fin=s.action==='final';
      h+=`<div class="turn ${fin?'final':''}">${k+1}. ${fin?'final':esc(s.action)}: ${esc(s.sql||s.assistant)}</div>`;
      if(s.observation) h+=`<div class="obs">→ ${esc(s.observation)}</div>`;
    });
    h+=`<div class="verdict" style="color:${t.correct?'#2F7D5C':'#A8402F'}">${t.correct?'✓ correct':'✗ wrong'} — ${esc(t.final_preview.split('\\n').slice(0,2).join(' · '))}</div>`;
    return h;
  }
  function draw(){
    const r=data.items[i];
    el.innerHTML=`<div class="bar"><b>${esc(data.title)}</b>${data.items.map((_,k)=>`<button class="${k===i?'on':''}" data-k="${k}">${k+1}</button>`).join('')}</div>
      <div class="q"><b>${esc(r.db_id)}</b> · ${esc(r.question)}<br><span style="color:var(--mut);font-size:13px">Evidence: ${esc(r.evidence||'(none)')}</span>${r.gold?`<br><span style="color:var(--mut);font-size:13px">Gold answer: ${esc(r.gold)}</span>`:''}</div>
      <div class="cols"><div class="col">${col(r.a,data.a_label,'#5C626F')}</div><div class="col">${col(r.b,data.b_label,'#D400BC')}</div></div>`;
    el.querySelectorAll('button').forEach(b=>b.onclick=()=>{i=+b.dataset.k;draw();});
  }
  draw();
});
</script>
"""
