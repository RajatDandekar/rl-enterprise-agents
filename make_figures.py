"""Concept figures with PaperBanana (concepts only; every measured number lives in analyze.py).

    GOOGLE_API_KEY=... .venv-pb/bin/python make_figures.py [name ...]
Writes site/concepts/<name>.png. The STYLE block is the Vizuara white-editorial register,
verbatim, with this project's semantic colour table substituted.
"""
import asyncio
import shutil
import sys

from paperbanana import DiagramType, GenerationInput, PaperBananaPipeline
from paperbanana.core.config import Settings

STYLE = """Refined editorial diagram for a serious research publication — the visual
register of a Financial Times or Economist explainer, not a poster. Pure white
background. Restrained use of a brand palette as clean flat fills: blue
(#2196C9) for the frozen language-model agent, its databases and its tools; magenta (#D400BC) for the
part of the system that learns (a prompt, a memory, a router, a verifier, an adapter); warm amber (#E39A3E) for rewards and the feedback signal;
near-black (#1F1E1A) for text and for the large expensive model, drawn with a dashed outline; light grey (#9AA1AC) for the naive baseline,
discarded items and secondary shapes; green (#2F7D5C) only for a correct final answer. Typography is QUIET and PROFESSIONAL:
medium-weight sans-serif, sentence case only — absolutely NO ALL-CAPS words,
no shouting, no oversized numbers, no heavy black banners. Labels modest in
size, the way a caption sits under a chart. Thin precise strokes (1.5-2px),
plenty of white space, generous margins, elements aligned to a clean grid.
Flat vector, no gradients, no 3D, no drop shadows. Calm, precise and
expensive — a diagram a researcher would be happy to put in a paper. Every
word spelled correctly. Do not render any measurement numbers or percentages:
concepts only."""

FIGS = {
    "hero": """A wide overview diagram titled 'Train the harness, not the model'. In the centre, a blue rounded box labelled
'Frozen agent (weights locked)' with a small padlock icon, connected by thin arrows to two small blue database cylinders labelled 'company data'.
Around the agent sit five small magenta components, each with a short label: 'prompt' (a sheet of text feeding into the agent),
'memory' (a small card index of past solved tasks feeding into the agent), 'router' (a fork before the agent that can send a task to a
dashed near-black box labelled 'large model'), 'verifier' (a check mark gate after the agent that picks among several answer cards),
and 'adapter' (a thin magenta layer clipped onto the side of the agent). A business question enters on the left; one green answer leaves on the right.
A thin amber dotted line runs along the bottom labelled 'reward: was the answer right?' with amber arrows rising into each of the five magenta parts.""",
    "gepa_loop": """A left-to-right loop with four steps. Step one, a magenta sheet labelled 'current prompt'. Step two, a blue box labelled
'frozen agent runs a few tasks', producing three small trace cards, two marked with a grey cross and one with a green check.
Step three, a near-black dashed box labelled 'teacher model reads the traces and the correct answers' with an amber note icon labelled 'feedback'.
Step four, a magenta sheet labelled 'rewritten prompt' passing through a small gate labelled 'keep only if it scores higher'. A curved arrow returns from
the gate to step one. Beside the loop, a small stack of magenta sheets labelled 'pool of best prompts'.""",
    "router_loop": """A decision diagram. On the left a question card. It goes first to a blue box labelled 'small frozen agent' which produces an
answer card. Then a magenta diamond labelled 'router' looks at the question and the answer. Two branches leave the diamond: the upper branch labelled
'keep' goes straight to the output; the lower branch labelled 'escalate' goes to a dashed near-black box labelled 'large model', drawn bigger, with a small
coin stack icon to suggest higher cost. Both branches meet at an output. An amber arrow labelled 'reward: correct minus the price of compute' returns
from the output to the router diamond.""",
    "verifier_loop": """A best-of-N selection diagram. A blue box labelled 'frozen agent' fans out into five answer cards stacked vertically, each card
showing a tiny table icon. Each card passes a magenta magnifying-glass component labelled 'verifier' that assigns it a small horizontal magenta bar of a
different length (no numbers). Cards with matching tables are grouped with a thin bracket. The group with the longest combined bars flows to a single
green answer card on the right. One card with a long grey bar but a wrong table is shown being set aside in grey.""",
    "memory_loop": """An experience-memory diagram. On the left, a magenta card-index box labelled 'memory of solved tasks', containing small cards,
each card showing a question line and a query line, each with a small amber check mark meaning the reward approved it. A new question card arrives at the top.
A thin magenta arrow labelled 'retrieve similar' pulls three cards out of the index. The new question and the three cards together enter a blue box labelled
'frozen agent'. Its answer goes to an amber reward check; a dotted magenta arrow labelled 'if correct, store it' returns the new solved card into the index.""",
    "harness_loop": """A diagram of an agent harness as a loop. A blue box labelled 'frozen agent' on the left. Arrows to a central rounded rectangle labelled
'harness' that contains three small labelled slots in a column: 'tools: run a query', 'turn budget', 'check the final answer'. From the harness, an arrow goes to a
blue database cylinder labelled 'database' and returns with a small result table. A small grey card labelled 'a value instead of a query' is stopped at the
'check the final answer' slot with an amber return arrow labelled 'error shown, try again' back to the agent. A green answer card exits on the right.""",
    "rft_loop": """A rejection-sampling fine-tuning diagram. A blue box labelled 'agent' produces many trajectory strips (thin horizontal lines with small
nodes), several in grey with a cross and a few with an amber check. A filter funnel labelled 'keep only rewarded trajectories' passes only the checked strips.
They flow into a thin magenta layer labelled 'small adapter' attached to the agent box, drawn as a second copy of the agent on the right labelled 'agent plus adapter'.
A curved arrow labelled 'repeat' returns to the start.""",
}


async def make(name, out_tmp):
    settings = Settings(vlm_model="gemini-3.5-flash", image_model="gemini-3-pro-image-preview",
                        refinement_iterations=2, output_dir=f"{out_tmp}/{name}")
    r = await PaperBananaPipeline(settings=settings).generate(
        GenerationInput(source_context=FIGS[name], communicative_intent=STYLE, diagram_type=DiagramType.METHODOLOGY))
    shutil.copy(r.image_path, f"site/concepts/{name}.png")
    print("done", name, flush=True)


async def main(names):
    sem = asyncio.Semaphore(3)

    async def one(n):
        async with sem:
            try:
                await make(n, "pb_out")
            except Exception as e:  # keep the others going
                print("FAILED", n, type(e).__name__, str(e)[:300], flush=True)

    await asyncio.gather(*(one(n) for n in names))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:] or list(FIGS)))
