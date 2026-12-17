"""Reference point: what if you CAN touch the weights?

Rejection-sampling fine-tuning (expert iteration / STaR / ReST): sample the agent on
the POOL, keep only the trajectories the reward marked correct, and fine-tune a LoRA
adapter on the agent's own winning turns. One step of policy improvement with a 0/1
reward, the simplest form of RL on weights.
"""
from __future__ import annotations

import math
import random
import time

from .agent import PROTOCOL_HINT, SEED_SYSTEM_PROMPT, _nudge, build_messages  # noqa: F401


def rebuild_conversation(task: dict, traj: dict, root: str) -> list[dict] | None:
    """Re-create the exact chat the harness produced for a trajectory (seed prompt, default harness)."""
    msgs = build_messages(task, SEED_SYSTEM_PROMPT, root)
    turns = traj["turns"]
    for k, s in enumerate(turns):
        if s["action"] == "context_overflow":
            return None
        msgs.append({"role": "assistant", "content": s["assistant"]})
        last = k == len(turns) - 1
        if s["action"] == "final":
            break
        if last:
            return None
        if s["action"] == "sql":
            msgs.append({"role": "user", "content": f"Result:\n{s['observation']}" + _nudge(k)})
        elif s["action"] == "final_rejected":
            msgs.append({"role": "user", "content": (
                f"Your final query could not run:\n{s['observation']}\n"
                "Put a runnable SQLite query inside <final>, not the value it returns. Fix it and submit again." + _nudge(k))})
        else:
            msgs.append({"role": "user", "content": "Format error: reply with exactly one <sql>...</sql> or <final>...</final>." + _nudge(k)})
    return msgs


def select_trajectories(trajs: list[dict], per_question: int = 2, seed: int = 0) -> list[dict]:
    """Correct trajectories that ended in a real <final>, at most `per_question` distinct final queries each."""
    rng = random.Random(seed)
    by_q: dict[int, list[dict]] = {}
    for t in trajs:
        if t["correct"] and t["final_source"] == "final":
            by_q.setdefault(t["qid"], []).append(t)
    out = []
    for q, ts in by_q.items():
        rng.shuffle(ts)
        seen = set()
        for t in ts:
            key = " ".join((t["final_sql"] or "").split()).lower()
            if key in seen:
                continue
            seen.add(key)
            out.append(t)
            if len(seen) >= per_question:
                break
    return out


def encode(tok, msgs: list[dict], max_len: int):
    """Token ids + labels where only assistant turns are trained on."""
    full = tok.apply_chat_template(msgs, tokenize=False)
    spans = []
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        pre = tok.apply_chat_template(msgs[:i], tokenize=False, add_generation_prompt=True)
        upto = tok.apply_chat_template(msgs[:i + 1], tokenize=False)
        if not full.startswith(pre) or not full.startswith(upto):
            return None
        spans.append((len(pre), len(upto)))
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    if len(ids) > max_len:
        return None
    labels = [tid if any(a <= s < b for a, b in spans) else -100 for tid, (s, _) in zip(ids, enc["offset_mapping"])]
    return ids, labels


def train_lora(model_id: str, convs: list[list[dict]], out_dir: str, epochs: int = 2, lr: float = 1e-4,
               rank: int = 32, accum: int = 16, max_len: int = 8192, log=print) -> dict:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    data = [e for e in (encode(tok, c, max_len) for c in convs) if e is not None]
    log(f"encoded {len(data)}/{len(convs)} conversations; mean len {sum(len(d[0]) for d in data) / len(data):.0f} tokens")
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    total = math.ceil(len(data) * epochs / accum)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, total // 20)) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    model.train()
    rng, step, t0, run_loss = random.Random(0), 0, time.time(), []
    for ep in range(epochs):
        order = list(range(len(data)))
        rng.shuffle(order)
        for k, i in enumerate(order):
            ids, labels = data[i]
            x = torch.tensor([ids], device="cuda")
            y = torch.tensor([labels], device="cuda")
            loss = model(input_ids=x, labels=y).loss / accum
            loss.backward()
            run_loss.append(loss.item() * accum)
            if (k + 1) % accum == 0 or k == len(order) - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(), sched.step(), opt.zero_grad()
                step += 1
                if step % 10 == 0:
                    log(f"epoch {ep} step {step}/{total} loss {sum(run_loss[-160:]) / len(run_loss[-160:]):.4f} {time.time() - t0:.0f}s")
    model.save_pretrained(out_dir)
    return {"n_examples": len(data), "steps": step, "secs": round(time.time() - t0),
            "final_loss": sum(run_loss[-200:]) / max(1, len(run_loss[-200:]))}
