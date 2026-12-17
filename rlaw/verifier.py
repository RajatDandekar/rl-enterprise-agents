"""Project 3: a small learned verifier that picks the best of N agent answers.

The verifier is a Qwen3 classifier: (question, evidence, final SQL, result preview)
-> P(correct). It is trained only on POOL questions, labelled by execution match.
Scores on the pool are cross-fitted (2 folds by question) so that downstream users
(the router) never see a score from a model that trained on that question.
"""
from __future__ import annotations

import json
import math
import random


def verifier_text(task: dict, traj: dict) -> str:
    return (
        f"Question: {task['question']}\n"
        f"Evidence: {task['evidence'] or '(none)'}\n"
        f"Database: {task['db_id']}\n"
        f"Final SQL ({traj.get('final_source')}): {traj.get('final_sql') or '(none)'}\n"
        f"Result: {traj.get('final_preview', '')}\n"
        f"Turns used: {traj.get('n_turns')}"
    )


def fold_of(qid: int) -> int:
    return (qid * 2654435761 % 2**32) % 2


def train_and_score(model_id: str, train_items: list[tuple[str, int]], score_items: list[str],
                    epochs: int = 2, lr: float = 2e-5, bs: int = 16, max_len: int = 1024, seed: int = 0,
                    log=print) -> list[float]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(seed)
    random.seed(seed)
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=1, torch_dtype=torch.bfloat16)
    model.config.pad_token_id = tok.pad_token_id
    model.cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * math.ceil(len(train_items) / bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / (0.05 * steps)) * max(0.0, 1 - s / steps))
    pos = sum(y for _, y in train_items) / len(train_items)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos, device="cuda"))
    step = 0
    for ep in range(epochs):
        items = train_items[:]
        random.shuffle(items)
        for i in range(0, len(items), bs):
            chunk = items[i:i + bs]
            enc = tok([t for t, _ in chunk], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to("cuda")
            y = torch.tensor([float(l) for _, l in chunk], device="cuda")
            logits = model(**enc).logits.squeeze(-1).float()
            loss = loss_fn(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            step += 1
            if step % 50 == 0:
                log(json.dumps({"epoch": ep, "step": step, "of": steps, "loss": round(loss.item(), 4)}))
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(score_items), 64):
            enc = tok(score_items[i:i + 64], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to("cuda")
            out += torch.sigmoid(model(**enc).logits.squeeze(-1).float()).tolist()
    return out
