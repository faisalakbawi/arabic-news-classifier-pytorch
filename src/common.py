import json, random
import numpy as np

SEED = 7
LABELS = ["sports", "politics", "economy", "health", "technology", "culture", "religion"]

def load(path="data/leads.jsonl"):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    return [r["text"] for r in rows], [LABELS.index(r["label"]) for r in rows]

def split(texts, labels):
    """Stratified 80/10/10 split with a fixed seed."""
    rng = random.Random(SEED)
    idx = {k: [] for k in range(len(LABELS))}
    for i, y in enumerate(labels):
        idx[y].append(i)
    tr, va, te = [], [], []
    for ids in idx.values():
        rng.shuffle(ids)
        a, b = int(len(ids) * 0.8), int(len(ids) * 0.9)
        tr += ids[:a]; va += ids[a:b]; te += ids[b:]
    pick = lambda ids: ([texts[i] for i in ids], [labels[i] for i in ids])
    return pick(tr), pick(va), pick(te)

def set_seed():
    import torch
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
