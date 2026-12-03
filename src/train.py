"""Train a small TextCNN in PyTorch on Arabic news leads (CPU only)."""
import json, time, collections
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model import TextCNN
from common import load, split, set_seed, LABELS

MAXLEN, EMB, FILTERS, EPOCHS, BATCH = 40, 128, 128, 8, 64
set_seed()
torch.set_num_threads(2)

(trx, try_), (vax, vay), (tex, tey) = split(*load())
freq = collections.Counter(w for t in trx for w in t.split())
vocab = {w: i + 2 for i, (w, c) in enumerate(freq.most_common()) if c >= 2}   # 0=pad, 1=unk

def encode(texts):
    out = torch.zeros(len(texts), MAXLEN, dtype=torch.long)
    for i, t in enumerate(texts):
        ids = [vocab.get(w, 1) for w in t.split()][:MAXLEN]
        out[i, :len(ids)] = torch.tensor(ids)
    return out

Xtr, Xva, Xte = encode(trx), encode(vax), encode(tex)
Ytr, Yva, Yte = map(torch.tensor, (try_, vay, tey))

model = TextCNN(len(vocab) + 2, len(LABELS))
opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)

def evaluate(X, Y):
    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(X[i:i + 512]).argmax(1) for i in range(0, len(X), 512)])
    return pred.numpy()

history, best, t0 = [], 0.0, time.time()
for ep in range(1, EPOCHS + 1):
    model.train()
    perm = torch.randperm(len(Xtr))
    total = 0.0
    for i in range(0, len(perm), BATCH):
        b = perm[i:i + BATCH]
        opt.zero_grad()
        loss = F.cross_entropy(model(Xtr[b]), Ytr[b])
        loss.backward(); opt.step()
        total += loss.item() * len(b)
    va_acc = accuracy_score(Yva.numpy(), evaluate(Xva, Yva))
    history.append({"epoch": ep, "train_loss": total / len(Xtr), "val_acc": va_acc})
    print(history[-1], flush=True)
    if va_acc > best:
        best = va_acc
        torch.save({"state": model.state_dict(), "vocab": vocab}, "results/model.pt")

ck = torch.load("results/model.pt")
model.load_state_dict(ck["state"])
pred = evaluate(Xte, Yte)
res = {"model": "textcnn_pytorch", "params": sum(p.numel() for p in model.parameters()),
       "train_seconds": round(time.time() - t0), "best_val_acc": best,
       "test_accuracy": accuracy_score(tey, pred), "test_macro_f1": f1_score(tey, pred, average="macro"),
       "n_train": len(Xtr), "n_val": len(Xva), "n_test": len(Xte), "history": history,
       "report": classification_report(tey, pred, target_names=LABELS, output_dict=True)}
json.dump(res, open("results/textcnn.json", "w"), indent=2)
print({k: v for k, v in res.items() if k not in ("history", "report")})

cm = confusion_matrix(tey, pred)
fig, ax = plt.subplots(figsize=(6, 5))
ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(len(LABELS)), LABELS, rotation=45, ha="right"); ax.set_yticks(range(len(LABELS)), LABELS)
for i in range(len(LABELS)):
    for j in range(len(LABELS)):
        ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title("TextCNN confusion matrix (test set)")
fig.tight_layout(); fig.savefig("results/confusion_matrix.png", dpi=130)
fig, ax = plt.subplots(figsize=(5, 3.2))
ax.plot([h["epoch"] for h in history], [h["val_acc"] for h in history], marker="o")
ax.set_xlabel("epoch"); ax.set_ylabel("validation accuracy"); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig("results/val_accuracy.png", dpi=130)
