"""Classify Arabic text with the trained model: python src/predict.py "نص الخبر هنا" """
import sys, torch
sys.path.insert(0, "src")
from prepare_data import normalize, LEAD_WORDS
from common import LABELS
from model import TextCNN

MAXLEN = 40
ck = torch.load("results/model.pt")
vocab = ck["vocab"]
model = TextCNN(len(vocab) + 2, len(LABELS)); model.load_state_dict(ck["state"]); model.eval()

def predict(text: str):
    words = normalize(text).split()[:LEAD_WORDS]
    x = torch.zeros(1, MAXLEN, dtype=torch.long)
    ids = [vocab.get(w, 1) for w in words][:MAXLEN]
    x[0, :len(ids)] = torch.tensor(ids)
    with torch.no_grad():
        p = torch.softmax(model(x), 1)[0]
    return sorted(zip(LABELS, p.tolist()), key=lambda t: -t[1])

if __name__ == "__main__":
    for label, p in predict(" ".join(sys.argv[1:]))[:3]:
        print(f"{label:11s} {p:.2f}")
