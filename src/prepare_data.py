"""Download the open Arabic news corpus and build a small, balanced lead-sentence dataset.

Source: Mohamed-almansop/Arabic-Multidomain-News-Dataset on Hugging Face (card license: MIT).
The corpus holds full articles. We keep only the first LEAD_WORDS words of each article
(a headline-like lead) so the model has to classify from a very short text.
"""
import csv, os, random, re, sys, urllib.request, json

URL = "https://huggingface.co/datasets/Mohamed-almansop/Arabic-Multidomain-News-Dataset/resolve/main/multisource_news_dataset_arabic.csv"
RAW = "data/raw.csv"
OUT = "data/leads.jsonl"
CLASSES = {"رياضة": "sports", "سياسة": "politics", "اقتصاد": "economy", "صحة": "health",
           "تكنولوجيا": "technology", "ثقافة": "culture", "دين": "religion"}
PER_CLASS = 4000
LEAD_WORDS = 30
SEED = 7

def normalize(t: str) -> str:
    t = re.sub(r"[\u064B-\u0652\u0640]", "", t)          # diacritics, tatweel
    t = re.sub("[إأآا]", "ا", t)
    t = t.replace("ى", "ي").replace("ة", "ه")
    t = re.sub(r"https?://\S+", " ", t)
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()

def main():
    if not os.path.exists(RAW):
        print("downloading raw corpus (~315 MB)...", file=sys.stderr)
        urllib.request.urlretrieve(URL, RAW)
    csv.field_size_limit(10**9)
    random.seed(SEED)
    buckets = {k: [] for k in CLASSES}
    with open(RAW, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            c = row["category"]
            if c in buckets:
                lead = " ".join(normalize(row["text"]).split()[:LEAD_WORDS])
                if len(lead.split()) >= 8:
                    buckets[c].append(lead)
    rows = []
    for ar, en in CLASSES.items():
        items = list(dict.fromkeys(buckets[ar]))        # drop exact duplicate leads
        random.shuffle(items)
        rows += [{"text": t, "label": en} for t in items[:PER_CLASS]]
    random.shuffle(rows)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows to {OUT}")

if __name__ == "__main__":
    main()
