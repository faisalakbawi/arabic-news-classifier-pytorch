"""Classical baseline: TF-IDF + logistic regression (scikit-learn). Same split as the PyTorch model."""
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from common import load, split

(trx, try_), _, (tex, tey) = split(*load())
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
clf = LogisticRegression(max_iter=1000).fit(vec.fit_transform(trx), try_)
pred = clf.predict(vec.transform(tex))
res = {"model": "tfidf_logreg", "test_accuracy": accuracy_score(tey, pred),
       "test_macro_f1": f1_score(tey, pred, average="macro")}
print(res)
json.dump(res, open("results/baseline.json", "w"), indent=2)
