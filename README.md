# Arabic news topic classifier (PyTorch)

A small deep-learning project: classify the opening 30 words of an Arabic news article into one of 7 topics
(sports, politics, economy, health, technology, culture, religion). It trains on CPU in about 70 seconds.

Built with AI assistance (an AI assistant wrote and ran the code with the repo owner directing the work).

## What is in here
- `src/prepare_data.py` builds a balanced dataset (4,000 leads per class, 28,000 total) from a public Arabic news corpus, with light Arabic text normalisation (diacritics, alef/yaa/taa-marbuta forms, punctuation).
- `src/train.py` trains a **TextCNN in PyTorch** (embedding 128, kernel sizes 2/3/4, 128 filters each, dropout 0.5, AdamW, 8 epochs, best epoch picked on validation accuracy). 4,433,159 parameters.
- `src/baseline.py` is a TF-IDF + logistic regression baseline (scikit-learn) on the same split.
- `src/predict.py` classifies any text with the trained model.
- `notebooks/arabic_news_classifier.ipynb` runs the whole pipeline with outputs saved.
- `results/` holds metrics, plots and the trained weights.

## Results (test set, 2,800 held-out leads, fixed seed 7)
| Model | Accuracy | Macro F1 |
|---|---|---|
| TF-IDF + logistic regression | 0.945 | 0.946 |
| PyTorch TextCNN | 0.921 | 0.922 |

The simple baseline beats the neural network here. With 22,400 training examples and short inputs, bag-of-words features are hard to beat, and the TextCNN overfits (train loss keeps falling, validation accuracy flattens near 92.6%). I report this as is. Likely next steps: pretrained Arabic embeddings or a fine-tuned Arabic BERT, which need more compute than this CPU setup.

Per-class results for the TextCNN:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| sports | 0.99 | 0.95 | 0.97 |
| politics | 0.94 | 0.91 | 0.93 |
| economy | 0.93 | 0.93 | 0.93 |
| health | 0.95 | 0.95 | 0.95 |
| technology | 0.86 | 0.92 | 0.89 |
| culture | 0.89 | 0.89 | 0.89 |
| religion | 0.89 | 0.89 | 0.89 |

![confusion matrix](results/confusion_matrix.png)

## Run it
```bash
pip install -r requirements.txt
export PYTHONPATH=src
python src/baseline.py
python src/train.py
python src/predict.py "فاز الفريق بنتيجة هدفين مقابل هدف في المباراة النهائية للدوري"
```
`data/leads.jsonl` is included. To rebuild it, run `python src/prepare_data.py` (downloads about 315 MB).

## Limits and honesty notes
- Data: Mohamed-almansop/Arabic-Multidomain-News-Dataset on Hugging Face (its card lists the MIT license; the original news sources are not documented there). Labels come from the corpus and were not manually checked.
- The model sees only the first 30 words, not full articles or real headlines. The corpus has no headline field.
- Only 7 of the corpus's 20 categories were used, balanced by sampling. Real-world topic mix is not balanced.
- Single run, single seed, one split. No confidence intervals.

## License
MIT, see LICENSE. The dataset keeps its own license (see above).
