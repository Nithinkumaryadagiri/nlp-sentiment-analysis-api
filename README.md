# NLP Sentiment Analysis API
Learning project: classify review/social text as positive/negative/neutral and serve it as an API, used for brand monitoring and customer feedback.
## Run
```bash
python3 demo.py
python3 -m unittest discover -s tests -v
# API: python3 -c "from src.sentiment import serve; serve(8000)"
# curl -X POST localhost:8000/sentiment -H "Content-Type: application/json" -d '{"text":"I love this product"}'
```
No dependencies, Python 3.10+ standard library only.
## What it does
- Tokenisation, multinomial Naive Bayes from scratch with Laplace smoothing, calibrated-ish confidence via softmax of log scores
- JSON HTTP API: `GET /health`, `POST /sentiment`
## Learning notes
- Naive Bayes works in log space to avoid underflow; smoothing (+1) handles unseen words.
- Bag-of-words ignores word order/negation ("not good") - know the limitation, then upgrade to TF-IDF + logistic regression or transformers (BERT).
- Production: train on labelled reviews, track per-class F1, handle sarcasm/multilingual text, add FastAPI + Docker.
## Structure
`src/sentiment.py` · `demo.py` · `tests/test_sentiment.py`
