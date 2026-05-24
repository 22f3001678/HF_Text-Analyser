---
title: HF-Text Sentiment-Category Analysis
emoji: 🏆
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.33.0
python_version: '3.13'
app_file: app.py
pinned: false
license: mit
short_description: Assignment for Getting Started with HuggingFace Environment.
---

# Smart Text Analyst

A practical NLP app built with HuggingFace Transformers and Gradio.  
Runs entirely on CPU, no GPU required.

## Features

| Tab | Model | What it does |
|-----|-------|-------------|
| Sentiment Analysis | `distilbert-base-uncased-finetuned-sst-2-english` | POSITIVE / NEGATIVE + confidence score |
| Topic Classification | `facebook/bart-large-mnli` | Zero-shot: detect any topic you define, no training needed |
| Batch Feedback Analyser | DistilBERT | Score multiple feedback lines at once |

## Running locally

```bash
pip install -r requirements.txt
python app.py
```

App opens at http://localhost:7860

## Deploying to HuggingFace Spaces

1. Create a new Space at https://huggingface.co/spaces
2. Choose **Gradio** as the SDK
3. Upload `app.py`, `requirements.txt`, and `README.md`
4. The Space builds automatically — first run downloads the models (~250 MB total)

## Models used

- **DistilBERT SST-2** — 66M params, fine-tuned on Stanford Sentiment Treebank
- **BART-large-MNLI** — 400M params, fine-tuned on MultiNLI for zero-shot classification

Both models are downloaded automatically from HuggingFace Hub on first run.
=======
