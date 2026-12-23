# Zero-Shot Text Classifier (NLI)

A terminal app that classifies any sentence into a set of labels **without training a model**. It uses a pretrained Natural Language Inference (NLI) model from Hugging Face and the `zero-shot-classification` pipeline.

Current labels: `finance`, `health`, `sports` (easy to change).

## How It Works

Zero-shot classification reuses an NLI model:

1. Your text is the **premise**.
2. Each label becomes a **hypothesis**, for example "This example is sports."
3. The model scores how strongly the premise *entails* each hypothesis.
4. The labels are returned sorted by score, highest first.

```
User text -> NLI model checks each label as a hypothesis -> labels ranked by score
```

No training data and no fine-tuning are needed, because the model was already trained on NLI data (MNLI).

## Features

- Classifies text into custom labels with no training
- Returns a confidence score for every label
- Interactive terminal loop (type `exit` to stop)
- Runs locally on CPU, with no API key and no cost per request

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3 |
| Model | `typeform/distilbert-base-uncased-mnli` (DistilBERT fine-tuned on MNLI) |
| Library | Hugging Face `transformers` (zero-shot pipeline) |
| Backend | PyTorch |

## Project Structure

```
sentiment_analysis/
├── sentiment_analysis.py   # Analyser class and CLI loop
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

**Requirements:** Python 3.9 or newer.

```bash
git clone https://github.com/YOUR_USERNAME/REPO_NAME.git
cd REPO_NAME

python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

pip install -r requirements.txt
```

The model (a few hundred MB) downloads automatically on the first run and is cached afterwards. It is public, so no Hugging Face token is needed.

## Usage

```bash
python sentiment_analysis.py
```

```
express your thought( exit to stop) The stock market fell sharply today
result : {'sequence': 'The stock market fell sharply today',
          'labels': ['finance', 'sports', 'health'],
          'scores': [0.71, 0.15, 0.14]}
express your thought( exit to stop) exit
by
```

The first label in `labels` is the prediction, and its score is the confidence. (Scores above are illustrative and will differ on your machine.)

## Configuration

| Setting | Where | Meaning |
|---|---|---|
| Labels | `sentiment_analysis()` | List of categories to choose from |
| Model | `__init__` | Any Hugging Face NLI model, e.g. `facebook/bart-large-mnli` |

To classify sentiment instead, change the labels to:

```python
label = ['positive', 'negative', 'neutral']
```

## Known Limitations

- Zero-shot accuracy is lower than a model fine-tuned on your own labeled data
- The model is small (DistilBERT), so ambiguous or sarcastic text can be misclassified
- One text at a time, and the full result dictionary is printed as is
- No tests yet

## Roadmap

- [ ] Print only the top label and its score
- [ ] Add a sentiment mode (`positive`, `negative`, `neutral`)
- [ ] Compare against an LLM prompt approach (Groq) on the same test sentences
- [ ] Fine-tune a DistilBERT model on a labeled dataset and compare accuracy
- [ ] Unit tests with `pytest`

## What I Learned

- What Natural Language Inference is and how it powers zero-shot classification
- The difference between a task (NLI, sentiment) and a model (DistilBERT, LLM)
- Using Hugging Face pipelines for classification
- Trade-offs between prompting an LLM, zero-shot NLI, and fine-tuning
