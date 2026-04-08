# Network Traffic Classification with PyTorch

This project trains a binary classifier to label network traffic as either normal or malicious.

It uses the KDD Cup 99 dataset and compares a traditional machine learning baseline against a PyTorch neural network.

## Why this project matters

This project is a good fit for roles involving:

- `PyTorch`
- machine learning and deep learning
- cybersecurity
- network traffic analysis

## What the project does

- Downloads the KDD Cup 99 10% dataset
- Preprocesses structured traffic features
- Builds a logistic regression baseline
- Trains a PyTorch MLP classifier
- Reports `accuracy`, `precision`, `recall`, and `F1-score`

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the project

```bash
python3 train.py --max-rows 25000 --epochs 8 --output-json results.json
```

If you want a faster first run, use a smaller sample:

```bash
python3 train.py --max-rows 5000 --epochs 5
```

## Resume bullets

- Built a `PyTorch` network traffic classification project to detect malicious and normal traffic from structured cybersecurity data.
- Preprocessed high-dimensional traffic features, trained a neural network classifier, and evaluated performance using `accuracy`, `precision`, `recall`, and `F1-score`.
- Compared a traditional machine learning baseline against a `PyTorch` model to analyze tradeoffs in network threat detection.
