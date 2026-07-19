# AI Network Intrusion Detector

A machine learning system that classifies network connection records as
**Normal** or **Attack** using the NSL-KDD benchmark dataset. Built with
Python and scikit-learn.

## Overview

This project trains a Random Forest classifier on network connection
features (protocol, service, byte counts, error rates, host-based
statistics, etc.) to detect malicious traffic. It's designed as a compact,
end-to-end intrusion detection pipeline: data loading → preprocessing →
training → evaluation → inference.

## Dataset

Uses the [NSL-KDD dataset](https://www.unb.ca/cic/datasets/nsl.html), an
improved version of the classic KDD Cup 1999 dataset that removes duplicate
records and redundancy bias. Each record represents a network connection
with 41 features plus a label (`normal` or one of several attack types,
here collapsed into a binary `Normal` / `Attack` label).

The test set (`KDDTest+`) deliberately includes attack types **not present**
in the training set, since real-world intrusion detection must generalize
to previously unseen attacks, not just memorize known ones.

## Results

| Metric | Score |
|---|---|
| Accuracy | 77.2% |
| Precision (Attack) | 96.7% |
| Recall (Attack) | 62.0% |
| F1 Score (Attack) | 75.5% |

High precision means very few false alarms — when the model flags a
connection as an attack, it's right 97% of the time. Recall is lower
because the test set includes novel attack types the model never saw
during training, which is expected and matches published NSL-KDD baselines.

Top predictive features: `src_bytes`, `dst_bytes`, `same_srv_rate`,
`dst_host_same_srv_rate`, `flag`.

See `confusion_matrix.png` for the full breakdown.

## Project Structure

```
ai-intrusion-detector/
├── columns.py          # NSL-KDD column definitions
├── preprocess.py        # Data loading, encoding, scaling
├── train_model.py        # Trains and evaluates the classifier
├── predict.py            # Runs inference on new connection records
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

Download the dataset (not included in this repo due to size):

```bash
curl -o NSL_KDD_Train.csv https://raw.githubusercontent.com/Mamcose/NSL-KDD-Network-Intrusion-Detection/master/NSL_KDD_Train.csv
curl -o NSL_KDD_Test.csv https://raw.githubusercontent.com/Mamcose/NSL-KDD-Network-Intrusion-Detection/master/NSL_KDD_Test.csv
```

## Usage

Train the model:

```bash
python train_model.py
```

Run predictions on sample connection records:

```bash
python predict.py
```

## Tech Stack

- Python 3
- pandas, scikit-learn (Random Forest)
- matplotlib, seaborn (visualization)
- joblib (model persistence)

## Future Improvements

- Try gradient boosting (XGBoost/LightGBM) for a recall boost on novel attacks
- Add multi-class attack-type classification (DoS, Probe, R2L, U2R) instead of binary
- Wrap inference in a small Flask API for real-time scoring
