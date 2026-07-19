"""
Run predictions on new network connection records using the trained
intrusion detection model.

Usage:
    python predict.py
"""

import joblib
import pandas as pd
from columns import COLUMNS, CATEGORICAL_COLUMNS


def load_artifacts():
    model = joblib.load("intrusion_model.joblib")
    scaler = joblib.load("scaler.joblib")
    encoders = joblib.load("encoders.joblib")
    return model, scaler, encoders


def predict_connections(df: pd.DataFrame) -> pd.DataFrame:
    """
    Predict normal/attack for a DataFrame of raw connection records
    (same schema as the NSL-KDD dataset, minus the label column).
    """
    model, scaler, encoders = load_artifacts()
    df = df.copy()

    for col in CATEGORICAL_COLUMNS:
        df[col] = encoders[col].transform(df[col])

    feature_cols = [c for c in COLUMNS if c != "label"]
    X = scaler.transform(df[feature_cols])

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    df["prediction"] = ["Attack" if p == 1 else "Normal" for p in predictions]
    df["attack_probability"] = probabilities.round(4)
    return df


if __name__ == "__main__":
    # Demo: run predictions on a handful of records from the test set
    sample = pd.read_csv("NSL_KDD_Test.csv", header=None, names=COLUMNS).head(10)
    sample_input = sample.drop(columns=["label"])
    sample_input["label"] = "unknown"  # placeholder, dropped before scaling

    results = predict_connections(sample.drop(columns=["label"]).assign(label="unknown"))
    print(results[["protocol_type", "service", "flag", "src_bytes", "dst_bytes",
                    "prediction", "attack_probability"]])
