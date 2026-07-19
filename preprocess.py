"""
Preprocessing pipeline for the NSL-KDD network intrusion dataset.
Converts raw connection records into model-ready feature vectors.
"""

import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from columns import COLUMNS, CATEGORICAL_COLUMNS


def load_dataset(path: str) -> pd.DataFrame:
    """Load a raw NSL-KDD CSV file (no header row) and attach column names."""
    df = pd.read_csv(path, header=None, names=COLUMNS)
    return df


def binarize_label(df: pd.DataFrame) -> pd.DataFrame:
    """Convert the multi-class attack label into a binary normal/attack label."""
    df = df.copy()
    df["binary_label"] = df["label"].apply(lambda x: 0 if x == "normal" else 1)
    return df


def encode_features(train_df: pd.DataFrame, test_df: pd.DataFrame):
    """
    Encode categorical columns and scale numeric features.
    Fits encoders/scaler on the training set only, then applies to both sets.
    """
    train_df = train_df.copy()
    test_df = test_df.copy()

    encoders = {}
    for col in CATEGORICAL_COLUMNS:
        le = LabelEncoder()
        le.fit(pd.concat([train_df[col], test_df[col]], axis=0))
        train_df[col] = le.transform(train_df[col])
        test_df[col] = le.transform(test_df[col])
        encoders[col] = le

    feature_cols = [c for c in COLUMNS if c != "label"]

    scaler = StandardScaler()
    train_features = scaler.fit_transform(train_df[feature_cols])
    test_features = scaler.transform(test_df[feature_cols])

    return train_features, test_features, feature_cols, encoders, scaler
