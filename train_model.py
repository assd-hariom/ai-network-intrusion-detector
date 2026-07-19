"""
Train a Random Forest classifier to detect network intrusions using the
NSL-KDD dataset, then evaluate and save the trained model.

Usage:
    python train_model.py
"""

import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

from preprocess import load_dataset, binarize_label, encode_features


def main():
    print("Loading NSL-KDD dataset...")
    train_df = binarize_label(load_dataset("NSL_KDD_Train.csv"))
    test_df = binarize_label(load_dataset("NSL_KDD_Test.csv"))

    print(f"Training records: {len(train_df):,} | Test records: {len(test_df):,}")

    X_train, X_test, feature_cols, encoders, scaler = encode_features(train_df, test_df)
    y_train, y_test = train_df["binary_label"], test_df["binary_label"]

    print("Training Random Forest classifier...")
    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=20,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    print("Evaluating on held-out test set...")
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"\nAccuracy:  {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Normal", "Attack"]))

    # Save confusion matrix plot
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Normal", "Attack"], yticklabels=["Normal", "Attack"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix - Network Intrusion Detection")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    print("\nSaved confusion matrix plot to confusion_matrix.png")

    # Feature importance
    importances = sorted(
        zip(feature_cols, model.feature_importances_), key=lambda x: -x[1]
    )[:10]
    print("\nTop 10 most important features:")
    for name, score in importances:
        print(f"  {name:35s} {score:.4f}")

    # Save model + preprocessing artifacts
    joblib.dump(model, "intrusion_model.joblib")
    joblib.dump(scaler, "scaler.joblib")
    joblib.dump(encoders, "encoders.joblib")
    print("\nSaved model to intrusion_model.joblib")


if __name__ == "__main__":
    main()
