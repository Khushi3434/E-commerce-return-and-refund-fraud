
from pathlib import Path

import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    brier_score_loss,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "ecommerce_return_abuse_dataset.csv"

FEATURES = [
    "total_orders_lifetime",
    "total_returns_lifetime",
    
    "customer_support_contacts",
    "previous_dispute_count",
    "wishlist_to_cart_time_hrs",
    "refund_to_order_ratio",
    
    "disputes_per_order",
    "support_contacts_per_order",
]


def main():
    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)

    # Create the binary target: legitimate = 0, abuse = 1
    df["target"] = (df["abuse_label"] != 0).astype(int)

    # Create the same engineered features used by the API
    safe_orders = df["total_orders_lifetime"].replace(0, 1)
    safe_aov = df["avg_order_value_usd"].replace(0, 1)

    df["refund_to_order_ratio"] = (
        df["refund_amount_requested_usd"] / safe_aov
    )
    df["returns_per_order"] = (
        df["total_returns_lifetime"] / safe_orders
    )
    df["disputes_per_order"] = (
        df["previous_dispute_count"] / safe_orders
    )
    df["support_contacts_per_order"] = (
        df["customer_support_contacts"] / safe_orders
    )

    X = df[FEATURES].fillna(0)
    y = df["target"]
    groups = df["customer_id"]

    # Keep each customer's records in only one split
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42,
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups=groups)
    )

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    print(f"Training rows: {len(train_idx)}")
    print(f"Testing rows: {len(test_idx)}")
    print(
        "Overlapping customers:",
        len(
            set(groups.iloc[train_idx])
            & set(groups.iloc[test_idx])
        ),
    )

    model = XGBClassifier(
        n_estimators=100,
        max_depth=2,
        learning_rate=0.03,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=5,
        reg_alpha=0.5,
        random_state=42,
        eval_metric="logloss",
    )

    print("\nTraining evaluation model...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    print("\n========== MODEL EVALUATION ==========")
    print(f"Accuracy:  {accuracy_score(y_test, predictions):.4f}")
    print(
        f"Precision: {precision_score(y_test, predictions, zero_division=0):.4f}"
    )
    print(
        f"Recall:    {recall_score(y_test, predictions, zero_division=0):.4f}"
    )
    print(f"F1-score:  {f1_score(y_test, predictions):.4f}")
    print(f"ROC-AUC:   {roc_auc_score(y_test, probabilities):.4f}")
    print(
        f"Brier score: {brier_score_loss(y_test, probabilities):.4f}"
    )

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Legitimate", "Potential Abuse"],
            zero_division=0,
        )
    )

    print("Confusion matrix:")
    print(
        confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1],
        )
    )

    print("\nFeature importance:")
    importance = pd.Series(
        model.feature_importances_,
        index=FEATURES,
    ).sort_values(ascending=False)

    print(importance.to_string())

    print(
        "\nNote: Results are from a synthetic dataset and do not "
        "guarantee real-world performance."
    )


if __name__ == "__main__":
    main()
