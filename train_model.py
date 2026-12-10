import os, json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, roc_auc_score)

FEATURES = ["amount", "amount_ratio", "odd_hour",
            "txn_count_10min", "new_payee", "new_device"]

def main():
    os.makedirs("models", exist_ok=True)
    df = pd.read_csv("data/transactions.csv")
    X, y = df[FEATURES], df["fraud_label"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(class_weight="balanced", max_iter=1000))
        ]),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, max_depth=10, class_weight="balanced",
            random_state=42, n_jobs=-1
        )
    }

    metrics = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        prob = model.predict_proba(X_test)[:, 1]
        metrics[name] = {
            "accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, prob)), 4),
            "confusion_matrix": confusion_matrix(y_test, pred).tolist()
        }
        joblib.dump(model, f"models/{name.lower().replace(' ', '_')}.joblib")

    # Fit Isolation Forest only on the legitimate training transactions.
    normal_train = X_train[y_train == 0]
    iso = IsolationForest(
        n_estimators=150, contamination=0.04, random_state=42
    )
    iso.fit(normal_train)
    iso_pred = (iso.predict(X_test) == -1).astype(int)
    metrics["Isolation Forest"] = {
        "accuracy": round(float(accuracy_score(y_test, iso_pred)), 4),
        "precision": round(float(precision_score(y_test, iso_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, iso_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, iso_pred, zero_division=0)), 4),
        "roc_auc": None,
        "confusion_matrix": confusion_matrix(y_test, iso_pred).tolist()
    }
    joblib.dump(iso, "models/isolation_forest.joblib")
    joblib.dump(FEATURES, "models/features.joblib")

    with open("models/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("Training complete. Models and evaluation saved in models/.")

if __name__ == "__main__":
    main()
