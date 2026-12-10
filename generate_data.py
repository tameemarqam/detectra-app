"""
Creates a SYNTHETIC UPI-style dataset for an academic demonstration.
It is not real UPI/NPCI/bank data and must not be presented as real-world evidence.
"""
import numpy as np
import pandas as pd

def make_dataset(n=6000, seed=42):
    rng = np.random.default_rng(seed)
    amount = np.clip(rng.lognormal(mean=7.7, sigma=1.0, size=n), 20, 200000)
    usual_amount = np.clip(rng.lognormal(mean=7.4, sigma=0.75, size=n), 20, 80000)
    amount_ratio = amount / usual_amount
    hour = rng.integers(0, 24, size=n)
    odd_hour = ((hour >= 0) & (hour < 5)).astype(int)
    txn_count_10min = np.clip(rng.poisson(lam=1.2, size=n), 0, 12)
    new_payee = rng.binomial(1, 0.22, size=n)
    new_device = rng.binomial(1, 0.08, size=n)

    # Synthetic labels: suspicious patterns are more likely to be labelled fraud.
    signal = (
        0.75 * (amount_ratio > 4).astype(float)
        + 0.55 * (txn_count_10min >= 4).astype(float)
        + 0.35 * odd_hour
        + 0.35 * new_payee
        + 0.45 * new_device
        + 0.35 * ((amount_ratio > 2) & (new_payee == 1)).astype(float)
    )
    probability = 1 / (1 + np.exp(-(signal - 2.0) * 2.0))
    fraud_label = rng.binomial(1, probability)

    df = pd.DataFrame({
        "transaction_id": [f"TXN{i:06d}" for i in range(1, n + 1)],
        "amount": amount.round(2),
        "amount_ratio": amount_ratio.round(3),
        "odd_hour": odd_hour,
        "txn_count_10min": txn_count_10min,
        "new_payee": new_payee,
        "new_device": new_device,
        "fraud_label": fraud_label
    })
    return df

if __name__ == "__main__":
    df = make_dataset()
    df.to_csv("data/transactions.csv", index=False)
    print(f"Created {len(df)} synthetic transactions.")
    print(df["fraud_label"].value_counts().rename({0:"legitimate", 1:"fraud"}))
