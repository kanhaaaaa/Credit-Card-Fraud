import pandas as pd
import numpy as np

np.random.seed(42)

n_samples = 10000
fraud_ratio = 0.5   # 50% fraud to avoid class imbalance

n_fraud = int(n_samples * fraud_ratio)
n_legit = n_samples - n_fraud

merchant_categories = ["grocery", "gas", "restaurant", "hotel", "online", "casino", "atm", "foreign"]

def generate_legit(n):
    data = {}
    data["transaction_id"] = [f"tx_L_{i:05d}" for i in range(n)]
    data["amount"] = np.round(np.random.gamma(shape=2.0, scale=1500, size=n), 2)
    data["time_of_day"] = np.random.randint(8, 22, size=n)  # 8 AM – 9 PM
    data["merchant_category"] = np.random.choice(
        merchant_categories,
        size=n,
        p=[0.25, 0.15, 0.25, 0.10, 0.15, 0.03, 0.04, 0.03]
    )
    data["days_since_last_tx"] = np.random.poisson(lam=2, size=n)
    data["distance_from_home_km"] = np.round(np.random.normal(loc=5, scale=3, size=n).clip(0, 50), 1)
    data["tx_count_30d"] = np.random.poisson(lam=15, size=n).clip(0, 80)
    data["is_fraud"] = np.zeros(n, dtype=int)
    return pd.DataFrame(data)

def generate_fraud(n):
    data = {}
    data["transaction_id"] = [f"tx_F_{i:05d}" for i in range(n)]
    # higher, more variable amounts
    data["amount"] = np.round(np.random.gamma(shape=2.0, scale=4000, size=n), 2)
    # more at night
    night = np.random.choice([True, False], size=n, p=[0.6, 0.4])
    data["time_of_day"] = np.where(
        night,
        np.random.randint(0, 6, size=n),              # 12 AM – 5 AM
        np.random.randint(6, 24, size=n)             # rest of day
    )
    # riskier merchants more frequent
    data["merchant_category"] = np.random.choice(
        merchant_categories,
        size=n,
        p=[0.05, 0.05, 0.1, 0.1, 0.25, 0.2, 0.15, 0.1]
    )
    # long gaps or many same‑day txs
    gap_mode = np.random.choice(["long", "burst"], size=n, p=[0.4, 0.6])
    days = np.where(
        gap_mode == "long",
        np.random.randint(5, 60, size=n),
        np.random.randint(0, 2, size=n)
    )
    data["days_since_last_tx"] = days
    # far from home
    data["distance_from_home_km"] = np.round(
        np.random.normal(loc=150, scale=80, size=n).clip(0, 1000), 1
    )
    # very high velocity
    data["tx_count_30d"] = np.random.randint(20, 120, size=n)
    data["is_fraud"] = np.ones(n, dtype=int)
    return pd.DataFrame(data)

legit_df = generate_legit(n_legit)
fraud_df = generate_fraud(n_fraud)

df = pd.concat([legit_df, fraud_df], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print(df["is_fraud"].value_counts(normalize=True))
df.to_csv("fraud_detection_dataset_large.csv", index=False)
print("Saved fraud_detection_dataset_large.csv with", len(df), "rows")
