"""
autoencoder.py — eksperiment 2: anomaly detection med en autoencoder.

Netværket trænes KUN på normal trafik til at genskabe sit eget input.
En stor rekonstruktionsfejl betyder, at forbindelsen ikke ligner normal trafik.

Kør fra projekt-roden efter prepare.py og train.py:
  python src/autoencoder.py
"""

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler

from evaluate import FAMILY_OF

DATA, OUT = Path("data/processed"), Path("reports")
PERCENTILE = 95  # threshold: 95 % af normal validerings-trafik ligger under


def log_scale(X_train, X_test):
    """log1p på de tre skæve features, derefter ny skalering fittet på train."""
    prep = joblib.load(DATA / "preprocessing.joblib")
    raw_train = prep["scaler"].inverse_transform(X_train)
    raw_test = prep["scaler"].inverse_transform(X_test)
    for name in ["duration", "src_bytes", "dst_bytes"]:
        i = prep["feature_names"].index(name)
        for raw in (raw_train, raw_test):
            raw[:, i] = np.log1p(np.maximum(raw[:, i], 0))
    scaler = StandardScaler().fit(raw_train)
    return (scaler.transform(raw_train).astype("float32"),
            scaler.transform(raw_test).astype("float32"))


def main() -> None:
    tf.keras.utils.set_random_seed(42)
    OUT.mkdir(exist_ok=True)
    X_train, X_test = log_scale(np.load(DATA / "X_train.npy"), np.load(DATA / "X_test.npy"))
    y_train, y_test = np.load(DATA / "y_train.npy"), np.load(DATA / "y_test.npy")

    split = int(len(X_train) * 0.9)
    normal_train = X_train[:split][y_train[:split] == 0]
    normal_val = X_train[split:][y_train[split:] == 0]

    model = tf.keras.Sequential([
        tf.keras.layers.Input((X_train.shape[1],)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(16, activation="relu"),  # flaskehals
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(X_train.shape[1]),
    ])
    model.compile(optimizer="adam", loss="mse")
    model.fit(normal_train, normal_train, validation_data=(normal_val, normal_val),
              epochs=15, batch_size=256, verbose=2)
    model.save("models/autoencoder.keras")

    def error(X):
        return np.mean((X - model.predict(X, batch_size=2048, verbose=0)) ** 2, axis=1)

    val_error, test_error = error(normal_val), error(X_test)

    for q in (95, 99):
        pred = test_error > np.percentile(val_error, q)
        tp = (pred & (y_test == 1)).sum()
        print(f"percentil {q}: accuracy={(pred == y_test).mean():.3f} "
              f"precision={tp / pred.sum():.3f} recall={pred[y_test == 1].mean():.3f} "
              f"fpr={pred[y_test == 0].mean():.3f}")

    threshold = np.percentile(val_error, PERCENTILE)
    pred = test_error > threshold
    seen = set(pd.read_csv("data/raw/Train.txt", header=None)[41])
    attacks = pd.DataFrame({"type": pd.read_csv("data/raw/Test.txt", header=None)[41],
                            "detected": pred})
    attacks = attacks[attacks["type"] != "normal"]
    print(attacks.groupby(attacks["type"].map(FAMILY_OF))["detected"].mean().round(3))
    print(attacks.groupby(attacks["type"].isin(seen))["detected"].mean().round(3))

    plt.figure(figsize=(7, 4))
    bins = np.logspace(-4, 2, 80)
    plt.hist(test_error[y_test == 0], bins=bins, alpha=0.6, label="normal (test)")
    plt.hist(test_error[y_test == 1], bins=bins, alpha=0.6, label="attack (test)")
    plt.axvline(threshold, color="black", linestyle="--", label="threshold")
    plt.xscale("log")
    plt.xlabel("rekonstruktionsfejl (MSE)")
    plt.ylabel("antal")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "reconstruction_error.png", dpi=150)


if __name__ == "__main__":
    main()