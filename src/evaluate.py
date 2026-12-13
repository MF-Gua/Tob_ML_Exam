"""
evaluate.py — evaluering af den trænede DNN på KDDTest+.

Kør fra projekt-roden efter train.py:
  python src/evaluate.py
Figurer og tal gemmes i reports/.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             f1_score, fbeta_score, precision_score, recall_score,
                             roc_auc_score)

DATA = Path("data/processed")
OUT = Path("reports")

FAMILIES = {
    "DoS": "apache2 back land mailbomb neptune pod processtable smurf teardrop udpstorm worm",
    "Probe": "ipsweep mscan nmap portsweep saint satan",
    "R2L": "ftp_write guess_passwd imap multihop named phf sendmail snmpgetattack "
           "snmpguess spy warezclient warezmaster xlock xsnoop",
    "U2R": "buffer_overflow httptunnel loadmodule perl ps rootkit sqlattack xterm",
}
FAMILY_OF = {name: fam for fam, names in FAMILIES.items() for name in names.split()}


def metrics(y, p, threshold=0.5) -> dict:
    pred = (p >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "false_pos_rate": pred[y == 0].mean(),
        "roc_auc": roc_auc_score(y, p),
    }


def evaluate() -> None:
    OUT.mkdir(exist_ok=True)
    X_train, y_train = np.load(DATA / "X_train.npy"), np.load(DATA / "y_train.npy")
    X_test, y_test = np.load(DATA / "X_test.npy"), np.load(DATA / "y_test.npy")
    model = tf.keras.models.load_model("models/nslkdd_dnn.keras")
    p_test = model.predict(X_test, batch_size=1024, verbose=0).ravel()

    # Samme validerings-udsnit som model.fit(validation_split=0.1): de sidste 10 %
    split = int(len(X_train) * 0.9)
    X_val, y_val = X_train[split:], y_train[split:]
    p_val = model.predict(X_val, batch_size=1024, verbose=0).ravel()

    # 1) Validering vs. test
    table = pd.DataFrame({"validation": metrics(y_val, p_val),
                          "test": metrics(y_test, p_test)}).T
    print("\n== DNN, threshold 0.5 ==\n", table.round(4))

    # 2) Baselines: er et DNN overhovedet nødvendigt?
    rows = {"DNN": metrics(y_test, p_test)}
    for name, clf in {
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    }.items():
        clf.fit(X_train[:split], y_train[:split])
        rows[name] = metrics(y_test, clf.predict_proba(X_test)[:, 1])
    baselines = pd.DataFrame(rows).T
    print("\n== Test: DNN vs. baselines ==\n", baselines.round(4))

    # 3) Recall pr. angrebsfamilie og kendt/ukendt angrebstype
    raw_train = pd.read_csv("data/raw/Train.txt", header=None)[41]
    raw_test = pd.read_csv("data/raw/Test.txt", header=None)[41]
    attacks = pd.DataFrame({"type": raw_test, "detected": p_test >= 0.5})
    attacks = attacks[attacks["type"] != "normal"].copy()
    attacks["family"] = attacks["type"].map(FAMILY_OF)
    attacks["seen"] = np.where(attacks["type"].isin(set(raw_train)), "kendt", "ukendt")
    by_family = attacks.groupby("family")["detected"].agg(["count", "mean"])
    by_seen = attacks.groupby("seen")["detected"].agg(["count", "mean"])
    print("\n== Recall pr. familie ==\n", by_family.round(3))
    print("\n== Recall: kendte vs. ukendte angreb ==\n", by_seen.round(3))

    # 4) Threshold vælges på VALIDERING (max F2: recall vægtes højest)
    grid = np.linspace(0.001, 0.999, 999)
    best = max(grid, key=lambda t: fbeta_score(y_val, p_val >= t, beta=2))
    thresholds = pd.DataFrame(
        {f"{t:.3f}": metrics(y_test, p_test, t) for t in (0.5, best)}).T
    print(f"\n== Threshold valgt på validering: {best:.3f} (test) ==\n", thresholds.round(4))

    for name, df in [("val_vs_test", table), ("baselines", baselines),
                     ("family_recall", by_family), ("seen_unseen", by_seen),
                     ("thresholds", thresholds)]:
        df.to_csv(OUT / f"{name}.csv")

    # Figurer
    history = np.load("models/history.npy", allow_pickle=True).item()
    plt.figure(figsize=(7, 4))
    plt.plot(history["loss"], label="train")
    plt.plot(history["val_loss"], label="validation")
    plt.xlabel("epoch")
    plt.ylabel("binary cross-entropy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "loss_curve.png", dpi=150)

    ConfusionMatrixDisplay.from_predictions(
        y_test, p_test >= 0.5, display_labels=["normal", "attack"], values_format="d")
    plt.tight_layout()
    plt.savefig(OUT / "confusion_matrix.png", dpi=150)

    RocCurveDisplay.from_predictions(y_test, p_test, name="DNN")
    plt.tight_layout()
    plt.savefig(OUT / "roc_curve.png", dpi=150)


if __name__ == "__main__":
    evaluate()