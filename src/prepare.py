"""
prepare.py — Datapreparation af NSL-KDD

Pipeline (i præsentations-rækkefølge):
  1. Indlæsning og oprydning   : CSV/TXT uden header -> navngivne kolonner, drop difficulty
  2. Label-encoding            : binary target, normal=0 / attack=1
  3. Kategoriske features      : one-hot encoding (protocol_type, service, flag)
  4. Skalering                 : StandardScaler, fit på train KUN, transform på test
  5. Gem resultatet            : .npy-filer + scaler + feature-navne i data/processed/

Forventede filer i data/raw/ (fra Kaggle, fx hassan06/nslkdd eller tilsvarende):
  - KDDTrain+.txt
  - KDDTest+.txt

Kør fra projekt-roden:
  (.venv) $ python src/prepare.py
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------------------------------
# Konfiguration
# --------------------------------------------------------------------------
RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")

# NSL-KDD har ingen header i rå-filen: 41 features + label + difficulty = 43 kolonner
FEATURE_COLS = [
    # --- basic connection features (9) ---
    "duration", "protocol_type", "service", "flag",
    "src_bytes", "dst_bytes", "land", "wrong_fragment", "urgent",
    # --- content features (13) ---
    "hot", "num_failed_logins", "logged_in", "num_compromised", "root_shell",
    "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login",
    # --- time-based traffic features (10) ---
    "count", "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate",
    "srv_rerror_rate", "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    # --- host-based traffic features (9) ---
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
]
# NB: det giver 41 features; 'service' og 'flag' er kategoriske -> one-hot opaminer dem
CAT_FEATURES = ["protocol_type", "service", "flag"]

LABEL_COL = "label"
DIFFICULTY_COL = "difficulty"


def load_split(path: Path) -> pd.DataFrame:
    """Trin 1: Indlæs én NSL-KDD-fil (ingen header) og navngiv kolonnerne."""
    n_cols_expected = len(FEATURE_COLS) + 2  # + label + difficulty
    df = pd.read_csv(path, header=None, names=FEATURE_COLS + [LABEL_COL, DIFFICULTY_COL])

    if df.shape[1] != n_cols_expected:
        raise ValueError(
            f"{path.name}: forventede {n_cols_expected} kolonner, fandt {df.shape[1]}. "
            "Tjek om filen er standard NSL-KDD-format."
        )

    # difficulty er evaluerings-metadata, ikke en feature -> drop
    df = df.drop(columns=[DIFFICULTY_COL])

    # Verificér (i stedet for at antage): manglende værdier og dubletter
    n_missing = int(df.isna().sum().sum())
    n_dupes = int(df.duplicated().sum())
    print(f"[load] {path.name}: {len(df):,} rækker, {df.shape[1]} kolonner, "
          f"manglende={n_missing}, dubletter={n_dupes}")
    return df


def add_binary_label(df: pd.DataFrame) -> pd.DataFrame:
    """Trin 2: binary target — 'normal' -> 0, alle angreb -> 1."""
    attack_types = sorted(df[LABEL_COL][df[LABEL_COL] != "normal"].unique())
    df = df.copy()
    df["target"] = (df[LABEL_COL] != "normal").astype(int)
    print(f"[label] angrebstyper i split ({len(attack_types)} stk.): {attack_types}")
    print(f"[label] klassefordeling: normal={int((df['target'] == 0).sum()):,}, "
          f"attack={int((df['target'] == 1).sum()):,}")
    return df.drop(columns=[LABEL_COL])


def prepare() -> None:
    train_df = load_split(RAW_DIR / "KDDTrain+.txt")
    test_df = load_split(RAW_DIR / "KDDTest+.txt")

    train_df = add_binary_label(train_df)
    test_df = add_binary_label(test_df)

    # Trin 3: one-hot encoding.
    # Vi encoder train og test SAMLET, så kolonnerne garanteret matcher.
    # (Bemærk: 'flag'/'protocol_type' fra test-sættet kan indeholde kategorier,
    #  som ikke findes i train — derfor samlet encoding frem for en fitter,
    #  der ville fejle på ukendte kategorier.)
    combined = pd.concat([train_df, test_df], axis=0, ignore_index=True)
    combined = pd.get_dummies(combined, columns=CAT_FEATURES, dtype=np.float32)

    n_before = len(FEATURE_COLS)
    n_after = combined.shape[1] - 1  # minus target-kolonnen
    print(f"[one-hot] input-dimension: {n_before} features -> {n_after} kolonner")

    train_enc = combined.iloc[: len(train_df)]
    test_enc = combined.iloc[len(train_df):]

    y_train = train_enc.pop("target").to_numpy(dtype=np.float32)
    y_test = test_enc.pop("target").to_numpy(dtype=np.float32)
    feature_names = list(train_enc.columns)

    # Trin 4: skalering — fit på TRAIN alene (undgår data leakage),
    # transformér test med samme scaler.
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_enc.to_numpy(dtype=np.float32)).astype(np.float32)
    X_test = scaler.transform(test_enc.to_numpy(dtype=np.float32)).astype(np.float32)

    print(f"[scale] X_train {X_train.shape}, X_test {X_test.shape}")
    print("[scale] eksempel — kolonnens middelværdier efter skalering "
          f"(train): {np.round(X_train.mean(axis=0)[:5], 4)}")

    # Trin 5: gem alt, som train.py skal bruge
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUT_DIR / "X_train.npy", X_train)
    np.save(OUT_DIR / "y_train.npy", y_train)
    np.save(OUT_DIR / "X_test.npy", X_test)
    np.save(OUT_DIR / "y_test.npy", y_test)
    joblib.dump({"scaler": scaler, "feature_names": feature_names},
                OUT_DIR / "preprocessing.joblib")
    print(f"[save] gemt i {OUT_DIR}/ — X/y som .npy, scaler+features i preprocessing.joblib")


if __name__ == "__main__":
    prepare()
