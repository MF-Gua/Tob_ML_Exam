"""
train.py.

Arkitektur:
  Input (122)  ->  Dense(64, ReLU)  ->  Dense(32, ReLU)  ->  Dense(1, sigmoid)

Mapping til eksamensspørgsmål:
  - Vægte/bias      : hver Dense indeholder weights + biases (lærte parametre)
  - Hidden layers   : de to lag med ReLU mellem input og output => "deep"
  - Forward prop.   : hvert batch: vægtet sum + bias -> ReLU -> næste lag -> sigmoid
  - Aktivering      : ReLU i hidden layers, sigmoid i output (P(angreb))
  - Error/loss      : binary cross-entropy
  - Backprop        : Keras beregner gradienter pr. parameter via chain rule
  - Learning rate   : 0.001
  - Momentum        : Adam = gradient descent + momentum + adaptiv skridtlængde
  - Ny vægt         : w_ny = w - lr * gradient (pr. mini-batch, batch_size=64)

Køres efter prepare.py:
  (.venv) $ python src/train.py
"""

from pathlib import Path

import numpy as np
import tensorflow as tf

# --------------------------------------------------------------------------
# Konfiguration
# --------------------------------------------------------------------------
IN_DIR = Path("data/processed")
MODEL_DIR = Path("models")

LEARNING_RATE = 0.001   # spørgsmål 15: hvor store skridt tager optimizeren?
BATCH_SIZE = 64         # mini-batch gradient descent: opdatering pr. 64 rækker
EPOCHS = 30             # max gennemløb; early stopping stopper typisk tidligere
VALIDATION_SPLIT = 0.1  # 10% af train holdes tilbage til validering/early stopping


def build_model(n_features: int) -> tf.keras.Model:
    """Bygger arkitekturen ovenfor. Kommentarerne er spørgsmål-mappingen."""
    model = tf.keras.Sequential([
        # Input-laget repræsenterer én netværksforbindelse (122 skalerede features)
        tf.keras.layers.Input(shape=(n_features,)),

        # Hidden layer 1: hver knude = Sigma(w*x) + b -> ReLU (sp. 6, 8, 9)
        tf.keras.layers.Dense(64, activation="relu"),

        # Hidden layer 2: sammensætter nonlineariteterne fra lag 1
        tf.keras.layers.Dense(32, activation="relu"),

        # Output-lag: 1 knude med sigmoid => P(attack), threshold 0.5 (sp. 3, 9)
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])

    # Loss = binary cross-entropy (sp. 12); Adam = lr + momentum (sp. 15, 16)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    return model


def train() -> None:
    # GPU-verifikation: smid KV outputtet ved eksamen, hvis spurt om hardware
    gpus = tf.config.list_physical_devices("GPU")
    print(f"[hardware] GPU'er fundet: {gpus if gpus else 'ingen — CPU bruges'}")

    X_train = np.load(IN_DIR / "X_train.npy")
    y_train = np.load(IN_DIR / "y_train.npy")
    X_test = np.load(IN_DIR / "X_test.npy")
    y_test = np.load(IN_DIR / "y_test.npy")
    print(f"[data] train {X_train.shape}, test {X_test.shape}")

    model = build_model(X_train.shape[1])
    model.summary()

    callbacks = [
        # Early stopping: stop når val-loss holder op med at falde.
        # Kurveball-deck: bruges mod overfitting (train-loss falder, val-loss stiger).
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True
        ),
    ]

    history = model.fit(
        X_train, y_train,
        validation_split=VALIDATION_SPLIT,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=2,
    )

    MODEL_DIR.mkdir(exist_ok=True)
    model_path = MODEL_DIR / "nslkdd_dnn.keras"
    model.save(model_path)

    # Gem træningshistorikken til evaluate.py (loss-kurver til punkt 6)
    np.save(MODEL_DIR / "history.npy", history.history)

    final_epoch = len(history.history["loss"])
    print(f"\n[færdig] stoppede efter {final_epoch} epochs (max {EPOCHS})")
    print(f"[færdig] model gemt i {model_path}")
    print(f"[færdig] endelig val-loss: {history.history['val_loss'][-1]:.4f}")


if __name__ == "__main__":
    train()
