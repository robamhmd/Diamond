"""Train and evaluate a neural network that predicts diamond prices.

Run:  python train.py
Creates the model/ and outputs/ folders used by app.py and the report.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import keras
from keras import layers
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from preprocess import FEATURES, encode, scale, to_dollars

SEED, BATCH_SIZE, EPOCHS = 42, 256, 120
LEARNING_RATE, WEIGHT_DECAY = 3e-3, 1e-4
ROOT = Path(__file__).parent
MODEL_DIR, OUT = ROOT / "model", ROOT / "outputs"


def load_data():
    df = pd.read_csv(ROOT / "data" / "diamonds.csv")
    report = {"raw_rows": len(df), "missing_values": int(df.isna().sum().sum())}
    # Cleaning uses fixed physical rules (no statistics), so it cannot leak test information.
    df = df.drop_duplicates()
    report["duplicates_removed"] = report["raw_rows"] - len(df)
    before = len(df)
    df = df[(df[["x", "y", "z"]] > 0).all(axis=1) & (df["y"] < 20) & (df["z"] < 20)]
    report["impossible_sizes_removed"] = before - len(df)
    report["clean_rows"] = len(df)
    return df.reset_index(drop=True), report


def explore(df):
    """Plots are drawn from the training set only."""
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].hist(df["price"], bins=60)
    ax[0].set(title="Price (skewed)", xlabel="USD", ylabel="Diamonds")
    ax[1].hist(np.log(df["price"]), bins=60)
    ax[1].set(title="log(price): the model target", xlabel="log USD")
    ax[2].scatter(df["carat"], df["price"], s=2, alpha=0.15)
    ax[2].set(title="Carat vs price", xlabel="Carat", ylabel="USD")
    fig.tight_layout()
    fig.savefig(OUT / "data_exploration.png", dpi=150)
    plt.close(fig)


def build_model(n_features):
    return keras.Sequential([
        keras.Input(shape=(n_features,)),
        layers.Dense(128, activation="relu"),
        layers.Dense(64, activation="relu"),
        layers.Dense(32, activation="relu"),
        layers.Dense(1),  # linear output for regression
    ], name="diamond_mlp")


class History(keras.callbacks.Callback):
    """After each epoch, measure both losses the same way, with the same weights."""

    def __init__(self, train, val):
        super().__init__()
        self.train, self.val, self.rows = train, val, []

    def on_epoch_end(self, epoch, logs=None):
        lr = float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate))
        tr = float(self.model.evaluate(*self.train, batch_size=4096, verbose=0))
        va = float(self.model.evaluate(*self.val, batch_size=4096, verbose=0))
        self.rows.append({"epoch": epoch + 1, "train_loss": tr, "val_loss": va, "lr": lr})
        logs["val_loss"] = va  # used by the scheduler and the checkpoint
        print(f"epoch {epoch+1:3d}  train {tr:.5f}  val {va:.5f}  lr {lr:.1e}")


def metrics(true, pred):
    mse = mean_squared_error(true, pred)
    return {"MAE": float(mean_absolute_error(true, pred)), "MSE": float(mse),
            "RMSE": float(np.sqrt(mse)), "R2": float(r2_score(true, pred))}


def main():
    keras.utils.set_random_seed(SEED)
    MODEL_DIR.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)

    df, report = load_data()
    train, rest = train_test_split(df, test_size=0.30, random_state=SEED)
    val, test = train_test_split(rest, test_size=0.50, random_state=SEED)
    report.update(train_rows=len(train), val_rows=len(val), test_rows=len(test))
    explore(train)

    # Fit preprocessing on the training set ONLY.
    x_raw = encode(train)
    log_y = np.log(train["price"].to_numpy(dtype=float))
    stats = {"x_mean": x_raw.mean(0).tolist(), "x_std": x_raw.std(0).tolist(),
             "y_mean": float(log_y.mean()), "y_std": float(log_y.std()),
             "ranges": {c: [float(train[c].min()), float(train[c].max())]
                        for c in ["carat", "depth", "table", "x", "y", "z"]}}

    def prepare(part):
        y = (np.log(part["price"].to_numpy(dtype=float)) - stats["y_mean"]) / stats["y_std"]
        return scale(encode(part), stats), y.astype("float32")

    (xtr, ytr), (xva, yva), (xte, _) = prepare(train), prepare(val), prepare(test)

    model = build_model(len(FEATURES))
    model.compile(optimizer=keras.optimizers.AdamW(LEARNING_RATE, weight_decay=WEIGHT_DECAY),
                  loss="mse")
    history = History((xtr, ytr), (xva, yva))
    callbacks = [
        history,  # must be first: it provides val_loss to the callbacks below
        keras.callbacks.ReduceLROnPlateau("val_loss", factor=0.5, patience=6, min_lr=1e-5),
        keras.callbacks.ModelCheckpoint(MODEL_DIR / "diamond_model.keras",
                                        monitor="val_loss", save_best_only=True),
    ]
    model.fit(xtr, ytr, batch_size=BATCH_SIZE, epochs=EPOCHS, callbacks=callbacks, verbose=0)

    hist = pd.DataFrame(history.rows)
    hist.to_csv(OUT / "loss_history.csv", index=False)
    best = hist.loc[hist["val_loss"].idxmin()]

    # Evaluate the saved best model (chosen on validation) on the untouched test set.
    model = keras.models.load_model(MODEL_DIR / "diamond_model.keras")
    true = test["price"].to_numpy(dtype=float)
    pred = to_dollars(model.predict(xte, verbose=0).ravel(), stats)

    results = {"Neural network": metrics(true, pred)}
    baselines = {"Linear regression": LinearRegression(),
                 "Random forest": RandomForestRegressor(n_estimators=100, random_state=SEED)}
    for name, est in baselines.items():
        est.fit(xtr, ytr)
        results[name] = metrics(true, to_dollars(est.predict(xte), stats))
    results["Predict the training mean"] = metrics(true, np.full_like(true, train["price"].mean()))

    report.update(
        best_epoch=int(best["epoch"]), best_train_loss=float(best["train_loss"]),
        best_val_loss=float(best["val_loss"]), final_train_loss=float(hist["train_loss"].iloc[-1]),
        final_val_loss=float(hist["val_loss"].iloc[-1]), final_lr=float(hist["lr"].iloc[-1]),
        parameters=int(model.count_params()), test_results=results,
        median_abs_pct_error=float(np.median(np.abs(pred - true) / true) * 100),
    )
    (OUT / "results.json").write_text(json.dumps(report, indent=2))
    (MODEL_DIR / "preprocessing.json").write_text(json.dumps(stats, indent=2))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(hist["epoch"], hist["train_loss"], label="Training loss")
    ax.plot(hist["epoch"], hist["val_loss"], label="Validation loss")
    ax.axvline(best["epoch"], ls="--", c="gray", label=f"Best epoch ({int(best['epoch'])})")
    ax.set(xlabel="Epoch", ylabel="MSE (standardised log price), log scale",
           title="Training and validation loss", yscale="log")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "loss_curves.png", dpi=150)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].scatter(true, pred, s=3, alpha=0.2)
    ax[0].plot([0, true.max()], [0, true.max()], "k--", lw=1)
    ax[0].set(title="Test set: predicted vs actual", xlabel="Actual (USD)", ylabel="Predicted (USD)")
    ax[1].hist(pred - true, bins=80, range=(-2000, 2000))
    ax[1].set(title="Test errors (within ±$2,000)", xlabel="Predicted − actual (USD)")
    fig.tight_layout()
    fig.savefig(OUT / "test_predictions.png", dpi=150)

    examples = test.sample(5, random_state=1)
    examples.to_csv(OUT / "demo_examples.csv", index=False)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
