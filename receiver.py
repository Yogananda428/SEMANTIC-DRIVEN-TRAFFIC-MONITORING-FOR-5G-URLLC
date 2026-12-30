"""
============================================================
 RECEIVER SECTION  (server / control centre)
 Receive frames -> annotate -> PCA -> GPR -> counts -> metrics

 Usage (in this order):
   1. python receiver.py collect   # save received windows
   2. fill in annotations.csv      # manual vehicle counts
   3. python receiver.py train     # PCA + GPR + evaluation
   4. python receiver.py live      # real-time prediction
============================================================
"""
import argparse
import csv
import io
import socket
import struct
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import IncrementalPCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (ConstantKernel, Matern, RBF,
                                              RationalQuadratic, WhiteKernel)
from sklearn.preprocessing import StandardScaler

# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------
CATEGORIES = ["car", "bike", "auto", "bus", "truck"]   # edit to match your data
N_COMPONENTS = 14                # per frame -> 25 x 14 = 350 features
DATA_DIR = Path("windows")
ANNOTATIONS = Path("annotations.csv")
MODEL_FILE = Path("traffic_model.joblib")
MAX_PAYLOAD = 100 * 1024 * 1024


# ------------------------------------------------------------
# RECEPTION OF SIGNIFICANT FRAMES
# ------------------------------------------------------------
def recv_exact(conn, n):
    data = bytearray()
    while len(data) < n:
        chunk = conn.recv(min(n - len(data), 1 << 20))
        if not chunk:
            raise ConnectionError("Transmitter disconnected")
        data.extend(chunk)
    return bytes(data)


def receive_windows(port):
    with socket.create_server(("0.0.0.0", port)) as server:
        print(f"Waiting for transmitter on port {port} ...")
        conn, address = server.accept()
        with conn:
            print(f"Connected: {address[0]}")
            while True:
                size = struct.unpack("!Q", recv_exact(conn, 8))[0]
                if size == 0:
                    break
                if size > MAX_PAYLOAD:
                    raise ValueError("Payload too large")
                payload = io.BytesIO(recv_exact(conn, size))
                with np.load(payload, allow_pickle=False) as data:
                    yield data["frames"]


# ------------------------------------------------------------
# DATASET PREPARATION + MANUAL VEHICLE ANNOTATION
# ------------------------------------------------------------
def collect(port):
    DATA_DIR.mkdir(exist_ok=True)
    start = len(list(DATA_DIR.glob("window_*.npz")))   # append, never overwrite
    new_file = not ANNOTATIONS.exists()
    with ANNOTATIONS.open("a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["window"] + CATEGORIES)
        for n, frames in enumerate(receive_windows(port), start):
            name = f"window_{n:05d}.npz"
            np.savez_compressed(DATA_DIR / name, frames=frames)
            writer.writerow([name] + [""] * len(CATEGORIES))
            f.flush()
            print(f"Saved {name}")
    print(f"Now fill the vehicle counts in {ANNOTATIONS}")


def load_annotations():
    names, counts = [], []
    with ANNOTATIONS.open(newline="") as f:
        for row in csv.DictReader(f):
            if all((row[c] or "").strip() for c in CATEGORIES):
                names.append(row["window"])
                counts.append([float(row[c]) for c in CATEGORIES])
    if len(names) < 8:
        raise ValueError("Annotate at least 8 windows (200 recommended)")
    return names, np.array(counts)


# ------------------------------------------------------------
# IMAGE FLATTENING (720 x 1280 = 921,600 pixels)
# ------------------------------------------------------------
def load_frames(name):
    with np.load(DATA_DIR / name, allow_pickle=False) as data:
        return data["frames"]


def flatten(frames):
    return frames.reshape(len(frames), -1).astype(np.float32) / 255.0


# ------------------------------------------------------------
# PCA DIMENSIONALITY REDUCTION (14 components per frame)
# ------------------------------------------------------------
def fit_pca(train_names):
    # Incremental PCA: the whole training set would not fit in RAM
    pca = IncrementalPCA(n_components=N_COMPONENTS)
    for i in range(0, len(train_names), 2):            # 50 frames per batch
        batch = [flatten(load_frames(n)) for n in train_names[i:i + 2]]
        pca.partial_fit(np.vstack(batch))
    return pca


# ------------------------------------------------------------
# FEATURE VECTOR GENERATION (25 x 14 = 350 features)
# ------------------------------------------------------------
def features(pca, frames):
    return pca.transform(flatten(frames)).reshape(-1)


# ------------------------------------------------------------
# SEPARATE GPR MODEL FOR EACH VEHICLE CATEGORY
# (kernel is chosen using the validation set)
# ------------------------------------------------------------
def train_gpr(X_train, y_train, X_val, y_val):
    n = X_train.shape[1]
    scale = np.sqrt(n)           # typical distance between scaled vectors
    bounds = (1e-1, 1e4)
    bases = [RBF(scale, bounds), Matern(scale, bounds, nu=1.5),
             RationalQuadratic(length_scale=scale, length_scale_bounds=bounds)]

    best_model, best_error = None, np.inf
    for base in bases:
        kernel = ConstantKernel(1.0) * base + WhiteKernel(0.1)
        model = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                         random_state=0)
        model.fit(X_train, y_train)
        # ---------------- MODEL VALIDATION ----------------
        error = np.mean((model.predict(X_val) - y_val) ** 2)
        if error < best_error:
            best_model, best_error = model, error
    return best_model


# ------------------------------------------------------------
# GPR MODEL PREDICTION -> PREDICTED VEHICLE COUNTS
# ------------------------------------------------------------
def predict_counts(models, X):
    predictions = np.column_stack([m.predict(X) for m in models])
    return np.clip(np.rint(predictions), 0, None)


# ------------------------------------------------------------
# PERFORMANCE EVALUATION (MSE, RMSE, MAE)
# ------------------------------------------------------------
def evaluate(y_true, y_pred):
    print(f"\n{'Category':<10}{'MSE':>8}{'RMSE':>8}{'MAE':>8}")
    for i, category in enumerate(CATEGORIES):
        error = y_true[:, i] - y_pred[:, i]
        mse = np.mean(error ** 2)
        print(f"{category:<10}{mse:8.3f}{np.sqrt(mse):8.3f}"
              f"{np.mean(np.abs(error)):8.3f}")


# ------------------------------------------------------------
# TRAINING / VALIDATION / TESTING (100 / 50 / 50 windows)
# ------------------------------------------------------------
def train():
    names, Y = load_annotations()
    n = len(names)
    n_train, n_val = n // 2, n // 4      # 200 windows -> 100 / 50 / 50
    train_end, val_end = n_train, n_train + n_val
    print(f"Train {n_train} | Val {n_val} | Test {n - val_end}")

    pca = fit_pca(names[:train_end])     # fitted on training data only
    X = np.array([features(pca, load_frames(name)) for name in names])

    scaler = StandardScaler().fit(X[:train_end])
    X = scaler.transform(X)

    models = [train_gpr(X[:train_end], Y[:train_end, i],
                        X[train_end:val_end], Y[train_end:val_end, i])
              for i in range(len(CATEGORIES))]

    evaluate(Y[val_end:], predict_counts(models, X[val_end:]))
    joblib.dump({"pca": pca, "scaler": scaler, "models": models,
                 "categories": CATEGORIES}, MODEL_FILE)
    print(f"\nModel saved to {MODEL_FILE}")


# ------------------------------------------------------------
# REAL-TIME PREDICTION
# ------------------------------------------------------------
def live(port):
    bundle = joblib.load(MODEL_FILE)     # load only model files you created
    for n, frames in enumerate(receive_windows(port)):
        x = bundle["scaler"].transform([features(bundle["pca"], frames)])
        counts = predict_counts(bundle["models"], x)[0]
        result = ", ".join(f"{c}: {int(v)}"
                           for c, v in zip(bundle["categories"], counts))
        print(f"Window {n} -> {result}")


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Traffic monitoring receiver")
    parser.add_argument("mode", choices=["collect", "train", "live"])
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()

    if args.mode == "collect":
        collect(args.port)
    elif args.mode == "train":
        train()
    else:
        live(args.port)


if __name__ == "__main__":
    main()
