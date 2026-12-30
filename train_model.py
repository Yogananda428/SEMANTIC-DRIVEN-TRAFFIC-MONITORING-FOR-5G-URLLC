"""
TRAINING (run once):  python train_model.py traffic_video.mp4
Creates annotations.csv on the first run; fill it, then run again.
"""
import argparse
import csv
import os

import numpy as np

from common import *

ANNOTATIONS = "annotations.csv"
STORE = "selected_frames.dat"
BLOCK = 250                                     # images held in RAM at once


# ---------------- DATASET: 25 FRAMES PER WINDOW ----------------
def prepare(video):
    n = 0
    with open(STORE, "wb") as f:
        for window_id, selected, _ in windows(video):
            f.write(np.stack(selected).tobytes())
            n = window_id
            print(f"\rWindow {n}", end="")
            if n == 200:
                break
    print()
    return n


# ---------------- MANUAL ANNOTATIONS ----------------
def read_counts(n):
    if not os.path.exists(ANNOTATIONS):
        with open(ANNOTATIONS, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Window"] + CATEGORIES)
            w.writerows([[i] + [""] * len(CATEGORIES) for i in range(1, n + 1)])
        raise SystemExit(f"Fill {ANNOTATIONS} and run again")
    with open(ANNOTATIONS, newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["Window"]))[:n]
    Y = np.array([[float(r[c] or 0) for c in CATEGORIES] for r in rows])
    if len(Y) != n or Y.sum() == 0:
        raise SystemExit("annotations.csv is empty or has too few rows")
    return Y


# ---------------- EIGEN TRAFFIC IMAGES (Gram matrix method) ----------------
def eigen_images(X):
    N = len(X)
    mean = np.zeros(X.shape[1], np.float64)
    for i in range(0, N, BLOCK):
        mean += X[i:i+BLOCK].sum(axis=0, dtype=np.float64)
    mean = (mean / N / 255).astype(np.float32)

    def centred(i):
        return X[i:i+BLOCK].astype(np.float32) / 255 - mean

    C = np.zeros((N, N))
    for i in range(0, N, BLOCK):
        A = centred(i)
        for j in range(0, i + 1, BLOCK):
            G = A @ centred(j).T
            C[i:i+len(A), j:j+G.shape[1]] = G
            C[j:j+G.shape[1], i:i+len(A)] = G.T
    values, U = np.linalg.eigh(C / (N - 1))
    values, U = values[::-1][:COMPONENTS], U[:, ::-1][:, :COMPONENTS]
    scale = (U / np.sqrt(values * (N - 1))).astype(np.float32)
    V = np.zeros((COMPONENTS, X.shape[1]), np.float32)
    for i in range(0, N, BLOCK):
        A = centred(i)
        V += scale[i:i+len(A)].T @ A
    print("Eigenvalues:", np.round(values, 1))
    return mean, V


# ---------------- DATA AUGMENTATION (training only) ----------------
def augment(F, Y, rng):
    Z = (F - F.mean(0)) / (F.std(0) + 1e-12)
    D = sq_dist(Z, Z)
    np.fill_diagonal(D, np.inf)
    near = np.argsort(D, axis=1)[:, :min(5, len(F) - 1)]
    new_F, new_Y = [F], [Y]
    for _ in range(2):                          # 100 -> 200 extra samples
        j = near[np.arange(len(F)), rng.integers(near.shape[1], size=len(F))]
        w = rng.uniform(0.3, 0.7, (len(F), 1))
        new_F.append(w * F + (1 - w) * F[j])
        new_Y.append(np.rint(w * Y + (1 - w) * Y[j]))
    return np.vstack(new_F), np.vstack(new_Y)


def solve(F, Y, sigma1, sigma2):
    K = np.exp(-sq_dist(F, F) / sigma2 ** 2)
    return np.linalg.solve(K + sigma1 ** 2 * np.eye(len(F)), Y)


# ---------------- HYPERPARAMETERS BY 5-FOLD CROSS-VALIDATION -------------
def cross_validate(F, Y):
    base = np.sqrt(np.median(sq_dist(F, F)))
    S1 = [0.01, 0.03, 0.1, 0.3, 1.0]
    S2 = [base * m for m in (0.25, 0.5, 1, 2, 4)]
    error = np.zeros((len(S1), len(S2), Y.shape[1]))
    for test in np.array_split(np.arange(len(F)), 5):
        train = np.setdiff1d(np.arange(len(F)), test)
        A, B = augment(F[train], Y[train], np.random.default_rng(0))
        for i, s1 in enumerate(S1):
            for j, s2 in enumerate(S2):
                k = np.exp(-sq_dist(F[test], A) / s2 ** 2)
                pred = k @ solve(A, B, s1, s2)
                error[i, j] += ((pred - Y[test]) ** 2).sum(0)
    best = [np.unravel_index(error[:, :, c].argmin(), error.shape[:2])
            for c in range(Y.shape[1])]
    return [(S1[i], S2[j]) for i, j in best]


# ---------------- EVALUATION ----------------
def evaluate(title, F, Y, model):
    P = np.array([predict(kernel_vector(f, model), model) for f in F])
    print(f"\n{title}\n{'Category':<12}{'MSE':>7}{'RMSE':>7}{'MAE':>7}")
    for c, name in enumerate(CATEGORIES):
        e = P[:, c] - Y[:, c]
        m = np.mean(e ** 2)
        print(f"{name:<12}{m:7.2f}{np.sqrt(m):7.2f}{np.mean(np.abs(e)):7.2f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    args = parser.parse_args()

    n = prepare(args.video)
    if n < 32:
        raise SystemExit("Need at least 32 windows (200 as in the report)")
    Y = read_counts(n)
    n_train, n_val = n // 2, n // 4             # 100 / 50 / 50

    frames = np.memmap(STORE, np.uint8, "r", shape=(n * 25, HEIGHT * WIDTH))
    mean, V = eigen_images(frames[:n_train * 25])
    F = np.array([features(frames[i*25:(i+1)*25], mean, V) for i in range(n)],
                 dtype=np.float64)

    params = cross_validate(F[:n_train], Y[:n_train])
    A, B = augment(F[:n_train], Y[:n_train], np.random.default_rng(42))
    alpha = np.array([solve(A, B[:, c], *params[c]) for c in range(len(CATEGORIES))])
    sigma2 = np.array([p[1] for p in params])
    model = dict(mean=mean, V=V, X_train=A, alpha=alpha,
                 sigma2=sigma2, sigma_ref=sigma2.max())
    np.savez("model.npz", **model)

    end = n_train + n_val
    evaluate("VALIDATION", F[n_train:end], Y[n_train:end], model)
    evaluate("TESTING", F[end:], Y[end:], model)
    print("\nSaved model.npz (copy it to both transmitter and receiver)")


if __name__ == "__main__":
    main()
