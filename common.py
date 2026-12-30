"""Shared pipeline used by all the scripts (keep in the same folder)."""
import struct
import time
from collections import deque

import cv2
import numpy as np

# ---------------- CONFIGURATION (as in the report) ----------------
FPS, WINDOW, STRIDE = 15, 75, 50
HEIGHT, WIDTH, COMPONENTS = 720, 1280, 14
CATEGORIES = ["Cars", "Bikes", "ARW", "Bus", "LCV", "Truck",
              "Bicycle", "Pedestrian", "Tractor", "Lorry"]
UDP_PORT = 5005
HEADER = struct.Struct("!IdI")          # window id, send time, vector length


# ---------------- 15 FPS FRAMES, GRAYSCALE ----------------
def read_frames(source):
    live = isinstance(source, int) or "://" in source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise IOError(f"Cannot open {source}")
    step = 1.0
    if not live:
        step = max(cap.get(cv2.CAP_PROP_FPS) / FPS, 1.0)
    index, next_pick, next_time = 0, 0.0, time.monotonic()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if live:                       # sample by clock for a camera/RTSP
            now = time.monotonic()
            take = now >= next_time
            if take:
                next_time = max(next_time + 1 / FPS, now)
        else:                          # sample by frame number for a file
            take = index >= next_pick
            if take:
                next_pick += step
        index += 1
        if take:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            yield cv2.resize(gray, (WIDTH, HEIGHT)), frame
    cap.release()


# ---------------- MSE, PEAKS, 25 SIGNIFICANT FRAMES ----------------
def mse(a, b):
    diff = a.astype(np.float32) / 255 - b.astype(np.float32) / 255
    return float(np.mean(diff * diff))


def select_frames(frames, scores):
    """scores[i] = MSE between frame i and frame i+1 (74 values)."""
    d = np.asarray(scores)
    peaks = [i for i in range(1, len(d) - 1) if d[i] > d[i-1] and d[i] >= d[i+1]]
    chosen = []
    for group in (peaks, range(len(d))):       # all scores only as fallback
        for i in sorted(group, key=lambda i: d[i], reverse=True):
            c = i + 1                          # frame where change appears
            if (len(chosen) < 5 and 2 <= c <= WINDOW - 3
                    and all(abs(c - p) >= 5 for p in chosen)):
                chosen.append(c)
    if len(chosen) < 5:
        chosen = [2, 19, 37, 55, 72]
    return [frames[c + k] for c in sorted(chosen) for k in range(-2, 3)]


# ---------------- SLIDING WINDOWS (75 frames, stride 50) ----------------
def windows(source):
    frames, scores = deque(maxlen=WINDOW), deque(maxlen=WINDOW - 1)
    count, window_id = 0, 0
    for gray, colour in read_frames(source):
        if frames:
            scores.append(mse(gray, frames[-1]))
        frames.append(gray)
        count += 1
        if count >= WINDOW and (count - WINDOW) % STRIDE == 0:
            window_id += 1
            yield window_id, select_frames(list(frames), list(scores)), colour


# ---------------- PCA FEATURES AND GAUSSIAN KERNEL ----------------
def features(selected, mean, V):
    X = np.stack(selected).reshape(25, -1).astype(np.float32) / 255 - mean
    return (X @ V.T).reshape(-1)               # 25 x 14 = 350


def sq_dist(A, B):
    d = (A*A).sum(1)[:, None] + (B*B).sum(1)[None] - 2 * A @ B.T
    return np.maximum(d, 0)


def kernel_vector(f, model):
    d = sq_dist(f[None].astype(np.float64), model["X_train"])[0]
    return np.exp(-d / float(model["sigma_ref"]) ** 2).astype(np.float32)


# ---------------- GPR PREDICTION AT THE RECEIVER ----------------
def predict(k_ref, model):
    counts = []
    for alpha, sigma in zip(model["alpha"], model["sigma2"]):
        # convert the received vector to this category's kernel width
        k = k_ref.astype(np.float64) ** ((float(model["sigma_ref"]) / sigma) ** 2)
        counts.append(max(int(np.rint(k @ alpha)), 0))
    return counts


def load_model(path="model.npz"):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


# ---------------- UDP PACKET ----------------
def pack(window_id, k):
    return HEADER.pack(window_id, time.time(), len(k)) + k.astype(">f4").tobytes()


def unpack(data):
    window_id, sent, n = HEADER.unpack_from(data)
    return window_id, sent, np.frombuffer(data, ">f4", n, HEADER.size)
