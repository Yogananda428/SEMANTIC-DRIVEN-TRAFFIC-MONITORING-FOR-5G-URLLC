"""
============================================================
 TRANSMITTER SECTION  (camera / roadside unit)
 Video -> 15 FPS frames -> grayscale -> normalisation
 -> 75-frame windows -> MSE -> peaks -> 25 frames -> send

 Usage:
   python transmitter.py traffic.mp4 --host <receiver_ip>
============================================================
"""
import argparse
import io
import socket
import struct

import cv2
import numpy as np

# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------
TARGET_FPS = 15
WINDOW_SIZE = 75                 # frames per window (5 s)
NUM_PEAKS = 5
NEIGHBOURS = 2                   # 2 before + 2 after each peak
HEIGHT, WIDTH = 720, 1280


# ------------------------------------------------------------
# VIDEO FRAME EXTRACTION (15 FPS)
# ------------------------------------------------------------
def extract_frames(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if src_fps < TARGET_FPS - 0.5:
        raise ValueError(f"Video is {src_fps:.2f} FPS; need at least {TARGET_FPS}")

    step = max(src_fps / TARGET_FPS, 1.0)
    index, next_pick = 0, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if index >= next_pick:
            yield frame
            next_pick += step
        index += 1
    cap.release()


# ------------------------------------------------------------
# GRAYSCALE CONVERSION
# ------------------------------------------------------------
def to_grayscale(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (WIDTH, HEIGHT))


# ------------------------------------------------------------
# IMAGE NORMALIZATION (Pixel / 255)
# ------------------------------------------------------------
def normalize(gray):
    return gray.astype(np.float32) / 255.0


# ------------------------------------------------------------
# FRAME WINDOW GENERATION (75 frames per window)
# ------------------------------------------------------------
def generate_windows(video_path):
    window = []
    for frame in extract_frames(video_path):
        window.append(to_grayscale(frame))
        if len(window) == WINDOW_SIZE:
            yield np.stack(window)
            window = []          # an incomplete last window is dropped


# ------------------------------------------------------------
# CONSECUTIVE FRAME MSE CALCULATION
# ------------------------------------------------------------
def consecutive_mse(window):
    mse = np.zeros(len(window), dtype=np.float64)
    previous = normalize(window[0])
    for i in range(1, len(window)):
        current = normalize(window[i])
        mse[i] = np.mean((current - previous) ** 2)
        previous = current
    return mse


# ------------------------------------------------------------
# LOCAL PEAK DETECTION
# ------------------------------------------------------------
def detect_peaks(mse):
    # Keep centres in range so that +/-2 neighbours always exist
    valid = range(NEIGHBOURS, len(mse) - NEIGHBOURS)
    local = [i for i in valid if mse[i] >= mse[i - 1] and mse[i] >= mse[i + 1]]
    local.sort(key=lambda i: mse[i], reverse=True)
    others = sorted(valid, key=lambda i: mse[i], reverse=True)

    # Strongest local peaks first, without overlapping groups
    peaks = []
    for i in local + others:
        if all(abs(i - p) > 2 * NEIGHBOURS for p in peaks):
            peaks.append(i)
        if len(peaks) == NUM_PEAKS:
            return sorted(peaks)

    # Rare fallback: use evenly spaced centres
    return np.linspace(NEIGHBOURS, len(mse) - 1 - NEIGHBOURS,
                       NUM_PEAKS).astype(int).tolist()


# ------------------------------------------------------------
# SIGNIFICANT FRAME SELECTION (5 peaks x 5 = 25 frames)
# ------------------------------------------------------------
def select_significant_frames(window):
    peaks = detect_peaks(consecutive_mse(window))
    indices = [p + k for p in peaks for k in range(-NEIGHBOURS, NEIGHBOURS + 1)]
    return window[indices]


# ------------------------------------------------------------
# TRANSMISSION OVER THE NETWORK (TCP over the 5G link)
# ------------------------------------------------------------
def send_window(sock, frames):
    buffer = io.BytesIO()
    np.savez_compressed(buffer, frames=frames)
    payload = buffer.getvalue()
    sock.sendall(struct.pack("!Q", len(payload)) + payload)
    return len(payload)


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Traffic video transmitter")
    parser.add_argument("video")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()

    with socket.create_connection((args.host, args.port)) as sock:
        for n, window in enumerate(generate_windows(args.video)):
            size = send_window(sock, select_significant_frames(window))
            print(f"Window {n}: sent 25 frames ({size / 1e6:.2f} MB)")
        sock.sendall(struct.pack("!Q", 0))      # end-of-stream marker


if __name__ == "__main__":
    main()
