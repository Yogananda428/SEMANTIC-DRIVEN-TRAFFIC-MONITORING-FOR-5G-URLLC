"""RECEIVER with live graphs:  python get_data.py"""
import socket
import threading
from collections import deque

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from common import *

history = deque(maxlen=200)                     # (window id, counts)


# ---------------- RECEIVE KERNEL VECTOR AND PREDICT ----------------
def receive(model):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(("0.0.0.0", UDP_PORT))
        print(f"Listening on UDP port {UDP_PORT} ...")
        while True:
            data, _ = sock.recvfrom(4096)
            try:
                window_id, sent, k = unpack(data)
                counts = predict(k, model)
            except Exception as error:
                print("Bad packet:", error)
                continue
            history.append((window_id, counts))
            shown = ", ".join(f"{c}={v}" for c, v in zip(CATEGORIES, counts))
            # delay is meaningful only if both clocks are synchronised
            print(f"Window {window_id} ({(time.time()-sent)*1000:.0f} ms): {shown}")


# ---------------- LIVE GRAPHS (cars and bikes) ----------------
def update(_, axes):
    data = list(history)
    for ax, column, colour in zip(axes, (0, 1), ("red", "blue")):
        ax.clear()
        ax.plot([w for w, _ in data], [c[column] for _, c in data],
                "o-", color=colour)
        ax.set_title(f"{CATEGORIES[column]} per window")
        ax.set_xlabel("Window")
        ax.set_ylabel("Count")
        ax.grid(True)


if __name__ == "__main__":
    threading.Thread(target=receive, args=(load_model(),), daemon=True).start()
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    animation = FuncAnimation(fig, update, fargs=(axes,), interval=500,
                              cache_frame_data=False)
    plt.tight_layout()
    plt.show()
