"""
TRANSMITTER:  python send_data.py <rtsp_url | video | 0> --ip <receiver_ip>
"""
import argparse
import queue
import socket
import threading

from common import *


# ---------------- CAPTURE THREAD (keeps reading while we process) ---------
def capture(source, jobs):
    try:
        for item in windows(source):
            jobs.put(item)
    finally:
        jobs.put(None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("--ip", default="127.0.0.1")
    args = parser.parse_args()
    source = int(args.source) if args.source.isdigit() else args.source

    model = load_model()
    jobs = queue.Queue(maxsize=4)
    threading.Thread(target=capture, args=(source, jobs), daemon=True).start()

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        while (item := jobs.get()) is not None:
            window_id, selected, _ = item
            start = time.perf_counter()
            # ---------------- SEMANTIC FEATURE + KERNEL VECTOR ------------
            k = kernel_vector(features(selected, model["mean"], model["V"]), model)
            ms = (time.perf_counter() - start) * 1000
            # ---------------- TRANSMIT OVER 5G ----------------
            packet = pack(window_id, k)
            sock.sendto(packet, (args.ip, UDP_PORT))
            print(f"Window {window_id}: {len(packet)} bytes, compute {ms:.0f} ms")


if __name__ == "__main__":
    main()
