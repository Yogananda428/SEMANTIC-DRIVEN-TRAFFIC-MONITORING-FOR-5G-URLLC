"""LOCAL TEST (no network):  python show_camera.py <video | rtsp_url | 0>"""
import sys

import cv2

from common import *


def main():
    source = sys.argv[1] if len(sys.argv) > 1 else "0"
    source = int(source) if source.isdigit() else source
    model = load_model()
    # display refreshes once per window (every 50 sampled frames)
    for window_id, selected, frame in windows(source):
        f = features(selected, model["mean"], model["V"])
        counts = predict(kernel_vector(f, model), model)
        lines = [f"Window {window_id}"] + [
            f"{c}: {v}" for c, v in zip(CATEGORIES, counts) if v]
        for i, text in enumerate(lines):
            cv2.putText(frame, text, (20, 40 + 35 * i),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        print(" | ".join(lines))
        cv2.imshow("Traffic Monitoring", frame)
        if cv2.waitKey(1000) & 0xFF == ord("q"):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
