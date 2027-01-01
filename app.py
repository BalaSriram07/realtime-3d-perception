"""Gradio live demo for Hugging Face Spaces (free, no Docker).

Upload to a Gradio Space as app.py together with perception.py
and requirements.txt (gradio, ultralytics, opencv-python-headless, numpy).
"""
import cv2
import gradio as gr
import numpy as np

from perception import Perception

perception = None  # lazy load inside GPU function (ZeroGPU requirement)

try:
    import spaces
    gpu = spaces.GPU(duration=60)
except Exception:
    def gpu(fn):
        return fn
RISK_COLOR = {"safe": (0, 255, 0), "warning": (0, 200, 255), "danger": (0, 0, 255)}


def annotate(frame, result):
    for o in result["objects"]:
        x1, y1, x2, y2 = o["box"]
        c = RISK_COLOR[o["risk"]]
        cv2.rectangle(frame, (x1, y1), (x2, y2), c, 2)
        label = f"#{o['id']} {o['cls']} {o['distance_m']}m"
        if o["ttc_s"]:
            label += f" TTC {o['ttc_s']}s"
        cv2.putText(frame, label, (x1, max(y1 - 8, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 2)
    return frame[:, :, ::-1]


def bev_image(result, size=480):
    img = np.full((size, size, 3), (40, 22, 10), dtype=np.uint8)  # dark blue BGR-ish
    img[:] = (58, 35, 16)
    for r in (10, 20, 30, 40, 50):
        cv2.circle(img, (240, 460), r * 7, (120, 90, 40), 1)
        cv2.putText(img, f"{r}m", (246, 460 - r * 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
    cv2.rectangle(img, (228, 438), (252, 478), (0, 220, 255), -1)
    cv2.putText(img, "EGO", (231, 462), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    for o in result["objects"]:
        x = int(240 + o["lateral_m"] * 7)
        y = int(460 - o["distance_m"] * 7)
        if 0 <= x < size and 0 <= y < size:
            c = RISK_COLOR[o["risk"]]
            cv2.circle(img, (x, y), 6 if o["cls"] == "person" else 9, c, -1)
            cv2.putText(img, f"#{o['id']} {o['distance_m']}m", (x + 11, y + 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    return img[:, :, ::-1]


@gpu
def analyze(image):
    global perception
    if perception is None:
        perception = Perception()
    if image is None:
        return None, None, "Upload a road image to run 3D perception."
    frame = image[:, :, ::-1].copy()
    result = perception.process(frame)
    rows = "\n".join(
        f"#{o['id']} {o['cls']}: {o['distance_m']} m away, lateral {o['lateral_m']} m, "
        f"risk {o['risk'].upper()}" + (f", TTC {o['ttc_s']}s" if o["ttc_s"] else "")
        for o in result["objects"]) or "No objects detected."
    summary = (f"FPS {result['fps']} · latency {result['latency_ms']} ms · "
               f"{len(result['objects'])} objects\n\n{rows}")
    return annotate(frame, result), bev_image(result), summary


demo = gr.Interface(
    fn=analyze,
    inputs=gr.Image(label="Upload a road / dashcam image"),
    outputs=[gr.Image(label="3D-Annotated View"),
             gr.Image(label="Bird's-Eye View"),
             gr.Textbox(label="Perception Results", lines=10)],
    title="🚗 Real-Time 3D Perception System",
    description=("YOLO11 detection + ByteTrack tracking + monocular depth + "
                 "Bird's-Eye View + collision-risk (TTC) alerts. "
                 "Built by Bala Sriram — AI/ML Engineer & Researcher."),
)

if __name__ == "__main__":
    demo.launch()
