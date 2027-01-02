"""Gradio live demo for Hugging Face Spaces (free, no Docker).

Upload to a Gradio Space as app.py together with perception.py
and requirements.txt (gradio, ultralytics, opencv-python-headless, numpy).
"""
import cv2
import gradio as gr
import numpy as np

from perception import Perception, draw_lane

perception = None  # lazy load inside GPU function (ZeroGPU requirement)

try:
    import spaces
    gpu = spaces.GPU(duration=60)
except Exception:
    def gpu(fn):
        return fn
RISK_COLOR = {"safe": (0, 255, 0), "warning": (0, 200, 255), "danger": (0, 0, 255)}


def lane_text(result):
    lane = result.get("lane") or {}
    if not lane.get("detected"):
        return "Lane: not detected (needs visible lane markings)"
    return (f"Lane: detected, ego {lane['status'].replace('_', ' ')} "
            f"(offset {lane['offset_ratio']:+.1%} of frame width)")


def annotate(frame, result):
    draw_lane(frame, result.get("lane"))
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
               f"{len(result['objects'])} objects\n{lane_text(result)}\n\n{rows}")
    return annotate(frame, result), bev_image(result), summary



@gpu
def analyze_video(video_path):
    """Process a dashcam clip frame-by-frame -> annotated video + risk summary."""
    global perception
    if perception is None:
        perception = Perception()
    if not video_path:
        return None, "Upload a dashcam video clip."
    cap = cv2.VideoCapture(video_path)
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
    w, h = int(cap.get(3)), int(cap.get(4))
    out_path = "/tmp/perception_output.mp4"
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"),
                             min(fps_in, 15), (w, h))
    frames, danger_frames, max_objects, min_ttc, lane_frames = 0, 0, 0, None, 0
    step = max(1, int(fps_in // 10))  # process ~10 fps for speed
    idx = 0
    while frames < 300:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if idx % step:
            continue
        result = perception.process(frame)
        max_objects = max(max_objects, len(result["objects"]))
        if (result.get("lane") or {}).get("detected"):
            lane_frames += 1
        if any(o["risk"] == "danger" for o in result["objects"]):
            danger_frames += 1
        ttcs = [o["ttc_s"] for o in result["objects"] if o["ttc_s"]]
        if ttcs:
            m = min(ttcs)
            min_ttc = m if min_ttc is None else min(min_ttc, m)
        writer.write(annotate(frame, result)[:, :, ::-1])
        frames += 1
    cap.release(); writer.release()
    summary = (f"Processed {frames} frames · max {max_objects} objects in a frame · "
               f"danger-risk frames: {danger_frames} · "
               f"minimum TTC: {min_ttc if min_ttc else 'n/a'} s · "
               f"lane detected in {lane_frames}/{frames} frames")
    return out_path, summary


image_demo = gr.Interface(
    fn=analyze,
    inputs=gr.Image(label="Upload a road / dashcam image"),
    outputs=[gr.Image(label="3D-Annotated View"),
             gr.Image(label="Bird's-Eye View"),
             gr.Textbox(label="Perception Results", lines=10)],
    title="🚗 Real-Time 3D Perception System",
    description=("YOLO11 detection + ByteTrack tracking + monocular depth + "
                 "lane detection + Bird's-Eye View + collision-risk (TTC) alerts. "
                 "Built by Bala Sriram — AI/ML Engineer & Researcher."),
)

video_demo = gr.Interface(
    fn=analyze_video,
    inputs=gr.Video(label="Upload a dashcam video clip"),
    outputs=[gr.Video(label="3D-Annotated Video"),
             gr.Textbox(label="Risk Summary", lines=4)],
    title="🎥 Video Perception",
    description="Frame-by-frame detection, tracking, depth and TTC risk analysis.",
)

demo = gr.TabbedInterface([image_demo, video_demo],
                          ["🖼️ Image Perception", "🎥 Video Perception"])

if __name__ == "__main__":
    demo.launch()
