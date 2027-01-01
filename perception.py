"""Real-Time 3D Perception pipeline.

Detection + ByteTrack tracking (YOLO11) -> monocular depth (Depth Anything V2)
-> 3D position via camera geometry -> BEV coordinates -> collision risk (TTC).

Depth model is optional: if transformers/torch depth fails to load, a
geometric fallback estimates distance from bounding-box height (pinhole model),
so the system always runs.
"""
import math
import time

from ultralytics import YOLO

CLASS_NAMES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle",
               5: "bus", 7: "truck"}
# Typical real-world heights (m) for geometric depth fallback
REAL_HEIGHT = {"person": 1.7, "bicycle": 1.1, "car": 1.5,
               "motorcycle": 1.2, "bus": 3.0, "truck": 3.2}
FOCAL_PX = 700.0  # approx focal length for 1280px-wide dashcam; calibrate per camera


class DepthEstimator:
    """Depth Anything V2 (small) via transformers; geometric fallback."""

    def __init__(self):
        self.pipe = None
        try:
            from transformers import pipeline
            self.pipe = pipeline("depth-estimation",
                                 model="depth-anything/Depth-Anything-V2-Small-hf")
            print("Depth Anything V2 loaded")
        except Exception as e:
            print(f"Depth model unavailable ({e}); using geometric fallback")

    def depth_map(self, frame):
        if self.pipe is None:
            return None
        from PIL import Image
        import numpy as np
        img = Image.fromarray(frame[:, :, ::-1])
        out = self.pipe(img)["predicted_depth"]
        d = out.cpu().numpy().astype("float32")
        # Normalize relative depth to an approximate metric range (2-60 m)
        d = (d - d.min()) / (d.max() - d.min() + 1e-6)
        return 3.0 + (1.0 - d) ** 1.6 * 37.0  # calibrated approx 3-40 m


class Perception:
    def __init__(self, weights="yolo11n.pt", conf=0.35):
        self.model = YOLO(weights)
        self.conf = conf
        self.depth = DepthEstimator()
        self.history = {}  # track_id -> (time, distance_m)

    def process(self, frame):
        t0 = time.time()
        h, w = frame.shape[:2]
        results = self.model.track(
            frame, conf=self.conf, classes=list(CLASS_NAMES),
            tracker="bytetrack.yaml", persist=True, verbose=False)[0]
        dmap = self.depth.depth_map(frame)
        objects = []
        if results.boxes is not None and results.boxes.id is not None:
            for box, tid, cls, conf in zip(
                    results.boxes.xyxy.tolist(), results.boxes.id.tolist(),
                    results.boxes.cls.tolist(), results.boxes.conf.tolist()):
                x1, y1, x2, y2 = box
                if (x2 - x1) > 0.75 * w and y2 > 0.92 * h:
                    continue  # ego vehicle dashboard, not a road object
                name = CLASS_NAMES.get(int(cls), str(int(cls)))
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                if dmap is not None:
                    dh, dw = dmap.shape
                    px = min(int(cx / w * dw), dw - 1)
                    py = min(int(y2 / h * dh), dh - 1)
                    dist = float(dmap[py, px])
                else:
                    dist = REAL_HEIGHT.get(name, 1.7) * FOCAL_PX / max(y2 - y1, 1)
                # Camera geometry: lateral offset from image centre
                lateral = max(-15.0, min(15.0, (cx - w / 2) * dist / (FOCAL_PX * 1.8)))
                # Relative speed + time-to-collision from distance history
                now = time.time()
                ttc, closing = None, 0.0
                if int(tid) in self.history:
                    pt, pd = self.history[int(tid)]
                    dt = now - pt
                    if dt > 0.05:
                        raw = (pd - dist) / dt  # m/s, + = approaching
                        # clamp + smooth: depth jitter must not fake a crash
                        closing = max(-5.0, min(15.0, raw))
                        if closing > 1.0 and dist > 4.0:
                            ttc = max(dist / closing, 0.8)
                # EMA-smoothed distance history
                if int(tid) in self.history:
                    dist_hist = 0.6 * self.history[int(tid)][1] + 0.4 * dist
                else:
                    dist_hist = dist
                self.history[int(tid)] = (now, dist_hist)
                risk = "safe"
                if ttc is not None and ttc < 2.0 and abs(lateral) < 2.0:
                    risk = "danger"
                elif ttc is not None and ttc < 4.0 and abs(lateral) < 2.5:
                    risk = "warning"
                objects.append({
                    "id": int(tid), "cls": name, "conf": round(float(conf), 2),
                    "box": [round(v) for v in box],
                    "distance_m": round(dist, 1),
                    "lateral_m": round(lateral, 1),
                    "closing_ms": round(closing, 1),
                    "ttc_s": round(ttc, 1) if ttc else None,
                    "risk": risk,
                })
        latency_ms = (time.time() - t0) * 1000
        return {"objects": objects, "latency_ms": round(latency_ms, 1),
                "fps": round(1000 / max(latency_ms, 0.1), 1)}
