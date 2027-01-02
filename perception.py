"""Real-Time 3D Perception pipeline.

Detection + ByteTrack tracking (YOLO11) -> monocular depth (Depth Anything V2)
-> 3D position via camera geometry -> BEV coordinates -> collision risk (TTC).

Depth model is optional: if transformers/torch depth fails to load, a
geometric fallback estimates distance from bounding-box height (pinhole model),
so the system always runs.
"""
import math
import time

import cv2
import numpy as np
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


class LaneDetector:
    """Classical lane detection: Canny edges + trapezoid ROI + Hough lines.

    Fits one line per side (x as a function of y, length-weighted), smooths
    the endpoints across frames with an EMA so video output does not jitter,
    and reports the ego vehicle's offset from the lane centre. No extra
    model or weights needed, so it runs anywhere OpenCV runs. It needs
    visible lane markings; on unmarked roads it honestly reports
    ``detected: False`` instead of inventing a lane.
    """

    def __init__(self, alpha=0.35, max_misses=8):
        self.alpha = alpha          # EMA weight for the newest frame
        self.max_misses = max_misses
        self.smoothed = None        # (left_pts, right_pts), each [(x,y),(x,y)]
        self.misses = 0

    @staticmethod
    def _fit_side(segments, y_bottom, y_top):
        """Length-weighted line fit for one side; returns [(x,y),(x,y)]."""
        xs, ys, ws = [], [], []
        for x1, y1, x2, y2 in segments:
            length = math.hypot(x2 - x1, y2 - y1)
            xs += [x1, x2]
            ys += [y1, y2]
            ws += [length, length]
        if len(xs) < 4:
            return None
        # Fit x = a*y + b (near-vertical lines fit badly as y = f(x)).
        a, b = np.polyfit(ys, xs, 1, w=ws)
        return [(float(a * y_bottom + b), float(y_bottom)),
                (float(a * y_top + b), float(y_top))]

    def detect(self, frame):
        h, w = frame.shape[:2]
        y_bottom, y_top = h - 1, int(h * 0.62)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(gray, 50, 150)
        roi = np.zeros_like(edges)
        trapezoid = np.array([[(int(w * 0.05), h), (int(w * 0.42), int(h * 0.58)),
                               (int(w * 0.58), int(h * 0.58)),
                               (int(w * 0.95), h)]], dtype=np.int32)
        cv2.fillPoly(roi, trapezoid, 255)
        edges = cv2.bitwise_and(edges, roi)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=40,
                                minLineLength=max(30, w // 25), maxLineGap=30)
        left_segs, right_segs = [], []
        if lines is not None:
            for x1, y1, x2, y2 in lines.reshape(-1, 4):  # shape varies by OpenCV version
                if x2 == x1:
                    continue
                slope = (y2 - y1) / (x2 - x1)
                if not 0.35 < abs(slope) < 2.5:
                    continue  # near-horizontal/vertical: not a lane edge
                if slope < 0 and max(x1, x2) < w * 0.65:
                    left_segs.append((x1, y1, x2, y2))
                elif slope > 0 and min(x1, x2) > w * 0.35:
                    right_segs.append((x1, y1, x2, y2))
        left = self._fit_side(left_segs, y_bottom, y_top)
        right = self._fit_side(right_segs, y_bottom, y_top)
        if left and right:
            width_bottom = right[0][0] - left[0][0]
            width_top = right[1][0] - left[1][0]
            sane = (left[0][0] < w / 2 < right[0][0]
                    and 0.25 * w < width_bottom < 0.98 * w
                    and 0 < width_top < width_bottom)
            if not sane:
                left = right = None
        if left and right:
            if self.smoothed is None:
                self.smoothed = (left, right)
            else:
                a = self.alpha
                self.smoothed = tuple(
                    [(a * nx + (1 - a) * ox, a * ny + (1 - a) * oy)
                     for (nx, ny), (ox, oy) in zip(new, old)]
                    for new, old in zip((left, right), self.smoothed))
            self.misses = 0
        else:
            self.misses += 1
            if self.misses > self.max_misses:
                self.smoothed = None
        if self.smoothed is None:
            return {"detected": False, "left": None, "right": None,
                    "offset_ratio": None, "status": "not_detected"}
        left, right = self.smoothed
        lane_centre = (left[0][0] + right[0][0]) / 2
        # +offset: lane centre is right of image centre -> ego sits left.
        offset_ratio = (lane_centre - w / 2) / w
        if abs(offset_ratio) <= 0.06:
            status = "centred"
        elif offset_ratio > 0:
            status = "ego_left_of_centre"
        else:
            status = "ego_right_of_centre"
        return {"detected": True,
                "left": [[round(x), round(y)] for x, y in left],
                "right": [[round(x), round(y)] for x, y in right],
                "offset_ratio": round(float(offset_ratio), 3),
                "status": status}


def draw_lane(frame, lane):
    """Draw the drivable-area overlay (translucent fill + boundary lines)."""
    if not lane or not lane.get("detected"):
        return frame
    polygon = np.array([lane["left"][0], lane["left"][1],
                        lane["right"][1], lane["right"][0]], dtype=np.int32)
    overlay = frame.copy()
    cv2.fillPoly(overlay, [polygon], (0, 200, 80))
    cv2.addWeighted(overlay, 0.28, frame, 0.72, 0, frame)
    for side in ("left", "right"):
        p1, p2 = [tuple(p) for p in lane[side]]
        cv2.line(frame, p1, p2, (0, 255, 255), 4)
    return frame


class Perception:
    def __init__(self, weights="yolo11n.pt", conf=0.35):
        self.model = YOLO(weights)
        self.conf = conf
        self.depth = DepthEstimator()
        self.lanes = LaneDetector()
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
        lane = self.lanes.detect(frame)
        latency_ms = (time.time() - t0) * 1000
        return {"objects": objects, "lane": lane,
                "latency_ms": round(latency_ms, 1),
                "fps": round(1000 / max(latency_ms, 0.1), 1)}
