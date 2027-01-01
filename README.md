# 🚗 Real-Time 3D Perception System

### ▶️ Live Demo: https://huggingface.co/spaces/BalaSriram07/realtime-3d-perception
Upload any road image and see detection, depth, Bird's-Eye View and collision-risk analysis live.

Advanced computer-vision system for autonomous driving: **YOLO11 detection +
ByteTrack tracking + monocular depth estimation (Depth Anything V2) + 3D
positioning + Bird's-Eye View mapping + collision-risk (time-to-collision)
alerts**, served as a live website with a REST API.

> Built by **Bala Sriram** — B.Tech AI & Data Science, VSB College of
> Engineering and Technical Campus. Aspiring AI/ML Engineer & Researcher.
> [GitHub](https://github.com/BalaSriram07) ·
> [LinkedIn](https://www.linkedin.com/in/bala-sriram-a-597165371)

## ✨ What it does

| Layer | Technology | Concept |
|---|---|---|
| Detection | YOLO11 | Single-pass detection, NMS |
| Tracking | ByteTrack | Persistent IDs, Kalman motion model |
| Depth | Depth Anything V2 | Monocular depth estimation |
| 3D geometry | Pinhole camera model | Distance + lateral offset per object |
| BEV | Coordinate transform | Top-down radar-style map |
| Risk engine | TTC = distance / closing speed | Danger < 2 s, warning < 4 s |
| Serving | FastAPI + Docker | Live dashboard, MJPEG stream, REST API |

## 🌐 Live Website

- `/` — dashboard: annotated camera view + BEV map + object table
- `/video` — MJPEG stream
- `/api/perception` — live JSON (objects, distance, TTC, risk, FPS)
- `/api/analyze` — POST any image, get 3D perception JSON
- `/docs` — interactive API documentation

## 🚀 Run Locally

```bash
pip install -r requirements.txt
# place a driving video as sample.mp4, then:
uvicorn app:app --host 0.0.0.0 --port 7860
# open http://localhost:7860
```

## ☁️ Deploy (free)

**Hugging Face Spaces (recommended, free CPU/GPU):**
1. Create a Space at huggingface.co/new-space → SDK: **Docker**
2. Upload all files from this repo (the YAML header above configures the Space)
3. Your live website: `https://huggingface.co/spaces/<you>/realtime-3d-perception`

**Docker anywhere:**
```bash
docker build -t perception .
docker run -p 7860:7860 perception
```

## ⚡ Optimization

Detection stage benchmarked on Tesla T4 (see Smart Campus Safety Monitor):
PyTorch FP32 113.7 FPS → TensorRT FP16 **326.5 FPS** (2.9× speedup).
Swap `yolo11n.pt` for `yolo11n.engine` in `perception.py` on GPU deployments.

## 🗺️ Roadmap

- [x] Detection + tracking + depth + BEV + TTC risk engine
- [x] Live website + REST API + Docker deployment
- [ ] TensorRT engine for full pipeline on GPU
- [ ] Lane detection + drivable-area segmentation
- [ ] Multi-camera surround view
