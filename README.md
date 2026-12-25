# Drone Hawk X (`dronewatch-surveillance`)

A local computer vision **prototype** that detects drones/UAVs in uploaded images, webcam frames, or video clips using **YOLOv8**, **OpenCV**, **FastAPI**, and **React**. It runs locally without sending images to a cloud inference API.

<p align="center">
  <img src="assets/drone-hawk-black-ui.png" alt="Drone Hawk X Operator UI" width="100%" />
</p>

---

## How It Works (4 Simple Steps)

```
Image / Video / Webcam Frame
        │
        ▼
1. Primary YOLOv8 Model (`backend/models/drone_yolov8n.pt`)
   Finds candidate drone bounding boxes + confidence score.
        │
        ▼
2. Secondary COCO Overlap Filter (`yolov8n.pt`)
   Checks if the candidate overlaps a `cell phone`, `tv`, `laptop`,
   `monitor`, `bird`, `kite`, or common indoor object and suppresses it.
        │
        ▼
3. IoU Tracker (`DroneKinematicTracker` in `local_detector.py`)
   Links detections across frames and estimates pixel speed/heading.
        │
        ▼
4. FastAPI Response + UI Overlay
   Returns bounding boxes, tracks, and adds an entry to an in-memory log list.
```

---

## Project Structure — What Every File Actually Does

```text
dronewatch-surveillance/
├── README.md                          # This guide
├── LICENSE                            # MIT License
├── run_app.bat                        # Windows helper to launch the app
├── run_dronewatch.bat                 # Windows helper to launch FastAPI + React UI
├── run_simple_ui.bat                  # Windows helper to launch only FastAPI + HTML UI
├── run_drone_hawk.py                  # Python launcher script
├── assets/
│   ├── drone-hawk-black-ui.png        # Screenshot (dark UI)
│   └── drone-hawk-glass-ui.png        # Screenshot (glass UI)
├── backend/
│   ├── main.py                        # FastAPI server & API routes
│   ├── local_detector.py              # YOLOv8 drone model, COCO overlap filter & tracker
│   ├── gemini_service.py              # Optional Gemini helper (not used by local mode)
│   ├── generate_real_world_videos.py  # Generates synthetic .mp4 test clips from still images
│   ├── test_accuracy.py               # Evaluates 17 hand-picked local sample images
│   ├── test_video_verification.py     # Script to test video processing pipeline
│   ├── simple_ui.html                 # Zero-build single-page HTML interface
│   ├── requirements.txt               # Python package list
│   ├── test_drone.jpg                 # Single quick test image
│   ├── models/
│   │   └── drone_yolov8n.pt           # Third-party YOLOv8n drone checkpoint (~12.4 MB)
│   └── test_samples/                  # 17 sample JPGs + 4 synthetic MP4 test clips
└── frontend/
    ├── package.json                   # Node dependencies & scripts
    ├── vite.config.js                 # Vite dev server configuration
    ├── index.html                     # HTML entry page for React app
    ├── public/samples/                # Copies of sample media served by Vite
    └── src/
        ├── main.jsx                   # React entry point
        ├── App.jsx                    # Full operator UI (upload, webcam, samples, logs)
        ├── App.css / index.css        # UI styling
        └── assets/react.svg           # Default Vite/React asset
```

### Quick File Reference Table

| File | Plain-English Role |
|---|---|
| `backend/main.py` | Exposes `/`, `/status`, `/detect`, `/api/process-video`, `/api/test-sample/{filename}`, `/api/sample-images`, `/api/sample-videos`, `/api/analytics`, and `/logs`. |
| `backend/local_detector.py` | Loads `drone_yolov8n.pt` and stock COCO `yolov8n.pt`. Runs detection, suppresses screen/bird/furniture overlaps, and tracks boxes across frames (`DroneKinematicTracker`). |
| `backend/generate_real_world_videos.py` | Animates still `.jpg` images into `.mp4` test clips (synthetic videos, not real flight footage). |
| `backend/test_accuracy.py` | Loops through **17 hand-picked local images** (8 drones, 8 distractors, 1 drone-on-phone photo) and prints TP/TN/FP/FN and latency. |
| `backend/simple_ui.html` | Lightweight HTML/JS dashboard served directly by FastAPI at `http://localhost:8000`. |
| `backend/models/drone_yolov8n.pt` | Primary fine-tuned YOLOv8n weights (~12.4 MB). Checkpoint metadata references `/cluster/scratch/tsmail/` (third-party pretrained model, not trained from scratch in this repo). |
| `frontend/src/App.jsx` | React 19 UI with drag-and-drop image/video analysis, webcam stream toggle, sample picker, and analytics view. |

---

## How to Run Locally

```bash
# 1. Start the FastAPI backend + simple HTML UI
cd backend
pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` (or `http://127.0.0.1:8000/docs` for Swagger UI).

```bash
# 2. Optional: start the React frontend
cd frontend
npm install
npm run dev
```

```bash
# 3. Run the 17-image local check
cd backend
python test_accuracy.py
```

---

## Honest Scope & Known Limitations

- **Small hand-picked sample set:** `backend/test_accuracy.py` tests only **17 hand-picked local images**. It does not measure generalization or mAP on unseen real-world datasets.
- **Hardcoded analytics endpoint:** `/api/analytics` and `/status` currently return static summary numbers in this version rather than reading live output from `test_accuracy.py`.
- **Synthetic demo videos:** The `.mp4` files in `test_samples/` are animated from still images by `generate_real_world_videos.py`.
- **Screen-overlap heuristic:** Anti-spoofing uses COCO `yolov8n.pt` box overlap (`cell phone`, `tv`, `laptop`, `monitor`). It does **not** implement FFT moiré analysis, SHA-256 weight verification, SQLite logging, or webhook/SIEM alerts.
- **Pretrained model credit:** `drone_yolov8n.pt` (~12.4 MB) metadata references `/cluster/scratch/tsmail/`.
- **Offline note:** `yolov8n.pt` is loaded by Ultralytics and may download on first run if not already present locally.
- **In-memory logs & local use:** Logs are stored in a Python list (cleared on restart) and there is no auth; run on `127.0.0.1` for local demos only.
