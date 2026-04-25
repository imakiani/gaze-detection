# 👁️ Real-Time Gaze Detection — Looking / Not Looking

A real-time gaze estimation pipeline that classifies each detected face as **"Looking"** or **"Not Looking"** at the camera. Built with **L2CS-Net (ResNet50)** for gaze estimation and runs across static images, video files, and live webcam feeds.

---

## 🎯 How It Works

```
Camera / Video / Image
        ↓
  Face Detection  (YOLO / RetinaFace via L2CS pipeline)
        ↓
  Gaze Estimation  (L2CS-Net → yaw + pitch angles per face)
        ↓
  Threshold Check  (|yaw| ≤ 15° AND |pitch| ≤ 15°)
        ↓
  "Looking" ✅  or  "Not Looking" ❌
```

Each detected face gets:
- A **coloured bounding box** (green = looking, red = not looking)
- A **gaze direction arrow** from the nose outward
- **Yaw / pitch angle** readout in degrees
- A **HUD overlay** with live face counts and device info

---

## 🚀 Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/gaze-detection.git
cd gaze-detection
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
pip install git+https://github.com/Ahmednull/L2CS-Net.git
```

### 3. Download model weights

Download `L2CSNet_gaze360.pkl` from the [official Google Drive](https://drive.google.com/drive/folders/1qDzyzXO6iaYIMDJDSyfn6hDQFbcF4R7T) and place it in:

```
gaze-detection/
└── weights/
    └── L2CSNet_gaze360.pkl   ← here
```

### 4. Run

```bash
python gaze_detection.py
```

Then choose a mode:
```
[1] Image   [2] Video   [3] Webcam
```

---

## ⚙️ Configuration

Edit the `CONFIG` section at the top of `gaze_detection.py`:

| Parameter | Default | Description |
|---|---|---|
| `L2CS_WEIGHTS` | `weights/L2CSNet_gaze360.pkl` | Path to model weights |
| `YAW_THRESH_DEG` | `15.0` | Horizontal gaze tolerance (degrees) |
| `PITCH_THRESH_DEG` | `15.0` | Vertical gaze tolerance (degrees) |
| `PITCH_FLIP` | `True` | Corrects L2CS pitch sign convention |
| `ARROW_LENGTH` | `250` | Gaze arrow length in pixels |
| `OUTPUT_DIR` | `output/` | Directory for saved results |

> **Note on `PITCH_FLIP`:** L2CS-Net outputs negative pitch when looking straight at a webcam. Setting `PITCH_FLIP = True` (default) corrects this so 0° = looking directly at camera. Set to `False` if your camera is ceiling/floor-mounted.

---

## 🖥️ Requirements

- Python 3.9+
- PyTorch 2.0+ (CUDA recommended for real-time video)
- OpenCV 4.8+
- GPU: GTX 1060 or better for smooth webcam inference

---

## 📁 Project Structure

```
gaze-detection/
├── gaze_detection.py      # Main script
├── requirements.txt       # Python dependencies
├── weights/               # Place L2CSNet_gaze360.pkl here (not tracked)
├── output/                # Saved results (auto-created)
├── docs/
│   └── architecture.md    # Pipeline details
└── CONTRIBUTING.md        # How to contribute
```

---

## 🏭 Real-World Use Cases

| Domain | Application |
|---|---|
| 📺 Retail & Digital Signage | Are people actually watching your screen? |
| 🎓 E-learning / Proctoring | Passive attention tracking during lessons or exams |
| 🚗 Driver Monitoring | Detect distraction before it becomes dangerous |
| 🏪 In-store Analytics | Dwell time and gaze patterns around product displays |
| 📞 Video Conferencing | Flag when a participant's attention drifts |

---

## 🔧 Known Issues & Fixes

**`[ERROR] need at least one array to stack`**
→ Occurs when no face is detected in a frame. Handled gracefully — the frame is shown with a clean HUD and zero face count.

**Pitch direction inverted**
→ L2CS-Net outputs negative pitch when looking at the camera. The `PITCH_FLIP` flag corrects this. If up/down arrows look backwards, toggle `PITCH_FLIP`.

**Low confidence at wide angles**
→ Increase `YAW_THRESH_DEG` / `PITCH_THRESH_DEG` if your camera has an angled mounting position.

---

## 🤝 Contributing

Contributions are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

Some ideas to work on:
- [ ] YOLO-based face detector integration (faster than RetinaFace)
- [ ] Multi-camera support
- [ ] Attention heatmap visualisation
- [ ] REST API / WebSocket streaming endpoint
- [ ] Export to ONNX for edge deployment
- [ ] Benchmark script (FPS vs GPU tier)

---

## 📜 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

- [L2CS-Net](https://github.com/Ahmednull/L2CS-Net) — Gaze estimation model
- [Gaze360 Dataset](http://gaze360.csail.mit.edu/) — Model training data
- [PyTorch](https://pytorch.org/) & [OpenCV](https://opencv.org/)
