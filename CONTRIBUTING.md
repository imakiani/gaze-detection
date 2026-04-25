# Contributing to Gaze Detection

Thanks for your interest in contributing! Here's how to get started.

## 🛠️ Setup for Development

```bash
git clone https://github.com/YOUR_USERNAME/gaze-detection.git
cd gaze-detection
pip install -r requirements.txt
pip install git+https://github.com/Ahmednull/L2CS-Net.git
```

## 🔄 Workflow

1. **Fork** the repository
2. **Create a branch**: `git checkout -b feature/your-feature-name`
3. **Make your changes** with clear, commented code
4. **Test** your changes on at least one mode (image / video / webcam)
5. **Commit** with a descriptive message: `git commit -m "Add: ONNX export support"`
6. **Push** and open a **Pull Request** against `main`

## 📋 What to Work On

Check the [open issues](../../issues) or pick from these ideas:

- 🚀 **Performance** — YOLO face detector integration, batch processing
- 🌐 **Deployment** — REST API, WebSocket streaming, Docker image
- 📊 **Analytics** — Attention heatmaps, CSV/JSON logging, dashboards
- 🔌 **Export** — ONNX, TensorRT, CoreML conversion
- 🧪 **Testing** — Unit tests, benchmark scripts, CI pipeline
- 📚 **Docs** — Tutorials, example notebooks, architecture diagrams

## 📐 Code Style

- Follow **PEP 8**
- Add **type hints** to function signatures
- Write **docstrings** for new functions
- Keep config variables in the `CONFIG` section at the top

## 🐛 Reporting Bugs

Open an issue with:
- Your OS, Python version, GPU
- Steps to reproduce
- The full error traceback

## 💡 Feature Requests

Open an issue with the `enhancement` label and describe:
- The use case
- Expected behaviour
- Any reference implementations you know of
