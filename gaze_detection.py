"""
L2CS-Net Gaze Detection — Looking / Not Looking
================================================
Real-time gaze estimation pipeline using:
  - YOLO (face detection)
  - L2CS-Net / ResNet50 (gaze estimation)

Classifies each detected face as "Looking" or "Not Looking"
based on yaw + pitch angle thresholds.

Modes:
  1 - Static image
  2 - Video file
  3 - Live webcam

Install:
  pip install -r requirements.txt
  pip install git+https://github.com/Ahmednull/L2CS-Net.git

Weights:
  Download L2CSNet_gaze360.pkl from:
  https://drive.google.com/drive/folders/1qDzyzXO6iaYIMDJDSyfn6hDQFbcF4R7T
"""

import math
import os
import pathlib
import cv2
import torch
from l2cs import Pipeline

# ──────────────────────────────────────────────────────────────
#  CONFIG  —  Edit these paths before running
# ──────────────────────────────────────────────────────────────
L2CS_WEIGHTS = pathlib.Path("weights/L2CSNet_gaze360.pkl")   # path to downloaded weights
OUTPUT_DIR   = "output"                                        # where results are saved

# Thresholds in degrees
YAW_THRESH_DEG   = 15.0   # horizontal ± degrees
PITCH_THRESH_DEG = 15.0   # vertical   ± degrees (after correction)

# L2CS pitch correction:
# The model outputs negative pitch when looking forward at webcam.
# Flipping the sign makes: 0 = straight ahead, + = down, - = up
PITCH_FLIP = True   # set False if your camera is mounted differently

ARROW_LENGTH = 250   # pixels — length of the gaze direction arrow

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Colours (BGR)
COLOR_LOOKING     = (0, 255,   0)
COLOR_NOT_LOOKING = (0,   0, 220)
COLOR_ARROW_LOOK  = (0, 255,   0)
COLOR_ARROW_AWAY  = (0,   0, 255)
COLOR_TEXT        = (255, 255, 255)


# ──────────────────────────────────────────────────────────────
#  INITIALISE PIPELINE
# ──────────────────────────────────────────────────────────────
def init_pipeline() -> Pipeline:
    """Load L2CS-Net weights and return the inference pipeline."""
    if not L2CS_WEIGHTS.exists():
        raise FileNotFoundError(
            f"Weights not found: {L2CS_WEIGHTS}\n"
            "Download from: https://drive.google.com/drive/folders/1qDzyzXO6iaYIMDJDSyfn6hDQFbcF4R7T"
        )
    print(f"[L2CS] Weights : {L2CS_WEIGHTS}")
    print(f"[L2CS] Device  : {DEVICE}")
    pipeline = Pipeline(weights=L2CS_WEIGHTS, arch="ResNet50", device=DEVICE)
    print(f"[L2CS] Thresholds — yaw ±{YAW_THRESH_DEG}°  pitch ±{PITCH_THRESH_DEG}°")
    return pipeline


# ──────────────────────────────────────────────────────────────
#  RESULT PARSING
# ──────────────────────────────────────────────────────────────
def _to_list(v) -> list:
    """Safely convert numpy array / iterable to plain Python list."""
    if v is None:
        return []
    if hasattr(v, "tolist"):
        return v.tolist()
    try:
        return list(v)
    except Exception:
        return []


def parse_results(results) -> list[dict]:
    """
    Extract per-face gaze data from L2CS pipeline output.

    Returns a list of dicts with keys:
        yaw_deg, pitch_deg, yaw_rad, pitch_rad, bbox, landmarks
    """
    if results is None:
        return []

    yaws    = _to_list(getattr(results, "yaw",       []))
    pitches = _to_list(getattr(results, "pitch",     []))
    bboxes  = _to_list(getattr(results, "bboxes",    []))
    ldmarks = _to_list(getattr(results, "landmarks", []))

    if not yaws:
        return []

    faces = []
    for i, (y_rad, p_rad) in enumerate(zip(yaws, pitches)):
        yaw_deg   = math.degrees(float(y_rad))
        pitch_deg = math.degrees(float(p_rad))

        if PITCH_FLIP:
            pitch_deg = -pitch_deg
            p_rad     = -float(p_rad)

        faces.append({
            "yaw_deg":   yaw_deg,
            "pitch_deg": pitch_deg,
            "yaw_rad":   float(y_rad),
            "pitch_rad": p_rad,
            "bbox":      list(bboxes[i]) if i < len(bboxes) else None,
            "landmarks": ldmarks[i]      if i < len(ldmarks) else None,
        })
    return faces


# ──────────────────────────────────────────────────────────────
#  DECISION LOGIC
# ──────────────────────────────────────────────────────────────
def is_looking(yaw_deg: float, pitch_deg: float) -> bool:
    """
    Return True if the face gaze is within the configured thresholds.

    After pitch flip:
      yaw   ≈ 0  →  looking straight horizontally
      pitch ≈ 0  →  looking directly at camera
    """
    return abs(yaw_deg) <= YAW_THRESH_DEG and abs(pitch_deg) <= PITCH_THRESH_DEG


# ──────────────────────────────────────────────────────────────
#  DRAWING HELPERS
# ──────────────────────────────────────────────────────────────
def _nose_origin(face: dict) -> tuple[int | None, int | None]:
    """
    Return (x, y) for the gaze arrow origin.
    Uses landmark[2] (nose tip) if available, else falls back to
    the lower-centre of the bounding box.
    """
    bbox      = face["bbox"]
    landmarks = face["landmarks"]

    if bbox is None:
        return None, None

    x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
    ox = (x1 + x2) // 2
    oy = y1 + int((y2 - y1) * 0.55)

    if landmarks is not None:
        try:
            lm   = list(landmarks)
            nose = lm[2]   # 5-point format: index 2 = nose tip
            pts  = list(nose) if hasattr(nose, "__iter__") else [nose.x, nose.y]
            ox, oy = int(pts[0]), int(pts[1])
        except Exception:
            pass   # keep bbox-based fallback

    return ox, oy


def draw_faces(frame, faces: list[dict]) -> tuple:
    """Annotate frame with bounding boxes, labels, and gaze arrows."""
    looking_count = 0

    for i, face in enumerate(faces):
        yaw_deg, pitch_deg = face["yaw_deg"], face["pitch_deg"]
        yaw_rad, pitch_rad = face["yaw_rad"], face["pitch_rad"]
        bbox    = face["bbox"]
        looking = is_looking(yaw_deg, pitch_deg)
        if looking:
            looking_count += 1

        box_color   = COLOR_LOOKING    if looking else COLOR_NOT_LOOKING
        arrow_color = COLOR_ARROW_LOOK if looking else COLOR_ARROW_AWAY
        status      = "Looking"        if looking else "Not Looking"

        if bbox and len(bbox) == 4:
            x1, y1 = int(bbox[0]), int(bbox[1])
            x2, y2 = int(bbox[2]), int(bbox[3])

            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2, cv2.LINE_AA)

            angle_txt = f"yaw {yaw_deg:+.1f}  pitch {pitch_deg:+.1f}"
            cv2.putText(frame, angle_txt, (x1, max(18, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2, cv2.LINE_AA)

            label = f"ID:{i + 1}  {status}"
            (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            ly = max(th + bl + 6, y1 - 35)
            cv2.rectangle(frame, (x1, ly - th - bl - 4), (x1 + tw + 8, ly), box_color, cv2.FILLED)
            cv2.putText(frame, label, (x1 + 4, ly - bl - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)

        ox, oy = _nose_origin(face)
        if ox is not None:
            dx = int(ARROW_LENGTH * math.sin(yaw_rad))
            dy = int(ARROW_LENGTH * math.sin(pitch_rad))
            cv2.arrowedLine(frame, (ox, oy), (ox + dx, oy + dy),
                            arrow_color, 3, cv2.LINE_AA, tipLength=0.25)
            cv2.circle(frame, (ox, oy), 5, arrow_color, -1)

    return frame, looking_count


def draw_hud(frame, total: int, looking: int, mode: str = "") -> None:
    """Overlay semi-transparent HUD with stats."""
    lines = [
        f"Mode    : {mode}",
        f"Faces   : {total}",
        f"Looking : {looking}   Away: {total - looking}",
        f"Thresh  : yaw ±{YAW_THRESH_DEG}°  pitch ±{PITCH_THRESH_DEG}°",
        f"Device  : {DEVICE}",
    ]
    lh, ow = 22, 360
    oh = len(lines) * lh + 12
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (ow, oh), (0, 0, 0), cv2.FILLED)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    for i, t in enumerate(lines):
        cv2.putText(frame, t, (6, 6 + (i + 1) * lh - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, COLOR_TEXT, 1, cv2.LINE_AA)


# ──────────────────────────────────────────────────────────────
#  RUN MODES
# ──────────────────────────────────────────────────────────────
def run_image(pipeline: Pipeline, image_path: str) -> None:
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"[ERROR] Cannot load image: {image_path}")
        return

    results = pipeline.step(frame)
    faces   = parse_results(results)

    for f in faces:
        print(f"  yaw={f['yaw_deg']:+.1f}°  pitch={f['pitch_deg']:+.1f}°  "
              f"looking={is_looking(f['yaw_deg'], f['pitch_deg'])}")

    frame, lc = draw_faces(frame, faces)
    draw_hud(frame, len(faces), lc, "Image")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out = os.path.join(OUTPUT_DIR, os.path.basename(image_path).rsplit(".", 1)[0] + "_gaze.jpg")
    cv2.imwrite(out, frame)
    print(f"  Saved: {out}")
    cv2.imshow("L2CS Gaze", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_webcam(pipeline: Pipeline, cam_idx: int = 0) -> None:
    cap = cv2.VideoCapture(cam_idx)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open webcam index {cam_idx}")
        return
    print("  Webcam running — press ESC to quit")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)

        try:
            results = pipeline.step(frame)
            faces   = parse_results(results)
            frame, lc = draw_faces(frame, faces)
            total = len(faces)
        except Exception as e:
            if "stack" not in str(e).lower():   # suppress "no face detected" noise
                print(f"  [ERROR] {e}")
            total, lc = 0, 0

        draw_hud(frame, total, lc, "Webcam")
        cv2.imshow("L2CS Gaze", frame)
        if cv2.waitKey(1) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


def run_video(pipeline: Pipeline, video_path: str) -> None:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {video_path}")
        return

    fw           = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh           = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps          = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    base     = os.path.splitext(os.path.basename(video_path))[0]
    out_path = os.path.join(OUTPUT_DIR, f"{base}_gaze.mp4")
    writer   = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (fw, fh))
    print(f"  Saving → {out_path}")

    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        try:
            results = pipeline.step(frame)
            faces   = parse_results(results)
            frame, lc = draw_faces(frame, faces)
            total = len(faces)
        except Exception as e:
            if "stack" not in str(e).lower():
                print(f"  [ERROR] {e}")
            total, lc = 0, 0

        draw_hud(frame, total, lc, f"Video  {n}/{total_frames}")
        writer.write(frame)
        cv2.imshow("L2CS Gaze", frame)
        if cv2.waitKey(1) == 27:
            break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"  Done → {out_path}")


# ──────────────────────────────────────────────────────────────
#  ENTRY POINT
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n  L2CS-Net Gaze Detection")
    print(f"  Device    : {DEVICE}")
    print(f"  Thresholds: yaw ±{YAW_THRESH_DEG}°  pitch ±{PITCH_THRESH_DEG}°")
    print(f"  Pitch flip: {PITCH_FLIP}\n")

    pipeline = init_pipeline()

    while True:
        c = input("  [1] Image   [2] Video   [3] Webcam  → ").strip()
        if c in ("1", "2", "3"):
            break

    if c == "1":
        p = input("  Image path: ").strip().strip('"')
        run_image(pipeline, p)
    elif c == "2":
        p = input("  Video path: ").strip().strip('"')
        run_video(pipeline, p)
    else:
        ci = input("  Webcam index [0]: ").strip()
        run_webcam(pipeline, int(ci) if ci.isdigit() else 0)
