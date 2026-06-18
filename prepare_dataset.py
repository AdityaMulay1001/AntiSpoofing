import cv2
import os
import numpy as np
import argparse

# ── Config ──────────────────────────────────────────────
FRAME_INTERVAL = 5        # Extract every Nth frame (lower = more frames)
MIN_FACE_SIZE  = 60       # Skip faces smaller than this (pixels)
OUTPUT_SIZE    = (80, 80) # Must match model input (80x80 for 1_80x80 patch)
# ────────────────────────────────────────────────────────

# Labels: 0=spoof_print, 1=real, 2=spoof_replay
VIDEO_CATEGORIES = {
    "real":         1,
    "spoof_print":  0,
    "spoof_replay": 2,
}

def load_face_detector():
    """Use OpenCV's built-in face detector (no extra install needed)."""
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    return cv2.CascadeClassifier(cascade_path)

def detect_face(detector, frame):
    """Returns the largest face bounding box or None."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, scaleFactor=1.1,
                                       minNeighbors=5, minSize=(MIN_FACE_SIZE, MIN_FACE_SIZE))
    if len(faces) == 0:
        return None
    # Pick the largest face
    faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
    return faces[0]  # (x, y, w, h)

def crop_face(frame, bbox, padding=0.2):
    """Crop face with padding and resize to OUTPUT_SIZE."""
    h_img, w_img = frame.shape[:2]
    x, y, w, h = bbox

    # Add padding
    pad_x = int(w * padding)
    pad_y = int(h * padding)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(w_img, x + w + pad_x)
    y2 = min(h_img, y + h + pad_y)

    face = frame[y1:y2, x1:x2]
    face = cv2.resize(face, OUTPUT_SIZE)
    return face

def extract_frames_from_video(video_path, output_dir, label, detector, counters):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  [SKIP] Cannot open: {video_path}")
        return

    video_name = os.path.splitext(os.path.basename(video_path))[0]
    frame_idx = 0
    saved = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % FRAME_INTERVAL == 0:
            bbox = detect_face(detector, frame)
            if bbox is not None:
                face_crop = crop_face(frame, bbox)
                filename = f"{video_name}_f{frame_idx:05d}.png"
                save_path = os.path.join(output_dir, str(label), filename)
                cv2.imwrite(save_path, face_crop)
                saved += 1
                counters[label] += 1

        frame_idx += 1

    cap.release()
    print(f"  ✅ {video_name}: {saved} frames saved (label={label})")

def main(args):
    detector = load_face_detector()

    # Output folder name matches what train.py expects
    patch_name = "1_80x80"
    output_base = os.path.join("datasets", "RGB_Images", patch_name)

    # Create class folders 0, 1, 2
    for label in [0, 1, 2]:
        os.makedirs(os.path.join(output_base, str(label)), exist_ok=True)

    counters = {0: 0, 1: 0, 2: 0}

    for category, label in VIDEO_CATEGORIES.items():
        video_folder = os.path.join(args.video_dir, category)
        if not os.path.exists(video_folder):
            print(f"[WARNING] Folder not found: {video_folder}, skipping.")
            continue

        print(f"\n📂 Processing: {category} (label={label})")
        for fname in os.listdir(video_folder):
            if fname.lower().endswith(('.mp4', '.avi', '.mov', '.mkv', '.webm')):
                video_path = os.path.join(video_folder, fname)
                extract_frames_from_video(video_path, output_base, label, detector, counters)

    print("\n" + "="*50)
    print("✅ Dataset preparation complete!")
    print(f"   Label 0 (spoof_print):  {counters[0]} images")
    print(f"   Label 1 (real/live):    {counters[1]} images")
    print(f"   Label 2 (spoof_replay): {counters[2]} images")
    print(f"   Total:                  {sum(counters.values())} images")
    print(f"   Saved to: {output_base}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_dir", type=str, default="my_videos",
                        help="Root folder containing real/, spoof_print/, spoof_replay/ subfolders")
    parser.add_argument("--frame_interval", type=int, default=5,
                        help="Extract every Nth frame (default: 5)")
    args = parser.parse_args()
    FRAME_INTERVAL = args.frame_interval
    main(args)