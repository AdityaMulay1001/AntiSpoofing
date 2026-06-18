import os
import cv2
import torch
import numpy as np
import argparse
from src.model_lib.MultiFTNet import MultiFTNet
from src.data_io import transform as trans


# ── Config ────────────────────────────────────────────────────────────────────
INPUT_SIZE  = [80, 80]
KERNEL_SIZE = (5, 5)
NUM_CLASSES = 3
EMBEDDING   = 128
IMG_CHANNEL = 3
LABELS      = {0: 'Spoof (Print)', 1: 'Real Face', 2: 'Spoof (Replay)'}
COLORS      = {0: (0, 0, 255), 1: (0, 255, 0), 2: (0, 165, 255)}
# ─────────────────────────────────────────────────────────────────────────────


def load_model(model_path, device):
    model = MultiFTNet(
        img_channel=IMG_CHANNEL,
        num_classes=NUM_CLASSES,
        embedding_size=EMBEDDING,
        conv6_kernel=KERNEL_SIZE
    )
    state = torch.load(model_path, map_location=device)
    # handle DataParallel saved weights (keys start with 'module.')
    if any(k.startswith('module.') for k in state.keys()):
        state = {k.replace('module.', ''): v for k, v in state.items()}
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    print(f"[INFO] Model loaded from: {model_path}")
    return model


def preprocess(image):
    """Resize and convert BGR numpy image to CHW float tensor."""
    transform = trans.Compose([
        trans.ToPILImage(),
        trans.Resize(INPUT_SIZE),
        trans.ToTensor()
    ])
    return transform(image).unsqueeze(0)   # → [1, 3, 80, 80]


def predict(model, image_bgr, device):
    tensor = preprocess(image_bgr).to(device)
    with torch.no_grad():
        output = model(tensor)             # eval mode → returns cls only
    probs      = torch.softmax(output, dim=1)[0]
    label      = torch.argmax(probs).item()
    confidence = probs[label].item()
    return label, confidence, probs.cpu().numpy()


def draw_result(image, label, confidence, bbox=None):
    color = COLORS[label]
    text  = f"{LABELS[label]}: {confidence:.2%}"
    if bbox is not None:
        x, y, w, h = bbox
        cv2.rectangle(image, (x, y), (x+w, y+h), color, 2)
        cv2.putText(image, text, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    else:
        cv2.putText(image, text, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
    return image


# ── Test on single image ──────────────────────────────────────────────────────
def test_image(model_path, image_path, device):
    model = load_model(model_path, device)
    image = cv2.imread(image_path)
    if image is None:
        print(f"[ERROR] Cannot read image: {image_path}")
        return

    label, confidence, probs = predict(model, image, device)

    print(f"\n── Result ──────────────────────────")
    print(f"  Prediction : {LABELS[label]}")
    print(f"  Confidence : {confidence:.2%}")
    print(f"  All probs  : Spoof(Print)={probs[0]:.2%} | Real={probs[1]:.2%} | Spoof(Replay)={probs[2]:.2%}")

    result = draw_result(image.copy(), label, confidence)
    cv2.imshow("Result", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ── Test on webcam ─────────────────────────────────────────────────────────────
def test_webcam(model_path, device):
    model    = load_model(model_path, device)
    detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    cap      = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("[ERROR] Cannot open webcam")
        return

    print("[INFO] Press 'q' to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))

        if len(faces) == 0:
            cv2.putText(frame, "No face detected", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        else:
            for (x, y, w, h) in faces:
                # add padding
                pad    = int(0.2 * w)
                x1     = max(0, x - pad)
                y1     = max(0, y - pad)
                x2     = min(frame.shape[1], x + w + pad)
                y2     = min(frame.shape[0], y + h + pad)
                face   = frame[y1:y2, x1:x2]

                if face.size == 0:
                    continue

                label, confidence, probs = predict(model, face, device)
                frame = draw_result(frame, label, confidence,
                                    bbox=(x1, y1, x2-x1, y2-y1))

        cv2.imshow("Anti-Spoofing (press q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# ── Test on video file ─────────────────────────────────────────────────────────
def test_video(model_path, video_path, device):
    model    = load_model(model_path, device)
    detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    cap      = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {video_path}")
        return

    print("[INFO] Press 'q' to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))

        for (x, y, w, h) in faces:
            pad  = int(0.2 * w)
            x1   = max(0, x - pad)
            y1   = max(0, y - pad)
            x2   = min(frame.shape[1], x + w + pad)
            y2   = min(frame.shape[0], y + h + pad)
            face = frame[y1:y2, x1:x2]

            if face.size == 0:
                continue

            label, confidence, _ = predict(model, face, device)
            frame = draw_result(frame, label, confidence,
                                bbox=(x1, y1, x2-x1, y2-y1))

        cv2.imshow("Anti-Spoofing", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test Anti-Spoofing Model')
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to .pth model file')
    parser.add_argument('--mode', type=str, default='webcam',
                        choices=['image', 'webcam', 'video'],
                        help='Test mode: image | webcam | video')
    parser.add_argument('--input', type=str, default=None,
                        help='Path to image or video file (required for image/video mode)')
    parser.add_argument('--device', type=str, default='cpu',
                        choices=['cpu', 'cuda'],
                        help='Device to run on')
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Using device: {device}")

    if args.mode == 'image':
        if not args.input:
            print("[ERROR] --input required for image mode")
        else:
            test_image(args.model_path, args.input, device)

    elif args.mode == 'webcam':
        test_webcam(args.model_path, device)

    elif args.mode == 'video':
        if not args.input:
            print("[ERROR] --input required for video mode")
        else:
            test_video(args.model_path, args.input, device)