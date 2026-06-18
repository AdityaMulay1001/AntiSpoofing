import cv2
import torch
import numpy as np
from src.model_lib.MultiFTNet import MultiFTNet
from src.data_io import transform as trans
from PIL import Image

# ── Config — update MODEL_PATH to your actual .pth file ──────────────────────
MODEL_PATH  = 'D:\Storeage-1\Main\SilentFlight\Silent-Face-Anti-Spoofing-master\saved_models\Anti_Spoofing_1_80x80\Anti_Spoofing_1_80x80_epoch_100_step_25100.pth'
INPUT_SIZE  = (80, 80)
KERNEL_SIZE = (5, 5)
NUM_CLASSES = 3
EMBEDDING   = 128
IMG_CHANNEL = 3
LABELS      = {0: 'Spoof (Print)', 1: 'Real Face', 2: 'Spoof (Replay)'}
COLORS      = {0: (0, 0, 255),     1: (0, 255, 0), 2: (0, 165, 255)}
THRESHOLD   = 0.7   # confidence threshold — raise to reduce false positives
# ─────────────────────────────────────────────────────────────────────────────


def load_model(model_path):
    device = torch.device('cpu')
    model  = MultiFTNet(
        img_channel=IMG_CHANNEL,
        num_classes=NUM_CLASSES,
        embedding_size=EMBEDDING,
        conv6_kernel=KERNEL_SIZE
    )
    state = torch.load(model_path, map_location=device)
    # strip DataParallel 'module.' prefix if present
    if any(k.startswith('module.') for k in state.keys()):
        state = {k.replace('module.', ''): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()
    print(f"[INFO] Model loaded: {model_path}")
    return model, device


def preprocess(face_bgr):
    """Convert BGR numpy face crop → [1, 3, 80, 80] tensor without custom Resize."""
    # Use cv2 to resize (no dependency on transform.Resize)
    face_resized = cv2.resize(face_bgr, INPUT_SIZE)          # → (80, 80, 3) BGR
    face_rgb     = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)  # BGR → RGB
    pil_img      = Image.fromarray(face_rgb)                  # → PIL

    transform = trans.Compose([
        trans.ToTensor()                                       # → [3, 80, 80] float
    ])
    return transform(pil_img).unsqueeze(0)                    # → [1, 3, 80, 80]


def predict(model, device, face_bgr):
    tensor = preprocess(face_bgr).to(device)
    with torch.no_grad():
        output = model(tensor)
    probs      = torch.softmax(output, dim=1)[0]
    label      = torch.argmax(probs).item()
    confidence = probs[label].item()
    return label, confidence, probs.cpu().numpy()


def main():
    model, device = load_model(MODEL_PATH)

    # Use OpenCV DNN face detector — much better than Haar cascade
    # Falls back to Haar if DNN model not available
    dnn_proto  = cv2.data.haarcascades + '../dnn/deploy.prototxt'
    dnn_model  = cv2.data.haarcascades + '../dnn/res10_300x300_ssd_iter_140000.caffemodel'

    use_dnn = False
    try:
        net     = cv2.dnn.readNetFromCaffe(dnn_proto, dnn_model)
        use_dnn = True
        print("[INFO] Using DNN face detector")
    except Exception:
        detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        print("[INFO] Using Haar cascade face detector")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam")
        return

    # Set reasonable resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    print("[INFO] Press 'q' to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        faces = []

        if use_dnn:
            # DNN detector
            blob = cv2.dnn.blobFromImage(
                cv2.resize(frame, (300, 300)), 1.0,
                (300, 300), (104.0, 177.0, 123.0))
            net.setInput(blob)
            detections = net.forward()
            for i in range(detections.shape[2]):
                confidence = detections[0, 0, i, 2]
                if confidence > 0.5:
                    box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                    x1, y1, x2, y2 = box.astype(int)
                    faces.append((x1, y1, x2 - x1, y2 - y1))
        else:
            # Haar cascade — tuned params for better detection
            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray  = cv2.equalizeHist(gray)   # improve contrast for detection
            faces = detector.detectMultiScale(
                gray,
                scaleFactor=1.05,            # finer scale steps
                minNeighbors=3,              # less strict (catches more faces)
                minSize=(80, 80),            # minimum face size
                flags=cv2.CASCADE_SCALE_IMAGE
            )

        if len(faces) == 0:
            cv2.putText(frame, "No face detected", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        else:
            for (x, y, fw, fh) in faces:
                # add 20% padding around face
                pad = int(0.2 * fw)
                x1  = max(0, x - pad)
                y1  = max(0, y - pad)
                x2  = min(w, x + fw + pad)
                y2  = min(h, y + fh + pad)

                face = frame[y1:y2, x1:x2]
                if face.size == 0:
                    continue

                label, conf, probs = predict(model, device, face)
                color = COLORS[label]
                text  = f"{LABELS[label]}: {conf:.0%}"

                # draw box and label
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.rectangle(frame, (x1, y1 - 30), (x2, y1), color, -1)
                cv2.putText(frame, text, (x1 + 4, y1 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                # show all class probabilities at bottom
                prob_text = (f"Print:{probs[0]:.0%}  "
                             f"Real:{probs[1]:.0%}  "
                             f"Replay:{probs[2]:.0%}")
                cv2.putText(frame, prob_text, (x1, y2 + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # show FPS hint
        cv2.putText(frame, "Press Q to quit", (10, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow("Anti-Spoofing", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()