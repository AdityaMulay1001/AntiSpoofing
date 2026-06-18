import os
import cv2
import numpy as np
import time
import warnings
from flask import Flask, request, jsonify

from src.anti_spoof_predict import AntiSpoofPredict
from src.generate_patches import CropImage
from src.utility import parse_model_name

warnings.filterwarnings('ignore')

# ─── Config ───────────────────────────────────────────────────────────────────

MODEL_DIR = "./resources/anti_spoof_models"
DEVICE_ID = 0
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "webp"}

app = Flask(__name__)

# Load models once at startup
model_test = AntiSpoofPredict(DEVICE_ID)
image_cropper = CropImage()

# ─── Helpers ──────────────────────────────────────────────────────────────────

def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def auto_resize_to_4_3(image: np.ndarray) -> np.ndarray:
    """Pad image to 3:4 (width:height) aspect ratio with black bars."""
    height, width = image.shape[:2]
    target_ratio = 3 / 4

    if abs(width / height - target_ratio) < 0.01:
        return image

    if width / height > target_ratio:
        new_width = width
        new_height = int(width / target_ratio)
    else:
        new_height = height
        new_width = int(height * target_ratio)

    padded = np.zeros((new_height, new_width, 3), dtype=np.uint8)
    y_offset = (new_height - height) // 2
    x_offset = (new_width - width) // 2
    padded[y_offset:y_offset + height, x_offset:x_offset + width] = image
    return padded


def get_largest_face_crop(image: np.ndarray):
    """
    Detect all faces and return:
      - cropped image containing only the largest face (with padding for context)
      - count of total faces detected
      - bounding box (x, y, w, h) of the selected face

    Returns (None, 0, None) if no face is found.
    """
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60)
    )

    if len(faces) == 0:
        return None, 0, None

    # Pick face with largest area (w * h)
    largest = max(faces, key=lambda f: f[2] * f[3])
    x, y, w, h = largest

    # Add 30% padding around the face for better model context
    pad_x = int(w * 0.3)
    pad_y = int(h * 0.3)
    img_h, img_w = image.shape[:2]

    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(img_w, x + w + pad_x)
    y2 = min(img_h, y + h + pad_y)

    cropped = image[y1:y2, x1:x2]
    return cropped, len(faces), (x, y, w, h)


def run_antispoofing(image: np.ndarray):
    """
    Run all models in MODEL_DIR on the given image.
    Returns (label, scores_dict, speed).
      label: 'real' | 'fake'
      scores_dict: {'real': float, 'fake': float}
    """
    image = auto_resize_to_4_3(image)
    image_bbox = model_test.get_bbox(image)

    prediction = np.zeros((1, 3))
    test_speed = 0.0

    for model_name in os.listdir(MODEL_DIR):
        h_input, w_input, model_type, scale = parse_model_name(model_name)
        param = {
            "org_img": image,
            "bbox": image_bbox,
            "scale": scale,
            "out_w": w_input,
            "out_h": h_input,
            "crop": True,
        }
        if scale is None:
            param["crop"] = False

        img = image_cropper.crop(**param)
        start = time.time()
        prediction += model_test.predict(img, os.path.join(MODEL_DIR, model_name))
        test_speed += time.time() - start

    label_idx = int(np.argmax(prediction))
    # 1 = real , 0 = fake 
    label = "real" if label_idx == 1 else "fake"

    total = float(prediction[0].sum()) or 1.0
    scores = {
        "real": round(float(prediction[0][1]) / total, 4),
        "fake": round(float(prediction[0][0]) / total, 4),
    }

    return label, scores, round(test_speed, 4)


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200


@app.route("/predict", methods=["POST"])
def predict():
    """
    POST /predict
    Form-data key: "image" (file)

    Response (success):
    {
        "success": true,
        "label": "real" | "fake",
        "confidence": {
            "real": 0.97,
            "fake": 0.03
        },
        "faces_detected": 3,
        "note": "Multiple faces detected. Used largest face for prediction.",
        "selected_face_bbox": {"x": 120, "y": 80, "w": 200, "h": 200},
        "inference_time_sec": 0.312
    }

    Response (error):
    {
        "success": false,
        "error": "<reason>"
    }
    """

    # ── 1. Validate file presence ──────────────────────────────────────────
    if "image" not in request.files:
        return jsonify({"success": False, "error": "No image file in request. Use key 'image'."}), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({"success": False, "error": "Empty filename."}), 400

    if not allowed_file(file.filename):
        return jsonify({
            "success": False,
            "error": f"Unsupported file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        }), 415

    # ── 2. Decode image ────────────────────────────────────────────────────
    file_bytes = np.frombuffer(file.read(), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if image is None:
        return jsonify({"success": False, "error": "Could not decode image. File may be corrupt."}), 422

    # ── 3. Face detection — pick largest face, never error on count ────────
    face_crop, num_faces, bbox = get_largest_face_crop(image)

    if num_faces == 0 or face_crop is None:
        return jsonify({
            "success": False,
            "error": "No face detected in the image."
        }), 422

    # Build an informational note for the caller when multiple faces exist
    note = None
    if num_faces > 1:
        note = f"Multiple faces detected ({num_faces}). Used largest face for prediction."

    # ── 4. Anti-spoofing inference on the largest face crop ────────────────
    try:
        label, scores, speed = run_antispoofing(face_crop)
    except Exception as e:
        return jsonify({"success": False, "error": f"Inference failed: {str(e)}"}), 500

    response = {
        "success": True,
        "label": label,
        "confidence": scores,
        "faces_detected": num_faces,
        "inference_time_sec": speed,
    }

    if note:
        response["note"] = note

    if bbox is not None:
        x, y, w, h = bbox
        response["selected_face_bbox"] = {"x": int(x), "y": int(y), "w": int(w), "h": int(h)}

    return jsonify(response), 200


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=9000, debug=False)