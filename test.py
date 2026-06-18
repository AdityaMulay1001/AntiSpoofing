import os
import cv2
import numpy as np
import argparse
import warnings
import time

from src.anti_spoof_predict import AntiSpoofPredict
from src.generate_patches import CropImage
from src.utility import parse_model_name

warnings.filterwarnings('ignore')

SAMPLE_IMAGE_PATH = "./images/sample/"


def auto_resize_to_4_3(image):
    """
    Instead of rejecting images with non-4:3 ratio,
    automatically resize/pad any image to the nearest 4:3 ratio.
    """
    height, width = image.shape[:2]

    # If already 3:4 (width:height), return as-is
    if abs(width / height - 3 / 4) < 0.01:
        return image

    # Calculate target dimensions maintaining 3:4 (w:h) ratio
    # Strategy: expand canvas with black padding (letterbox)
    target_ratio = 3 / 4  # width / height

    if width / height > target_ratio:
        # Image is too wide → pad top and bottom
        new_width = width
        new_height = int(width / target_ratio)
    else:
        # Image is too tall → pad left and right
        new_height = height
        new_width = int(height * target_ratio)

    # Create black canvas of target size
    padded = np.zeros((new_height, new_width, 3), dtype=np.uint8)

    # Center the original image on the canvas
    y_offset = (new_height - height) // 2
    x_offset = (new_width - width) // 2
    padded[y_offset:y_offset + height, x_offset:x_offset + width] = image

    print(f"[INFO] Image resized from ({width}x{height}) → ({new_width}x{new_height}) [4:3 padded]")
    return padded


def test(image_name, model_dir, device_id):
    model_test = AntiSpoofPredict(device_id)
    image_cropper = CropImage()

    # Support both full path and filename-only
    if os.path.isabs(image_name) or os.path.exists(image_name):
        image = cv2.imread(image_name)
    else:
        image = cv2.imread(SAMPLE_IMAGE_PATH + image_name)

    if image is None:
        print(f"[ERROR] Could not load image: {image_name}")
        return

    # ✅ Auto-fix aspect ratio instead of rejecting
    image = auto_resize_to_4_3(image)

    image_bbox = model_test.get_bbox(image)
    prediction = np.zeros((1, 3))
    test_speed = 0

    # Loop over all models in the model directory
    for model_name in os.listdir(model_dir):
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
        prediction += model_test.predict(img, os.path.join(model_dir, model_name))
        test_speed += time.time() - start

    # Get label: 1 = Real, 0 = Fake
    label = np.argmax(prediction)
    value = prediction[0][label] / 2

    if label == 1:
        print(f"✅ Real Face  | Score: {value:.4f} | Speed: {test_speed:.1f}s")
        result_text = f"RealFace Score: {value:.2f}"
        color = (0, 255, 0)
    else:
        print(f"❌ Fake Face  | Score: {value:.4f} | Speed: {test_speed:.1f}s")
        result_text = f"FakeFace Score: {value:.2f}"
        color = (0, 0, 255)

    # Display result on image
    result_image = image.copy()
    x, y, w, h = image_bbox
    cv2.rectangle(result_image, (x, y), (x + w, y + h), color, 2)
    cv2.putText(result_image, result_text, (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.imshow("Anti-Spoofing Result", result_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return label, value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Silent Face Anti-Spoofing")
    parser.add_argument("--device_id", type=int, default=0,
                        help="GPU device id (use 0 for CPU if no GPU)")
    parser.add_argument("--model_dir", type=str,
                        default="./resources/anti_spoof_models",
                        help="Path to model directory")
    parser.add_argument("--image_name", type=str, required=True,
                        help="Image filename (in ./images/sample/) or full path")
    args = parser.parse_args()

    test(args.image_name, args.model_dir, args.device_id)