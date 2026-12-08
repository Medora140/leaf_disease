import base64
import io
from pathlib import Path
import albumentations as A
import cv2
import numpy as np
import timm
import torch
from albumentations.pytorch import ToTensorV2
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel
from ultralytics import YOLO


ROOT_DIR = Path(__file__).resolve().parents[1]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 256

CLASS_NAMES = [
    "aloe_healthy",
    "aloe_rot",
    "aloe_rust",
    "background_other",
    "coriander_healthy",
    "curry_leaf_healthy",
    "green_chilli_healthy",
    "hibiscus_diseased",
    "hibiscus_healthy",
    "pepper_healthy",
    "rose_healthy",
    "tomato_bacterial_spot",
    "tomato_early_blight",
    "tomato_healthy",
    "tomato_late_blight",
    "tomato_leaf_mold",
    "tomato_mosaic_virus",
    "tomato_septoria_leaf_spot",
    "tomato_target_spot",
    "tomato_yellow_leaf_curl_virus",
    "tulsi_healthy",
]

YOLO_WEIGHTS = ROOT_DIR / "best.pt"
CLASSIFIER_WEIGHTS = ROOT_DIR / "efficientnet_b0_best.pth"

yolo_detector = YOLO(str(YOLO_WEIGHTS))
classifier = timm.create_model(
    "efficientnet_b0.ra_in1k",
    pretrained=False,
    num_classes=len(CLASS_NAMES),
)
classifier.load_state_dict(torch.load(CLASSIFIER_WEIGHTS, map_location=DEVICE))
classifier.to(DEVICE)
classifier.eval()

classifier_transform = A.Compose(
    [
        A.Resize(height=IMG_SIZE, width=IMG_SIZE),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ]
)

REMEDIES: dict[str, dict[str, str]] = {
    "aloe_rot": {
        "plant": "Aloe Vera",
        "issue": "Root/Leaf Rot (Excessive moisture / waterlogged soil)",
        "action": "1. Cease watering immediately; empty saucer tray under pot.\n2. Prune brown, soggy lower leaves with a sterilized cutter.\n3. Repot in porous red soil mixed with 40% sand or perlite.",
    },
    "aloe_rust": {
        "plant": "Aloe Vera",
        "issue": "Rust Fungus (High humidity / damp air)",
        "action": "1. Remove severely spotted leaves.\n2. Spray organic Neem oil (5ml) + mild soap (2ml) in 1L water.\n3. Move pot to get 4–5 hours of direct morning sunlight.",
    },
    "tomato_early_blight": {
        "plant": "Tomato",
        "issue": "Early Blight (Alternaria solani - common in Bangalore)",
        "action": "1. Prune all bottom leaves touching the pot soil.\n2. Water only the base soil in the morning; avoid wetting foliage.\n3. Spray organic sour buttermilk or copper fungicide.",
    },
    "tomato_septoria_leaf_spot": {
        "plant": "Tomato",
        "issue": "Septoria Leaf Spot (Small circular fungal lesions)",
        "action": "1. Remove infected lower leaves immediately.\n2. Improve balcony airflow and avoid overhead watering.\n3. Apply organic neem spray or bio-fungicide weekly.",
    },
    "tomato_yellow_leaf_curl_virus": {
        "plant": "Tomato",
        "issue": "Yellow Leaf Curl Virus (Transmitted by Whiteflies)",
        "action": "1. Place yellow sticky cards near the plant to catch whiteflies.\n2. Spray cold-pressed neem oil (5ml/L) under the leaves.\n3. Isolate the pot if neighboring plants are clean.",
    },
    "tulsi_healthy": {
        "plant": "Tulsi (Holy Basil)",
        "issue": "Healthy Plant! ✨",
        "action": "1. Provide 4–6 hours of direct sunlight.\n2. Water only when the top 1 inch of soil feels dry.\n3. Pinch top flowering tips (Manjari) to promote bushy foliage.",
    },
    "curry_leaf_healthy": {
        "plant": "Curry Leaf (Kadi Patta)",
        "issue": "Healthy Plant! ✨",
        "action": "1. Feed diluted sour curd/buttermilk once a month for a nitrogen boost.\n2. Keep in bright direct sunlight.\n3. Check leaf nodes periodically for scale insects.",
    },
    "pepper_healthy": {
        "plant": "Bell Pepper / Capsicum",
        "issue": "Healthy Plant! ✨",
        "action": "1. Ensure 5+ hours of sunlight on your terrace or balcony.\n2. Keep soil evenly moist, not soggy.",
    },
}

DEFAULT_REMEDY = {
    "plant": "Home Garden Plant",
    "issue": "Leaf Stress or Fungal Pathogen",
    "action": "1. Isolate the affected pot from neighboring plants.\n2. Prune heavily damaged leaves.\n3. Spray cold-pressed Neem oil (5ml/L water) as a broad-spectrum preventive.",
}

NO_LEAF_REMEDY = {
    "plant": "No plant leaf detected",
    "issue": "Try a closer leaf photograph",
    "action": "Take a clear daylight photo focused on one leaf, then scan it again.",
}


class TopPrediction(BaseModel):
    class_name: str
    confidence: float


class Remedy(BaseModel):
    plant: str
    issue: str
    action: str


class PredictionResponse(BaseModel):
    annotated_image_base64: str
    predicted_class: str
    top_predictions: list[TopPrediction]
    detection_status: str
    remedy: Remedy


def diagnose_image(image: Image.Image) -> PredictionResponse:
    img_rgb = np.array(image.convert("RGB"))
    img_h, img_w, _ = img_rgb.shape
    total_area = img_w * img_h

    yolo_results = yolo_detector(img_rgb, conf=0.15, verbose=False)[0]
    annotated_img = img_rgb.copy()
    crop_to_classify = img_rgb
    leaf_detected_by_yolo = False

    if len(yolo_results.boxes) > 0:
        valid_candidates: list[tuple[float, float, int, tuple[int, int, int, int]]] = []
        for box in yolo_results.boxes:
            cls_id = int(box.cls.item())
            conf_val = float(box.conf.item())
            xmin, ymin, xmax, ymax = box.xyxy[0].cpu().numpy().astype(int)
            area = max(1, (xmax - xmin) * (ymax - ymin))

            if cls_id != 10 and (xmax - xmin) > 40 and (ymax - ymin) > 40:
                score = conf_val * (area**0.5)
                valid_candidates.append(
                    (score, conf_val, area, (xmin, ymin, xmax, ymax))
                )

        if valid_candidates:
            leaf_detected_by_yolo = True
            valid_candidates.sort(key=lambda candidate: candidate[0], reverse=True)
            _, best_conf, box_area, (xmin, ymin, xmax, ymax) = valid_candidates[0]

            if box_area < 0.85 * total_area:
                pad_w = int((xmax - xmin) * 0.20)
                pad_h = int((ymax - ymin) * 0.20)
                c_xmin = max(0, xmin - pad_w)
                c_ymin = max(0, ymin - pad_h)
                c_xmax = min(img_w, xmax + pad_w)
                c_ymax = min(img_h, ymax + pad_h)
                crop_to_classify = img_rgb[c_ymin:c_ymax, c_xmin:c_xmax]

                cv2.rectangle(
                    annotated_img, (xmin, ymin), (xmax, ymax), (0, 255, 0), 3
                )
                cv2.putText(
                    annotated_img,
                    "Target Leaf",
                    (xmin, max(25, ymin - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )

    augmented = classifier_transform(image=crop_to_classify)
    tensor_img = augmented["image"].unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = classifier(tensor_img)[0]
        if leaf_detected_by_yolo:
            background_index = CLASS_NAMES.index("background_other")
            logits[background_index] = -1e9

        probabilities = torch.softmax(logits, dim=0)
        top_probabilities, top_indices = torch.topk(probabilities, 3)

    predicted_class = CLASS_NAMES[top_indices[0].item()]
    top_confidence = top_probabilities[0].item() * 100
    top_predictions = [
        TopPrediction(
            class_name=CLASS_NAMES[class_index.item()],
            confidence=round(probability.item() * 100, 2),
        )
        for probability, class_index in zip(top_probabilities, top_indices)
    ]

    if (
        not leaf_detected_by_yolo
        and (predicted_class == "background_other" or top_confidence < 25.0)
    ):
        remedy = NO_LEAF_REMEDY
    else:
        remedy = REMEDIES.get(predicted_class, DEFAULT_REMEDY)

    image_buffer = io.BytesIO()
    Image.fromarray(annotated_img).save(image_buffer, format="JPEG", quality=90)

    return PredictionResponse(
        annotated_image_base64=base64.b64encode(image_buffer.getvalue()).decode("ascii"),
        predicted_class=predicted_class,
        top_predictions=top_predictions,
        detection_status=(
            "leaf_detected" if leaf_detected_by_yolo else "full_image_fallback"
        ),
        remedy=Remedy(**remedy),
    )


app = FastAPI(title="UrbanLeaf Plant Diagnostics", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/api/predict", response_model=PredictionResponse)
def predict(file: UploadFile = File(...)) -> PredictionResponse:
    try:
        image_bytes = file.file.read()
        image = Image.open(io.BytesIO(image_bytes))
        image.load()
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise HTTPException(
            status_code=400, detail="Upload a valid JPG, PNG, or WEBP image."
        ) from error
    finally:
        file.file.close()

    return diagnose_image(image)
