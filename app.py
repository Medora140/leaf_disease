import torch
import cv2
import numpy as np
from PIL import Image
from pathlib import Path
import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2
from ultralytics import YOLO
import gradio as gr

# 1. HARDWARE ACCELERATION SETUP
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🖥️ Local execution device: {DEVICE}")

IMG_SIZE = 256

# 2. CLASS DEFINITIONS (Must match your 21 training classes)
class_names = [
    "aloe_healthy", "aloe_rot", "aloe_rust", "background_other",
    "coriander_healthy", "curry_leaf_healthy", "green_chilli_healthy",
    "hibiscus_diseased", "hibiscus_healthy", "pepper_healthy",
    "rose_healthy", "tomato_bacterial_spot", "tomato_early_blight",
    "tomato_healthy", "tomato_late_blight", "tomato_leaf_mold",
    "tomato_mosaic_virus", "tomato_septoria_leaf_spot",
    "tomato_target_spot", "tomato_yellow_leaf_curl_virus", "tulsi_healthy"
]
NUM_CLASSES = len(class_names)

# 3. LOAD STAGE 1: YOLO26 DETECTOR
YOLO_WEIGHTS = "best.pt"
print("Loading Stage 1: YOLO26 Detector...")
yolo_detector = YOLO(YOLO_WEIGHTS)

# 4. LOAD STAGE 2: EFFICIENTNET-B0 CLASSIFIER
CLASSIFIER_WEIGHTS = "efficientnet_b0_best.pth"
print("Loading Stage 2: EfficientNet-B0 Classifier...")
classifier = timm.create_model("efficientnet_b0.ra_in1k", pretrained=False, num_classes=NUM_CLASSES)
classifier.load_state_dict(torch.load(CLASSIFIER_WEIGHTS, map_location=DEVICE))
classifier.to(DEVICE)
classifier.eval()

# Classifier preprocessing transform
classifier_transform = A.Compose([
    A.Resize(height=IMG_SIZE, width=IMG_SIZE),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2()
])

# 5. ACTIONABLE BANGALORE REMEDIES
REMEDIES = {
    "aloe_rot": {
        "plant": "Aloe Vera",
        "issue": "Root/Leaf Rot (Excessive moisture in pot)",
        "action": "1. Stop watering immediately; ensure drain holes are clear.\n2. Cut off mushy/discolored lower leaves.\n3. Repot in red soil mixed with 40% sand and perlite."
    },
    "aloe_rust": {
        "plant": "Aloe Vera",
        "issue": "Rust Fungus (High humidity / damp air)",
        "action": "1. Remove severely infected leaves.\n2. Spray 5ml Neem oil + 2ml liquid dish soap in 1L water.\n3. Move pot to receive direct morning sun."
    },
    "tomato_early_blight": {
        "plant": "Tomato",
        "issue": "Early Blight (Alternaria solani - common in Bangalore)",
        "action": "1. Prune all bottom leaves touching the pot soil.\n2. Water only the base soil; never wet leaves in the evening.\n3. Spray organic sour buttermilk or copper fungicide."
    },
    "tomato_yellow_leaf_curl_virus": {
        "plant": "Tomato",
        "issue": "Yellow Leaf Curl Virus (Whitefly vector)",
        "action": "1. Hang yellow sticky cards around your balcony.\n2. Spray organic neem spray under all leaf surfaces.\n3. Isolate if newly spreading."
    },
    "tulsi_healthy": {
        "plant": "Tulsi (Holy Basil)",
        "issue": "Healthy Plant! ✨",
        "action": "1. Ensure 4–6 hours of sunlight.\n2. Water when top 1 inch of soil is dry.\n3. Pinch top flowering tips (Manjari) to maintain dense vegetative growth."
    },
    "curry_leaf_healthy": {
        "plant": "Curry Leaf (Kadi Patta)",
        "issue": "Healthy Plant! ✨",
        "action": "1. Feed sour curd/buttermilk diluted in water once a month for nitrogen boost.\n2. Keep in bright direct sunlight.\n3. Watch leaf nodes for scale insects."
    }
}

DEFAULT_REMEDY = {
    "plant": "Home Garden Plant",
    "issue": "Leaf Pathology / Physiological Stress",
    "action": "1. Isolate the affected pot from neighboring balcony plants.\n2. Prune heavily infested foliage.\n3. Spray 5ml/L cold-pressed organic Neem oil as a preventative."
}

# 6. TWO-STAGE CASCADED PIPELINE FUNCTION
def two_stage_diagnosis(input_image):
    if input_image is None:
        return None, "Please upload an image.", "", ""

    img_rgb = np.array(input_image.convert("RGB"))
    img_h, img_w, _ = img_rgb.shape

    # --- STAGE 1: YOLO26 DETECTION & LOCALIZATION ---
    yolo_results = yolo_detector(img_rgb, conf=0.15, verbose=False)[0]
    
    annotated_img = img_rgb.copy()
    crop_to_classify = img_rgb
    detection_status = "No specific leaf box detected; analyzing full image directly."

    if len(yolo_results.boxes) > 0:
        # Sort boxes by confidence and choose the highest-confidence bounding box
        boxes = yolo_results.boxes
        best_box_idx = int(torch.argmax(boxes.conf).item())
        box_coords = boxes.xyxy[best_box_idx].cpu().numpy().astype(int)
        
        xmin, ymin, xmax, ymax = box_coords
        # Boundary clipping
        xmin, ymin = max(0, xmin), max(0, ymin)
        xmax, ymax = min(img_w, xmax), min(img_h, ymax)

        if (xmax - xmin) > 20 and (ymax - ymin) > 20:
            crop_to_classify = img_rgb[ymin:ymax, xmin:xmax]
            detection_status = f"Leaf detected by YOLO26 [BBox: ({xmin}, {ymin}) to ({xmax}, {ymax})]"
            
            # Draw visual bounding box for user feedback
            cv2.rectangle(annotated_img, (xmin, ymin), (xmax, ymax), (0, 255, 0), 3)
            cv2.putText(annotated_img, "Detected Leaf", (xmin, max(25, ymin - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # --- STAGE 2: EFFICIENTNET-B0 CLASSIFICATION ---
    augmented = classifier_transform(image=crop_to_classify)
    tensor_img = augmented["image"].unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = classifier(tensor_img)
        probabilities = torch.softmax(outputs, dim=1)[0]
        conf, pred_idx = torch.max(probabilities, dim=0)

    class_label = class_names[pred_idx.item()]
    confidence_score = conf.item() * 100

    # Safety rejection
    if confidence_score < 30.0 or "background" in class_label:
        return (
            annotated_img,
            "⚠️ Unclear or Non-Leaf Subject Detected",
            f"Confidence: {confidence_score:.2f}%",
            "Please upload a clearer, well-lit photo of your balcony plant leaf."
        )

    remedy_info = REMEDIES.get(class_label, DEFAULT_REMEDY)
    header = f"🌿 Diagnosis: {class_label.upper().replace('_', ' ')}"
    conf_str = f"Confidence: {confidence_score:.2f}% | {detection_status}"
    details = (
        f"**Plant Category:** {remedy_info['plant']}\n\n"
        f"**Symptom:** {remedy_info['issue']}\n\n"
        f"**Actionable Bangalore Remedy:**\n{remedy_info['action']}"
    )

    return annotated_img, header, conf_str, details

# 7. GRADIO INTERFACE
demo = gr.Interface(
    fn=two_stage_diagnosis,
    inputs=gr.Image(type="pil", label="Upload Leaf or Whole Plant Photo"),
    outputs=[
        gr.Image(type="numpy", label="YOLO26 Leaf Localization & Inspection"),
        gr.Textbox(label="Diagnosis Result"),
        gr.Textbox(label="Confidence & Stage 1 Status"),
        gr.Markdown(label="Actionable Steps & Remedies")
    ],
    title="🌱 UrbanLeaf AI (V2) — Cascaded YOLO26 + EfficientNet-B0",
    description="Two-stage architecture: YOLO26 isolates and bounding-boxes leaves in messy natural backgrounds, while EfficientNet-B0 provides 99.74% disease classification and tailored Bangalore remedies."
)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)