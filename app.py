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

# 2. EXACT 21 TRAINING CLASSES (Strict Alphabetical Order)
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

# 3. LOAD MODELS
YOLO_WEIGHTS = "best.pt"
CLASSIFIER_WEIGHTS = "efficientnet_b0_best.pth"

print("Loading Stage 1: YOLO Detector...")
yolo_detector = YOLO(YOLO_WEIGHTS)

print("Loading Stage 2: EfficientNet-B0 Classifier...")
classifier = timm.create_model("efficientnet_b0.ra_in1k", pretrained=False, num_classes=NUM_CLASSES)
classifier.load_state_dict(torch.load(CLASSIFIER_WEIGHTS, map_location=DEVICE))
classifier.to(DEVICE)
classifier.eval()

# Preprocessing
classifier_transform = A.Compose([
    A.Resize(height=IMG_SIZE, width=IMG_SIZE),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2()
])

# 4. ACTIONABLE REMEDIES
REMEDIES = {
    "aloe_rot": {
        "plant": "Aloe Vera",
        "issue": "Root/Leaf Rot (Excessive moisture / waterlogged soil)",
        "action": "1. Cease watering immediately; empty saucer tray under pot.\n2. Prune brown, soggy lower leaves with a sterilized cutter.\n3. Repot in porous red soil mixed with 40% sand or perlite."
    },
    "aloe_rust": {
        "plant": "Aloe Vera",
        "issue": "Rust Fungus (High humidity / damp air)",
        "action": "1. Remove severely spotted leaves.\n2. Spray organic Neem oil (5ml) + mild soap (2ml) in 1L water.\n3. Move pot to get 4–5 hours of direct morning sunlight."
    },
    "tomato_early_blight": {
        "plant": "Tomato",
        "issue": "Early Blight (Alternaria solani - common in Bangalore)",
        "action": "1. Prune all bottom leaves touching the pot soil.\n2. Water only the base soil in the morning; avoid wetting foliage.\n3. Spray organic sour buttermilk or copper fungicide."
    },
    "tomato_septoria_leaf_spot": {
        "plant": "Tomato",
        "issue": "Septoria Leaf Spot (Small circular fungal lesions)",
        "action": "1. Remove infected lower leaves immediately.\n2. Improve balcony airflow and avoid overhead watering.\n3. Apply organic neem spray or bio-fungicide weekly."
    },
    "tomato_yellow_leaf_curl_virus": {
        "plant": "Tomato",
        "issue": "Yellow Leaf Curl Virus (Transmitted by Whiteflies)",
        "action": "1. Place yellow sticky cards near the plant to catch whiteflies.\n2. Spray cold-pressed neem oil (5ml/L) under the leaves.\n3. Isolate the pot if neighboring plants are clean."
    },
    "tulsi_healthy": {
        "plant": "Tulsi (Holy Basil)",
        "issue": "Healthy Plant! ✨",
        "action": "1. Provide 4–6 hours of direct sunlight.\n2. Water only when the top 1 inch of soil feels dry.\n3. Pinch top flowering tips (Manjari) to promote bushy foliage."
    },
    "curry_leaf_healthy": {
        "plant": "Curry Leaf (Kadi Patta)",
        "issue": "Healthy Plant! ✨",
        "action": "1. Feed diluted sour curd/buttermilk once a month for a nitrogen boost.\n2. Keep in bright direct sunlight.\n3. Check leaf nodes periodically for scale insects."
    },
    "pepper_healthy": {
        "plant": "Bell Pepper / Capsicum",
        "issue": "Healthy Plant! ✨",
        "action": "1. Ensure 5+ hours of sunlight on your terrace or balcony.\n2. Keep soil evenly moist, not soggy."
    }
}

DEFAULT_REMEDY = {
    "plant": "Home Garden Plant",
    "issue": "Leaf Stress or Fungal Pathogen",
    "action": "1. Isolate the affected pot from neighboring plants.\n2. Prune heavily damaged leaves.\n3. Spray cold-pressed Neem oil (5ml/L water) as a broad-spectrum preventive."
}

# 5. INFERENCE FUNCTION (FIXED STAGE 1 + STAGE 2 HANDOFF)
def two_stage_diagnosis(input_image):
    if input_image is None:
        return None, "Please upload an image.", "", ""

    img_rgb = np.array(input_image.convert("RGB"))
    img_h, img_w, _ = img_rgb.shape
    total_area = img_w * img_h

    # --- STAGE 1: YOLO26 DETECTION ---
    yolo_results = yolo_detector(img_rgb, conf=0.15, verbose=False)[0]
    
    annotated_img = img_rgb.copy()
    crop_to_classify = img_rgb
    leaf_detected_by_yolo = False
    detection_status = "Direct full-image analysis (No sub-box isolated)."

    if len(yolo_results.boxes) > 0:
        # Filter out YOLO class 10 ("background without leaves")
        valid_candidates = []
        for i, box in enumerate(yolo_results.boxes):
            cls_id = int(box.cls.item())
            conf_val = float(box.conf.item())
            xmin, ymin, xmax, ymax = box.xyxy[0].cpu().numpy().astype(int)
            area = max(1, (xmax - xmin) * (ymax - ymin))
            
            if cls_id != 10 and (xmax - xmin) > 40 and (ymax - ymin) > 40:
                # Score by confidence * sqrt(area) so full leaves beat tiny stem tips
                score = conf_val * (area ** 0.5)
                valid_candidates.append((score, conf_val, area, (xmin, ymin, xmax, ymax)))

        if valid_candidates:
            leaf_detected_by_yolo = True
            valid_candidates.sort(key=lambda x: x[0], reverse=True)
            _, best_conf, box_area, (xmin, ymin, xmax, ymax) = valid_candidates[0]

            if box_area < 0.85 * total_area:
                # Add 20% padding to keep leaf margins and venation intact
                pad_w = int((xmax - xmin) * 0.20)
                pad_h = int((ymax - ymin) * 0.20)
                
                c_xmin = max(0, xmin - pad_w)
                c_ymin = max(0, ymin - pad_h)
                c_xmax = min(img_w, xmax + pad_w)
                c_ymax = min(img_h, ymax + pad_h)

                crop_to_classify = img_rgb[c_ymin:c_ymax, c_xmin:c_xmax]
                detection_status = f"Leaf isolated by YOLO26 ({best_conf*100:.1f}% det conf)"
                
                cv2.rectangle(annotated_img, (xmin, ymin), (xmax, ymax), (0, 255, 0), 3)
                cv2.putText(annotated_img, "Target Leaf", (xmin, max(25, ymin - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            else:
                detection_status = "Full-frame leaf detected by YOLO26."

    # --- STAGE 2: EFFICIENTNET-B0 CLASSIFICATION ---
    augmented = classifier_transform(image=crop_to_classify)
    tensor_img = augmented["image"].unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = classifier(tensor_img)[0]
        
        # If YOLO26 already confirmed a leaf is present, suppress 'background_other' (index 3)
        # so blurred outdoor bokeh backgrounds don't override a valid leaf detection
        if leaf_detected_by_yolo:
            bg_idx = class_names.index("background_other")
            logits[bg_idx] = -1e9
            
        probabilities = torch.softmax(logits, dim=0)
        top3_prob, top3_idx = torch.topk(probabilities, 3)

    pred_class = class_names[top3_idx[0].item()]
    top_confidence = top3_prob[0].item() * 100

    top3_details = "**Top Candidates:**\n"
    for i in range(3):
        c_name = class_names[top3_idx[i].item()].replace('_', ' ').title()
        c_prob = top3_prob[i].item() * 100
        top3_details += f"- **{c_name}**: {c_prob:.2f}%\n"

    # Reject only if NEITHER stage found a leaf
    if not leaf_detected_by_yolo and (pred_class == "background_other" or top_confidence < 25.0):
        return (
            annotated_img,
            "⚠️ Non-Leaf Background Detected",
            f"Confidence: {top_confidence:.2f}%",
            "No plant leaf was detected. Please take a clear photo closer to the leaf.\n\n" + top3_details
        )

    remedy_info = REMEDIES.get(pred_class, DEFAULT_REMEDY)
    header = f"🌿 Detected: {pred_class.upper().replace('_', ' ')}"
    conf_str = f"Confidence: {top_confidence:.2f}% | {detection_status}"
    
    details = (
        f"{top3_details}\n---\n"
        f"**Plant Category:** {remedy_info['plant']}\n\n"
        f"**Primary Diagnosis:** {remedy_info['issue']}\n\n"
        f"**Actionable Bangalore Remedy:**\n{remedy_info['action']}"
    )

    return annotated_img, header, conf_str, details

# 6. GRADIO INTERFACE
demo = gr.Interface(
    fn=two_stage_diagnosis,
    inputs=gr.Image(type="pil", label="Upload Leaf or Plant Photo"),
    outputs=[
        gr.Image(type="numpy", label="Leaf Localization Inspection"),
        gr.Textbox(label="Diagnosis Result"),
        gr.Textbox(label="Confidence & Stage 1 Status"),
        gr.Markdown(label="Top Predictions & Actionable Remedies")
    ],
    title="🌱 UrbanLeaf AI (V2) — Cascaded YOLO26 + EfficientNet-B0",
    description="Dual-stage architecture: YOLO isolates leaf candidates, and EfficientNet-B0 provides disease classification with actionable Bangalore gardening remedies."
)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)