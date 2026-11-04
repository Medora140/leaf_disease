import torch
import torch.nn as nn
import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image
import numpy as np
import gradio as gr
from pathlib import Path

# 1. SETUP DEVICE & CONFIG
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🖥️ Running on device: {DEVICE}")
IMG_SIZE = 256

# Define your exact class names matching your training order
# (Or load dynamically from a folder structure if you created 'dataset_classes/')
CLASSES_DIR = Path("./dataset_classes")
if CLASSES_DIR.exists():
    class_names = sorted([d.name for d in CLASSES_DIR.iterdir() if d.is_dir()])
else:
    # Fallback hardcoded list based on your training classes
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

# 2. LOAD TRAINED MODEL
MODEL_NAME = "efficientnet_b0.ra_in1k"
MODEL_WEIGHTS = "efficientnet_b0_best.pth" # Ensure this file is in the same folder

model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=NUM_CLASSES)
model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=DEVICE))
model.to(DEVICE)
model.eval()

# Preprocessing pipeline
transform = A.Compose([
    A.Resize(height=IMG_SIZE, width=IMG_SIZE),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2()
])

# 3. ACTIONABLE BANGALORE GARDENING REMEDIES
REMEDIES = {
    "aloe_rot": {
        "plant": "Aloe Vera",
        "issue": "Root/Leaf Rot (Overwatering or poor drainage)",
        "action": "1. Stop watering immediately. Move pot to a well-ventilated spot.\n2. Cut away mushy, brown leaves with a sterilized blade.\n3. Repot in fresh, well-draining sandy soil."
    },
    "aloe_rust": {
        "plant": "Aloe Vera",
        "issue": "Rust Fungus (High humidity / stagnant air)",
        "action": "1. Prune heavily infected outer leaves.\n2. Spray organic Neem oil (5ml per liter of water) bi-weekly.\n3. Ensure 4–5 hours of direct morning sunlight."
    },
    "tomato_early_blight": {
        "plant": "Tomato",
        "issue": "Early Blight (Common in Bangalore monsoons)",
        "action": "1. Remove lower leaves touching the soil.\n2. Avoid overhead watering; water strictly at the base.\n3. Apply organic Neem oil spray."
    },
    "tulsi_healthy": {
        "plant": "Tulsi (Holy Basil)",
        "issue": "Healthy Plant! ✨",
        "action": "1. Maintain 4–6 hours of sunlight.\n2. Water only when topsoil feels dry.\n3. Pinch off top flowering shoots regularly for bushier growth."
    }
}

DEFAULT_REMEDY = {
    "plant": "Home Garden Plant",
    "issue": "Leaf Stress or Pathogen Detected",
    "action": "1. Isolate the affected pot from neighboring plants.\n2. Prune heavily damaged leaves.\n3. Spray organic cold-pressed Neem oil (5ml/L) as a preventative treatment."
}

# 4. PREDICTION LOGIC
def predict_leaf_disease(image):
    if image is None:
        return "Please upload an image.", "", ""
    
    img_np = np.array(image.convert("RGB"))
    augmented = transform(image=img_np)
    tensor_img = augmented["image"].unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        outputs = model(tensor_img)
        probabilities = torch.softmax(outputs, dim=1)[0]
        conf, pred_idx = torch.max(probabilities, dim=0)
        
    class_label = class_names[pred_idx.item()]
    confidence = conf.item() * 100
    
    if confidence < 50.0 or "background" in class_label:
        return "⚠️ Unclear or Non-Leaf Image Detected", f"Confidence: {confidence:.2f}%", "Please upload a clear, well-lit close-up photo of a single plant leaf."
    
    remedy_info = REMEDIES.get(class_label, DEFAULT_REMEDY)
    
    header = f"🌿 Detected: {class_label.upper().replace('_', ' ')}"
    conf_str = f"Confidence Score: {confidence:.2f}%"
    details = f"**Plant Type:** {remedy_info['plant']}\n\n**Diagnosis:** {remedy_info['issue']}\n\n**Actionable Bangalore Remedy:**\n{remedy_info['action']}"
    
    return header, conf_str, details

# 5. LAUNCH GRADIO LOCAL UI
demo = gr.Interface(
    fn=predict_leaf_disease,
    inputs=gr.Image(type="pil", label="Upload Leaf Photo"),
    outputs=[
        gr.Textbox(label="Diagnosis Result"),
        gr.Textbox(label="Confidence Level"),
        gr.Markdown(label="Actionable Steps & Remedies")
    ],
    title="🌱 UrbanLeaf AI — Local Bangalore Balcony Garden Doctor",
    description="Run locally via VS Code. Upload a photo of your balcony plant leaf to detect diseases instantly!"
)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)