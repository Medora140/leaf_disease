# EVS Project 2 — Codebase-First Technical Audit

**Audited:** 8 December 2026  
**Project directory:** C:\Users\Medora Gomes\Desktop\evs project 2

## Evidence policy and scope

This report treats the runnable application, packaged model files and metadata, local data assets, results CSV, and bundled runtime as the primary evidence. The PDF is listed in the inventory but its notebook cells and execution outputs are not used to define the system’s behavior, training process, or scores. thought.txt is treated as informal documentation, not executable evidence.

I recursively inventoried the project directory. I read the application source, ignore rules, local results CSV, and model checkpoint metadata. I did not launch the app, run training, or run inference. Package files and Git internals are fully inventoried by path, type, and size, but third-party source and binary objects are grouped by their containing directory rather than individually reviewed as application code.

## 1. Complete File & Folder Inventory

The companion [inventory CSV](evs-project-inventory.csv) lists every file and directory beneath the project root, with relative path, type, and exact file size. It includes hidden directories and the bundled virtual environment. The inventory contains **45,106 entries: 41,335 files and 3,771 directories**; the project root itself is not counted.

| Item | Size / contents | Codebase role |
|---|---:|---|
| app.py | 9,753 bytes | Sole application source file. Defines model loading, two-stage inference, remedy text, and the Gradio interface. |
| best.pt | 5,456,773 bytes | Ultralytics YOLO26n detector checkpoint. Its embedded metadata includes the detector labels, training arguments, and 30-epoch metric history. |
| efficientnet_b0_best.pth | 16,437,125 bytes | PyTorch state dictionary loaded into the app’s EfficientNet-B0 classifier. The folder contains no training script or provenance record tying this file to a particular run. |
| data_test/ | 43 files: 42 JPG/JPEG images plus one CSV; 21 class folders; 18,571,768 bytes total | Two images per app class, plus urban_leaf_model_comparison_results.csv. app.py does not load these files. |
| data_test/urban_leaf_model_comparison_results.csv | 374 bytes | Four-row model comparison with parameter counts, test scores, and inference-time claims. It does not include a test-set manifest, sample count, command, or generating code. |
| .gitignore | 192 bytes | Excludes venv/, data_test/, thought.txt, best.pt, *.pth, and efficientnet_b0_best*. |
| thought.txt | 6,663 bytes | Informal class mappings, data-source notes, candidate model configuration, and benchmark claims; not executable source. |
| ml model training pdf.pdf | 21,238,967 bytes | Notebook export present in the folder, but not used as evidence for this codebase-first report. |
| venv/ | 41,244 files; 3,719 directories; 1,408,620,121 bytes | Bundled Python 3.10.11 environment with third-party modules, metadata, native extensions, executables, and caches. |
| .git/ | 37 files; 26 directories | Git metadata and object database, not application runtime. |
| .github/ | 5 files; 4 directories | Repository tooling under .github/modernize/.runtime/agent-hooks: modernization guard and telemetry sender support. Not imported by app.py. |

The 21 data_test subdirectories are: aloe_healthy, aloe_rot, aloe_rust, background_other, coriander_healthy, curry_leaf_healthy, green_chilli_healthy, hibiscus_diseased, hibiscus_healthy, pepper_healthy, rose_healthy, tomato_bacterial_spot, tomato_early_blight, tomato_healthy, tomato_late_blight, tomato_leaf_mold, tomato_mosaic_virus, tomato_septoria_leaf_spot, tomato_target_spot, tomato_yellow_leaf_curl_virus, and tulsi_healthy. Each contains exactly two images. The inventory CSV supplies every exact filename and byte size.

## 2. Project Purpose & Societal Impact

### What the code does

The application accepts one uploaded plant or leaf photo. It asks YOLO26 to detect candidate regions, chooses a candidate crop when appropriate, and sends that crop—or the full image—to EfficientNet-B0 for one of 21 class predictions. The interface returns an annotated image, a predicted class, top-three softmax percentages, detection status, and a hard-coded remedy or generic fallback.

The Gradio server is configured for 127.0.0.1:7860 with sharing disabled. The source describes the remedy language as Bangalore gardening guidance.

### Problem and potential impact

The code targets home and urban gardeners who want an image-based indication of plant health or disease. If the model and recommendations work reliably, earlier recognition could help gardeners choose timely care and potentially avoid preventable plant loss.

The codebase contains no evidence measuring plant-loss reduction, pesticide use, yield, user outcomes, or environmental benefit. Those are possible intended benefits, not demonstrated results. The remedy text has no attached references or review record.

## 3. Tech Stack & Dependencies

### Runtime and libraries present locally

The app imports Python libraries for:

- PyTorch, timm, and Ultralytics for classification and object detection.
- Albumentations and ToTensorV2 for image resizing and normalization.
- OpenCV, NumPy, and Pillow for image conversion, cropping, and annotation.
- Gradio for the single-image interface.

The bundled venv is Python 3.10.11. Its package metadata records PyTorch 2.14.1, torchvision 0.29.2, timm 1.0.31, Ultralytics 8.4.202, Gradio 6.31.0, Albumentations 2.0.8, OpenCV 5.0.0.93, NumPy 2.2.6, and Pillow 12.3.0. It also contains Pandas, Matplotlib, and scikit-learn.

There is no requirements.txt, pyproject.toml, or lock file. The venv is machine-specific and is not a reproducible dependency specification.

## 4. System Architecture

### Inference flow implemented in app.py

    User uploads a PIL image
      -> convert to RGB NumPy array
      -> YOLO26 detector at confidence 0.15
      -> discard detector class ID 10
      -> ignore boxes with width or height <= 40 pixels
      -> rank boxes by confidence × square-root(box area)
      -> crop the top box with 20% padding if its area is <85% of the image
         otherwise use full image; if no valid box, use full image
      -> resize to 256×256 and apply ImageNet normalization
      -> EfficientNet-B0 classifier emits 21 logits
      -> if YOLO selected a leaf, suppress classifier background_other logit
      -> calculate softmax top-three predictions
      -> reject only when no detector leaf was found and classifier says
         background_other or confidence is below 25%
      -> return annotated image, prediction, confidence/status, and remedy

The detector checkpoint metadata names class ID 10 “background without leaves,” which matches the source code’s hard-coded filter. The app’s classifier labels are a separate alphabetically ordered 21-class list.

### Model handoff

YOLO is used as a localizer; its disease class is not passed through as the final diagnosis. EfficientNet-B0 determines the displayed disease/health class. The remedies dictionary is selected by that classifier label. Both weights are loaded once at module import using relative filenames.

## 5. End-to-End Workflow

### 1. Input and local data structure

The UI accepts one image as a PIL object. The only local image collection is data_test: two images in each of 21 folder-named classes. There is no code in app.py that reads or evaluates this folder.

### 2. Preprocessing

For the detector, app.py passes the RGB NumPy image to Ultralytics with confidence threshold 0.15. It removes class 10 and boxes smaller than 40 pixels in either dimension, then scores candidates by detector confidence multiplied by the square root of box area. A selected box gets 20% padding unless it covers at least 85% of the image. The classifier receives a 256×256 resize with ImageNet mean/std normalization and tensor conversion.

The source has no data-cleaning, deduplication, or augmentation pipeline. Those processes are not part of the application code.

### 3. Train/validation/test splitting

No splitting code, split manifest, or train/validation/test directory exists in the codebase inventory. The 42 data_test images are not wired into the application, and their independence from training data is not documented.

### 4. Training

app.py loads two pre-existing weight files; it does not train either model. The EfficientNet is instantiated with pretrained=False and 21 output classes before its state dictionary is loaded. Training data, training code, class-frequency data, and an evaluation script for this classifier are absent.

The best.pt metadata records a YOLO26n detection run: 30 epochs, batch size 16, image size 640, AdamW, initial learning rate 0.0004, weight decay 0.0005, seed 0, deterministic mode, AMP enabled, and 8 workers. Its recorded data path is /kaggle/working/data.yaml, which is not present in the project folder.

### 5. Output generation

On a valid input, the function returns four UI elements: an inspection image, diagnosis text, confidence/detector status, and Markdown with the top candidates and remedy. A no-image input returns a prompt. A non-leaf warning is returned only when YOLO has not found a candidate and the classifier predicts background or gives less than 25% top confidence.

The code has no batch, command-line, API, mobile, or hosted deployment path. It binds to localhost and sets share=False.

## 6. Models Used & Evaluation Metrics

### Packaged model behavior and available metadata

| Model | Codebase evidence | What can be concluded |
|---|---|---|
| EfficientNet-B0 classifier | app.py creates timm model efficientnet_b0.ra_in1k with pretrained=False and num_classes=21, then loads efficientnet_b0_best.pth. | Architecture and output count are specified. No training run, accuracy, or validation report is tied to this file in executable source. |
| YOLO26n detector | best.pt metadata names yolo26n.yaml and contains 21 labels. The app calls it at conf=0.15. | The file is a detection checkpoint and its class 10 is background. Its stored training history is available, but no test-set report is supplied. |

The detector’s stored training history has these epoch-30 validation values:

| Metric | Epoch 30 | Best value in stored 30-epoch history |
|---|---:|---:|
| Precision (boxes) | 87.745% | 87.745% (epoch 30) |
| Recall (boxes) | 26.304% | 39.849% (epoch 13) |
| mAP@0.50 | 34.003% | 34.003% (epoch 30) |
| mAP@0.50:0.95 | 29.856% | 29.856% (epoch 30) |

These values are detector history values from checkpoint metadata, not an independent test result. They indicate that missed detections are a major risk for a cascade that relies on localization.

### Scores in the codebase results CSV

The local CSV records the following comparison:

| Model | Parameters (M) | Test accuracy | Macro precision | Macro recall | Macro F1 | Inference ms/image |
|---|---:|---:|---:|---:|---:|---:|
| EfficientNet-B0 | 4.03 | 99.74% | 99.74% | 99.72% | 99.72% | 3.73 |
| SwinV2-Tiny | 27.59 | 99.62% | 99.65% | 99.50% | 99.57% | 11.39 |
| ResNet50 | 23.55 | 99.47% | 99.39% | 99.01% | 99.19% | 6.36 |
| ConvNeXt-V2-Tiny | 27.88 | 99.59% | 98.82% | 99.13% | 98.92% | 9.15 |

The CSV does not identify its test images, sample count, split method, code revision, run date, or producing script. It does not say that the EfficientNet row measures efficientnet_b0_best.pth, and its per-image inference number is not an end-to-end timing for the two-stage app. Treat these as recorded claims, not verified packaged-app performance.

The app itself computes softmax percentages but contains no metric calculation or confidence calibration. No classifier precision, recall, F1, confusion matrix, or test accuracy is generated by app.py.

## 7. Advantages & Strengths

- The code implements a complete local upload-to-result user flow, with a visible detection annotation and top-three candidates.
- The two-stage handoff can crop a detected leaf and has a full-image fallback.
- Model loading, class labels, preprocessing, and UI outputs are explicit in one application file.
- It supports CPU fallback when CUDA is not available.
- The detector checkpoint includes a 21-class label map and training-history metadata.
- The local sample folders cover all 21 app labels, and the results CSV makes benchmark claims easy to inspect.

## 8. Disadvantages & Limitations

- **No reproducible training code.** The application only loads weights; the classifier training process and its dataset are absent.
- **No verified app-level evaluation.** data_test has two examples per class but is not loaded by app.py. There is no evidence that either the classifier CSV metrics or YOLO training history measures the full cascade on a held-out set.
- **Detector recall is low.** The stored history peaks at 39.849% recall and ends at 26.304%; missing a leaf in stage one can impair the entire result.
- **The classifier rejects few uncertain cases.** When YOLO has selected a leaf, the app removes the background logit and always returns the highest remaining classifier class. The 25% rejection threshold is applied only when YOLO has not selected a leaf.
- **Displayed confidence is raw softmax.** No calibration or reliability evaluation appears in source.
- **Remedy coverage is incomplete.** Only eight of 21 labels have specific entries; all remaining outputs receive one generic treatment message.
- **Relative weight paths depend on the launch directory.** Starting app.py from elsewhere may prevent it finding best.pt or efficientnet_b0_best.pth.
- **RGB handoff should be validated.** app.py passes an RGB NumPy array directly to Ultralytics. The expected channel order should be made explicit and checked against known images for the installed version.
- **No input size limit or exception handling is visible.** Corrupt, oversized, or unsupported images may fail without a user-friendly response.
- **Environment and data are excluded by Git ignore rules.** .gitignore excludes data_test/, venv/, best.pt, and *.pth; the model files and local sample data may need separate packaging or retrieval instructions.
- **No README, dependency lock, class manifest, API, or production deployment configuration is present.** The local Gradio server is loopback-only and sharing is disabled.
- **Advice is hard-coded and uncited.** The source includes region-specific gardening guidance but no references or review metadata.

## 9. Gap Analysis: What Is Missing & Recommendations

### Missing from the codebase

- EfficientNet-B0 training code, dataset manifest, class counts, split files, and a run record linked to efficientnet_b0_best.pth.
- YOLO training data configuration at /kaggle/working/data.yaml, training images/labels, and a held-out detector test report.
- A test script that loads both packaged weights and evaluates the complete YOLO-to-EfficientNet handoff on an independent 21-class dataset.
- Provenance for the model comparison CSV: test-set identity, sample size, split, code revision, and generating script.
- More than two locally available images per class and documentation showing whether they are held out.
- README, requirements or lock file, class-label manifest, path configuration, and packaging instructions for ignored model/data files.

### Recommendations

1. Add a reproducible training and evaluation package for the exact EfficientNet-B0 weights shipped with the app. Record class order, data hashes, split assignment, parameters, and checkpoint ID.
2. Measure the packaged cascade on an independent set, reporting detector recall/mAP, classifier per-class precision/recall/F1, end-to-end confusion matrix, and confidence calibration. Include enough examples for every class.
3. Improve or retune the detector based on the low recall history. Validate color-channel order and crop selection with labeled sample images before changing thresholds.
4. Add an uncertainty policy for the classifier even when YOLO finds a candidate. Keep detector confidence and disease confidence distinct in the interface.
5. Complete and review remedy mappings for all supported labels; attach source and review information to each recommendation.
6. Anchor weight paths to the application file, handle image decode and size errors, and provide documented installation and startup instructions.
7. Package or document retrieval of the model weights and test assets that .gitignore currently excludes. Pin the environment with a requirements/lock file.
8. Retain the CSV as a report of claims, but add its provenance and an automated script so future results can be reproduced.

### Codebase-first conclusion

The folder contains a concrete two-stage local inference application, two model checkpoints, a 21-class sample image set, a four-model score CSV, and a large local environment. It does not contain the training code, dataset manifests, or evaluation harness needed to verify that the score CSV describes the classifier weights or the full app. The strongest codebase-grounded performance concern is the YOLO checkpoint’s low stored recall. The app is inspectable, but its 21-class end-to-end accuracy is not established by the runnable source and assets in this folder.
