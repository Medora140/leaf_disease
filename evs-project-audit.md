# EVS Project 2 — Technical and Functional Audit

**Audited:** 8 December 2026  
**Project directory:** C:\Users\Medora Gomes\Desktop\evs project 2

## Scope and evidence

I recursively inventoried the target directory, read the app and notes, reviewed the local test-image folders and bundled environment, examined the model checkpoint metadata without loading/unpickling the models, and extracted all 77 PDF pages. The PDF is image-rendered with almost no selectable text, so its notebook cells and outputs were OCRed; key counts and metrics were checked against rendered pages.

This is a static audit; I did not launch the app, run training, or run inference.

The inventory is exhaustive. The 41,244 virtual-environment payload files and Git internals are listed with paths, types, and sizes and classified by their containing directory; I reviewed package metadata and project-relevant files, but did not read every third-party source file or binary object as application code.

The report separates the PDF notebook’s results from the separately packaged models and from benchmark numbers written in thought.txt.

## 1. Complete File & Folder Inventory

The companion [exhaustive inventory CSV](evs-project-inventory.csv) lists every file and directory beneath the target folder, with relative path, type, and exact file size in bytes. It includes hidden directories, Git internals, the full virtual environment, and every image. It contains **45,106 entries: 41,335 files and 3,771 directories** (the target root itself is not counted).

### Root-level items and roles

| Item | Size / contents | Role |
|---|---:|---|
| app.py | 9,753 bytes | Gradio inference application; loads both packaged model checkpoints and produces a diagnosis and remedy text. |
| best.pt | 5,456,773 bytes | Ultralytics YOLO26n detection checkpoint. Embedded metadata records 21 detection labels and a 30-epoch run. |
| efficientnet_b0_best.pth | 16,437,125 bytes | PyTorch state dictionary loaded by the app into a 21-output EfficientNet-B0 classifier. |
| ml model training pdf.pdf | 21,238,967 bytes; 77 pages | Exported Google Colab notebook with code, markdown, plots, and outputs. |
| thought.txt | 6,663 bytes | Project notes: class mappings, candidate dataset sources, proposed training configuration, and benchmark scores. It is not executable training code. |
| .gitignore | 192 bytes | Ignores venv/, data_test/, thought.txt, best.pt, *.pth, and efficientnet_b0_best*. |
| data_test/ | 42 JPG/JPEG images in 21 class folders plus one CSV; 18,571,768 bytes total | Small labeled image collection. Each class folder contains exactly two images. No code in app.py loads these images. 
| data_test/urban_leaf_model_comparison_results.csv | 374 bytes | Four-row benchmark-results table with parameter counts, test accuracy, macro precision/recall/F1, and inference time. |
| venv/ | 41,244 files and 3,719 directories; 1,408,620,121 bytes | Bundled Python 3.10.11 environment, including installed package code, native extensions, metadata, executables, and caches. |
| .git/ | 37 files and 26 directories | Repository metadata and object database; not part of application runtime. |
| .github/ | 5 files and 4 directories | Contains .github/modernize/.runtime/agent-hooks: a modernization guard script, telemetry sender scripts for PowerShell and shell, a telemetry path file, and a local .gitignore. These are repository tooling, not EVS inference code. |

The 21 data_test folders and their two files each are:

| Class folder | Files |
|---|---|
| aloe_healthy | aloe_h1 (1008).jpg; aloe_h1 (1044).jpg |
| aloe_rot | aloe_ro (1099).jpg; aloe_ro (308).jpg |
| aloe_rust | aloe_ru1 (1041).jpg; aloe_ru1 (111).jpg |
| background_other | pv_image (1006).jpg; pv_image (1065).jpg |
| coriander_healthy | med_156.jpg; med_352.jpg |
| curry_leaf_healthy | med_458.jpg; med_606.jpg |
| green_chilli_healthy | med_38.jpg; med_64.jpg |
| hibiscus_diseased | hib_train_IMG_20201129_161010_1.jpg; hib_train_IMG_20201129_161027.jpg |
| hibiscus_healthy | hib_train_IMG_20201129_160659_1.jpg; med_560.jpg |
| pepper_healthy | pv_image (1010).JPG; pv_image (1291).JPG |
| rose_healthy | med_IMG_20201003_170828.jpg; med_IMG_20201003_171435.jpg |
| tomato_bacterial_spot | pv_image (1009).JPG; pv_image (1124).JPG |
| tomato_early_blight | pv_image (255).JPG; pv_image (516).JPG |
| tomato_healthy | pv_image (1023).JPG; pv_image (1463).JPG |
| tomato_late_blight | pv_image (1042).JPG; pv_image (1209).JPG |
| tomato_leaf_mold | pv_image (15).JPG; pv_image (388).JPG |
| tomato_mosaic_virus | pv_image (144).JPG; pv_image (230).JPG |
| tomato_septoria_leaf_spot | pv_image (1003).JPG; pv_image (1024).JPG |
| tomato_target_spot | pv_image (1131).JPG; pv_image (1194).JPG |
| tomato_yellow_leaf_curl_virus | pv_image (1021).JPG; pv_image (1051).JPG |
| tulsi_healthy | med_20190911_122637.jpg; med_20190920_183841.jpg |

The inventory CSV is the complete path-by-path listing for the 41,244 environment files and the internal .git/.github entries as well. The environment’s main package payload includes PyTorch, torchvision, timm, Albumentations, OpenCV, NumPy, Pillow, Ultralytics, Gradio, Pandas, Matplotlib, and scikit-learn.

## 2. Project Purpose & Societal Impact

### What the project does

The app accepts one plant or leaf image. It first uses YOLO26n to find a candidate leaf region, then classifies the selected crop (or the full image when no suitable crop is selected) with EfficientNet-B0. It returns an annotated image, a predicted class, a top-three list with softmax percentages, detector status/confidence, and a hard-coded gardening recommendation.

The app exposes this workflow through a local Gradio interface on 127.0.0.1:7860 with sharing disabled. It contains 21 output classes.

### Problem and potential impact

The stated problem is visual identification of plant health/disease for home and urban gardening, with remedy suggestions written for Bangalore gardening. If reliable, this could help gardeners recognize likely problems sooner and make more informed care decisions, potentially reducing preventable plant loss or unsuitable watering and pest responses.

Those are intended benefits, not measured outcomes. The files contain no study of plant-loss reduction, pesticide use, community adoption, crop yield, or environmental benefit. The recommendations are code strings, not a cited or independently reviewed agronomy source.

## 3. Tech Stack & Dependencies

### App and local environment

- Python 3.10.11 in the bundled virtual environment.
- PyTorch 2.14.1 and torchvision 0.29.2; CUDA is selected automatically when available, otherwise the code falls back to CPU.
- timm 1.0.31 for EfficientNet-B0.
- Ultralytics 8.4.202 for YOLO.
- Albumentations 2.0.8 and ToTensorV2, NumPy 2.2.6, OpenCV 5.0.0.93, Pillow 12.3.0.
- Gradio 6.31.0 for the UI.

These versions are present in the bundled venv’s package metadata. There is no requirements.txt or lock file to reproduce them.

### Colab notebook and notes

The PDF shows Google Colab, Kaggle API access through Colab userdata, Google Drive storage, PyTorch, torchvision ResNet-18, Albumentations, OpenCV, Pillow, NumPy, Pandas, Matplotlib, Seaborn, scikit-learn, ImageHash, and Kaggle. Later cells install pytorch-grad-cam, ONNX, onnxscript, and ONNX Runtime.

The notebook logs PyTorch 2.11.0+cu128 and, in a later runtime section, 2.11.0+cu130; both report a Tesla T4 GPU. The local venv’s PyTorch version differs from those notebook sessions.

## 4. System Architecture

### Packaged app inference path

    Uploaded image
      -> PIL RGB conversion
      -> YOLO26n detection at confidence 0.15
      -> discard detector class 10 (“background without leaves”)
      -> rank remaining boxes by confidence × square-root(area)
      -> crop best box with 20% padding when its area is below 85% of the frame
         (otherwise retain full frame; if no usable box, use full frame)
      -> resize to 256×256 + ImageNet normalization
      -> EfficientNet-B0, 21 logits
      -> suppress classifier “background_other” logit when YOLO found a leaf
      -> top-three softmax probabilities and threshold/reject handling
      -> annotated image + diagnosis + remedy text in Gradio

The detector checkpoint’s embedded label list confirms that its class 10 is “background without leaves,” matching the app’s hard-coded exclusion. The classifier’s class order is separately hard-coded in app.py.

### Notebook training path

    PlantVillage files in Colab
      -> filter to 10 canonical classes
      -> validate, hash, deduplicate, and split
      -> ResNet-18 pretrained on ImageNet, dropout 0.3, 10-class head
      -> validation-based best checkpoint
      -> held-out metrics, confusion matrix, Grad-CAM
      -> TorchScript and ONNX exports to Google Drive

The notebook’s ResNet-18 path is not the same as the packaged app path: the app loads a 21-class EfficientNet-B0 plus YOLO26n. The PDF does not show training of that exact packaged cascade.

## 5. End-to-End Workflow

### 1. Data loading and structure

The notebook downloads the Kaggle PlantVillage archive mexwell/identification-of-plant-leaf-diseases. It reports a 1.70 GB download, 116,934 archive entries, and 39 source class folders. The filtered raw collection contains 12,041 images in 10 target classes before duplicate removal.

After the notebook’s first cleanup, the class counts total 12,025:

| PlantVillage class | Images |
|---|---:|
| background_other | 1,141 |
| pepper_bacterial_spot | 997 |
| pepper_healthy | 1,478 |
| potato_early_blight | 1,000 |
| potato_healthy | 152 |
| potato_late_blight | 1,000 |
| tomato_early_blight | 1,000 |
| tomato_healthy | 1,585 |
| tomato_late_blight | 1,901 |
| tomato_septoria_leaf_spot | 1,771 |
| **Total** | **12,025** |

The notebook also clones PlantDoc. It maps five specific PlantDoc disease folders into canonical classes and excludes ambiguous generic pepper/tomato labels. After removing two exact duplicates with conflicting class labels, the PlantDoc metadata contains 524 images: potato early blight 108, potato late blight 96, tomato early blight 79, tomato late blight 101, and tomato septoria leaf spot 140.

The local folder contains only 42 images in a folder named data_test, two per app class; the files do not establish whether those images are independent held-out samples. It does not contain the 12,025-image training collection, the PlantDoc data, or the notebook’s metadata/split files.

### 2. Cleaning, preprocessing, and augmentation

The notebook verifies image files and reports zero corrupted PlantVillage images. Before deduplication it reports 10,898 images at 256×256 and 1,143 at 256×192. It detects 15 exact pHash groups representing 16 redundant files, reports zero cross-class groups, and reduces the filtered collection from 12,041 to 12,025 before splitting. A later dHash pass reports 12,025 unique hashes, zero duplicate groups, and a clean count of 12,025.

For PlantDoc, the notebook checks SHA-256 duplicates and pHash distance. One cross-dataset pHash candidate at distance 6 is visually reviewed and retained because the images are different photographs.

For ResNet-18 training, Albumentations resizes to 256×256, applies horizontal flip (p=0.5), vertical flip (p=0.2), random 90-degree rotation (p=0.5), shift/scale/rotate (shift 0.0625, scale 0.1, rotation up to 45 degrees, p=0.5), and color jitter (brightness/contrast/saturation 0.2, hue 0.1, p=0.4), then ImageNet-normalizes and converts to a tensor. Validation and test use resize, normalization, and tensor conversion only.

### 3. Splitting

The notebook records two different split workflows:

- An initial stratified 70/15/15 split with random_state=42: 8,417 train, 1,804 validation, and 1,804 test images. The export shows a missing test directory and an incomplete validation directory during an intermediate step; later cells restore the missing files. It then adds 524 PlantDoc images to the combined training split only, yielding 8,941 train, 1,804 validation, and 1,804 test images.
- The ResNet-18 training code later creates a separate stratified 80/10/10 split of the 12,025 PlantVillage images with random_state=42: 9,620 train, 1,202 validation, and 1,203 test. The training DataFrame is built from raw_filtered PlantVillage paths, not the earlier combined PlantDoc directory. Thus the reported ResNet-18 evaluation is not a PlantDoc holdout evaluation.

### 4. Model training

The PDF trains a torchvision ResNet-18 initialized with ImageNet weights, replaces its final layer with dropout p=0.3 and a 10-class linear layer, and runs on a Tesla T4. It uses 10 epochs, batch size 32, Adam with learning rate 0.001 and weight decay 0.0001, CrossEntropyLoss, and CosineAnnealingLR with T_max=10. It saves the best checkpoint according to validation loss to Google Drive.

Separately, the packaged YOLO checkpoint metadata records yolo26n.yaml / yolo26n.pt, detection task, 30 epochs, batch size 16, image size 640, AdamW, initial learning rate 0.0004, weight decay 0.0005, seed 0, deterministic mode, AMP enabled, and 8 workers. Its data setting points to /kaggle/working/data.yaml, which is not in the project folder.

### 5. Inference and output generation

The notebook evaluates the ResNet-18 checkpoint on its test loader, produces a classification report and confusion matrix, creates Grad-CAM visualizations, and saves TorchScript and ONNX exports under Google Drive. The ONNX exporter reports a failure converting to opset 14, then reports that the ONNX file was saved; ONNX Runtime subsequently executes it and returns shape (1, 10). None of these ResNet-18 exported files is in the local folder.

The local app’s separate inference path is described in Section 4. No local app result, test report, or end-to-end cascade score is present.

## 6. Models Used & Evaluation Metrics

### Models and recorded hyperparameters

| Model or method | Evidence and configuration |
|---|---|
| ResNet-18 classifier | Actual notebook training run; ImageNet initialization, dropout 0.3, 10 classes, 10 epochs, batch 32, Adam lr=0.001, weight_decay=0.0001, CrossEntropyLoss, cosine schedule. |
| EfficientNet-B0 classifier | Loaded by app using timm model name efficientnet_b0.ra_in1k with pretrained=False and 21 outputs. Weights are present, but the PDF does not train or evaluate this packaged model. |
| YOLO26n detector | Loaded from best.pt; embedded metadata identifies yolo26n.yaml, 21 labels, 30 epochs, batch 16, 640-pixel training size, AdamW, lr=0.0004, weight decay 0.0005. App inference confidence threshold is 0.15. |
| Benchmark candidates in thought.txt | ResNet50, EfficientNet-B0, ConvNeXt-V2-Tiny, and SwinV2-Tiny. The notes also describe IMG_SIZE=256, batch 32, 30 epochs, CrossEntropyLoss with label smoothing 0.1, AdamW lr=0.0002 / weight decay 0.01, cosine schedule, and GradScaler. Their training source code is not present. |
| Grad-CAM | Notebook uses Grad-CAM, Grad-CAM++ and an additional ResNet layer to visualize six test examples; this is qualitative explainability, not a separate performance metric. |

### PDF ResNet-18 training log

| Epoch | Train loss | Train accuracy | Validation loss | Validation accuracy |
|---:|---:|---:|---:|---:|
| 1 | 0.4503 | 85.31% | 0.2599 | 90.77% |
| 2 | 0.2485 | 91.63% | 0.1386 | 94.68% |
| 3 | 0.1891 | 93.40% | 0.0957 | 96.84% |
| 4 | 0.1410 | 95.10% | 0.0984 | 96.51% |
| 5 | 0.1162 | 96.25% | 0.1398 | 95.26% |
| 6 | 0.0729 | 97.70% | 0.0340 | 98.84% |
| 7 | 0.0506 | 98.38% | 0.0373 | 98.75% |
| 8 | 0.0417 | 98.67% | 0.0266 | 99.08% |
| 9 | 0.0265 | 99.19% | 0.0137 | 99.67% |
| 10 | 0.0285 | 99.13% | 0.0141 | 99.58% |

The log reports 12 minutes 19 seconds total training time and best validation loss 0.0137.

### PDF ResNet-18 held-out test report

Test accuracy is **99.92% on 1,203 images**. The report’s macro precision / recall / F1 are 99.94% / 99.90% / 99.92%; weighted precision / recall / F1 are all 99.92%.

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| background_other | 1.0000 | 1.0000 | 1.0000 | 114 |
| pepper_bacterial_spot | 1.0000 | 1.0000 | 1.0000 | 100 |
| pepper_healthy | 1.0000 | 1.0000 | 1.0000 | 148 |
| potato_early_blight | 1.0000 | 1.0000 | 1.0000 | 100 |
| potato_healthy | 1.0000 | 1.0000 | 1.0000 | 15 |
| potato_late_blight | 1.0000 | 1.0000 | 1.0000 | 100 |
| tomato_early_blight | 1.0000 | 0.9900 | 0.9950 | 100 |
| tomato_healthy | 1.0000 | 1.0000 | 1.0000 | 159 |
| tomato_late_blight | 1.0000 | 1.0000 | 1.0000 | 190 |
| tomato_septoria_leaf_spot | 0.9944 | 1.0000 | 0.9972 | 177 |

This is a high result on the notebook’s PlantVillage-only split; it is not a score for the packaged 21-class app.

### Packaged YOLO checkpoint history

The 30-epoch training history inside best.pt records these epoch-30 validation values:

| Metric | Epoch 30 | Best value in recorded history |
|---|---:|---:|
| Precision (boxes) | 87.745% | 87.745% (epoch 30) |
| Recall (boxes) | 26.304% | 39.849% (epoch 13) |
| mAP@0.50 | 34.003% | 34.003% (epoch 30) |
| mAP@0.50:0.95 | 29.856% | 29.856% (epoch 30) |

These are detector history values from checkpoint metadata, not a held-out test result. No detector test metrics are present. The low recorded recall is a material limitation for the app’s first stage.

### Benchmark scores recorded in thought.txt and urban_leaf_model_comparison_results.csv

The same four rows appear in thought.txt and the CSV under data_test. The implementation, run log, test-set identity, and class counts that produced these figures are absent.

| Model | Parameters (M) | Test accuracy | Macro precision | Macro recall | Macro F1 | Inference ms/image |
|---|---:|---:|---:|---:|---:|---:|
| EfficientNet-B0 | 4.03 | 99.74% | 99.74% | 99.72% | 99.72% | 3.73 |
| SwinV2-Tiny | 27.59 | 99.62% | 99.65% | 99.50% | 99.57% | 11.39 |
| ResNet50 | 23.55 | 99.47% | 99.39% | 99.01% | 99.19% | 6.36 |
| ConvNeXt-V2-Tiny | 27.88 | 99.59% | 98.82% | 99.13% | 98.92% | 9.15 |

The same notes record epoch-30 validation losses and scores, but those outputs are not linked to the packaged checkpoint by a script, class manifest, or run identifier.

## 7. Advantages & Strengths

- The app provides an actual upload-and-result interface, including a visualized detection box, top-three classifications, and text guidance.
- The two-stage design attempts to isolate a leaf before disease classification, and falls back to full-image classification for close-up photos.
- The classifier’s resize and ImageNet normalization are explicit. It uses a compact EfficientNet-B0 model and supports CPU fallback.
- The detector checkpoint’s 21-label metadata agrees with the app’s class-10 background exclusion.
- The notebook demonstrates data filtering, image verification, deduplication, stratified splits, validation-based checkpoint saving, class-wise metrics, a confusion matrix, Grad-CAM, and model export.
- The notebook’s PlantDoc mapping explicitly excludes uncertain generic “healthy” and disease labels instead of forcing them into the wrong class.
- The test-image folders cover all 21 app classes, albeit with only two images each.

## 8. Disadvantages & Limitations

- **The artifacts do not describe one reproducible model pipeline.** The PDF trains a 10-class ResNet-18; app.py loads a 21-class EfficientNet-B0 and a 21-label YOLO26n detector. The 99.92% PDF result and the 99.74% EfficientNet note score are not verified results for the packaged cascade.
- **Detector recall is weak in the stored history.** Epoch-30 recall is 26.304%, with a recorded peak of only 39.849%. Since the app depends on YOLO to localize leaves, missed detections can undermine the second stage.
- **No end-to-end app evaluation is present.** There is no evidence that both packaged checkpoints were measured together on an independent test set. data_test has only two samples per class and is not called by app.py.
- **The PlantDoc data is not a held-out evaluation set.** The notebook adds its 524 curated images to a combined training folder, then trains the ResNet-18 on a separate PlantVillage-only split. It provides no PlantDoc test score.
- **Dataset sizes and class balance vary substantially.** In the 10-class notebook data, potato_healthy has 152 examples while tomato_late_blight has 1,901. The app’s 21-class training counts are not included.
- **The remedies are incomplete and generic for many predictions.** Only eight class keys have specific remedy entries; other predicted classes receive one generic “Leaf Stress or Fungal Pathogen” response.
- **Confidence is not calibrated.** The app presents raw softmax values as percentages. When YOLO has a candidate, it suppresses the background logit and does not apply a classifier rejection threshold, so a disease label is always selected even if the classifier is uncertain.
- **Paths are working-directory dependent.** The model files are loaded by relative filenames. Launching app.py from another directory can fail to locate them.
- **Notebook reproducibility is weak.** The PDF shows multiple Colab sessions, two different split schemes, an intermediate missing test folder, a PlantDoc uppercase/lowercase path correction, failed deletion paths before a corrected deletion, and a missing sha256 column error that required rehashing. Outputs are stored on Drive paths that are absent locally.
- **No pinned dependencies or deployment guide are included.** The 1.41 GB venv is machine-specific and not a substitute for a requirements/lock file. There is no README explaining data provenance, labels, startup, expected hardware, or model licensing.
- **The app’s color-channel handoff should be verified.** It passes an RGB NumPy array to Ultralytics; make the expected array channel order explicit for the installed version and test it with known samples.
- **No cited agronomy review or safety boundary is present for the remedies.** Recommendations are fixed text; the files do not document clinical/agronomic validation or how uncertainty should be communicated.

## 9. Gap Analysis: What Is Missing & Recommendations

### Missing or not packaged

- The original 1.70 GB PlantVillage archive, filtered training images, and the 932.92 MB PlantDoc clone used in Colab.
- The Colab Drive outputs: metadata.csv, split manifests, duplicate logs, PlantDoc mapping/metadata/review logs, combined dataset, and the corresponding dataset configuration.
- /kaggle/working/data.yaml and the detector training labels/images referenced by best.pt metadata.
- Executable training scripts or an original .ipynb. The PDF is an export, not a runnable notebook.
- A local ResNet-18 checkpoint or exports named resnet18_best.pth, resnet18_plantvillage.pt, and resnet18_plantvillage.onnx that the PDF says it saved to Drive.
- Training code, provenance, and evaluation outputs linking efficientnet_b0_best.pth to the app’s 21-class taxonomy.
- requirements.txt or another dependency lock, README, and explicit model/data class manifest.
- Performance evaluation for the packaged cascade, a detector test report, calibrated thresholds, and a meaningful 21-class held-out test set.

### Recommendations

1. **Make the model source of truth explicit.** Choose and document the intended supported taxonomy and model pipeline. Keep the training class order, app class order, detector labels, test data, and remedies in one versioned manifest; add a check that checkpoint output dimensions and labels match it.
2. **Evaluate the packaged cascade.** Create a held-out, source-diverse test set with enough examples per class. Report detector recall/mAP, classifier per-class precision/recall/F1, end-to-end accuracy, confusion matrix, and calibration/rejection behavior. Include real-world PlantDoc images in a separate external evaluation, not only training.
3. **Reproduce training from versioned inputs.** Package training code, data configuration, dataset manifests and hashes, split seeds, class mappings, exact dependency versions, and checkpoint provenance. Record whether each dataset source belongs to train, validation, or test.
4. **Improve detection before relying on remedies.** Investigate the low detector recall, verify RGB/BGR handling, measure crop quality, and tune detection and classifier rejection thresholds using validation data.
5. **Harden the interface and advice.** Resolve model paths relative to app.py, handle unreadable/oversized images cleanly, distinguish detector confidence from disease confidence, cover every supported class with reviewed guidance, and communicate when a prediction is uncertain.
6. **Keep export and licensing details with the model.** Add reproducible export checks for TorchScript/ONNX. best.pt metadata identifies the Ultralytics AGPL-3.0 license; retain that provenance and review distribution requirements before productizing.

### Audit conclusion

The folder contains a functioning-looking local inference app and its two model files, plus a Colab export and a small 21-class image sample. It does not contain the datasets or training source needed to reproduce the packaged 21-class models. The notebook’s very high ResNet-18 test score is for a different, 10-class model; the packaged detector history shows low recall. Therefore the current folder does not provide evidence that the delivered app achieves the accuracy claimed in its notes or reliably diagnoses real-world images.





