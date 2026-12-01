# Model card - AgroVision corn & weed detector

## What is deployed
**YOLOv8n fine-tuned for 2 classes (`corn`, `weed`)** - `models/best.pt` (6.5 MB, 3.14 M params, 8.75 GFLOPs).
This is **NOT YOLOv8-MLD**. The YOLOv8-MLD architecture (MLCA/C2f-ML, ML-BiFPN, TDADH + DCNv2, MPDIoU) was re-implemented
in `research/custom_modules/` and passed forward/backward/loss and a 1-epoch smoke-training check, but it was **not trained to
convergence, and LAMP pruning + distillation were not run** (CPU-only machine; MLD is ~3x slower per image). No claim is made
that MLD, pruned or distilled models were evaluated or that paper results were reproduced.

## Training
COCO-pretrained `yolov8n.pt` -> fine-tuned 30 epochs, 640 px, SGD (lr0 0.01, wd 5e-4, cosine), batch 8, seed 0, on CPU
(AMD Ryzen 5 5625U), ~7 min/epoch. Best epoch chosen on the validation split. Online augmentation (train only): mosaic, scale,
translate, rotation, flip, HSV, perspective, Gaussian noise, motion blur, brightness/contrast.
Data: CornWeed (Zenodo 7961764, CC-BY-4.0), 974 train / 108 val / 85 test images, block-split by recording time (see `dataset/dataset_sources.md`).

## Measured results (this project, imgsz 640, conf 0.001 for mAP)
| split | images | precision | recall | F1 | mAP@50 | mAP@50-95 | corn AP50 | weed AP50 |
|---|---|---|---|---|---|---|---|---|
| val | 108 | 0.835 | 0.805 | 0.820 | 0.836 | 0.471 | 0.956 | 0.715 |
| **test (used once)** | 85 | 0.820 | 0.795 | 0.807 | **0.792** | **0.448** | 0.942 | 0.643 |

At conf 0.25 on the test split (IoU>=0.5 matching): corn TP 485 / FP 36 / FN 43; weed TP 4,988 / FP 2,165 / FN 2,403.
CPU latency (batch 1, 640 px): about 62-82 ms/image (median of 20 runs; varies with load). No GPU was available.
Files: `results/metrics_val.json`, `results/metrics_test.json`, `results/model_comparison_*.csv`, plots in `results/val_plots/`, `results/test_plots/`.
Paper reference (different, UAV dataset; **not** reproduced here): YOLOv8n 91.6% / YOLOv8-MLD 96.5% mAP@50.

## Strengths / weaknesses
- Corn is detected reliably (AP50 ~0.94-0.96; 36 false positives and 43 misses in 85 test images).
- **Weeds are the weak class**: AP50 0.64-0.72. They are very small and dense (~72 per image); about a quarter to a third are missed
  and many boxes are false positives. Treat weed counts as approximate.
- Test set has only 85 images, so test metrics carry wide uncertainty. Validation and test differ by ~4 mAP points.

## Limitations (do not skip)
- Trained on one site/robot camera (Langsenkamp, 3 recording days, ground-level RGB). Performance on drone imagery, other crops,
  other growth stages, lighting, soil or heavy occlusion is **untested** and likely worse.
- Unrelated images (e.g. non-field photos) were not systematically tested; results for them are unverified. The app marks
  results "Uncertain" when the best detection is below 0.40 confidence and "No objects detected" when nothing passes 0.25.
- Weed percentage = weeds / (corn + weeds) by object count, **not** land-area coverage.
- Video/live "unique" counts come from a simple IoU tracker and are estimates.
- Thresholds (conf 0.25, IoU 0.5, uncertain 0.40) are defaults, not tuned per-use-case; no systematic threshold study was done.

## Export
`models/best.onnx` (12.75 MB) exports and runs under ONNX Runtime, **but is not identical to PyTorch**: over 25 test images it produced
1,854 vs 1,702 detections at conf 0.3 (mean best-match IoU 0.85). Use PyTorch for the app; verify ONNX before relying on it.
FP16/INT8/TensorRT/Jetson: not attempted.

## Licenses
Ultralytics AGPL-3.0; dataset CC-BY-4.0 (attribution required); see `dataset/LICENSES.md`.
