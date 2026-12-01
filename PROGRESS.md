# AgroVision AI — progress log (resume point)
Updated as work completes. Only verified items are ticked.

## Environment (verified)
- CPU-only: Ryzen 5 5625U (6c/12t), 16 GB RAM, no CUDA. Py 3.10.10, Node 24. venv: `.venv` (torch 2.14.1+cpu, ultralytics 8.4.224)
- Disk: C: ~4.4 GB free, D: ~85 GB -> raw data in D:\agrovision_data

## Findings
- Official repo vanillazrn/YOLOv8-MLD: source zip only. NO weights, NO dataset, NO pruning/distillation, NO MPDIoU.
  Its yaml is syntactically broken and modules don't run -> architecture re-implemented from paper in `research/`.
- Dataset: CornWeed (Zenodo 7961764, CC-BY-4.0, 3574 labelled imgs, YOLO fmt, maize/weeds/crop-row). Download -> D:\agrovision_data\raw\maize_dataset.zip (resumable: raw/dl.sh)
- Paper itself could not be located by web search; paper details come from the user's brief.

## Checklist
- [x] Phase 1 inspect, backup (../agrovision_backups/frontend_original.zip)
- [x] Phase 2 official repo inspected
- [x] Phase 3 dataset prepared: dataset/ (974/108/85 imgs, 0=corn 1=weed, leakage-safe block split, validate_dataset.py = 0 errors). Source: CornWeed (CC-BY-4.0). Raw: D:grovision_dataaw\maize_dataset_labelled_prefix.zip (labelled part only, CRC-verified)
- [x] Phase 5 MLD architecture implemented in research/custom_modules (MLCA, C2f-ML, ML-BiFPN w/ P2, TDADH+DCNv2, MPDIoU). Smoke-tested: fwd/bwd/loss OK; MLD-n 2.67M params; 162 COCO backbone tensors transfer. (tests/smoke_arch.py). LAMP pruning + distillation NOT yet implemented.
- [ ] Phase 6-8 train / prune / distill / compare
- [ ] Phase 9-11 backend + frontend integration
- [ ] Phase 12-14 tests, export, docs
- DB DECISION: user requested MongoDB (replaces SQLite default). mongod 8.0.4 running locally on 27017; backend/app/db.py uses pymongo.

## Status log
- Backend (FastAPI + MongoDB), frontend integration (image/video/live/history/analytics/dashboard/reports) written; 8 API tests pass vs UNTRAINED fixture (plumbing only).
- Train: `python scripts/train.py --model yolov8n --epochs 30 --imgsz 640 --name v8n` running in background (log: runs_v8n.log). Resume: add --resume.
- NEXT: after v8n -> train MLD (`--model mld --epochs 20`), LAMP prune (research/pruning), distill (research/distillation), evaluate.py on val, pick model,
  evaluate ONCE on test, copy to models/best.pt + write models/model_info.json, rerun tests with real model, browser check, export ONNX, README/MODEL_CARD.
- CPU benchmark: YOLOv8n 0.36 s/img train step @640; MLD ~3x slower (DCNv2 backward on CPU dominates).

## FINAL STATE (2026-12-02)
- v8n trained (30 ep) -> models/best.pt installed; val mAP50 0.836, TEST mAP50 0.792 (85 imgs, evaluated once). model_info.json written. 8/8 API tests pass on real model.
- ONNX exported (models/best.onnx) but outputs differ from PyTorch (documented in MODEL_CARD.md).
- NOT DONE: MLD training, LAMP pruning, distillation (code written, never run on trained model); browser walkthrough of UI; unrelated-image robustness tests; FP16/INT8.
- Run: start.bat -> http://localhost:8000 (needs MongoDB service running).
