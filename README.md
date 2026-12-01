# AgroVision AI - corn & weed detection

React (Vite) frontend + FastAPI backend + MongoDB + a trained YOLO detector (classes: `corn`, `weed`).
Image, video and live-camera detection, history, analytics, PDF/CSV reports. Runs locally and offline once installed.

> **Read [MODEL_CARD.md](MODEL_CARD.md) for what the model can and cannot do, and for the measured metrics.**
> Research-paper numbers (YOLOv8-MLD, IEEE Access) are *not* this project's results.

## Requirements
Python 3.10-3.12, Node.js 18+, **MongoDB** running on `localhost:27017` (override with `AGRO_MONGO_URI`, `AGRO_MONGO_DB`).
No GPU needed (CPU inference/training works; training on CPU is slow).

## Install & run
```bat
setup.bat          :: Windows: venv, dependencies, frontend build, DB check
start.bat          :: http://localhost:8000  (API docs at /docs)
```
```bash
./setup.sh && ./start.sh        # Linux / macOS
```
Dev mode (hot reload): terminal 1 `.venv\Scripts\python -m uvicorn backend.app.main:app --port 8000`, terminal 2 `npm run dev` (http://localhost:5173, proxies `/api`).

## Layout
| path | purpose |
|---|---|
| `src/`, `public/` | frontend (original design preserved; `public/legacy-js/*` are the feature modules, now wired to the API) |
| `backend/app/` | FastAPI app: `main.py` routes, `model_service.py`, `db.py` (MongoDB), `video.py`, `vision.py` (drawing + IoU tracker), `reports.py` |
| `research/` | YOLOv8-MLD re-implementation: `custom_modules/` (MLCA, C2f-ML, ML-BiFPN, TDADH+DCNv2, MPDIoU), `pruning/` (LAMP), `distillation/`, `yolov8_mld.yaml` |
| `scripts/` | `download_dataset`, `prepare_dataset`, `validate_dataset`, `train`, `evaluate`, `predict`, `export_model` |
| `dataset/` | prepared YOLO dataset + `data.yaml`, `dataset_statistics.json`, `dataset_sources.md`, `LICENSES.md` |
| `models/` | `best.pt`, `model_info.json` (thresholds + measured metrics shown in the UI) |
| `results/` | evaluation outputs, comparison tables, plots, sample predictions |
| `tests/` | pytest suite |

## API
`GET /api/health`, `GET /api/model/info`, `POST /api/detect/image` (multipart `image`), `POST /api/detect/video` (multipart `video`) +
`GET /api/detect/video/{id}/status`, `WS /api/detect/live` (binary JPEG frames in, JSON out), `GET /api/detections/history`
(`q,type,sort,order,limit,offset`), `GET/DELETE /api/detections/{id}`, `GET /api/detections/statistics`, `DELETE /api/detections/history`,
`GET /api/reports/pdf?id=`, `GET /api/reports/csv[?id=]`. Interactive docs: `/docs`.

## Dataset, training, evaluation, export
```bat
.venv\Scripts\python scripts\download_dataset.py --out D:\agrovision_data\raw      :: CornWeed (CC-BY-4.0), ~8.7 GB, resumable, MD5-checked
.venv\Scripts\python scripts\prepare_dataset.py --zip D:\agrovision_data\raw\maize_dataset.zip --out dataset
.venv\Scripts\python scripts\validate_dataset.py --dataset dataset
.venv\Scripts\python scripts\train.py --model yolov8n --epochs 30 --imgsz 640 --name v8n     :: or --model yolov8s | mld
.venv\Scripts\python scripts\train.py --model v8n --name v8n --resume                         :: resume an interrupted run (use the same --model/--name)
.venv\Scripts\python scripts\evaluate.py --weights runs\v8n\weights\best.pt --split val
.venv\Scripts\python scripts\export_model.py --weights models\best.pt
.venv\Scripts\python -m pytest tests -q
```
YOLOv8-MLD extras: `python -m research.pruning.lamp_prune --weights runs/mld/weights/best.pt --ratio 0.2 --out runs/mld_p20.pt`, then
`python -m research.distillation.kd --teacher runs/mld/weights/best.pt --student runs/mld_p20.pt --name mld_student`.

## Honest notes
- The official YOLOv8-MLD repo has no weights/dataset/pruning/distillation/MPDIoU and its modules do not run as published;
  `research/` is an independent re-implementation. See MODEL_CARD.md for which pieces were actually trained/verified.
- Weed percentage everywhere = weeds / (corn + weeds) by *object count*, never land area.
- Video/live "unique" counts are tracker estimates; per-frame counts are exact for that frame.
