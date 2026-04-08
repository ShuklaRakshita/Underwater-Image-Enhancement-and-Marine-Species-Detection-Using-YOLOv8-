# Underwater Image Enhancement & Object Detection Platform

A full-stack app for underwater image enhancement and object detection using FastAPI (backend) and React + Tailwind (frontend). Supports dataset upload and YOLOv8 training.

## Project Structure
```
backend/
  main.py
  models/
    __init__.py
    enhancement.py
    detection.py
  utils/
    image_io.py
  weights/
    enhancement/            # place enhancement model files here (optional)
    yolo_best.pt            # trained/best YOLO weights (optional)
  dataset/                  # extracted YOLO dataset goes here
frontend/
  index.html
  vite.config.js
  tailwind.config.js
  postcss.config.js
  package.json
  src/
    main.jsx
    App.jsx
    index.css
    api.js
    components/
      ImagePreview.jsx
    pages/
      Upload.jsx
      Result.jsx
requirements.txt
```

## Prerequisites
- Python 3.10+
- Node.js 18+
- (Optional) NVIDIA GPU + CUDA/cuDNN for training/inference acceleration

## 1) Backend: Setup & Run
```bash
# In project root
python -m venv .venv
.venv\\Scripts\\activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt

# Run FastAPI (reload for dev)
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

Health check:
```
curl http://127.0.0.1:8000/health
```

### API Endpoints
- POST /enhance
  - Form-Data: file (image)
  - Returns: base64 PNG of enhanced image

- POST /detect
  - Form-Data: file (image), conf (float, optional), iou (float, optional)
  - Returns: base64 PNG with boxes + detection list

- POST /upload_dataset
  - Form-Data: file (ZIP of YOLO-format dataset containing train/val images & labels and a data.yaml)
  - Extracts into `backend/dataset/`

- POST /train_yolo
  - Form-Data: `epochs` (int, default 50), `imgsz` (int, default 640), `batch` (int, default 8), `device` ("auto" or e.g. "0"), `model_name` (e.g. yolov8n.pt), `data_yaml_path` (optional)
  - If `data_yaml_path` is empty, uses `backend/dataset/data.yaml`
  - Saves best weights to `backend/weights/yolo_best.pt` and hot-reloads detector

Example cURL:
```
# Enhance
curl -F "file=@sample.jpg" http://127.0.0.1:8000/enhance > enhance.json

# Detect
curl -F "file=@sample.jpg" -F conf=0.25 -F iou=0.45 http://127.0.0.1:8000/detect > detect.json

# Upload dataset zip
curl -F "file=@dataset.zip" http://127.0.0.1:8000/upload_dataset

# Train
curl -F epochs=50 -F imgsz=640 -F batch=8 -F device=auto -F model_name=yolov8n.pt http://127.0.0.1:8000/train_yolo
```

### YOLO Weights
- If `backend/weights/yolo_best.pt` exists at startup, it will be used.
- Otherwise the app falls back to `yolov8n.pt` from Ultralytics.

### Enhancement Model Integration
This repo includes a classical enhancement fallback (gray-world WB + CLAHE + gamma) that works without a deep model.
To integrate the deep model from:
- https://github.com/pranjalibajpai/underwater-image-enhancement

Steps (high-level):
1. Clone/download that repo and identify the inference script/model class.
2. Place the trained weights under `backend/weights/enhancement/` (e.g., `model.pth`).
3. In `backend/models/enhancement.py`, replace the TODO in `__init__` to load the model, and implement inference in `enhance()` using that model's API. Keep input/output as OpenCV BGR `np.ndarray`.
4. Restart the backend; the model will be loaded on startup.

Notes:
- Keep preprocessing consistent with the original repo (resize/normalize/tensor conversion, device handling).
- Convert outputs back to BGR `np.ndarray` for returning.

## 2) Frontend: Setup & Run
```bash
# In project root
cd frontend
npm install
npm run dev
```
- Vite dev server runs at http://127.0.0.1:5173 by default.
- Backend defaults to http://127.0.0.1:8000

### Configure API Base URL
Create `frontend/.env` if needed:
```
VITE_API_BASE=http://127.0.0.1:8000
```

## Using the App
1. Open the frontend in the browser.
2. Upload an image and click:
   - "Enhance Underwater Image" to run enhancement
   - "Detect Objects" to run YOLO
3. Results page shows original and processed image with download.
4. For training:
   - Upload a YOLO-format dataset ZIP (must include data.yaml and train/val splits).
   - Click "Train YOLO" to start training.

## Dataset Format (YOLO)
Expected structure inside the ZIP:
```
.
├─ data.yaml            # paths and class names
├─ train/
│  ├─ images/*.jpg
│  └─ labels/*.txt
└─ val/
   ├─ images/*.jpg
   └─ labels/*.txt
```

## GPU Usage
- Ultralytics automatically uses CUDA if available. Control with `device` form field:
  - `auto` (default), `0` for first GPU, `cpu` to force CPU.
- For best performance, install the CUDA-enabled PyTorch that matches your system before `ultralytics` installation. See https://pytorch.org/get-started/locally/

## Packaging Models
- Enhancement model: place weights under `backend/weights/enhancement/` and update `enhancement.py` loader.
- YOLO model: place `best.pt` at `backend/weights/yolo_best.pt`.

## Notes
- Security: This demo enables wide-open CORS for ease of local dev. Restrict in production.
- Large ZIPs: For very large datasets, consider streaming/unzipping to a temp dir and moving/validating.
- Logging: Add structured logging for production.
