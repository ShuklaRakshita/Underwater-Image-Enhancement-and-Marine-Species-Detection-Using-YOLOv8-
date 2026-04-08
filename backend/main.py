import os
import io
import zipfile
import subprocess
import threading
import time
from typing import Optional

import uvicorn
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.models.enhancement import UnderwaterEnhancer
from backend.models.detection import YoloDetector
from backend.utils.image_io import read_imagefile_to_bgr, bgr_to_base64_png


APP_HOST = os.getenv("APP_HOST", "0.0.0.0")
APP_PORT = int(os.getenv("APP_PORT", "8000"))

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.path.join(BASE_DIR, "weights")
ENHANCE_WEIGHTS = os.path.join(WEIGHTS_DIR, "enhancement", "model.pth")
YOLO_WEIGHTS = os.path.join(WEIGHTS_DIR, "yolo_best.pt")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

app = FastAPI(title="Underwater Image Enhancement & Object Detection Platform")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


enhancer: Optional[UnderwaterEnhancer] = None
detector: Optional[YoloDetector] = None

# Training process management
training_proc: Optional[subprocess.Popen] = None
training_lock = threading.Lock()
training_status = {
    "running": False,
    "started_at": None,
    "ended_at": None,
    "params": {},
    "message": "idle",
    "pid": None,
}


@app.on_event("startup")
def load_models():
    global enhancer, detector
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    os.makedirs(os.path.join(WEIGHTS_DIR, "enhancement"), exist_ok=True)
    os.makedirs(DATASET_DIR, exist_ok=True)

    enhancer = UnderwaterEnhancer(model_path=ENHANCE_WEIGHTS if os.path.exists(ENHANCE_WEIGHTS) else None)
    detector = YoloDetector(weights_path=YOLO_WEIGHTS if os.path.exists(YOLO_WEIGHTS) else None)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/enhance")
async def enhance_image(file: UploadFile = File(...)):
    try:
        img_bgr = read_imagefile_to_bgr(file)
        result_bgr = enhancer.enhance(img_bgr)
        b64_png = bgr_to_base64_png(result_bgr)
        return JSONResponse({
            "filename": file.filename,
            "result_base64_png": b64_png,
        })
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/enhance_detect")
async def enhance_then_detect(
    file: UploadFile = File(...),
    conf: float = Form(0.25),
    iou: float = Form(0.45),
):
    """Pipeline: enhance image first, then run detection on the enhanced image."""
    try:
        img_bgr = read_imagefile_to_bgr(file)
        enhanced_bgr = enhancer.enhance(img_bgr)
        det_bgr, detections = detector.infer(enhanced_bgr, conf=conf, iou=iou)
        enhanced_b64 = bgr_to_base64_png(enhanced_bgr)
        det_b64 = bgr_to_base64_png(det_bgr)
        return JSONResponse({
            "filename": file.filename,
            "enhanced_base64_png": enhanced_b64,
            "detected_base64_png": det_b64,
            "detections": detections,
        })
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/detect")
async def detect_objects(
    file: UploadFile = File(...),
    conf: float = Form(0.25),
    iou: float = Form(0.45),
):
    try:
        img_bgr = read_imagefile_to_bgr(file)
        result_bgr, detections = detector.infer(img_bgr, conf=conf, iou=iou)
        b64_png = bgr_to_base64_png(result_bgr)
        return JSONResponse({
            "filename": file.filename,
            "result_base64_png": b64_png,
            "detections": detections,
        })
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/upload_dataset")
async def upload_dataset(file: UploadFile = File(...)):
    try:
        content = await file.read()
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            zf.extractall(DATASET_DIR)
        return {"status": "uploaded", "dataset_dir": DATASET_DIR}
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": str(e)})


@app.post("/train_yolo")
async def train_yolo(
    epochs: int = Form(50),
    imgsz: int = Form(640),
    batch: int = Form(8),
    device: str = Form("cpu"),
    model_name: str = Form("yolov8n.pt"),
    data_yaml_path: str = Form(""),
):
    """
    Trains YOLO using Ultralytics. Expects a valid data.yaml path inside dataset dir.
    If `data_yaml_path` is empty, tries `<DATASET_DIR>/data.yaml`.
    Saves the best weights to backend/weights/yolo_best.pt
    """
    try:
        from ultralytics import YOLO
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": f"Ultralytics not installed: {e}"})

    try:
        # Resolve 'auto' to best available device; default to CPU if CUDA not available
        if device == "auto":
            try:
                import torch
                device = "0" if torch.cuda.is_available() else "cpu"
            except Exception:
                device = "cpu"
        data_yaml = data_yaml_path or os.path.join(DATASET_DIR, "data.yaml")
        if not os.path.exists(data_yaml):
            return JSONResponse(status_code=400, content={"error": f"data.yaml not found at {data_yaml}"})

        model = YOLO(model_name)
        results = model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=device,
            project=os.path.join(BASE_DIR, "runs"),
            name="train",
            exist_ok=True,
        )
        # Try copying best weights
        best_path = os.path.join(BASE_DIR, "runs", "train", "weights", "best.pt")
        os.makedirs(WEIGHTS_DIR, exist_ok=True)
        if os.path.exists(best_path):
            import shutil
            shutil.copy(best_path, YOLO_WEIGHTS)
        # Reload detector with new weights
        global detector
        detector = YoloDetector(weights_path=YOLO_WEIGHTS)
        return {"status": "training_complete", "best_weights": YOLO_WEIGHTS}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/train_yolo_start")
async def train_yolo_start(
    epochs: int = Form(50),
    imgsz: int = Form(640),
    batch: int = Form(8),
    device: str = Form("cpu"),
    model_name: str = Form("yolov8n.pt"),
    data_yaml_path: str = Form(""),
):
    """Starts YOLO training in a background subprocess. Non-blocking."""
    global training_proc
    with training_lock:
        if training_status["running"]:
            return JSONResponse(status_code=400, content={"error": "Training already running"})

        # Resolve data.yaml
        data_yaml = data_yaml_path or os.path.join(DATASET_DIR, "data.yaml")
        if not os.path.exists(data_yaml):
            return JSONResponse(status_code=400, content={"error": f"data.yaml not found at {data_yaml}"})

        # Resolve 'auto' device
        if device == "auto":
            try:
                import torch
                device = "0" if torch.cuda.is_available() else "cpu"
            except Exception:
                device = "cpu"

        # Build yolo CLI command
        # Use python -m ultralytics if 'yolo' shim isn't available reliably
        cmd = [
            os.environ.get("PYTHON", "python"), "-m", "ultralytics",
            "train",
            f"model={model_name}",
            f"data={data_yaml}",
            f"epochs={epochs}",
            f"imgsz={imgsz}",
            f"batch={batch}",
            f"device={device}",
            f"project={os.path.join(BASE_DIR, 'runs')}",
            "name=train",
            "exist_ok=True",
        ]

        # Start subprocess
        creationflags = 0
        try:
            # On Windows, create a new process group so we can terminate child processes reliably
            creationflags = subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]
        except Exception:
            creationflags = 0

        training_proc = subprocess.Popen(
            cmd,
            cwd=BASE_DIR,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            creationflags=creationflags,
        )
        training_status.update({
            "running": True,
            "started_at": time.time(),
            "ended_at": None,
            "params": {"epochs": epochs, "imgsz": imgsz, "batch": batch, "device": device, "model_name": model_name, "data": data_yaml},
            "message": "training started",
            "pid": training_proc.pid,
        })

        # Watcher thread to detect completion and copy best weights if available
        def _watch():
            global training_proc, detector
            if training_proc is None:
                return
            training_proc.wait()
            with training_lock:
                training_status["running"] = False
                training_status["ended_at"] = time.time()
                training_status["message"] = f"exit_code={training_proc.returncode}"
                training_status["pid"] = None
            # Copy best.pt if exists
            best_path = os.path.join(BASE_DIR, "runs", "train", "weights", "best.pt")
            if os.path.exists(best_path):
                try:
                    import shutil
                    os.makedirs(WEIGHTS_DIR, exist_ok=True)
                    shutil.copy(best_path, YOLO_WEIGHTS)
                    detector = YoloDetector(weights_path=YOLO_WEIGHTS)
                except Exception:
                    pass
            training_proc = None

        threading.Thread(target=_watch, daemon=True).start()
        return {"status": "started", "params": training_status["params"]}


@app.get("/train_yolo_status")
async def train_yolo_status():
    with training_lock:
        return training_status.copy()


@app.post("/train_yolo_stop")
async def train_yolo_stop():
    global training_proc
    with training_lock:
        if not training_status["running"] or training_proc is None:
            return {"status": "not_running"}
        try:
            pid = training_proc.pid
            # Try cross-platform termination of the whole process tree
            if os.name == "nt":
                # Windows: taskkill to kill tree
                subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            else:
                try:
                    os.killpg(os.getpgid(pid), 15)  # SIGTERM group
                except Exception:
                    training_proc.terminate()

            training_status["message"] = "termination requested"
            return {"status": "stopping", "pid": pid}
        except Exception as e:
            return JSONResponse(status_code=500, content={"error": str(e)})


if __name__ == "__main__":
    # Run using the in-memory app object to avoid module import issues when CWD is not project root
    uvicorn.run(app, host=APP_HOST, port=APP_PORT, reload=True)
