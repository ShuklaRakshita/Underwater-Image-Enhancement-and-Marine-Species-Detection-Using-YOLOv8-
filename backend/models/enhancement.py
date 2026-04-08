import cv2
import numpy as np
from typing import Optional


class UnderwaterEnhancer:
    """
    Wrapper for an underwater image enhancement model.
    Attempts to use a local deep model if provided; otherwise falls back to a
    classic image processing pipeline suited for underwater images:
    - White balance (gray-world)
    - CLAHE on LAB
    - Gentle gamma correction
    """

    def __init__(self, model_path: Optional[str] = None):
        self.model_path = model_path
        self.model = None
        # Placeholder for integrating the deep model from
        # https://github.com/pranjalibajpai/underwater-image-enhancement
        # If model files are placed under `backend/weights/enhancement/`,
        # you can load them here.
        try:
            if model_path:
                # TODO: load the actual enhancement model if available
                # self.model = load_model(model_path)
                self.model = None
        except Exception:
            self.model = None

    def enhance(self, img_bgr: np.ndarray) -> np.ndarray:
        if self.model is not None:
            # Implement actual model inference here if integrated
            pass
        return self._classic_pipeline(img_bgr)

    @staticmethod
    def _classic_pipeline(img_bgr: np.ndarray) -> np.ndarray:
        img = img_bgr.copy()
        img = UnderwaterEnhancer._white_balance_gray_world(img)
        img = UnderwaterEnhancer._clahe_lab(img)
        img = UnderwaterEnhancer._gamma_correction(img, gamma=0.9)
        return img

    @staticmethod
    def _white_balance_gray_world(img: np.ndarray) -> np.ndarray:
        # Gray-world: scale channels so that mean becomes 128
        result = img.astype(np.float32)
        mean_b, mean_g, mean_r = result.mean(axis=(0, 1))
        mean_gray = (mean_b + mean_g + mean_r) / 3.0
        result[:, :, 0] *= mean_gray / (mean_b + 1e-6)
        result[:, :, 1] *= mean_gray / (mean_g + 1e-6)
        result[:, :, 2] *= mean_gray / (mean_r + 1e-6)
        return np.clip(result, 0, 255).astype(np.uint8)

    @staticmethod
    def _clahe_lab(img: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        limg = cv2.merge((cl, a, b))
        return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

    @staticmethod
    def _gamma_correction(img: np.ndarray, gamma: float = 1.0) -> np.ndarray:
        inv_gamma = 1.0 / max(gamma, 1e-6)
        table = (np.arange(256) / 255.0) ** inv_gamma
        table = np.clip(table * 255.0, 0, 255).astype(np.uint8)
        return cv2.LUT(img, table)
