"""
DICOM Processing & Image Standardization
Owner: Sanjoli Vaibhav
Handles loading, windowing, and preprocessing of DICOM / medical image data.
"""

import os
from typing import Any, Dict, Optional, Tuple, Union
import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None

try:
    import pydicom
except ImportError:
    pydicom = None


class DicomProcessor:
    """Preprocesses DICOM and standard medical images, applies HU windowing/CLAHE, and produces VLM-ready arrays."""

    def __init__(self, target_resolution: Tuple[int, int] = (512, 512)):
        self.target_resolution = target_resolution

    @staticmethod
    def apply_windowing(
        pixel_array: np.ndarray,
        window_center: Optional[float] = None,
        window_width: Optional[float] = None,
    ) -> np.ndarray:
        """Applies radiological window level/width clamping and scales to uint8 [0, 255]."""
        if window_center is None and window_width is None and pixel_array.dtype == np.uint8:
            return pixel_array.copy()

        arr = pixel_array.astype(np.float32)
        if window_center is not None and window_width is not None and window_width > 0:
            lower = window_center - (window_width / 2.0)
            upper = window_center + (window_width / 2.0)
            arr = np.clip(arr, lower, upper)
            arr = (arr - lower) / (upper - lower) * 255.0
        else:
            p_min, p_max = float(np.min(arr)), float(np.max(arr))
            if p_max > p_min:
                arr = (arr - p_min) / (p_max - p_min) * 255.0
            elif 0.0 <= p_min <= 255.0:
                arr = arr
            else:
                arr = np.zeros_like(arr)
        return np.clip(arr, 0, 255).astype(np.uint8)

    @staticmethod
    def apply_clahe(gray_u8: np.ndarray, clip_limit: float = 2.0, tile_grid: Tuple[int, int] = (8, 8)) -> np.ndarray:
        """Enhances local lung/parenchymal contrast using CLAHE when OpenCV is available."""
        if cv2 is None:
            return gray_u8
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
        return clahe.apply(gray_u8)

    def _resize_gray(self, gray_u8: np.ndarray) -> np.ndarray:
        """Resizes 2D grayscale image to self.target_resolution (height, width)."""
        target_h, target_w = self.target_resolution
        if gray_u8.shape[:2] == (target_h, target_w):
            return gray_u8
        if cv2 is not None:
            return cv2.resize(gray_u8, (target_w, target_h), interpolation=cv2.INTER_AREA)
        if Image is not None:
            pil_img = Image.fromarray(gray_u8)
            return np.asarray(pil_img.resize((target_w, target_h)))
        return gray_u8

    def _to_grayscale(self, arr: np.ndarray) -> np.ndarray:
        if arr.ndim == 2:
            return arr
        if arr.ndim == 3:
            if arr.shape[2] == 1:
                return arr[:, :, 0]
            if cv2 is not None:
                return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
            return np.mean(arr[:, :, :3], axis=2)
        raise ValueError(f"Unsupported image array shape: {arr.shape}")

    def load_dicom(
        self,
        file_path_or_buffer: Union[str, np.ndarray, Any],
        window_center: Optional[float] = None,
        window_width: Optional[float] = None,
        enhance_contrast: bool = True,
    ) -> Dict[str, Any]:
        """
        Loads DICOM (.dcm) or standard medical image files / arrays, applies windowing & normalization,
        and returns structured metadata alongside the VLM-ready normalized tensor.
        If a file path does not exist on disk (e.g., synthetic mock path), returns safe ungrounded metadata.
        """
        # Case 1: In-memory numpy array
        if isinstance(file_path_or_buffer, np.ndarray):
            gray = self._to_grayscale(file_path_or_buffer)
            u8 = self.apply_windowing(gray, window_center, window_width)
            if enhance_contrast:
                u8 = self.apply_clahe(u8)
            resized = self._resize_gray(u8)
            tensor = (resized.astype(np.float32) / 255.0)
            return {
                "source": "<ndarray>",
                "patient_id": "IN-MEMORY",
                "modality": "DX",
                "dimensions": self.target_resolution,
                "original_shape": tuple(file_path_or_buffer.shape),
                "window_center": window_center or 128,
                "window_width": window_width or 256,
                "processed": True,
                "exists_on_disk": True,
                "pixel_array": resized,
                "normalized_tensor": tensor,
                "quality_metrics": self._compute_quality_metrics(resized),
            }

        # Case 2: PIL Image
        if Image is not None and isinstance(file_path_or_buffer, Image.Image):
            arr = np.asarray(file_path_or_buffer.convert("L"))
            u8 = self.apply_windowing(arr, window_center, window_width)
            if enhance_contrast:
                u8 = self.apply_clahe(u8)
            resized = self._resize_gray(u8)
            tensor = resized.astype(np.float32) / 255.0
            return {
                "source": "<PIL.Image>",
                "patient_id": "IN-MEMORY",
                "modality": "DX",
                "dimensions": self.target_resolution,
                "original_shape": arr.shape,
                "window_center": window_center or 128,
                "window_width": window_width or 256,
                "processed": True,
                "exists_on_disk": True,
                "pixel_array": resized,
                "normalized_tensor": tensor,
                "quality_metrics": self._compute_quality_metrics(resized),
            }

        # Case 3: File path string
        source_str = str(file_path_or_buffer)
        if not os.path.exists(source_str):
            return {
                "source": source_str,
                "patient_id": "UNRESOLVED",
                "modality": "DX",
                "dimensions": self.target_resolution,
                "window_center": window_center or 40,
                "window_width": window_width or 400,
                "processed": False,
                "exists_on_disk": False,
                "pixel_array": None,
                "normalized_tensor": None,
                "quality_metrics": {},
            }

        ext = os.path.splitext(source_str)[1].lower()
        patient_id = "UNKNOWN"
        modality = "DX"
        wc, ww = window_center, window_width
        dicom_meta: Dict[str, Any] = {}

        if ext == ".dcm":
            if pydicom is None:
                raise RuntimeError("pydicom is required to load .dcm DICOM files (install via `pip install pydicom`).")
            ds = pydicom.dcmread(source_str)
            patient_id = str(getattr(ds, "PatientID", "UNKNOWN"))
            modality = str(getattr(ds, "Modality", "DX"))
            slope = float(getattr(ds, "RescaleSlope", 1.0))
            intercept = float(getattr(ds, "RescaleIntercept", 0.0))
            arr = ds.pixel_array.astype(np.float32) * slope + intercept

            if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
                arr = np.max(arr) - arr

            if wc is None and hasattr(ds, "WindowCenter"):
                raw_wc = ds.WindowCenter
                wc = float(raw_wc[0] if hasattr(raw_wc, "__iter__") else raw_wc)
            if ww is None and hasattr(ds, "WindowWidth"):
                raw_ww = ds.WindowWidth
                ww = float(raw_ww[0] if hasattr(raw_ww, "__iter__") else raw_ww)

            dicom_meta = {
                "view_position": str(getattr(ds, "ViewPosition", "")),
                "body_part": str(getattr(ds, "BodyPartExamined", "")),
                "study_date": str(getattr(ds, "StudyDate", "")),
            }
        elif ext == ".npy":
            arr = self._to_grayscale(np.load(source_str))
        elif cv2 is not None:
            loaded = cv2.imread(source_str, cv2.IMREAD_UNCHANGED)
            if loaded is None:
                raise ValueError(f"Failed to decode medical image: {source_str}")
            arr = self._to_grayscale(loaded)
        elif Image is not None:
            with Image.open(source_str) as img:
                arr = np.asarray(img.convert("L"))
        else:
            raise RuntimeError("No image decoding backend available (install opencv-python or pillow).")

        u8 = self.apply_windowing(arr, wc, ww)
        if enhance_contrast:
            u8 = self.apply_clahe(u8)
        resized = self._resize_gray(u8)
        tensor = resized.astype(np.float32) / 255.0

        return {
            "source": source_str,
            "patient_id": patient_id,
            "modality": modality,
            "dimensions": self.target_resolution,
            "original_shape": tuple(arr.shape),
            "window_center": wc if wc is not None else 128,
            "window_width": ww if ww is not None else 256,
            "processed": True,
            "exists_on_disk": True,
            "dicom_metadata": dicom_meta,
            "pixel_array": resized,
            "normalized_tensor": tensor,
            "quality_metrics": self._compute_quality_metrics(resized),
        }

    @staticmethod
    def _compute_quality_metrics(gray_u8: np.ndarray) -> Dict[str, float]:
        """Computes basic radiographic exposure and contrast quality indicators."""
        mean_val = float(np.mean(gray_u8))
        std_val = float(np.std(gray_u8))
        p5, p95 = np.percentile(gray_u8, [5, 95])
        snr = mean_val / (std_val + 1e-5)
        return {
            "mean_intensity": round(mean_val, 2),
            "std_intensity": round(std_val, 2),
            "dynamic_range_p5_p95": round(float(p95 - p5), 2),
            "snr_estimate": round(snr, 2),
        }
