
from pathlib import Path
import sys
import __main__

import streamlit as st
from ultralytics import YOLO

from src.cbam import C3k2CBAM
from src.rcnn import FasterRCNN


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_ROOT = PROJECT_ROOT / "models"

MODEL_REGISTRY = {
    "E1 — YOLO26n (усі культури)": {
        "path": "universal/yolo26n.pt",
        "cbam": False,
    },
    "E2 — YOLO26n-CBAM-L6 (усі культури)": {
        "path": "universal/yolo26n_cbam_l6.pt",
        "cbam": True,
    },
    "E3 — YOLO26n-CBAM-L8 (усі культури)": {
        "path": "universal/yolo26n_cbam_l8.pt",
        "cbam": True,
    },
    "E4.1 — YOLO26n (просо)": {
        "path": "millet/yolo26n.pt",
        "cbam": False,
    },
    "E4.2 — YOLO26n (жито)": {
        "path": "rye/yolo26n.pt",
        "cbam": False,
    },
    "E4.3 — YOLO26n (кукурудза)": {
        "path": "corn/yolo26n.pt",
        "cbam": False,
    },
    "E5.1 — YOLO26n-CBAM (просо)": {
        "path": "millet/yolo26n_cbam.pt",
        "cbam": True,
    },
    "E5.2 — YOLO26n-CBAM (жито)": {
        "path": "rye/yolo26n_cbam.pt",
        "cbam": True,
    },
    "E5.3 — YOLO26n-CBAM (кукурудза)": {
        "path": "corn/yolo26n_cbam.pt",
        "cbam": True,
    },
    "R4.1 — R-CNN (кукурудза)": {
            "path": "corn/frozen_inference_graph.pb",
            "cbam": False,
    },
    "R4.2 — R-CNN (просо)": {
            "path": "millet/frozen_inference_graph.pb",
            "cbam": False,
    },
    "R4.3 — R-CNN (жито)": {
            "path": "rye/frozen_inference_graph.pb",
            "cbam": False,
    },
}


def register_custom_classes():
    """
    Реєстрація класу, збереженого в Colab
    як __main__.C3k2CBAM.
    """
    __main__.C3k2CBAM = C3k2CBAM

    main_module = sys.modules.get("__main__")
    if main_module is not None:
        setattr(main_module, "C3k2CBAM", C3k2CBAM)



@st.cache_resource(show_spinner="Завантаження моделі...")
def load_model(model_name):
    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Невідома модель: {model_name}"
        )

    config = MODEL_REGISTRY[model_name]
    model_path = MODELS_ROOT / config["path"]

    if not model_path.exists():
        raise FileNotFoundError(
            f"Не знайдено файл моделі: {model_path}"
        )

    # Завантаження Faster R-CNN
    if model_path.suffix.lower() == ".pb":
        return FasterRCNN(model_path)

    # Завантаження YOLO26n та YOLO26n-CBAM
    if config["cbam"]:
        register_custom_classes()

    model = YOLO(str(model_path))

    if config["cbam"]:
        expected_layer = (
            8 if model_name.startswith("E3") else 6
        )

        actual_layer = model.model.model[expected_layer]

        if not isinstance(actual_layer, C3k2CBAM):
            raise RuntimeError(
                f"CBAM не знайдено в шарі {expected_layer}"
            )

    return model
