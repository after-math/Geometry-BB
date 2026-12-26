from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["D00", "D01", "D02", "D03", "D04"]
MECH = ["G-D00", "D02", "D03"]
METHODS = ["M00", "M01", "M02", "M03", "M04", "M05", "M06"]
NAMES = dict(
    zip(
        METHODS,
        [
            "Geometry-BB",
            "Native BB",
            "Budget-Adapted BB",
            "ALMA",
            "FMN",
            "SuperDeepFool",
            "Targeted FAB",
        ],
    )
)
MODEL_NAMES = {
    "D00": "MNIST",
    "D01": "CIFAR-10 Standard",
    "D02": "CIFAR-10 Robust",
    "D03": "ImageNet Standard",
    "D04": "ImageNet Robust",
    "G-D00": "CIFAR-100",
}
LIMIT_FILE = ROOT / "data/frozen_distortion_limits.json"
LIMITS = {k: v["E_m"] for k, v in json.loads(LIMIT_FILE.read_text())["models"].items()}
