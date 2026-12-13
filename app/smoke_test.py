"""
Prueba de humo del núcleo de inferencia (gradcam.py) y de la interfaz (app.py).

IMPORTANTE: usa un checkpoint con pesos ALEATORIOS que imita el formato real de
`save_deployment_checkpoint`. Comprueba que el código corre, que las formas y rangos son
correctos y que los mapas Grad-CAM se calculan; NO valida la calidad del modelo real.

Uso:   python smoke_test.py
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gradcam import (IMAGE_SIZE, PneumoniaMobileNetV2, analyze, decide,  # noqa: E402
                     load_model, looks_like_color_photo)


def make_fake_checkpoint(path: Path) -> None:
    torch.manual_seed(0)
    model = PneumoniaMobileNetV2(pretrained=False, dropout_p=0.3)
    torch.save({
        "architecture": "mobilenet_v2", "backbone": "mobilenet_v2", "seed": 0, "best_epoch": 1,
        "val_auc": 0.5, "default_threshold": 0.50, "optimal_threshold": 0.74, "screening_threshold": 0.94,
        "imagenet_mean": [0.485, 0.456, 0.406], "imagenet_std": [0.229, 0.224, 0.225],
        "image_size": IMAGE_SIZE, "dropout_p": 0.3, "class_names": ["NORMAL", "PNEUMONIA"],
        "gradcam_target_layer": "features.18", "state_dict": model.state_dict(),
    }, path)


def synthetic_xray(size=(512, 400)) -> Image.Image:
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:size[1], 0:size[0]]
    base = 90 + 80 * np.exp(-(((xx - size[0] / 2) / 160) ** 2 + ((yy - size[1] / 2) / 140) ** 2))
    arr = np.clip(base + rng.normal(0, 8, base.shape), 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "fake.pt"
        make_fake_checkpoint(ckpt)

        # 1) carga y metadatos
        model, meta = load_model(ckpt, torch.device("cpu"))
        assert not model.training, "el modelo debe quedar en eval()"
        assert abs(meta["youden_threshold"] - 0.74) < 1e-9 and abs(meta["screening_threshold"] - 0.94) < 1e-9, meta

        # 2) análisis de una imagen en escala de grises y de una en RGB
        for img in (synthetic_xray(), synthetic_xray().convert("RGB")):
            res = analyze(model, img, torch.device("cpu"))
            assert 0.0 <= res["score"] <= 1.0
            for k in ("overlay_pneumonia", "overlay_normal", "base_rgb"):
                assert res[k].shape == (IMAGE_SIZE, IMAGE_SIZE, 3), (k, res[k].shape)
            for k in ("cam_pneumonia", "cam_normal"):
                assert res[k].shape == (IMAGE_SIZE, IMAGE_SIZE), (k, res[k].shape)
                assert np.isfinite(res[k]).all()
            assert not np.allclose(res["overlay_pneumonia"], res["base_rgb"]), "el overlay no aporta nada"

        # 3) decisión por umbral (>= umbral -> PNEUMONIA)
        assert decide(0.74, 0.74) == "PNEUMONIA" and decide(0.7399, 0.74) == "NORMAL"

        # 4) aviso de foto a color
        assert not looks_like_color_photo(synthetic_xray())
        color = Image.fromarray(np.random.default_rng(1).integers(0, 255, (64, 64, 3), dtype=np.uint8))
        assert looks_like_color_photo(color)

        # 5) checkpoint ausente -> error claro
        try:
            load_model(Path(tmp) / "no_existe.pt", torch.device("cpu"))
        except FileNotFoundError as exc:
            assert "best_mobilenetv2.pt" in str(exc) or "no_existe" in str(exc)
        else:
            raise AssertionError("debió lanzar FileNotFoundError")

        # 6) la interfaz Gradio se construye y predice con el checkpoint falso
        os.environ["MODEL_PATH"] = str(ckpt)
        import app  # noqa: PLC0415
        assert app.LOAD_ERROR is None, app.LOAD_ERROR
        orig, overlay, text = app.predict(synthetic_xray(), 0.74)
        assert "Resultado" in text and overlay.shape[:2] == (IMAGE_SIZE, IMAGE_SIZE)
        none_out = app.predict(None, 0.74)
        assert none_out[0] is None and none_out[1] is None
        print("OK: smoke test superado (pesos aleatorios; no valida la calidad del modelo).")


if __name__ == "__main__":
    main()
