# App web (versión Streamlit)

**Demo en vivo:** https://pneumonia-xray-gradcam-h9x2fvux5sth6uckau5uft.streamlit.app/

Misma app que `app/` (MobileNetV2 + Grad-CAM + umbral ajustable) desplegada en
**Streamlit Community Cloud** directamente desde GitHub. Reutiliza `app/gradcam.py` y `app/best_mobilenetv2.pt`.

> Herramienta de uso estrictamente académico (curso CC0D1 - UNI); no constituye diagnóstico médico.

## Probar localmente
```bash
pip install -r app_streamlit/requirements.txt
python app_streamlit/test_streamlit.py        # prueba headless con el modelo real
streamlit run app_streamlit/streamlit_app.py
```

## Despliegue (Streamlit Community Cloud)
- Repositorio: `Edy-Serrano/pneumonia-xray-gradcam` (rama `main`)
- Archivo principal: `app_streamlit/streamlit_app.py`
- URL pública: https://pneumonia-xray-gradcam-h9x2fvux5sth6uckau5uft.streamlit.app/
