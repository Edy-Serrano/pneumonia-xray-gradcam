# App web (versión Streamlit)

Misma app que `app/` (MobileNetV2 + Grad-CAM + umbral ajustable) para desplegar gratis en
**Streamlit Community Cloud** directamente desde GitHub. Reutiliza `app/gradcam.py` y `app/best_mobilenetv2.pt`.

> Herramienta de uso estrictamente académico (curso CC0D1 - UNI); no constituye diagnóstico médico.

## Probar localmente
```bash
pip install -r app_streamlit/requirements.txt
python app_streamlit/test_streamlit.py        # prueba headless con el modelo real
streamlit run app_streamlit/streamlit_app.py
```

## Desplegar
1. Entra a https://share.streamlit.io con tu cuenta de GitHub.
2. "Create app" -> repo `Edy-Serrano/pneumonia-xray-gradcam`, rama `main`,
   archivo principal `app_streamlit/streamlit_app.py`.
3. Deploy. Si falla la instalación de `torch`, revisa los logs: es el punto más probable de problemas
   (límite de memoria/disco del plan gratuito). Pega la URL pública en el README principal y en el informe.

Verificado solo en el entorno de desarrollo (Python 3.13); no se ha probado aún en Streamlit Community Cloud.
