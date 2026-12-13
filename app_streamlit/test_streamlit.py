"""Prueba headless con streamlit.testing (usa el modelo real si app/best_mobilenetv2.pt existe)."""
from pathlib import Path
from streamlit.testing.v1 import AppTest

here = Path(__file__).resolve().parent
at = AppTest.from_file(str(here / "streamlit_app.py"), default_timeout=120).run()
assert not at.exception, at.exception
assert any("Sube una radiograf" in i.value for i in at.info), "estado inicial inesperado"
at.selectbox[0].select("TP_person99_bacteria_473.jpeg").run()
assert not at.exception, at.exception
sub = [s.value for s in at.subheader]
print("Subheader:", sub)
assert sub and sub[0].startswith("Resultado: PNEUMONIA"), sub
at.selectbox[0].select("TN_IM-0103-0001.jpeg").run()
assert [s.value for s in at.subheader][0].startswith("Resultado: NORMAL")
at.radio[0].set_value(at.radio[0].options[0]).run()   # preset 0.50
assert abs(at.slider[0].value - 0.50) < 1e-9, at.slider[0].value
print("OK: streamlit test superado")
