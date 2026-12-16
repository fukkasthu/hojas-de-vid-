from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from tensorflow import keras

# ---------- Configuración (debe coincidir con el entrenamiento) ----------
RUTA_MODELO = Path(__file__).parent / "modelo_vid_final.keras"
CLASES = ["Podredumbre negra", "Esca", "Tizón foliar", "Sana"]  # mismo orden que en el entrenamiento
TAM = 128        # tamaño de entrada de la CNN: 128x128 píxeles
UMBRAL = 0.70    # bajo este valor se muestra una advertencia

st.set_page_config(page_title="Clasificador de hojas de vid", page_icon="🍇")


@st.cache_resource
def cargar_modelo():
    """Carga el modelo propio una sola vez y lo reutiliza entre ejecuciones."""
    return keras.models.load_model(RUTA_MODELO, compile=False)


def predecir(img):
    """Deja la imagen igual que en el entrenamiento (RGB, 128x128, valores 0-255) y predice."""
    img = ImageOps.fit(img, (TAM, TAM))                  # recorte central cuadrado + reducción
    x = np.asarray(img, dtype="float32")[None, ...]      # forma (1, 128, 128, 3)
    # No se divide por 255: el modelo ya incluye la capa Rescaling
    return modelo.predict(x, verbose=0)[0]


modelo = cargar_modelo()

st.title("Clasificador de enfermedades en hojas de vid")
st.write("CNN entrenada desde cero con imágenes de PlantVillage. "
         "Clases: Podredumbre negra, Esca, Tizón foliar y Sana.")

origen = st.radio("Origen de la imagen", ["Subir archivo", "Usar la cámara"], horizontal=True)
if origen == "Subir archivo":
    archivo = st.file_uploader("Foto de una hoja de vid", type=["jpg", "jpeg", "png", "webp"])
else:
    archivo = st.camera_input("Toma una foto de la hoja")

if archivo is not None:
    try:
        img = ImageOps.exif_transpose(Image.open(archivo)).convert("RGB")  # corrige rotación de celular
    except Exception:
        st.error("No se pudo leer el archivo como imagen.")
    else:
        probs = predecir(img)
        idx = int(np.argmax(probs))

        vista = img.copy()
        vista.thumbnail((600, 600))
        st.image(vista, caption="Imagen ingresada")

        st.subheader(f"Predicción: {CLASES[idx]}")
        st.metric("Confianza", f"{probs[idx]:.1%}")
        if probs[idx] < UMBRAL:
            st.warning("Confianza baja: el modelo solo conoce estas 4 clases y siempre elige una.")

        st.write("Probabilidad por clase")
        for nombre, p in sorted(zip(CLASES, probs), key=lambda t: -t[1]):
            st.progress(float(p), text=f"{nombre}: {p:.1%}")
