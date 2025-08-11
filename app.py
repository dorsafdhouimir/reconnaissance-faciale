import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tempfile
import os

st.set_page_config(page_title="Face Detection App", layout="centered")

st.title("Détection de Visages")

st.markdown("""
**Instructions :**

1. Téléchargez une image contenant des visages.
2. Ajustez les paramètres de détection pour améliorer les résultats :
   - `scaleFactor` : précision du redimensionnement d'image (valeur entre 1.05 et 2.0).
   - `minNeighbors` : nombre minimum de voisins pour valider une détection.
3. Choisissez la couleur des rectangles entourant les visages détectés.
4. Cliquez sur le bouton **Détecter** pour lancer la détection.
5. Visualisez l'image annotée.
6. Cliquez sur **Sauvegarder l'image** pour télécharger le résultat.
""")


uploaded_file = st.file_uploader("Choisissez une image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    
    image = Image.open(uploaded_file).convert("RGB")
    image_np = np.array(image)
    image_cv = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

    
    scaleFactor = st.slider("Ajuster scaleFactor", 1.05, 2.0, 1.1, 0.01,
                            help="Plus la valeur est petite, plus la détection est précise mais lente")
    minNeighbors = st.slider("Ajuster minNeighbors", 1, 10, 5,
                            help="Plus la valeur est élevée, plus la détection est stricte")
    rect_color = st.color_picker("Choisissez la couleur des rectangles", "#00FF00")

    
    rect_color_bgr = tuple(int(rect_color.lstrip('#')[i:i+2], 16) for i in (4, 2, 0))

    
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    if st.button("Détecter les visages"):
        gray = cv2.cvtColor(image_cv, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=scaleFactor, minNeighbors=minNeighbors)

        st.write(f"Nombre de visages détectés : {len(faces)}")

        
        for (x, y, w, h) in faces:
            cv2.rectangle(image_cv, (x, y), (x + w, y + h), rect_color_bgr, 3)

        
        image_rgb = cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB)
        st.image(image_rgb, caption="Image annotée", use_column_width=True)

        
        with tempfile.NamedTemporaryFile(delete=False, suffix='.png') as tmp_file:
            cv2.imwrite(tmp_file.name, image_cv)
            tmp_file_path = tmp_file.name

        
        with open(tmp_file_path, "rb") as file:
            btn = st.download_button(
                label="📥 Sauvegarder l'image annotée",
                data=file,
                file_name="image_detected_faces.png",
                mime="image/png"
            )

        
        if btn:
            os.remove(tmp_file_path)

else:
    st.info("Veuillez télécharger une image .")

