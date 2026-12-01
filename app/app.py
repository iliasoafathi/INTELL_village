import streamlit as st
import tensorflow as tf
import numpy as np
import json

from pathlib import Path
from PIL import Image


# ==========================================
# 1. CONFIGURATION DE LA PAGE
# ==========================================

st.set_page_config(
    page_title="INTELL Village",
    page_icon="🌿",
    layout="wide"
)


# ==========================================
# 2. CHEMINS DES FICHIERS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "cnn_personnalise.keras"
CLASS_NAMES_PATH = BASE_DIR / "models" / "class_names.json"


# ==========================================
# 3. CHARGEMENT DU MODÈLE CNN
# ==========================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


cnn_model = load_model()


# ==========================================
# 4. CHARGEMENT DES CLASSES
# ==========================================

with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
    class_names = json.load(file)


# ==========================================
# 5. TRADUCTION DES CLASSES EN FRANÇAIS
# ==========================================

class_translations = {

    "Grape___Black_rot":
        "Raisin - Pourriture noire",

    "Grape___Esca_(Black_Measles)":
        "Raisin - Esca (rougeot parasitaire)",

    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)":
        "Raisin - Brûlure des feuilles",

    "Grape___healthy":
        "Raisin - Feuille saine",

    "Potato___Early_blight":
        "Pomme de terre - Alternariose précoce",

    "Potato___Late_blight":
        "Pomme de terre - Mildiou",

    "Potato___healthy":
        "Pomme de terre - Feuille saine",

    "Tomato___Bacterial_spot":
        "Tomate - Tache bactérienne",

    "Tomato___Early_blight":
        "Tomate - Alternariose précoce",

    "Tomato___Late_blight":
        "Tomate - Mildiou",

    "Tomato___Leaf_Mold":
        "Tomate - Moisissure des feuilles",

    "Tomato___Septoria_leaf_spot":
        "Tomate - Septoriose",

    "Tomato___Spider_mites Two-spotted_spider_mite":
        "Tomate - Acariens (araignées rouges)",

    "Tomato___Target_Spot":
        "Tomate - Tache cible",

    "Tomato___Tomato_Yellow_Leaf_Curl_Virus":
        "Tomate - Virus de l'enroulement jaune des feuilles",

    "Tomato___Tomato_mosaic_virus":
        "Tomate - Virus de la mosaïque",

    "Tomato___healthy":
        "Tomate - Feuille saine"
}


# ==========================================
# 6. PRÉTRAITEMENT DE L'IMAGE
# ==========================================

def preprocess_image(image):

    # Conversion en RGB
    image = image.convert("RGB")

    # Redimensionnement en 224 x 224
    image = image.resize((224, 224))

    # Conversion en tableau NumPy
    image_array = np.array(image)

    # Normalisation des pixels entre 0 et 1
    image_array = image_array.astype("float32") / 255.0

    # Ajout de la dimension du batch
    image_array = np.expand_dims(image_array, axis=0)

    return image_array


# ==========================================
# 7. INTERFACE UTILISATEUR
# ==========================================

st.title("🌿 INTELL Village")

st.subheader(
    "Détection intelligente des maladies des feuilles"
)

st.write("""
Bienvenue dans INTELL Village !

Cette application utilise le Deep Learning pour détecter
les maladies des feuilles de tomate, de pomme de terre et de raisin.
""")

st.info(
    "Importez une image nette montrant de préférence une seule feuille."
)


# ==========================================
# 8. IMPORTATION DE L'IMAGE
# ==========================================

uploaded_file = st.file_uploader(
    "Importer une image de feuille",
    type=["jpg", "jpeg", "png", "webp"]
)


# ==========================================
# 9. AFFICHAGE ET PRÉDICTION
# ==========================================

if uploaded_file is not None:

    try:

        # Chargement de l'image
        image = Image.open(uploaded_file)

        # Prétraitement de l'image
        processed_image = preprocess_image(image)

        # Bouton d'analyse
        analyze_button = st.button(
            "🔍 Analyser la feuille",
            type="primary"
        )

        # Création des deux colonnes
        col_image, col_result = st.columns(
            [1, 1.2],
            gap="large"
        )
        # ======================================
        # COLONNE GAUCHE : IMAGE
        # ======================================

        with col_image:

            st.subheader("📷 Image analysée")

            st.image(
                image,
                caption="Image importée",
                width="stretch"
            )
        # ======================================
        # COLONNE DROITE : RÉSULTATS
        # ======================================

        with col_result:

            st.subheader("🔍 Résultat de l'analyse")

            if analyze_button:

                with st.spinner("Analyse en cours..."):

                    # Prédiction du modèle
                    predictions = cnn_model.predict(
                        processed_image,
                        verbose=0
                    )

                    # Classe ayant la probabilité la plus élevée
                    predicted_index = np.argmax(predictions[0])

                    # Nom original de la classe
                    predicted_class = class_names[predicted_index]

                    # Traduction en français
                    predicted_class_fr = class_translations.get(
                        predicted_class,
                        predicted_class
                    )

                    # Niveau de confiance
                    confidence = (
                        float(predictions[0][predicted_index]) * 100
                    )

                    # Détermination du statut sanitaire
                    if confidence < 70:

                        status = "incertain"

                    elif "healthy" in predicted_class:

                        status = "healthy"

                    else:

                        status = "disease"
                # ==================================
                # AFFICHAGE DU STATUT
                # ==================================

                if status == "healthy":

                    st.success("🌿 Feuille saine")

                elif status == "disease":

                    st.error("⚠️ Maladie détectée")

                else:

                    st.warning(
                        "Résultat incertain. Veuillez importer une image "
                        "plus nette montrant une seule feuille."
                    )
                # ==================================
                # CLASSE DÉTECTÉE
                # ==================================

                st.markdown("**Classe détectée :**")

                st.write(predicted_class_fr)
                # ==================================
                # NIVEAU DE CONFIANCE
                # ==================================

                st.metric(
                    "Niveau de confiance",
                    f"{confidence:.2f}%"
                )
                # ==================================
                # TOP 3 DES PRÉDICTIONS
                # ==================================

                st.markdown("---")

                st.subheader("📊 Top 3 des prédictions")

                top_indices = np.argsort(
                    predictions[0]
                )[-3:][::-1]

                for rank, index in enumerate(top_indices, start=1):

                    # Traduction de la classe
                    class_name = class_translations.get(
                        class_names[index],
                        class_names[index]
                    )

                    # Probabilité
                    probability = float(predictions[0][index])

                    probability_percent = probability * 100
                    # Affichage du nom
                    st.write(
                        f"**{rank}. {class_name}**"
                    )
                    # Barre de progression
                    st.progress(probability)
                    # Pourcentage
                    st.caption(
                        f"Probabilité : {probability_percent:.2f}%"
                    )
            else:

                st.info(
                    "Cliquez sur **Analyser la feuille** "
                    "pour afficher les résultats ici."
                )
    except Exception as e:
        st.error(
            f"Une erreur est survenue lors du traitement de l'image : {e}"
        )
