# -*- coding: utf-8 -*-
"""
config.py : tous les chemins et paramètres réglables au même endroit.

Chaque membre peut surcharger les valeurs SANS modifier ce fichier :
créer un fichier config_local.py (ignoré par git) contenant par exemple
    TESSERACT_CMD = r"C:/Users/moi/AppData/Local/Programs/Tesseract-OCR/tesseract.exe"
"""
import os
from pathlib import Path

RACINE = Path(__file__).resolve().parent

# --- Chemins
DOSSIER_SRC = RACINE / "data" / "src"
DOSSIER_DST = RACINE / "data" / "dst"
MODELE_EAST = RACINE / "models" / "frozen_east_text_detection.pb"
# None = tesseract est dans le PATH ; sinon chemin complet vers tesseract.exe
TESSERACT_CMD = os.environ.get("TESSERACT_CMD")
TESSERACT_LANG = "fra"            # nécessite fra.traineddata ; sinon "eng"

# --- Prétraitement
LARGEUR_MAX = 1200                # on réduit les grandes photos (vitesse)
CLAHE_CLIP = 2.0
CLAHE_GRILLE = (8, 8)

# --- Filtrage : "auto", "aucun", "gaussien", "median", "bilateral"
FILTRE = "auto"

# --- Segmentation
TAILLE_CARTE = (856, 540)         # format ID-1 (85,6 x 54 mm) -> ratio 1,585
AIRE_MIN_CARTE = 0.15             # la carte doit couvrir au moins 15 % de l'image

# --- EAST
EAST_TAILLE = (640, 416)          # multiples de 32, ratio proche de celui de la carte
EAST_CONFIANCE = 0.5
EAST_NMS = 0.3
MARGE_BOITE = 4                   # pixels ajoutés autour de chaque boîte avant OCR

# --- Classification
SEUIL_INCONNU = 0.45              # proba max en dessous -> "inconnu"

# --- Vidéo
VIDEO_ANALYSE_TOUTES_N_IMAGES = 15

try:                               # surcharges personnelles (non versionnées)
    from config_local import *     # noqa: F401,F403
except ImportError:
    pass
