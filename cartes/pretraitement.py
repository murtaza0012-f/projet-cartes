# -*- coding: utf-8 -*-
"""
Module PRÉTRAITEMENT + FILTRAGE  (responsable : Maëva)

Entrée  : image BGR quelconque (photo de la carte, avec du fond)
Sortie  : image BGR, même contenu, taille bornée, contraste amélioré, bruit réduit

Ce qu'il reste à faire / à justifier dans le rapport (séances 3 et 4) :
  - comparer gaussien / médian / bilatéral sur nos photos (mesurer l'effet
    sur le nombre de mots bien lus, pas seulement « à l'œil »)
  - comparer égalisation globale vs CLAHE
  - documenter le choix final avec des images avant/après
"""
import cv2 as cv
import numpy as np

import config


def redimensionner(img: np.ndarray, largeur_max: int = config.LARGEUR_MAX) -> np.ndarray:
    """Réduit l'image si elle est trop large (ne l'agrandit jamais)."""
    h, w = img.shape[:2]
    if w <= largeur_max:
        return img
    ratio = largeur_max / w
    return cv.resize(img, (largeur_max, int(h * ratio)), interpolation=cv.INTER_AREA)


def ameliorer_contraste(img: np.ndarray) -> np.ndarray:
    """CLAHE appliqué sur la luminance L de l'espace L*a*b* (séance 3).
    On garde la couleur : elle sert plus tard (couleur dominante)."""
    lab = cv.cvtColor(img, cv.COLOR_BGR2LAB)
    l, a, b = cv.split(lab)
    clahe = cv.createCLAHE(clipLimit=config.CLAHE_CLIP, tileGridSize=config.CLAHE_GRILLE)
    return cv.cvtColor(cv.merge((clahe.apply(l), a, b)), cv.COLOR_LAB2BGR)


def estimer_bruit_impulsionnel(img: np.ndarray) -> float:
    """Proportion de pixels très différents de leur médiane 3x3.
    Élevée -> bruit poivre et sel -> filtre médian."""
    gris = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    diff = cv.absdiff(gris, cv.medianBlur(gris, 3))
    return float(np.mean(diff > 60))


def filtrer(img: np.ndarray, methode: str = config.FILTRE) -> tuple[np.ndarray, str]:
    """Réduction du bruit. Retourne (image filtrée, méthode réellement appliquée)."""
    if methode == "auto":
        methode = "median" if estimer_bruit_impulsionnel(img) > 0.01 else "bilateral"
    if methode == "gaussien":
        return cv.GaussianBlur(img, (3, 3), 0), methode
    if methode == "median":
        return cv.medianBlur(img, 3), methode
    if methode == "bilateral":
        # lisse les zones uniformes mais préserve les bords des caractères
        return cv.bilateralFilter(img, 7, 50, 50), methode
    return img, "aucun"


def pretraiter(img: np.ndarray, debug: bool = False) -> tuple[np.ndarray, dict]:
    """Point d'entrée du module. Retourne (image, infos) où infos est un dict
    libre (méthode de filtre choisie, images de debug...)."""
    infos = {}
    img = redimensionner(img)
    img = ameliorer_contraste(img)
    img, infos["filtre"] = filtrer(img)
    if debug:
        infos["debug_pretraitee"] = img
    return img, infos
