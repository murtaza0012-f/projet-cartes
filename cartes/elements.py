# -*- coding: utf-8 -*-
"""
Module EXTRACTION DES ÉLÉMENTS GRAPHIQUES  (responsable : Chanez)

Entrée  : carte redressée BGR
Sortie  : Elements (visages, codes-barres, QR codes, couleur)

  - Visage / photo d'identité : cascade de Haar (séance 8). Carte d'identité
    et carte étudiant ont une photo, la carte de fidélité presque jamais :
    c'est probablement LE critère le plus discriminant.
  - Code-barres : gradient de Sobel (séance 5) -> zones à fort gradient
    horizontal et faible gradient vertical -> fermeture morphologique (séance 4).
  - QR code : cv.QRCodeDetector (intégré à OpenCV).
  - Couleur : histogramme de teinte HSV (séance 3).
"""
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

import config
from cartes.types import Elements


@lru_cache(maxsize=1)
def _cascade_visage():
    """Cherche le XML dans models/ (copié depuis les ressources de la séance 8),
    puis dans le dossier fourni par opencv-python."""
    nom = "haarcascade_frontalface_default.xml"
    if not hasattr(cv, "CascadeClassifier"):
        # OpenCV 5 a sorti les cascades de Haar du paquet de base
        print(f"[elements] cv.CascadeClassifier absent (OpenCV {cv.__version__}) : "
              f"installer opencv-python<5. Détection de visage désactivée.")
        return None    
    candidats = [config.RACINE / "models" / nom]
    if hasattr(cv, "data"):
        candidats.append(Path(cv.data.haarcascades) / nom)
    for chemin in candidats:
        if chemin.is_file():
            return cv.CascadeClassifier(str(chemin))
    print(f"[elements] {nom} introuvable : détection de visage désactivée "
          f"(copier le fichier de la séance 8 dans models/)")
    return None


def detecter_visages(carte: np.ndarray) -> list[tuple]:
    cascade = _cascade_visage()
    if cascade is None or cascade.empty():
        return []
    gris = cv.equalizeHist(cv.cvtColor(carte, cv.COLOR_BGR2GRAY))
    h = carte.shape[0]
    faces = cascade.detectMultiScale(gris, scaleFactor=1.1, minNeighbors=5,
                                               minSize=(h // 8, h // 8))
    return [tuple(int(v) for v in f) for f in faces]


def detecter_codes_barres(carte: np.ndarray, debug: dict | None = None) -> list[tuple]:
    gris = cv.cvtColor(carte, cv.COLOR_BGR2GRAY)
    gx = cv.Sobel(gris, cv.CV_32F, 1, 0, ksize=-1)
    gy = cv.Sobel(gris, cv.CV_32F, 0, 1, ksize=-1)
    grad = cv.convertScaleAbs(cv.subtract(np.abs(gx), np.abs(gy)))
    grad = cv.blur(grad, (9, 9))
    _, binaire = cv.threshold(grad, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
    binaire = cv.morphologyEx(binaire, cv.MORPH_CLOSE,
                              cv.getStructuringElement(cv.MORPH_RECT, (21, 7)))
    binaire = cv.dilate(cv.erode(binaire, None, iterations=4), None, iterations=4)
    if debug is not None:
        debug["codes_barres_masque"] = binaire
    contours, _ = cv.findContours(binaire, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    aire = carte.shape[0] * carte.shape[1]
    res = []
    for c in contours:
        x, y, w, h = cv.boundingRect(c)
        # un code-barres est plus large que haut et occupe 2 à 30 % de la carte
        if w > 1.5 * h and 0.02 * aire < w * h < 0.30 * aire:
            res.append((x, y, w, h))
    return res


def detecter_qr(carte: np.ndarray) -> tuple[list[tuple], list[str]]:
    ok, contenus, points, _ = cv.QRCodeDetector().detectAndDecodeMulti(carte)
    if not ok or points is None:
        return [], []
    boites = [tuple(int(v) for v in cv.boundingRect(p.astype(np.float32))) for p in points]
    return boites, [c for c in contenus]


def analyser_couleur(carte: np.ndarray) -> tuple[tuple[int, int, int], np.ndarray]:
    hsv = cv.cvtColor(carte, cv.COLOR_BGR2HSV)
    # on ignore les pixels peu saturés (blanc/gris/noir du texte et du fond)
    masque = cv.inRange(hsv, (0, 60, 40), (180, 255, 255))
    histo = cv.calcHist([hsv], [0], masque, [18], [0, 180]).ravel()
    histo = histo / histo.sum() if histo.sum() > 0 else histo
    h_dom = int(np.argmax(histo) * 10 + 5)
    moy = cv.mean(hsv, mask=masque if masque.any() else None)
    return (h_dom, int(moy[1]), int(moy[2])), histo


def extraire_elements(carte: np.ndarray, debug: dict | None = None) -> Elements:
    """Point d'entrée du module."""
    el = Elements()
    el.visages = detecter_visages(carte)
    el.codes_barres = detecter_codes_barres(carte, debug)
    el.qr_codes, el.qr_contenu = detecter_qr(carte)
    el.couleur_dominante_hsv, el.histo_teinte = analyser_couleur(carte)
    return el
