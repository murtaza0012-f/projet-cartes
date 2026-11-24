# -*- coding: utf-8 -*-
"""
Module SEGMENTATION  (responsable : Murtaza)

Entrée  : image BGR prétraitée (carte + fond)
Sortie  : (carte redressée BGR de taille config.TAILLE_CARTE, quadrilatère ou None)

Méthode de base : contours (Canny, séance 5) -> plus grand contour à 4 côtés
-> transformation perspective. Si rien n'est trouvé, on renvoie l'image entière
redimensionnée (le reste du pipeline fonctionne quand même).

Pistes d'amélioration :
  - seuillage d'Otsu / adaptatif + fermeture morphologique (séances 4-5)
    quand le fond est clair et la carte claire (Canny échoue)
  - segmentation HSV si le fond a une couleur nettement différente
  - remettre la carte à l'endroit (rotation 180°) : tester les deux sens et
    garder celui où EAST trouve le plus de texte / où un visage est trouvé
"""
import cv2 as cv
import numpy as np

import config


def ordonner_points(pts: np.ndarray) -> np.ndarray:
    """Ordonne 4 points : haut-gauche, haut-droit, bas-droit, bas-gauche."""
    pts = pts.reshape(4, 2).astype("float32")
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype="float32")


def redresser(img: np.ndarray, quad: np.ndarray, taille=config.TAILLE_CARTE) -> np.ndarray:
    """Transformation perspective du quadrilatère vers un rectangle taille=(w,h).
    Si la carte est « debout » (plus haute que large) on la couche."""
    rect = ordonner_points(quad)
    (hg, hd, bd, bg) = rect
    largeur = max(np.linalg.norm(hd - hg), np.linalg.norm(bd - bg))
    hauteur = max(np.linalg.norm(bg - hg), np.linalg.norm(bd - hd))
    if hauteur > largeur:                      # carte en portrait -> on tourne les coins
        rect = np.roll(rect, -1, axis=0)
    w, h = taille
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype="float32")
    M = cv.getPerspectiveTransform(rect, dst)
    return cv.warpPerspective(img, M, (w, h))


def trouver_quadrilatere(img: np.ndarray, debug: dict | None = None) -> np.ndarray | None:
    gris = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    gris = cv.GaussianBlur(gris, (5, 5), 0)
    bords = cv.Canny(gris, 50, 150)
    bords = cv.dilate(bords, cv.getStructuringElement(cv.MORPH_RECT, (5, 5)))
    if debug is not None:
        debug["segmentation_bords"] = bords
    contours, _ = cv.findContours(bords, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    aire_image = img.shape[0] * img.shape[1]
    for c in sorted(contours, key=cv.contourArea, reverse=True)[:5]:
        if cv.contourArea(c) < config.AIRE_MIN_CARTE * aire_image:
            break
        approx = cv.approxPolyDP(c, 0.02 * cv.arcLength(c, True), True)
        if len(approx) == 4 and cv.isContourConvex(approx):
            return approx.reshape(4, 2)
        # repli : rectangle de surface minimale autour du contour
        rect = cv.boxPoints(cv.minAreaRect(c))
        if cv.contourArea(c) > 0.85 * cv.contourArea(rect):
            return rect.astype(int)
    return None


def segmenter(img: np.ndarray, debug: dict | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """Point d'entrée du module."""
    quad = trouver_quadrilatere(img, debug)
    if quad is None:
        return cv.resize(img, config.TAILLE_CARTE), None
    return redresser(img, quad), quad
