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


def verifier_ratio_carte(quad: np.ndarray) -> bool:
    """Vérifie si le ratio largeur/hauteur est réaliste pour une carte """
    rect = ordonner_points(quad)
    (hg, hd, bd, bg)  = rect

    # Calculer la largeur et la hauter reelles (en pixels)
    largeur = max(np.linalg.norm(hd - hg), np.linalg.norm(bd - bg))
    hauteur = max(np.linalg.norm(bg - hg), np.linalg.norm(bd - hd))

    #Sécurité : éviter la division par zéro
    if largeur == 0 or hauteur == 0:
        return False

    # Calculer le ratio max/min pour étre indépendant de l'orientation (portrait/paysage)
    ratio = max(largeur, hauteur) / min(largeur, hauteur)

    #Vérifier avec les seuils définis dans le config.py
    return config.RATIO_CARTE_MIN <= ratio <= config.RATIO_CARTE_MAX

def trouver_quad_par_otsu(img: np.ndarray, aire_image: float, debug: dict | None=None) -> np.ndarray | None:
    """Méthode de secours : Otsu + morphologie quand Canny échoue (fond clair/carte claire)."""
    gris = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

    # 1. Binarisaation avec Otsu
    _, binaire = cv.threshold(gris, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)

    # 2. Fermeture morphologique pour boucher les trous et lisser les bords
    noyau = cv.getStructuringElement(cv.MORPH_RECT, (7, 7))
    binaire = cv.morphologyEx(binaire, cv.MORPH_CLOSE, noyau, iterations=2)

    if debug is not None:
        debug["segmentation_otsu"] = binaire

    # 3. Recherche de contours sur l'image binaire
    contours, _ = cv.findContours(binaire, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    for c in sorted(contours, key=cv.contourArea, reverse=True)[:5]:
        if cv.contourArea(c) < config.AIRE_MIN_CARTE * aire_image:
            break

        approx = cv.approxPolyDP(c, config.APPROX_EPSILON * cv.arcLength(c, True), True)
        if len(approx) == 4 and cv.isContourConvex(approx):
            quad = approx.reshape(4, 2)
            if verifier_ratio_carte(quad):
                return quad

        rect = cv.boxPoints(cv.minAreaRect(c))
        if cv.contourArea(c) > config.COUVERTURE_MIN_RECT * cv.contourArea(rect):
            if verifier_ratio_carte(rect):
                return rect.astype(int)
    return None
        




def trouver_quadrilatere(img: np.ndarray, debug: dict | None = None) -> np.ndarray | None:
    """Cherche un quadrilatère avec Cqnny, puis avec Otsu en secours."""
    aire_image = img.shape[0] * img.shape[1]
    
    # 1ère tentative : CANNY (bords)
    gris = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    gris = cv.GaussianBlur(gris, config.CANNY_FLOU, 0)
    bords = cv.Canny(gris, config.CANNY_SEUILS[0], config.CANNY_SEUILS[1])
    bords = cv.dilate(bords, cv.getStructuringElement(cv.MORPH_RECT, config.DILATE_TAILLE))
    if debug is not None:
        debug["segmentation_bords"] = bords
    contours, _ = cv.findContours(bords, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    for c in sorted(contours, key=cv.contourArea, reverse=True)[:5]:
        if cv.contourArea(c) < config.AIRE_MIN_CARTE * aire_image:
            break
        # --- Test 1 : approxPolyDP (4 côtés et convexe)
        approx = cv.approxPolyDP(c, config.APPROX_EPSILON * cv.arcLength(c, True), True)
        if len(approx) == 4 and cv.isContourConvex(approx):
            quad = approx.reshape(4, 2)
            if verifier_ratio_carte(quad):
                return quad #Ratio valide -> on renvoi directement

        # --- Test 2 (repli) : minAreaRect
        rect = cv.boxPoints(cv.minAreaRect(c))
        if cv.contourArea(c) > config.COUVERTURE_MIN_RECT * cv.contourArea(rect):
            if verifier_ratio_carte(rect):
                return rect.astype(int) # Ratio valide -> on renvoi directement

    # 2ème tentative : OTSU (si Canny a échoué)
    return trouver_quad_par_otsu(img, aire_image, debug)


def segmenter(img: np.ndarray, debug: dict | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """Point d'entrée du module."""
    quad = trouver_quadrilatere(img, debug)
    if quad is None:
        # --- FALLBACK : Redimentionnemnt avec conservation du ration + Paddining
        h_img, w_img = img.shape[:2]
        w_cible, h_cible = config.TAILLE_CARTE # TAILLE_CARTE = (w h)

        # 1. Caluler du facteur d'échelle (on prend le minimum pour que tout rentre)
        echelle = min(w_cible / w_img, h_cible / h_img)
        new_w = int(w_img * echelle)
        new_h = int(h_img * echelle)

        # 2. Redimentionnement de l'image originale
        img_redim = cv.resize(img, (new_w, new_h), interpolation=cv.INTER_AREA)

        # 3. Création d'un fond noir de la taille exacte de la carte
        fond = np.zeros((h_cible, w_cible, 3), dtype=np.uint8)

        # 4. calcul des décalages pour centrer l'image
        dx = (w_cible - new_w) // 2
        dy = (h_cible - new_h) // 2

        # 5. collage de l'image au centre du fond
        fond[dy:dy+new_h, dx:dx+new_w] = img_redim

        if debug is not None: 
            debug["segmentation_fallback"] = fond

        return fond, None
    return redresser(img, quad), quad
