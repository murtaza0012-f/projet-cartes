# -*- coding: utf-8 -*-
"""
visualisation.py : SEUL module autorisé à dessiner (responsable : Maëva).

dessiner_carte()   -> carte redressée annotée (texte, visage, codes)
dessiner_resultat() -> image d'origine avec le contour de la carte et la classe
                       (utilisé aussi par la vidéo)
"""
import cv2 as cv
import numpy as np

from cartes.types import Analyse

VERT, BLEU, ROUGE, JAUNE = (0, 200, 0), (255, 120, 0), (0, 0, 255), (0, 220, 220)


def _rect(img, b, couleur, ep=2):
    x, y, w, h = b
    cv.rectangle(img, (x, y), (x + w, y + h), couleur, ep)


def dessiner_carte(a: Analyse) -> np.ndarray:
    img = a.carte.copy()
    for z in a.zones_texte:
        _rect(img, z.boite, VERT, 1)
        if z.texte:
            cv.putText(img, z.texte[:40], (z.boite[0], max(10, z.boite[1] - 3)),
                       cv.FONT_HERSHEY_SIMPLEX, 0.4, VERT, 1, cv.LINE_AA)
    for b in a.elements.visages:
        _rect(img, b, BLEU, 2)
    for b in a.elements.codes_barres:
        _rect(img, b, JAUNE, 2)
    for b in a.elements.qr_codes:
        _rect(img, b, ROUGE, 2)
    return img


def bandeau(img: np.ndarray, a: Analyse) -> np.ndarray:
    r = a.resultat
    p = r.probabilites.get(r.classe, 0.0)
    texte = f"{r.classe.upper()} ({r.famille})  p={p:.2f}   {a.temps.get('total', 0) * 1000:.0f} ms"
    cv.rectangle(img, (0, 0), (img.shape[1], 30), (0, 0, 0), -1)
    cv.putText(img, texte, (8, 21), cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv.LINE_AA)
    return img


def dessiner_resultat(img: np.ndarray, a: Analyse) -> np.ndarray:
    """Dessine sur une COPIE de img (qui doit avoir la taille de a.image_pretraitee)."""
    out = img.copy()
    if a.quadrilatere is not None:
        cv.polylines(out, [a.quadrilatere.astype(np.int32).reshape(-1, 1, 2)], True, VERT, 3)
    return bandeau(out, a)
