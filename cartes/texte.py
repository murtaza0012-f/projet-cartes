# -*- coding: utf-8 -*-
"""
Module EXTRACTION DU TEXTE : EAST + Tesseract  (responsable : Joumana)

Entrée  : carte redressée BGR
Sortie  : list[ZoneTexte] (boîtes dans le repère de la carte + texte lu)

Différences avec east.py / char_recog.py des TP (et pourquoi) :
  1. Le réseau EAST est chargé UNE seule fois (_reseau_east), au lieu d'être
     relu à chaque appel : indispensable pour la vidéo.
  2. east_detect() renvoyait une image annotée ; ici on renvoie les BOÎTES.
     Plus besoin de sauvegarder img_resultat.jpg puis de la relire.
  3. char_recog.py découpait les zones dans im2, sur laquelle les rectangles
     verts étaient déjà dessinés -> le vert polluait l'OCR. On découpe ici
     dans l'image propre.
  4. Taille d'entrée EAST 640x416 au lieu de 320x320 : on respecte le ratio
     de la carte (sinon le texte est écrasé horizontalement).
  5. Les boîtes « mot » d'EAST sont fusionnées en LIGNES, puis chaque ligne
     est lue avec --psm 7 (une ligne) après agrandissement x2 + Otsu.
"""
import re
import unicodedata
from functools import lru_cache

import cv2 as cv
import numpy as np

import config
from cartes.types import ZoneTexte

try:
    import pytesseract
    if config.TESSERACT_CMD:
        pytesseract.pytesseract.tesseract_cmd = config.TESSERACT_CMD
except ImportError:                       # le pipeline tourne quand même, sans OCR
    pytesseract = None

COUCHES_EAST = ["feature_fusion/Conv_7/Sigmoid", "feature_fusion/concat_3"]

@lru_cache(maxsize=1)
def _langue_ocr() -> str:
    """Langue demandée dans config si elle est installée, sinon 'eng'."""
    try:
        dispo = pytesseract.get_languages(config="")
    except Exception:
        return config.TESSERACT_LANG
    if config.TESSERACT_LANG in dispo:
        return config.TESSERACT_LANG
    print(f"[texte] langue '{config.TESSERACT_LANG}' non installée dans Tesseract "
          f"(disponibles : {dispo}) -> utilisation de 'eng'")
    return "eng"
@lru_cache(maxsize=1)
def _reseau_east():
    return cv.dnn.readNet(str(config.MODELE_EAST))


# ---------------------------------------------------------------- détection
def detecter_zones(carte: np.ndarray) -> list[ZoneTexte]:
    """Applique EAST et renvoie les boîtes de MOTS (repère de la carte)."""
    H, W = carte.shape[:2]
    nW, nH = config.EAST_TAILLE
    rW, rH = W / nW, H / nH
    blob = cv.dnn.blobFromImage(carte, 1.0, (nW, nH), (123.68, 116.78, 103.94),
                                swapRB=True, crop=False)
    net = _reseau_east()
    net.setInput(blob)
    scores, geo = net.forward(COUCHES_EAST)

    # Décodage vectorisé (même calcul que la double boucle de east.py)
    sc = scores[0, 0]
    ys, xs = np.where(sc >= config.EAST_CONFIANCE)
    if len(xs) == 0:
        return []
    d0, d1, d2, d3, ang = (geo[0, i, ys, xs] for i in range(5))
    cos, sin = np.cos(ang), np.sin(ang)
    h, w = d0 + d2, d1 + d3
    endX = xs * 4.0 + cos * d1 + sin * d2
    endY = ys * 4.0 - sin * d1 + cos * d2
    boites = [[int((ex - bw) * rW), int((ey - bh) * rH), int(bw * rW), int(bh * rH)]
              for ex, ey, bw, bh in zip(endX, endY, w, h)]
    conf = sc[ys, xs].astype(float).tolist()
    garder = cv.dnn.NMSBoxes(boites, conf, config.EAST_CONFIANCE, config.EAST_NMS)
    return [ZoneTexte(boite=tuple(boites[i]), confiance_detection=conf[i])
            for i in np.array(garder).ravel()]


def fusionner_en_lignes(zones: list[ZoneTexte], ecart_max: float = 1.2) -> list[ZoneTexte]:
    """Regroupe les mots alignés horizontalement (même ligne, proches)."""
    zones = sorted(zones, key=lambda z: (z.boite[1] + z.boite[3] / 2, z.boite[0]))
    lignes: list[list[ZoneTexte]] = []
    for z in zones:
        x, y, w, h = z.boite
        cy = y + h / 2
        for ligne in lignes:
            lx, ly, lw, lh = _englobante([m.boite for m in ligne])
            meme_ligne = abs(cy - (ly + lh / 2)) < 0.5 * max(h, lh)
            proche = x - (lx + lw) < ecart_max * h and x + w > lx - ecart_max * h
            if meme_ligne and proche:
                ligne.append(z)
                break
        else:
            lignes.append([z])
    return [ZoneTexte(boite=_englobante([m.boite for m in l]),
                      confiance_detection=float(np.mean([m.confiance_detection for m in l])))
            for l in lignes]


def _englobante(boites):
    x0 = min(b[0] for b in boites); y0 = min(b[1] for b in boites)
    x1 = max(b[0] + b[2] for b in boites); y1 = max(b[1] + b[3] for b in boites)
    return (x0, y0, x1 - x0, y1 - y0)


# ---------------------------------------------------------------- lecture
def preparer_pour_ocr(carte: np.ndarray, boite, marge=config.MARGE_BOITE) -> np.ndarray:
    """Découpe + agrandissement x2 + niveaux de gris + Otsu + bord blanc."""
    x, y, w, h = boite
    H, W = carte.shape[:2]
    x0, y0 = max(0, x - marge), max(0, y - marge)
    x1, y1 = min(W, x + w + marge), min(H, y + h + marge)
    zone = carte[y0:y1, x0:x1]
    if zone.size == 0:
        return zone
    gris = cv.cvtColor(zone, cv.COLOR_BGR2GRAY)
    gris = cv.resize(gris, None, fx=2, fy=2, interpolation=cv.INTER_CUBIC)
    _, binaire = cv.threshold(gris, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
    if np.mean(binaire) < 127:            # texte clair sur fond foncé -> on inverse
        binaire = 255 - binaire
    return cv.copyMakeBorder(binaire, 10, 10, 10, 10, cv.BORDER_CONSTANT, value=255)


def lire(zone_bin: np.ndarray) -> tuple[str, float]:
    """OCR d'une ligne. Retourne (texte, confiance moyenne 0..100)."""
    if pytesseract is None or zone_bin.size == 0:
        return "", -1.0
    d = pytesseract.image_to_data(zone_bin, lang=_langue_ocr(), config="--psm 7",
                                  output_type=pytesseract.Output.DICT)
    mots = [(t, float(c)) for t, c in zip(d["text"], d["conf"]) if t.strip() and float(c) >= 0]
    if not mots:
        return "", -1.0
    return " ".join(t for t, _ in mots), float(np.mean([c for _, c in mots]))


def nettoyer(texte: str) -> str:
    """Garde lettres (accents compris), chiffres et quelques symboles utiles
    (< pour la bande MRZ, / . - pour les dates, ' pour les noms)."""
    texte = unicodedata.normalize("NFC", texte)
    texte = re.sub(r"[^\w\s<>/.\-']", " ", texte)
    return re.sub(r"\s+", " ", texte).strip()


def extraire_texte(carte: np.ndarray, debug: dict | None = None) -> list[ZoneTexte]:
    """Point d'entrée du module."""
    lignes = fusionner_en_lignes(detecter_zones(carte))
    for z in lignes:
        z.texte_brut, z.confiance_ocr = lire(preparer_pour_ocr(carte, z.boite))
        z.texte = nettoyer(z.texte_brut)
    return lignes
