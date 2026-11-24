# -*- coding: utf-8 -*-
"""
Module CARACTÉRISTIQUES  (responsables : Joumana pour le texte, Chanez pour le reste)

Entrée  : list[ZoneTexte] + Elements (+ taille de la carte)
Sortie  : dict[str, float] -- un VECTEUR DE CARACTÉRISTIQUES à plat, numérique.

C'est la frontière entre « extraction » et « classification » : la
classification ne regarde QUE ce dictionnaire. Ajouter une caractéristique =
ajouter une clé ici (préfixe txt_ / vis_ / gfx_ / col_), sans casser les autres.
"""
import re
import unicodedata
from difflib import SequenceMatcher

import numpy as np

from cartes.types import Elements, ZoneTexte

# Mots-clés par classe (en minuscules, sans accents). À compléter en regardant
# ce que Tesseract lit RÉELLEMENT sur nos 18 images (data/dst/resultats.csv).
MOTS_CLES = {
    "identite": ["republique", "francaise", "carte", "nationale", "identite", "nom",
                 "prenom", "prenoms", "sexe", "nationalite", "ne", "naissance",
                 "taille", "signature", "titulaire", "identity", "card"],
    "etudiant": ["universite", "etudiant", "etudiante", "student", "annee",
                 "universitaire", "ine", "inscription", "numero", "ecole", "campus",
                 "faculte", "master", "licence", "bu", "crous", "izly"],
    "fidelite": ["fidelite", "carte", "club", "points", "avantages", "client",
                 "membre", "privilege", "magasin", "offre", "remise", "www", "com",
                 "plus", "card", "member"],
}


def sans_accents(s: str) -> str:
    s = unicodedata.normalize("NFD", s.lower())
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def correspond(mot: str, cle: str, seuil: float = 0.8) -> bool:
    """Comparaison tolérante aux erreurs d'OCR (« UNIVERSITE » lu « UNIVERSlTE »)."""
    if len(cle) <= 3:
        return mot == cle
    return SequenceMatcher(None, mot, cle).ratio() >= seuil


def caracteristiques_texte(zones: list[ZoneTexte]) -> dict[str, float]:
    texte = sans_accents(" ".join(z.texte for z in zones))
    mots = re.findall(r"[a-z0-9]+", texte)
    f = {"txt_nb_lignes": float(len(zones)), "txt_nb_mots": float(len(mots))}
    for classe, cles in MOTS_CLES.items():
        f[f"txt_mots_{classe}"] = float(sum(any(correspond(m, c) for m in mots) for c in cles))
    f["txt_date"] = float(bool(re.search(r"\b\d{2}[./ -]\d{2}[./ -]\d{2,4}\b", texte)))
    # bande MRZ des cartes d'identité : lignes avec beaucoup de '<'
    f["txt_mrz"] = float(any(z.texte.count("<") >= 5 for z in zones))
    f["txt_long_nombre"] = float(bool(re.search(r"\d{8,}", texte.replace(" ", ""))))
    conf = [z.confiance_ocr for z in zones if z.confiance_ocr >= 0]
    f["txt_conf_ocr_moy"] = float(np.mean(conf)) if conf else 0.0
    return f


def caracteristiques_elements(el: Elements, taille_carte) -> dict[str, float]:
    w, h = taille_carte
    aire = float(w * h)
    f = {"vis_nb": float(len(el.visages)),
         "vis_aire": max((a * b for _, _, a, b in el.visages), default=0) / aire,
         # position horizontale du visage : 0 = bord gauche, 1 = bord droit
         "vis_pos_x": (el.visages[0][0] + el.visages[0][2] / 2) / w if el.visages else -1.0,
         "gfx_code_barres": float(len(el.codes_barres) > 0),
         "gfx_qr": float(len(el.qr_codes) > 0)}
    if el.couleur_dominante_hsv:
        f["col_teinte"], f["col_saturation"], f["col_valeur"] = map(float, el.couleur_dominante_hsv)
    return f


def extraire_caracteristiques(zones, elements, taille_carte) -> dict[str, float]:
    """Point d'entrée du module."""
    return {**caracteristiques_texte(zones), **caracteristiques_elements(elements, taille_carte)}
