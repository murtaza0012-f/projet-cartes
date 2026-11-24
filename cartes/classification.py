# -*- coding: utf-8 -*-
"""
Module CLASSIFICATION  (responsable : Joumana, aidé de Murtaza pour les réglages)

Entrée  : dict de caractéristiques (cf. caracteristiques.py)
Sortie  : Classification (classe, famille, probabilités, scores, explications)

Approche : règles pondérées (classifieur à base de connaissances), choix
justifiable avec 18 images seulement -- un apprentissage (k-NN, arbre...)
sur si peu d'exemples sur-apprendrait. Chaque règle ajoute des points à une
classe ; les scores sont transformés en probabilités par softmax, et chaque
règle déclenchée est notée dans `explications` (diagnostic demandé dans le
rapport : « pourquoi cette carte a été classée ainsi »).

Hiérarchie à 2 niveaux :
    officiel   -> identite, etudiant   (photo, nom, date...)
    commercial -> fidelite             (code-barres, logo, couleurs vives)
"""
import numpy as np

import config
from cartes.types import CLASSES, Classification

FAMILLE = {"identite": "officiel", "etudiant": "officiel", "fidelite": "commercial"}

# (nom lisible, condition sur f, {classe: points})  -- à régler par l'équipe
REGLES = [
    ("visage détecté",        lambda f: f["vis_nb"] >= 1,        {"identite": 2.0, "etudiant": 2.0, "fidelite": -1.5}),
    ("aucun visage",          lambda f: f["vis_nb"] == 0,        {"fidelite": 1.5}),
    ("bande MRZ (<<<)",       lambda f: f["txt_mrz"] > 0,        {"identite": 3.0}),
    ("date présente",         lambda f: f["txt_date"] > 0,       {"identite": 0.5, "etudiant": 0.5}),
    ("code-barres",           lambda f: f["gfx_code_barres"] > 0, {"fidelite": 1.5, "etudiant": 0.5}),
    ("QR code",               lambda f: f["gfx_qr"] > 0,         {"fidelite": 1.0, "etudiant": 0.5}),
    ("long numéro",           lambda f: f["txt_long_nombre"] > 0, {"fidelite": 0.5, "etudiant": 0.5}),
]
POIDS_MOT_CLE = 0.8          # points par mot-clé reconnu de la classe


def classer(f: dict[str, float]) -> Classification:
    """Point d'entrée du module."""
    scores = {c: 0.0 for c in CLASSES}
    explications = []
    for nom, cond, points in REGLES:
        try:
            if cond(f):
                for c, p in points.items():
                    scores[c] += p
                explications.append(f"{nom} -> " + ", ".join(f"{c} {p:+.1f}" for c, p in points.items()))
        except KeyError:          # caractéristique absente : la règle est ignorée
            continue
    for c in CLASSES:
        n = f.get(f"txt_mots_{c}", 0.0)
        if n:
            scores[c] += POIDS_MOT_CLE * n
            explications.append(f"{int(n)} mot(s)-clé(s) {c} -> {c} {POIDS_MOT_CLE * n:+.1f}")

    v = np.array([scores[c] for c in CLASSES])
    p = np.exp(v - v.max()); p /= p.sum()
    probas = {c: float(pi) for c, pi in zip(CLASSES, p)}
    meilleure = max(probas, key=probas.get)
    classe = meilleure if probas[meilleure] >= config.SEUIL_INCONNU else "inconnu"
    return Classification(classe=classe, famille=FAMILLE.get(classe, "inconnu"),
                          probabilites=probas, scores=scores, explications=explications)
