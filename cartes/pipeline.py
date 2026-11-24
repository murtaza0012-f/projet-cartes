# -*- coding: utf-8 -*-
"""
pipeline.py : enchaîne les modules (responsable : Joumana -- à ne modifier qu'à plusieurs).

    image -> pretraiter -> segmenter -> extraire_texte  \
                                     -> extraire_elements -> caracteristiques -> classer

Chaque étape est chronométrée (analyse.temps) pour la partie
« statistiques / performances » du rapport.
"""
import time
from contextlib import contextmanager

import numpy as np

from cartes.caracteristiques import extraire_caracteristiques
from cartes.classification import classer
from cartes.elements import extraire_elements
from cartes.pretraitement import pretraiter
from cartes.segmentation import segmenter
from cartes.texte import extraire_texte
from cartes.types import Analyse


@contextmanager
def _chrono(analyse: Analyse, etape: str):
    t0 = time.perf_counter()
    yield
    analyse.temps[etape] = time.perf_counter() - t0


def analyser(image: np.ndarray, nom: str = "", debug: bool = False,
             avec_texte: bool = True) -> Analyse:
    a = Analyse(image_originale=image, nom=nom)
    dbg = a.debug if debug else None

    with _chrono(a, "pretraitement"):
        a.image_pretraitee, infos = pretraiter(image, debug=debug)
    with _chrono(a, "segmentation"):
        a.carte, a.quadrilatere = segmenter(a.image_pretraitee, dbg)
    if avec_texte:
        with _chrono(a, "texte"):
            a.zones_texte = extraire_texte(a.carte, dbg)
    with _chrono(a, "elements"):
        a.elements = extraire_elements(a.carte, dbg)
    with _chrono(a, "caracteristiques"):
        h, w = a.carte.shape[:2]
        a.caracteristiques = extraire_caracteristiques(a.zones_texte, a.elements, (w, h))
        a.caracteristiques["meta_carte_trouvee"] = float(a.quadrilatere is not None)
    with _chrono(a, "classification"):
        a.resultat = classer(a.caracteristiques)
    a.temps["total"] = sum(a.temps.values())
    if debug:
        a.debug.update({k: v for k, v in infos.items() if k.startswith("debug_")})
    return a
