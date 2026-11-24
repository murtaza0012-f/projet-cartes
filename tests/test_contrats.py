# -*- coding: utf-8 -*-
"""
Tests des CONTRATS d'entrée/sortie. À lancer avant chaque push :
    python -m pytest tests        (ou : python tests/test_contrats.py)

Ils ne vérifient pas que le résultat est « bon », seulement que chaque module
respecte les types convenus dans cartes/types.py. Si un test casse après
votre modification, c'est que vous avez changé une interface.
"""
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from cartes import caracteristiques, classification, elements, pretraitement, segmentation  # noqa: E402
from cartes.types import CLASSES, Classification, Elements  # noqa: E402


def image_test():
    """Fausse photo : une carte blanche penchée sur un fond foncé, avec du texte."""
    fond = np.full((700, 1000, 3), 60, np.uint8)
    carte = np.full((540, 856, 3), 235, np.uint8)
    cv.putText(carte, "UNIVERSITE DE LA ROCHELLE", (40, 90), cv.FONT_HERSHEY_SIMPLEX, 1.3, (20, 20, 20), 3)
    cv.putText(carte, "CARTE ETUDIANT 2026", (40, 170), cv.FONT_HERSHEY_SIMPLEX, 1.3, (20, 20, 20), 3)
    src = np.float32([[0, 0], [855, 0], [855, 539], [0, 539]])
    dst = np.float32([[120, 90], [880, 60], [900, 620], [100, 640]])
    M = cv.getPerspectiveTransform(src, dst)
    masque = cv.warpPerspective(np.full((540, 856), 255, np.uint8), M, (1000, 700))
    fond[masque > 0] = cv.warpPerspective(carte, M, (1000, 700))[masque > 0]
    return fond


def test_pretraitement():
    img, infos = pretraitement.pretraiter(image_test())
    assert img.dtype == np.uint8 and img.ndim == 3 and isinstance(infos, dict)


def test_segmentation():
    img, _ = pretraitement.pretraiter(image_test())
    carte, quad = segmentation.segmenter(img)
    assert carte.shape[:2] == (config.TAILLE_CARTE[1], config.TAILLE_CARTE[0])
    assert quad is not None and quad.shape == (4, 2), "la carte de test devrait être trouvée"


def test_elements_et_classification():
    carte = cv.resize(image_test(), config.TAILLE_CARTE)
    el = elements.extraire_elements(carte)
    assert isinstance(el, Elements)
    f = caracteristiques.extraire_caracteristiques([], el, config.TAILLE_CARTE)
    assert all(isinstance(v, float) for v in f.values())
    r = classification.classer(f)
    assert isinstance(r, Classification)
    assert set(r.probabilites) == set(CLASSES)
    assert abs(sum(r.probabilites.values()) - 1) < 1e-6


if __name__ == "__main__":
    for nom, fn in list(globals().items()):
        if nom.startswith("test_"):
            fn()
            print("OK", nom)
