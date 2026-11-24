# -*- coding: utf-8 -*-
"""
types.py : LE CONTRAT ENTRE LES MODULES.

Toute l'équipe lit ce fichier avant de coder. On ne modifie une structure
ici qu'après accord du groupe (une PR dédiée, relue par Joumana).

Conventions valables partout :
  - Une image est un numpy.ndarray uint8, en BGR (format OpenCV), 3 canaux,
    sauf si le nom de la variable finit par _gris (1 canal) ou _bin (0/255).
  - Une boîte est un tuple d'entiers (x, y, w, h), dans le repère de
    l'image de la CARTE REDRESSÉE (sortie de la segmentation), jamais
    dans le repère de la photo d'origine.
  - Aucune fonction d'un module n'affiche de fenêtre (pas de cv.imshow) ni
    n'écrit de fichier : c'est le rôle de visualisation.py / main.py.
    Pour déboguer, utiliser le paramètre debug=True qui remplit
    analyse.debug[...] avec des images intermédiaires.
"""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

Boite = tuple[int, int, int, int]          # (x, y, w, h)

CLASSES = ("identite", "etudiant", "fidelite")   # + "inconnu" en sortie


@dataclass
class ZoneTexte:
    """Une ligne (ou un mot) de texte détectée par EAST puis lue par Tesseract."""
    boite: Boite
    confiance_detection: float = 0.0       # score EAST (0..1)
    texte_brut: str = ""                    # sortie Tesseract telle quelle
    texte: str = ""                         # texte nettoyé (cf. texte.nettoyer)
    confiance_ocr: float = -1.0             # confiance moyenne Tesseract (0..100, -1 = inconnue)


@dataclass
class Elements:
    """Éléments graphiques détectés sur la carte (hors texte)."""
    visages: list[Boite] = field(default_factory=list)
    codes_barres: list[Boite] = field(default_factory=list)
    qr_codes: list[Boite] = field(default_factory=list)
    qr_contenu: list[str] = field(default_factory=list)
    couleur_dominante_hsv: Optional[tuple[int, int, int]] = None
    histo_teinte: Optional[np.ndarray] = None   # histogramme H normalisé (18 cases)


@dataclass
class Classification:
    classe: str = "inconnu"                         # une des CLASSES ou "inconnu"
    famille: str = "inconnu"                        # "officiel" / "commercial" / "inconnu"
    probabilites: dict[str, float] = field(default_factory=dict)
    scores: dict[str, float] = field(default_factory=dict)
    explications: list[str] = field(default_factory=list)   # règles déclenchées (diagnostic)


@dataclass
class Analyse:
    """Objet qui traverse tout le pipeline. Chaque module remplit SES champs."""
    # --- entrée
    image_originale: np.ndarray
    nom: str = ""
    # --- prétraitement + filtrage (Maëva)
    image_pretraitee: Optional[np.ndarray] = None
    # --- segmentation (Murtaza)
    quadrilatere: Optional[np.ndarray] = None       # 4 points (x,y) dans l'image prétraitée, ou None
    carte: Optional[np.ndarray] = None              # carte redressée, taille fixe config.TAILLE_CARTE
    # --- extraction (Personnes 1 et 3)
    zones_texte: list[ZoneTexte] = field(default_factory=list)
    elements: Elements = field(default_factory=Elements)
    caracteristiques: dict[str, float] = field(default_factory=dict)
    # --- classification (Joumana)
    resultat: Classification = field(default_factory=Classification)
    # --- instrumentation (tout le monde)
    temps: dict[str, float] = field(default_factory=dict)        # secondes par étape
    debug: dict[str, np.ndarray] = field(default_factory=dict)   # images intermédiaires

    @property
    def texte_complet(self) -> str:
        return "\n".join(z.texte for z in self.zones_texte if z.texte)
