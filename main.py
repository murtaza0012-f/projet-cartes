# -*- coding: utf-8 -*-
"""
main.py : point d'entrée.

    python main.py --image data/src/carteetudiant1.jpg      # une image, affichage
    python main.py --image data/src/carteetudiant1.jpg --debug
    python main.py --dossier data/src                       # toutes les images -> data/dst
    python main.py --video 0 [--miroir]                     # challenge 3

Sous Spyder : Exécuter > Configuration par fichier > « Options de ligne de commande ».
"""
import argparse
from pathlib import Path

import cv2 as cv

import config
from cartes.pipeline import analyser
from cartes.visualisation import dessiner_carte, dessiner_resultat

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def afficher_console(a):
    r = a.resultat
    print(f"\n=== {a.nom} -> {r.classe.upper()} ({r.famille})")
    print("   probabilités :", ", ".join(f"{c}={p:.2f}" for c, p in r.probabilites.items()))
    for e in r.explications:
        print("   -", e)
    print("   texte lu     :", " | ".join(z.texte for z in a.zones_texte if z.texte)[:300])
    print("   temps (ms)   :", ", ".join(f"{k}={v * 1000:.0f}" for k, v in a.temps.items()))


def traiter_image(chemin: Path, debug=False, montrer=True, dossier_sortie: Path | None = None):
    img = cv.imread(str(chemin))
    if img is None:
        print(f"!! illisible : {chemin}")
        return None
    a = analyser(img, nom=chemin.name, debug=debug)
    afficher_console(a)
    vue_carte, vue_globale = dessiner_carte(a), dessiner_resultat(a.image_pretraitee, a)
    if dossier_sortie:
        dossier_sortie.mkdir(parents=True, exist_ok=True)
        cv.imwrite(str(dossier_sortie / f"{chemin.stem}_carte.jpg"), vue_carte)
        cv.imwrite(str(dossier_sortie / f"{chemin.stem}_global.jpg"), vue_globale)
        (dossier_sortie / f"{chemin.stem}_texte.txt").write_text(a.texte_complet, encoding="utf-8")
    if montrer:
        cv.imshow("carte", vue_carte)
        cv.imshow("global", vue_globale)
        for nom, im in a.debug.items():
            cv.imshow(nom, im)
        cv.waitKey(0)
        cv.destroyAllWindows()
    return a


def main():
    p = argparse.ArgumentParser(description="Extraction d'information et classification de cartes")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--image")
    g.add_argument("--dossier")
    g.add_argument("--video", help="0, 1, URL ou fichier vidéo")
    p.add_argument("--debug", action="store_true")
    p.add_argument("--miroir", action="store_true")
    args = p.parse_args()

    if args.image:
        traiter_image(Path(args.image), debug=args.debug, dossier_sortie=config.DOSSIER_DST)
    elif args.dossier:
        for f in sorted(Path(args.dossier).iterdir()):
            if f.suffix.lower() in EXTENSIONS:
                traiter_image(f, montrer=False, dossier_sortie=config.DOSSIER_DST)
    else:
        from cartes.video import lancer
        src = int(args.video) if args.video.isdigit() else args.video
        lancer(src, miroir=args.miroir)


if __name__ == "__main__":
    main()
