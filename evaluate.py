# -*- coding: utf-8 -*-
"""
evaluate.py : mesure les performances (responsable : Maëva, chiffres pour le rapport).

La vérité terrain vient du nom de fichier :
    carteidentite*  -> identite    carteetudiant* -> etudiant    cartefidelite* -> fidelite

Produit dans data/dst/ :
    resultats.csv           une ligne par image (classe, probas, temps, caractéristiques)
    matrice_confusion.txt   matrice + taux de reconnaissance + temps moyens

    python evaluate.py                  # sur data/src
    python evaluate.py --dossier autre/ --sans-texte   # rapide, sans EAST/OCR
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2 as cv
import numpy as np

import config
from cartes.pipeline import analyser
from cartes.types import CLASSES

PREFIXES = {"carteidentite": "identite", "carteetudiant": "etudiant", "cartefidelite": "fidelite"}


def verite(nom: str) -> str | None:
    return next((c for p, c in PREFIXES.items() if nom.lower().startswith(p)), None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dossier", default=str(config.DOSSIER_SRC))
    ap.add_argument("--sans-texte", action="store_true")
    args = ap.parse_args()

    lignes, temps = [], defaultdict(list)
    etiquettes = list(CLASSES) + ["inconnu"]
    matrice = {v: {p: 0 for p in etiquettes} for v in CLASSES}

    for f in sorted(Path(args.dossier).iterdir()):
        v = verite(f.name)
        img = cv.imread(str(f))
        if v is None or img is None:
            continue
        a = analyser(img, nom=f.name, avec_texte=not args.sans_texte)
        r = a.resultat
        matrice[v][r.classe] += 1
        for k, t in a.temps.items():
            temps[k].append(t)
        lignes.append({"image": f.name, "verite": v, "prediction": r.classe,
                       "correct": int(v == r.classe),
                       **{f"p_{c}": round(r.probabilites[c], 3) for c in CLASSES},
                       **{f"t_{k}": round(t, 3) for k, t in a.temps.items()},
                       **a.caracteristiques,
                       "texte": a.texte_complet.replace("\n", " | ")})
        print(f"{f.name:25s} verite={v:9s} prediction={r.classe:9s} {'OK' if v == r.classe else 'ERREUR'}")

    if not lignes:
        print("Aucune image trouvée (noms attendus : carteidentite*, carteetudiant*, cartefidelite*)")
        return
    config.DOSSIER_DST.mkdir(parents=True, exist_ok=True)
    cles = sorted({k for l in lignes for k in l}, key=lambda k: list(lignes[0]).index(k) if k in lignes[0] else 999)
    with open(config.DOSSIER_DST / "resultats.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cles, delimiter=";")
        w.writeheader()
        w.writerows(lignes)

    n_ok = sum(l["correct"] for l in lignes)
    rapport = ["Matrice de confusion (lignes = vérité, colonnes = prédiction)",
               " " * 10 + "".join(f"{p:>10s}" for p in etiquettes)]
    for v in CLASSES:
        rapport.append(f"{v:10s}" + "".join(f"{matrice[v][p]:>10d}" for p in etiquettes))
    rapport.append(f"\nTaux de reconnaissance global : {n_ok}/{len(lignes)} = {100 * n_ok / len(lignes):.1f} %")
    for v in CLASSES:
        tot = sum(matrice[v].values())
        if tot:
            rapport.append(f"  rappel {v:9s}: {matrice[v][v]}/{tot}")
    rapport.append("\nTemps moyens par étape (ms) :")
    rapport += [f"  {k:16s} {1000 * np.mean(t):8.0f}  (max {1000 * np.max(t):.0f})" for k, t in temps.items()]
    texte = "\n".join(rapport)
    (config.DOSSIER_DST / "matrice_confusion.txt").write_text(texte, encoding="utf-8")
    print("\n" + texte)


if __name__ == "__main__":
    main()
