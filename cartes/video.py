# -*- coding: utf-8 -*-
"""
video.py : CHALLENGE 3, analyse sur flux vidéo (responsable : Murtaza).

Principe (séance 8) : on lit la caméra en continu, mais on ne relance
l'analyse complète (EAST + Tesseract, ~1 s) que toutes les N images ; entre
deux analyses on affiche le dernier résultat. Avec un thread, l'affichage
reste fluide pendant l'analyse.

Sources possibles :
    0, 1...                  -> webcam (1 = souvent la 2e caméra / caméra arrière)
    "http://IP:8080/video"   -> téléphone avec une appli type « IP Webcam »
    "ma_video.mp4"           -> fichier
--miroir : retourne l'image horizontalement (caméra frontale = image inversée).
"""
import threading
import time

import cv2 as cv

import config
from cartes.pipeline import analyser
from cartes.pretraitement import redimensionner
from cartes.visualisation import dessiner_resultat


def lancer(source=0, miroir: bool = False, n=config.VIDEO_ANALYSE_TOUTES_N_IMAGES):
    cap = cv.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Impossible d'ouvrir la source vidéo {source!r}")
    dernier = None
    en_cours = threading.Event()
    verrou = threading.Lock()

    def travail(image):
        nonlocal dernier
        try:
            res = analyser(image, nom="video")
            with verrou:
                dernier = res
        finally:
            en_cours.clear()

    i, t_fps, fps = 0, time.time(), 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if miroir:
            frame = cv.flip(frame, 1)
        frame = redimensionner(frame)
        if i % n == 0 and not en_cours.is_set():
            en_cours.set()
            threading.Thread(target=travail, args=(frame.copy(),), daemon=True).start()
        with verrou:
            res = dernier
        affiche = dessiner_resultat(frame, res) if res is not None else frame.copy()
        i += 1
        if i % 10 == 0:
            fps, t_fps = 10 / (time.time() - t_fps), time.time()
        cv.putText(affiche, f"{fps:.1f} fps", (8, affiche.shape[0] - 10),
                   cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv.imshow("Cartes - q pour quitter", affiche)
        if cv.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv.destroyAllWindows()
