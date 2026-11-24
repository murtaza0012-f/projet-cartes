# Projet de synthèse : extraction d'information et classification de cartes

Application Python + OpenCV qui, à partir de la photo d'une carte (identité, étudiant, fidélité), extrait le texte, la photo, les codes-barres et la couleur, puis en déduit le type de carte. Fonctionne sur des images ou sur un flux vidéo.

Plan détaillé, choix techniques et répartition : **[docs/PLAN.md](docs/PLAN.md)**.

## Installation

```bash
pip install -r requirements.txt     # Python ≥ 3.10
```

1. **Tesseract** : lancer `tesseract-ocr-w64-setup-v4.1.0.20190314.exe` et **cocher la langue « French »** dans les composants (sinon passer `TESSERACT_LANG = "eng"`).
2. **Modèle EAST** : copier `frozen_east_text_detection.pb` (Moodle, ~97 Mo) dans `models/`. Il n'est pas versionné, car il est trop lourd pour Git.
3. **Visage** : si la détection de visage est désactivée au lancement, copier `haarcascade_frontalface_default.xml` (ressources de la séance 8) dans `models/`.
4. Créer à la racine un fichier **`config_local.py`** (non versionné) avec votre chemin :
   ```python
   TESSERACT_CMD = r"C:/Users/<vous>/AppData/Local/Programs/Tesseract-OCR/tesseract.exe"
   ```


## Utilisation

```bash
python main.py --image data/src/carteetudiant1.jpg          # une image + fenêtres
python main.py --image data/src/carteetudiant1.jpg --debug  # + images intermédiaires
python main.py --dossier data/src                           # tout le dossier -> data/dst/
python main.py --video 0 --miroir                           # webcam (challenge 3)
python evaluate.py                                          # matrice de confusion + temps
python tests/test_contrats.py                               # à lancer avant chaque push
```

## Arborescence

```
config.py             paramètres et chemins (surchargés par config_local.py)
main.py               point d'entrée (image / dossier / vidéo)
evaluate.py           évaluation : data/dst/resultats.csv + matrice_confusion.txt
cartes/
  types.py            ★ CONTRAT des données échangées entre modules
  pipeline.py         enchaînement des modules + chronométrage
  pretraitement.py    redimensionnement, CLAHE, filtrage           (Maëva)
  segmentation.py     détection et redressement de la carte        (Murtaza)
  texte.py            EAST + Tesseract                             (Joumana)
  elements.py         visage, code-barres, QR, couleur             (Chanez)
  caracteristiques.py vecteur de caractéristiques                  (P1 + P3)
  classification.py   règles pondérées + probabilités              (Joumana)
  visualisation.py    tous les dessins                             (Maëva)
  video.py            flux vidéo                                   (Murtaza)
tests/test_contrats.py vérifie les entrées/sorties de chaque module
data/src, data/dst     images d'entrée / résultats (dst non versionné)
models/                modèles (non versionnés)
```

## Règles de travail Git

1. `main` doit **toujours fonctionner**. On n'y pousse jamais directement.
2. Une branche par tâche : `git checkout -b seg/orientation`, `ocr/psm`, `pre/clahe`...
3. On ne modifie que **ses** fichiers. Pour toucher `types.py`, `pipeline.py` ou le fichier d'un autre : on prévient le groupe et Joumana relit.
4. Avant chaque push : `python tests/test_contrats.py` puis `python evaluate.py`. Indiquer le score obtenu dans la description de la merge request.
5. Petits commits, messages clairs : `segmentation: repli Otsu quand Canny échoue`.
6. Pas de `cv.imshow` ni d'écriture de fichier dans les modules `cartes/*` : le débogage passe par `analyse.debug[...]`, affiché par `main.py --debug`.
7. Ne jamais versionner : modèles `.pb`, `.exe`, `config_local.py`, `data/dst/`.

Mise en route du dépôt (une seule fois, par Joumana) :

```bash
git init && git add . && git commit -m "Squelette du projet"
git branch -M main && git remote add origin <url> && git push -u origin main
```
