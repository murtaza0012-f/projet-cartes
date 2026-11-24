# Plan du projet – Extraction d'information et classification de cartes

## 1. Chaîne de traitement

```
            Photo de la carte
                    │
                    ▼
   ┌─────────────────────────────────┐
   │ 1. PRÉTRAITEMENT + FILTRAGE     │  redimensionnement, CLAHE,
   └─────────────────────────────────┘  filtre bilatéral ou médian
                    │
                    ▼
   ┌─────────────────────────────────┐
   │ 2. SEGMENTATION                 │  Canny, 4 coins,
   └─────────────────────────────────┘  redressement perspective
                    │
          ┌─────────┴─────────┐
          ▼                   ▼
   ┌─────────────┐     ┌─────────────┐
   │ 3a. TEXTE   │     │ 3b. ÉLÉMENTS│  visage, code-barres,
   │ EAST +      │     │ GRAPHIQUES  │  QR code, couleur HSV
   │ Tesseract   │     │             │
   └─────────────┘     └─────────────┘
          └─────────┬─────────┘
                    ▼
   ┌─────────────────────────────────┐
   │ 4. CARACTÉRISTIQUES             │  dictionnaire de valeurs
   └─────────────────────────────────┘
                    │
                    ▼
   ┌─────────────────────────────────┐
   │ 5. CLASSIFICATION               │  règles + probabilités
   └─────────────────────────────────┘  + explications
                    │
                    ▼
      identité / étudiant / fidélité
```

## 2. Modules

| Étape | Fichier | Séances | Entrée | Sortie |
|---|---|---|---|---|
| Prétraitement | `pretraitement.py` | 3, 4 | photo | image améliorée |
| Segmentation | `segmentation.py` | 4, 5 | image améliorée | carte redressée 856×540 |
| Texte | `texte.py` | 6 | carte | liste de `ZoneTexte` |
| Éléments | `elements.py` | 3, 5, 8 | carte | `Elements` |
| Caractéristiques | `caracteristiques.py` | — | texte + éléments | dictionnaire |
| Classification | `classification.py` | — | dictionnaire | `Classification` |
| Vidéo | `video.py` | 8 | flux caméra | affichage |
| Évaluation | `evaluate.py` | — | dossier d'images | CSV + matrice de confusion |

Tous les modules sont dans le dossier `cartes/`, sauf `evaluate.py` (à la racine).

> **Règle d'or :** les structures de `cartes/types.py` sont le contrat entre nous.
> Chacun peut tout changer *à l'intérieur* de son module, tant que la fonction
> principale garde les mêmes entrées et sorties. `tests/test_contrats.py` le vérifie.

## 3. Répartition

Chaque personne est **propriétaire** d'un ou deux fichiers, ce qui évite les conflits Git.

### Joumana — texte, classification, intégration

- **`texte.py`** : régler EAST (taille d'entrée, seuils), la fusion en lignes et la préparation OCR ; tester `--psm 6` / `--psm 7` et `fra` / `eng`
- **`caracteristiques.py`** (partie texte) : mots-clés réellement lus, bande MRZ, dates
- **`classification.py`** : règles, poids, seuil « inconnu », hiérarchie, explications
- **Gardienne** de `types.py` et `pipeline.py` ; relit et fusionne les merge requests
- **Rapport** : « Extraction du texte » et « Classification »

### Murtaza — segmentation et vidéo

- **`segmentation.py`** : fiabilité sur les 18 images (fond clair, carte claire), solution de repli Otsu / HSV, carte à l'envers (rotation 180°)
- **`video.py`** : réglage du nombre d'images analysées, test webcam et téléphone, option miroir, démo de la soutenance
- **Rapport** : « Segmentation » et « Application vidéo »

### Chanez — éléments graphiques

- **`elements.py`** : visage (Haar) et position de la photo, code-barres, QR code, couleur dominante
- **`caracteristiques.py`** (parties `vis_`, `gfx_`, `col_`) : proposer à Joumana les règles qui en découlent
- **Rapport** : « Extraction des éléments graphiques »

### Maëva — prétraitement, évaluation, mise en forme

- **`pretraitement.py`** : comparer les filtres gaussien, médian, bilatéral, l'égalisation et CLAHE ; faire des images avant/après pour le rapport
- **`evaluate.py`** : le lancer après chaque fusion et tenir le tableau d'évolution des scores (ce sont les chiffres du rapport)
- **`visualisation.py`** : affichage des résultats pour la démo et le diaporama
- **Nouvelles images de test** : photos de vraies cartes, sous différents éclairages et angles
- **Rapport et diaporama** : coordonner l'assemblage (chacun écrit sa section)

En cas de blocage, Chanez est la binôme de référence de Maëva (leurs modules sont les plus proches).
