# Hack4Dev · Dater le bâti à partir d’images Landsat

**3ᵉ place au Madagascar Data Science Regional Hackathon 2026** · Mickaël Ramisarivelo · Fianarantsoa, Madagascar · 24–27 novembre 2026

Combien de pixels faut-il annoter pour adapter à Amsterdam un modèle entraîné à Madrid ? Appliquée directement à Amsterdam, la forêt aléatoire de Madrid obtient un F1 macro de **0,3013**. Avec **25 pixels annotés par classe**, soit 100 au total, la solution finale V27 atteint **0,7211** en moyenne sur dix tirages locaux.

[3 · Prétraitement des séries Landsat](notebooks/3-Preprocessing_submission.ipynb) · [4 · Modélisation et évaluation de V27](notebooks/4-Modelling_submission.ipynb)

## La soumission finale du hackathon

La tâche consiste à attribuer à chaque pixel de 30 m de côté l’une de quatre périodes de construction. Un pixel peut couvrir plusieurs bâtiments. Le premier seuil dépend de l’histoire de la ville (1960 à Madrid, 1945 à Amsterdam). Les deux suivants sont 1984 et 2004.

| Données du notebook 3 · 1984–2025 | Lignes brutes | Pixels distincts |
|---|---:|---:|
| Madrid · entraînement | 3 172 765 | 76 263 |
| Amsterdam · adaptation et évaluation | 1 062 877 | 25 992 |

![Répartition des pixels entre les quatre périodes à Madrid et à Amsterdam](reports/overview.png)

1. **Préparer une ligne par pixel.** Le notebook 3 filtre les observations affectées par la brume, complète les séries annuelles et calcule des indices spectraux. Il produit 128 variables (60 initiales et 68 supplémentaires) et une table temporelle distincte de 341 variables. L’imputation par la médiane et la standardisation des 128 variables sont ajustées sur Madrid puis appliquées à Amsterdam.
2. **Entraîner le modèle source.** Le notebook 4 reprend les 60 variables initiales et ajoute 26 mesures du voisinage sur des fenêtres de 5 × 5 et 21 × 21 pixels. Le Random Forest de Madrid utilise ces 86 variables et 500 arbres.
3. **Adapter le modèle à Amsterdam.** V27 combine les séries temporelles, la proximité spatiale et l’ordre des périodes de construction. Une validation sur les pixels annotés détermine le poids du nouveau classifieur. Si le gain estimé est insuffisant, la prédiction de V26 est conservée.

### Résultats locaux à Amsterdam

Le **F1 macro** donne le même poids aux quatre classes. À chaque tirage, les pixels annotés servent à l’adaptation et sont retirés du calcul du score. Les versions V26 et V27 utilisent les mêmes dix tirages par niveau d’annotation.

| Pixels annotés par classe | Pixels annotés au total | Référence des organisateurs¹ | V26 | V27 · moyenne ± écart-type |
|---:|---:|---:|---:|---:|
| 5 | 20 | 0,5437 | 0,6156 | 0,6156 ± 0,0516 |
| 25 | 100 | 0,5986 | 0,7206 | **0,7211 ± 0,0188** |
| 50 | 200 | 0,6079 | 0,7429 | 0,7435 ± 0,0105 |
| 100 | 400 | 0,6129 | 0,7706 | 0,7711 ± 0,0087 |
| 200 | 800 | 0,6150 | 0,7939 | **0,7951 ± 0,0053** |

¹ La référence est reprise de la conclusion du [notebook 4](notebooks/4-Modelling_submission.ipynb). Les colonnes V26 et V27 proviennent de sa sortie `COMPARISON`. Les écarts-types décrivent la dispersion des dix tirages.

**Sur les cinq niveaux du concours**, le F1 macro moyen de V27 atteint **0,7293** sur 50 essais, contre **0,5956** pour la référence, soit **+13,37 points**. Le progrès par rapport à V26 est beaucoup plus faible. À 200 pixels par classe, les moyennes passent de 0,7939 à 0,7951. La significativité de cet écart reste à établir.

Le notebook affiche aussi **0,7164** sur 60 essais. Cette seconde moyenne inclut le niveau exploratoire de 10 pixels par classe (V27 à 0,6519 ± 0,0419). Il est exclu du calcul à cinq niveaux.

### Portée des résultats

- **Madrid.** Le F1 macro de 0,7092 ± 0,0031 provient d’une validation stratifiée à cinq plis répétée cinq fois. Les variables ont été préparées avant le découpage et les plis ne sont pas séparés géographiquement.
- **Amsterdam.** La méthode utilise les caractéristiques des pixels non annotés pour construire le graphe de voisinage. Les tirages aléatoires peuvent placer des pixels voisins de part et d’autre de la séparation. Ces résultats locaux ne mesurent donc pas la performance sur une ville entièrement inconnue. Le score du jury sur un jeu caché n’est pas disponible.
- **Contrôle d’export.** Sur un tirage distinct de 100 pixels annotés, le notebook rapporte 99,99 % d’accord entre V27 en mémoire et l’export (F1 macro de 0,689533 et 0,689594). Le script externe et l’export concordent à 100 % sur ce tirage. Ce contrôle porte sur un seul tirage, distinct de la moyenne à 25 pixels par classe.

### Relire et reproduire les notebooks

Les sorties de la soumission sont consultables sur GitHub. Pour relancer les calculs avec les données du concours, utiliser le même répertoire de travail pour les deux notebooks.

1. Placer `madrid_train.parquet` et `amsterdam_data.parquet` dans `data/` sous ce répertoire. Le notebook 3 crée `data/preprocessed/preprocessed_data2.pkl` et `data/preprocessed/temporal_v26.npz`.
2. Ouvrir le notebook 4 dans un noyau neuf. Pour retrouver les tirages historiques, conserver la graine 42, les six niveaux dans l’ordre d’origine et les dix tirages par niveau. La cellule `OFFICIAL_BUDGETS` sélectionne les cinq niveaux du concours après les tirages.
3. Prévoir `tqdm` en complément des dépendances Python du projet et PyTorch pour recalculer la représentation neuronale en l’absence du cache. Les derniers contrôles d’export nécessitent aussi `cloudpickle`, le fichier `submission/few_shot_transfer_v27.pkl` et le script `v27_transfer.py`. Ces deux fichiers et les données brutes ne sont pas fournis dans ce dépôt. Charger uniquement des fichiers pickle de confiance.

Les [archives de préparation](notebooks/archive_preparation_v26.ipynb) et de [transfert](notebooks/archive_transfert_v26.ipynb) retracent les essais antérieurs V24–V26. Le [journal historique](reports/history.json) concerne ces essais.

## Après le concours · validation sur des zones géographiques séparées

J’ai ensuite entraîné un modèle LightGBM plus compact pour mesurer l’apport des séries temporelles sur des blocs de 64 × 64 pixels réservés à la validation. Le fichier `models/madrid.txt` et les commandes ci-dessous correspondent à cette expérience. Les scores de cette section reposent sur un découpage différent de celui de V27.

[Notebook de synthèse](notebooks/building_age.ipynb) · [Protocole et données](docs/protocole.md) · [Modèle LightGBM](models/madrid.txt) · [Résultats par pli](reports/metrics.json)

Les tableaux présentent les moyennes et les écarts-types entre cinq plis spatiaux. Les deux variantes de Madrid utilisent les mêmes pixels, blocs et paramètres LightGBM.

| Madrid | Variables | F1 macro moyen | Écart-type |
|---|---:|---:|---:|
| Moyennes des bandes | 6 | 0,4985 | 0,0201 |
| Séries temporelles | 70 | **0,5724** | 0,0237 |

Le gain atteint **7,39 points** et reste positif dans les cinq plis. La confusion la plus fréquente en proportion touche la première période. Le modèle attribue 29,2 % de ses pixels à la deuxième période.

![Comparaison des cinq plis géographiques de Madrid](reports/madrid.png)

| Amsterdam · pixels annotés par classe | Méthode | F1 macro moyen | Écart-type |
|---:|---|---:|---:|
| 0 | Modèle de Madrid seul | 0,4618 | 0,0261 |
| 5 | Adaptation locale | 0,5000 | 0,0351 |
| 25 | Adaptation locale | 0,6018 | 0,0282 |
| 50 | Adaptation locale | 0,6190 | 0,0377 |
| 100 | Adaptation locale | 0,6484 | 0,0380 |
| 200 | Adaptation locale | **0,6542** | 0,0402 |

Pour chaque budget positif, Extra Trees apprend sur des pixels annotés d’Amsterdam en utilisant les 70 variables et les quatre probabilités de Madrid. Le score à 200 correspond à **800 pixels d’apprentissage par pli**. Ces modèles locaux servent à l’évaluation. La commande `predict` utilise seulement le modèle de Madrid, même à Amsterdam.

![Apport des annotations à Amsterdam](reports/transfer.png)

## Prise en main du modèle compact

Environnement testé sous Windows avec Python 3.13.14. Exécuter les commandes depuis la racine du dépôt dans CMD. Les versions des bibliothèques scientifiques figurent dans [pyproject.toml](pyproject.toml).

```bat
py -3.13 -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install -e ".[dev]"
python -m pytest -q
python -m building_age plots
```

Les graphiques, les vérifications du modèle et le notebook de synthèse fonctionnent sans les Parquet. Dans Jupyter ou VS Code, sélectionner le noyau Python de `.venv`. Le test de réentraînement s’active après la préparation des tables.

### Prédire avec le modèle fourni

Placer un fichier Landsat au [format documenté](docs/protocole.md) dans `data/raw/`. L’année de construction est facultative pour cette commande et ne fait jamais partie des variables d’entrée.

```bat
python -m building_age predict data/raw/amsterdam_data.parquet --city Amsterdam
```

Le fichier local `outputs/Amsterdam_predictions.csv` contient les coordonnées `px_key` et `py_key`, la classe prédite `age_class` et les probabilités `p1` à `p4`. La commande remplace la sortie de cette ville. Les probabilités brutes ne sont pas calibrées. Cette sortie ne constitue pas une soumission officielle.

### Refaire la validation spatiale

Avec les deux fichiers annotés fournis pour l’exercice, placer `madrid_train.parquet` et `amsterdam_data.parquet` dans `data/raw/`, puis lancer les commandes suivantes. L’entraînement remplace le modèle et les métriques locaux. Travailler sur une branche dédiée pour garder la version d’origine.

```bat
python -m building_age prepare
python -m building_age train
python -m building_age plots
python -m pytest -q
```

## Organisation

| Dossier | Contenu |
|---|---|
| [src/building_age](src/building_age/) | Préparation par lots, validation spatiale, entraînement, inférence et graphiques |
| [models](models/) | Modèle LightGBM et manifeste avec ordre des variables, seuils et empreinte SHA-256 |
| [notebooks](notebooks/) | Notebooks 3 et 4 de la soumission V27, synthèse du modèle compact et archives V26 |
| [reports](reports/) | Résultats agrégés, [matrice de confusion](reports/confusion.png) et [comparaison historique](reports/history.png) |
| [tests](tests/) | Contrat des données, séparation des blocs, parité et intégrité du modèle |
| `data/`, `outputs/`, `archive/` | Données, prédictions individuelles et originaux locaux exclus du dépôt |

## Limites et provenance

Les deux villes n’ont pas la même première limite chronologique. La couverture nuageuse et la proximité entre blocs peuvent aussi influer sur les résultats. Les observations s’étendent jusqu’en 2025 et permettent une classification rétrospective. Elles ne démontrent aucune capacité de prévision dans une ville inconnue.

Les données proviennent du matériel pédagogique du hackathon. Leur redistribution n’est pas incluse. Les résultats historiques et les limites de comparaison sont détaillés dans le [protocole](docs/protocole.md).
