# Hack4Dev · Classifier l’âge du bâti à partir de Landsat

**Mickaël Ramisarivelo · 3ᵉ place au Madagascar Data Science Regional Hackathon 2026**

Fianarantsoa, Madagascar · 24–27 novembre 2026

Comment dater un quartier quand on dispose d’images satellites, mais de peu de bâtiments datés sur place ? À Madrid, j’ai étudié les changements de réflectance sur quatre décennies. À Amsterdam, j’ai mesuré ce qu’apportent quelques exemples annotés localement. La prédiction porte sur une période de construction pour un **pixel de 30 m de côté**. Un pixel peut contenir plusieurs bâtiments.

[Notebook de synthèse](notebooks/building_age.ipynb) · [Protocole et données](docs/protocole.md) · [Modèle LightGBM](models/madrid.txt) · [Résultats par pli](reports/metrics.json)

![Distribution des quatre périodes par ville](reports/overview.png)

## De l’expérience du hackathon à un modèle réutilisable

Deux travaux sont conservés dans ce dépôt. Ils répondent à des questions différentes.

- **Pendant le hackathon**, j’ai comparé V24 et V26 sur les mêmes tirages aléatoires à Amsterdam. Avec 25 annotations par classe, le F1 macro moyen est passé de **0,7150 à 0,7206**. Le [journal agrégé](reports/history.json) garde les 60 paires de scores arrondis. Les notebooks de [préparation](notebooks/archive_preparation_v26.ipynb) et de [transfert](notebooks/archive_transfert_v26.ipynb) documentent ces travaux.
- **Après le concours**, j’ai réentraîné une version compacte depuis les observations brutes et mesuré l’apport des variables temporelles sur des blocs géographiques réservés. Le modèle enregistré dans `models/` correspond à cette seconde expérience. Il apprend sur Madrid uniquement.

Les scores de cette page sont des évaluations locales. Les jeux de test des organisateurs ne sont pas disponibles.

## Résultats mesurés

Le F1 macro accorde le même poids à chacune des quatre classes. Les tableaux présentent les moyennes et les écarts-types entre cinq plis spatiaux. Les deux variantes de Madrid utilisent les mêmes pixels, blocs et paramètres LightGBM.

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

## Prise en main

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

### Refaire l’évaluation complète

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
| [models](models/) | Modèle natif et manifeste avec ordre des variables, seuils et empreinte SHA-256 |
| [notebooks](notebooks/) | Synthèse exécutable et deux carnets historiques nettoyés |
| [reports](reports/) | Résultats agrégés, [matrice de confusion](reports/confusion.png) et [comparaison historique](reports/history.png) |
| [tests](tests/) | Contrat des données, séparation des blocs, parité et intégrité du modèle |
| `data/`, `outputs/`, `archive/` | Données, prédictions individuelles et originaux locaux exclus du dépôt |

## Limites et provenance

Les deux villes n’ont pas la même première limite chronologique. La couverture nuageuse et la proximité entre blocs peuvent aussi influer sur les résultats. Les observations s’étendent jusqu’en 2025 et permettent une classification rétrospective. Elles ne démontrent aucune capacité de prévision dans une ville inconnue.

Les données proviennent du matériel pédagogique du hackathon. Leur redistribution n’est pas incluse. Les résultats historiques et les limites de comparaison sont détaillés dans le [protocole](docs/protocole.md).
