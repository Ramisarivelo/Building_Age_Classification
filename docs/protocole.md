# Données, décisions et traçabilité

## Sujet du concours

À partir de séries Landsat, construire un classifieur à Madrid, puis l’adapter à Amsterdam avec 5, 25, 50, 100 ou 200 pixels annotés par classe. Le sujet demande d’évaluer les quatre classes par F1 macro et d’examiner les confusions. Les données d’évaluation finale sont réservées aux organisateurs. Les documents et logos du kit sont conservés dans l’archive locale.

## Unité d’analyse et contrôles

| Ville | Lignes pixel-année | Lignes valides après filtrage | Pixels | Classes 1 / 2 / 3 / 4 |
|---|---:|---:|---:|---|
| Madrid | 3 172 765 | 3 148 279 | 76 263 | 13 794 / 27 152 / 18 672 / 16 645 |
| Amsterdam | 1 062 877 | 1 058 333 | 25 992 | 7 568 / 8 802 / 6 745 / 2 877 |

Chaque ville a son fichier. La clé d’un pixel est le couple `(px_key, py_key)` dans une ville. Les 4 235 642 lignes annuelles donnent 102 255 pixels distincts. Dans les deux sources de travail, toutes les lignes ont `usable_label=true`. Il y a zéro doublon par pixel et année, zéro cible contradictoire par pixel et zéro pixel entièrement écarté après contrôle qualité. Un ancien essai utilisait `pixel_id` et comptait les années comme observations indépendantes. Son rapport est exclu des comparaisons.

### Colonnes nécessaires

- `city` vaut exactement `Madrid` ou `Amsterdam`. `px_key` et `py_key` sont les coordonnées entières de la grille. `year` appartient à la période 1984–2025.
- Pour chaque acquisition `i` allant de 1 à 3, fournir `qa_valid_i`, booléen, et les valeurs numériques `Blue_i`, `Green_i`, `Red_i`, `NIR_i`, `SWIR1_i`, `SWIR2_i` aux échelles du kit. Les valeurs absentes sont admises.
- Pour l’apprentissage et l’évaluation seulement, `weighted_mean_year` est une année moyenne pondérée constante par pixel. Les sources annotées doivent être limitées aux cibles utilisables avant la préparation. Les labels de référence sont construits selon les seuils du notebook fourni.

| Classe | Madrid | Amsterdam |
|---|---|---|
| 1 | ≤ 1960 | ≤ 1945 |
| 2 | > 1960 et ≤ 1984 | > 1945 et ≤ 1984 |
| 3 | > 1984 et ≤ 2004 | > 1984 et ≤ 2004 |
| 4 | > 2004 | > 2004 |

L’année moyenne peut masquer plusieurs périodes dans un pixel. Les seuils s’appliquent directement à la valeur décimale, sans arrondi. L’algorithme n’a reçu ni année de construction, ni coordonnées, ni identifiant, ni ville comme variable prédictive.

## Pipeline compact

1. Lire les colonnes nécessaires par lots de 125 000 observations spectrales. Garder la première acquisition dont les six bandes sont finies, avec un indicateur qualité vrai et une valeur du bleu au plus égale à 15 000. En l’absence de créneau valide, laisser l’année manquante. Les pixels sans année valide sont écartés et dénombrés.
2. Calculer NDVI, NDBI, MNDWI et BSI. Chaque rapport utilise `(A − B)/(A + B)`, avec respectivement les couples (NIR, rouge), (SWIR1, NIR), (vert, SWIR1) et (SWIR1 + rouge, NIR + bleu). Un dénominateur nul donne une valeur manquante.
3. Pour les dix signaux, calculer moyenne et écart-type sur la série, moyennes sur 1984–1993, 1994–2003, 2004–2013, 2014–2025, puis différence entre dernière et première période. Ces 70 variables sont présentées dans l’ordre du manifeste. Les lacunes temporelles restent manquantes.
4. Diviser la grille en blocs de 64 × 64 pixels par division entière des coordonnées. Former cinq plis avec `GroupKFold`. Les blocs sont disjoints, sans zone tampon. Les observations de part et d’autre d’une frontière peuvent rester corrélées.
5. Comparer deux LightGBM à pondération équilibrée, 85 itérations, 15 feuilles, au moins 50 exemples par feuille, taux 0,08 et graine 42. Garder la représentation temporelle pour le modèle source. Les plis ont servi à comparer les variantes. Un test indépendant reste nécessaire pour estimer la performance après cette sélection.
6. Ajuster le modèle source sur tout Madrid. Après sauvegarde au format texte LightGBM, comparer les probabilités avant et après relecture sur les deux villes à une tolérance absolue de 10⁻¹². Le manifeste protège contre les incohérences entre fichiers et variables. Conserver ensemble le modèle et le manifeste.
7. Appliquer ce modèle à Amsterdam. Pour chaque pli, les données locales de validation sont exclues des tirages. Avec une graine de 42 plus l’indice du pli, sélectionner les premiers pixels d’une permutation par classe. Les budgets sont emboîtés. Un Extra Trees de 120 arbres apprend sur les données de support et les probabilités source. Aucun modèle adapté à un pli n’est réutilisé en production.

Le F1 macro moyenne les F1 des quatre classes, avec zéro pour une classe sans score défini. La moyenne du tableau du README donne le même poids aux cinq plis. L’écart-type est descriptif, calculé avec `ddof=0`. Sur toutes les prédictions regroupées, le F1 macro du transfert sans annotation vaut 0,4655 contre 0,4618 en moyenne par pli.

## Optimisation historique V24 → V26

La version V24 traite les voisinages, les résidus et la décision par classe. V26 ajoute des séries temporelles issues des acquisitions valides, une réduction de dimension et un contexte spatial. Elle combine Extra Trees et SVM, diffuse les résidus sur le graphe et fusionne les scores avec V24. Les représentations utilisent aussi les observations non annotées d’Amsterdam. Ce protocole est transductif et les tirages ne réservent aucun bloc spatial.

| Pixels par classe | V24 | V26 | Écart-type V26 | Gain en points |
|---:|---:|---:|---:|---:|
| 5 | 0,6075 | 0,6156 | 0,0516 | +0,81 |
| 10* | 0,6415 | 0,6519 | 0,0416 | +1,04 |
| 25 | 0,7150 | 0,7206 | 0,0187 | +0,56 |
| 50 | 0,7369 | 0,7430 | 0,0104 | +0,61 |
| 100 | 0,7642 | 0,7706 | 0,0083 | +0,63 |
| 200 | 0,7894 | 0,7939 | 0,0049 | +0,46 |

\* Budget exploratoire ajouté au notebook. Pour chaque budget, dix essais appariés figurent dans [history.json](../reports/history.json), dans l’ordre V24 puis V26. Les moyennes, écarts-types et gains ont été repris du journal original, chaque valeur arrondie indépendamment à quatre décimales. L’amélioration moyenne ne garantit pas un gain à chaque essai.

![Gain par budget sur les tirages historiques](../reports/history.png)

### Relecture des archives

Les deux notebooks `archive_*` sont des versions de recherche nettoyées. La partie commune du kit a été réécrite pour reconstruire les 60 variables initiales. Les extensions conservent les conventions historiques, dont certaines fenêtres se terminent en 2024. Les résultats de l’époque ne doivent pas être attribués au modèle compact.

1. Avec les deux fichiers locaux, lancer `archive_preparation_v26.ipynb` dans l’environnement du projet. Il produit dans `data/preprocessed/` le pickle et les séries temporelles. Charger exclusivement le pickle produit localement.
2. Ouvrir `archive_transfert_v26.ipynb` dans un noyau neuf. L’expérience complète permet une branche neuronale avec PyTorch pour les petits budgets. Cette dépendance facultative ne fait pas partie du modèle compact. Conserver la configuration et la graine pour étudier les tirages historiques.
3. Lors de la restructuration, un essai de fonctionnement a été exécuté sur 400 pixels réels par ville, cinq annotations par classe et un tirage, branche neuronale désactivée. Les 60 essais historiques n’ont pas été recalculés. Les poids intermédiaires de cette chaîne ne sont pas fournis.

### Pistes écartées

L’archive locale contient aussi une [solution externe étudiée](https://huggingface.co/Karar-git/hack4dev-building-age-winners). Le modèle et les tables préparées de cette référence ne sont pas utilisés dans le pipeline publié. Un autre essai local avec cinq arbres avait amélioré le score interne sur un sous-ensemble de Madrid, sans gain moyen à Amsterdam. Ces essais, le sujet et les modèles antérieurs restent disponibles dans l’archive locale à des fins de traçabilité.
