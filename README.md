# OTTO Recommender System : recommandation par co-visitation

Solution au challenge Kaggle [OTTO – Multi-Objective Recommender System](https://www.kaggle.com/competitions/otto-recommender-system). À partir des événements d'une session e-commerce (clics, ajouts au panier, commandes), le modèle prédit les **20 articles** les plus probables pour chacune des trois actions futures.

L'approche repose sur des **matrices de co-visitation** construites avec [Polars](https://pola.rs/). Elle est simple, sans réseau de neurones, et tient en mémoire sur un notebook Kaggle.

![Graphical Abstract](graphical_abstract-1.png)

> Version vectorielle : [`graphical_abstract.pdf`](graphical_abstract.pdf) · source LaTeX/TikZ : [`graphical_abstract.tex`](graphical_abstract.tex)

---

## Résultats (validation locale)

| Modèle                          | Clicks | Carts  | Orders | **Score pondéré** |
|---------------------------------|:------:|:------:|:------:|:-----------------:|
| Baseline (récents + populaires) | 0.3269 | 0.3112 | 0.5742 | 0.4706            |
| **Co-visitation**               | **0.5229** | **0.4018** | **0.6459** | **0.5604** |
| Gain                            | +0.1960 | +0.0906 | +0.0717 | **+0.0898 (+19 %)** |

Métrique : `Recall@20` par type d'action, puis score pondéré  
`0.10 × clicks + 0.30 × carts + 0.60 × orders`.

---

## Principe du pipeline

1. **Données brutes** : `train.jsonl` et `test.jsonl`. Une session est une liste d'événements `(aid, ts, type)` avec `type ∈ {clicks, carts, orders}`.
2. **Prétraitement** : lecture JSONL ligne par ligne, aplatissement (1 ligne = 1 événement), écriture en **Parquet par blocs de 100 000 sessions**, puis relecture Polars en types compacts (`Int32` / `Int64` / `Int8`). La conversion n'est faite qu'une fois (fichier témoin `_OK`).
3. **Découpage temporel** (mode `valid`) : coupure à `t_max − 7 jours`. Les sessions démarrées après la coupure servent de validation, avec un point de coupure aléatoire par session (au moins 1 événement visible et 1 caché). Les événements cachés ne sont **jamais** utilisés pour construire le modèle (pas de fuite de données). En mode `submit`, l'historique est le train complet et la cible est le test.
4. **Matrices de co-visitation** : trois matrices, chacune limitée aux **20 meilleurs voisins** par article.

   | Matrice    | Fenêtre | Pondération                                             |
   |------------|---------|---------------------------------------------------------|
   | `clicks`   | 24 h    | croît avec la récence de la paire (de 1 à 4)            |
   | `buys`     | 24 h    | selon le type du voisin : clic = 1, panier = 6, commande = 3 |
   | `buy2buy`  | 14 jours| 1, uniquement paniers et commandes                      |

   Seuls les 30 derniers événements de chaque session sont conservés, et le calcul est découpé en 8 parties pour limiter la mémoire.
5. **Génération des prédictions** : pour chaque session,
   - les articles **déjà vus** reçoivent le score `poids(type) / √(1 + rang)` (les actions récentes comptent plus) ;
   - les **voisins co-visités** sont ajoutés avec des poids normalisés : `clicks` utilise la matrice `clicks`, `carts` et `orders` utilisent `buys` + `buy2buy` ;
   - priorité aux articles vus, puis aux voisins, triés par score ;
   - complétion avec les **articles populaires** de la dernière semaine pour atteindre 20.
6. **Sortie** : `submission.csv` (`session_type`, `labels`) et évaluation `Recall@20` en mode validation.

---

## Utilisation

### Prérequis

- Python 3.10+
- `polars`, `numpy`
- Les données du challenge, disponibles sur Kaggle (`/kaggle/input/competitions/otto-recommender-system`)

```bash
pip install polars numpy
```

### Exécution sur Kaggle

1. Ajouter la compétition OTTO au notebook.
2. Exécuter la **cellule baseline** : conversion en Parquet, découpage, fonctions utilitaires (`predict`, `evaluate`, `write_submission`).
3. Exécuter la **cellule co-visitation**.
4. Choisir le mode dans chaque cellule (`MODE` et `MODE_COVIS`) :
   - `"valid"` : validation locale, affiche les `Recall@20` et le score pondéré ;
   - `"submit"` : prédiction sur le test et génération de `submission.csv`.

### Paramètres principaux

| Paramètre       | Valeur par défaut | Rôle                                              |
|-----------------|:-----------------:|---------------------------------------------------|
| `PARTS`         | 8                 | découpage du calcul des matrices (à augmenter si la mémoire sature) |
| `SESSION_CHUNK` | 500 000           | taille des blocs de sessions pour les jointures   |
| `TOPK`          | 20                | nombre de voisins conservés par article           |
| `WEIGHTS`       | 0.10 / 0.30 / 0.60| poids de la métrique (clicks / carts / orders)    |

---

## Pistes d'amélioration

- Ajouter un **second niveau de classement** (LightGBM / XGBoost) sur les candidats générés.
- Enrichir les candidats avec des **embeddings** d'articles (Word2Vec sur les sessions).
- Ajuster les fenêtres temporelles et les poids par type d'action.
- Utiliser davantage que les 30 derniers événements, si la mémoire le permet.

---

## Références

- Compétition : [OTTO – Multi-Objective Recommender System (Kaggle)](https://www.kaggle.com/competitions/otto-recommender-system)
- Librairie : [Polars](https://pola.rs/)
