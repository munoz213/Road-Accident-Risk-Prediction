# 🛣️ Road Accident Risk Prediction

A supervised machine learning project (regression) that predicts road accident risk scores (`accident_risk`) from physical and contextual road features. Built as a Kaggle notebook.

---

## 📋 Description du problème

L'objectif est de prédire un score de risque d'accident continu entre 0 et 1 pour chaque route du jeu de test, à partir de variables décrivant :

- la géométrie de la route (nombre de voies, courbure, limitation de vitesse)
- les conditions environnementales (météo, éclairage, période)
- le contexte (route publique, présence de panneaux, vacances scolaires)
- l'historique (nombre d'accidents déclarés)

---

## 📁 Structure du projet

```
ds52-mini-project.ipynb     # Notebook principal
submission.csv              # Fichier de soumission généré
```

**Données attendues (Kaggle) :**

```
/kaggle/input/datasets/munozz/risk-roads/train.csv
/kaggle/input/datasets/munozz/risk-roads/test.csv
```

---

## ⚙️ Pipeline ML

### 1. Chargement & EDA
- Inspection des types, valeurs manquantes et doublons
- Distribution de la cible et test de normalité (Shapiro-Wilk)
- Analyse des variables catégorielles, numériques et booléennes vs la cible
- Heatmap de corrélation

### 2. Feature Engineering
À partir des 4 variables numériques de base, ~20 nouvelles features sont créées :

| Type | Exemples |
|---|---|
| Interactions physiques | `curv_speed`, `speed_x_lanes`, `curv_x_acc` |
| Ratios | `acc_per_lane`, `curv_per_lane`, `risk_density` |
| Transformations log | `curv_log`, `speed_log`, `acc_log` |
| Flags binaires | `sharp_curve`, `high_speed`, `critical_zone` |
| Polynômes | `poly_mix1`, `poly_mix2` |

### 3. Préprocessing
- `OneHotEncoder` sur les 4 variables catégorielles (`road_type`, `lighting`, `weather`, `time_of_day`)
- `StandardScaler` pour les modèles linéaires et KNN
- Le tout encapsulé dans des `Pipeline` scikit-learn

### 4. Comparaison de modèles (5-Fold CV, RMSE)

| Modèle | Description |
|---|---|
| Ridge, Lasso, ElasticNet | Baselines linéaires régularisées |
| HuberRegressor | Robustesse aux outliers |
| KNN | Basé sur la similarité locale |
| ExtraTrees | Forêts aléatoires extrêmes |
| HistGradientBoosting | Boosting rapide (style LightGBM natif sklearn) |
| **XGBoost** | Meilleur modèle — boosting avec régularisation |
| LightGBM | Alternative rapide au XGBoost |

### 5. Tuning (RandomizedSearchCV)
Optimisation de XGBoost sur 20 combinaisons aléatoires de hyperparamètres :
`n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, `reg_alpha`, `reg_lambda`, `min_child_weight`

### 6. Évaluation finale
Métriques sur le jeu d'entraînement : RMSE, MAE, R²  
Visualisations : True vs Predicted, distribution des résidus

---

## 🔧 Dépendances

```bash
pip install numpy pandas scipy matplotlib seaborn scikit-learn xgboost lightgbm
```

| Bibliothèque | Usage |
|---|---|
| `pandas` / `numpy` | Manipulation des données |
| `scipy` | Test de normalité |
| `matplotlib` / `seaborn` | Visualisations |
| `scikit-learn` | Pipelines, modèles, CV, métriques |
| `xgboost` | Modèle principal |
| `lightgbm` | Modèle comparatif |

---

## 🚀 Reproduction

1. Charger le notebook sur Kaggle avec le dataset `munozz/risk-roads`
2. Exécuter les cellules dans l'ordre (1 → 9)
3. Le fichier `submission.csv` est généré dans `/kaggle/working/`

---

## 📊 Métrique cible

**RMSE** (Root Mean Squared Error) — évaluée en validation croisée 5 folds, sur des prédictions clippées dans `[0, 1]`.
