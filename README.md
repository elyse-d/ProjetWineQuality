# Wine Quality Prediction — Data Science Pipeline

## 🇬🇧 English

### Overview
This project predicts red wine quality from its physicochemical properties (acidity, alcohol, sugar, pH, etc.) using the UCI Wine Quality dataset (1,599 red wines, 11 features, quality scores from 3 to 8).

### Pipeline
1. **Exploratory Data Analysis (EDA)** — distributions, class imbalance analysis (most wines are rated 5–6), correlation heatmap (alcohol is the feature most correlated with quality).
2. **Data cleaning** — no missing values in this dataset, but ~240 duplicated rows were detected and removed.
3. **Problem framing** — the quality score is binarized into a classification target: "good" wine (quality ≥ 7) vs "not good".
4. **Preprocessing** — train/test split (80/20, stratified) and feature standardization with `StandardScaler`.
5. **Dimensionality reduction** — PCA to analyze explained variance and visualize the data in 2D.
6. **Supervised learning** — comparison of Logistic Regression, Decision Trees (Gini and Entropy criteria) and SVM, using 5-fold cross-validation. F1-score is used instead of accuracy because of class imbalance.
7. **Unsupervised learning** — K-Means clustering (number of clusters chosen with the elbow method) and DBSCAN, then comparison of clusters with actual quality labels.
8. **Final model** — a Multi-Layer Perceptron (MLP) classifier, compared against the previous models.

### Tech stack
Python, Pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Jupyter.

### How to run
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
jupyter notebook wine_analysis.ipynb
```

### Key takeaways
- Class imbalance makes accuracy misleading; F1-score gives a fairer evaluation.
- Feature scaling is essential for SVM, PCA and neural networks.
- Alcohol content is the strongest single predictor of wine quality in this dataset.

---

## 🇫🇷 Français

### Présentation
Ce projet prédit la qualité de vins rouges à partir de leurs propriétés physico-chimiques (acidité, alcool, sucre, pH, etc.) avec le dataset UCI Wine Quality (1 599 vins rouges, 11 variables, notes de qualité de 3 à 8).

### Pipeline
1. **Analyse exploratoire (EDA)** — distributions, analyse du déséquilibre des classes (la plupart des vins sont notés 5–6), heatmap de corrélation (l'alcool est la variable la plus corrélée à la qualité).
2. **Nettoyage des données** — pas de valeurs manquantes dans ce dataset, mais ~240 lignes dupliquées détectées et supprimées.
3. **Formulation du problème** — la note de qualité est binarisée en cible de classification : vin « bon » (qualité ≥ 7) vs « pas bon ».
4. **Prétraitement** — séparation train/test (80/20, stratifiée) et standardisation des variables avec `StandardScaler`.
5. **Réduction de dimension** — PCA pour analyser la variance expliquée et visualiser les données en 2D.
6. **Apprentissage supervisé** — comparaison de la régression logistique, des arbres de décision (critères Gini et Entropie) et du SVM, avec validation croisée à 5 plis. Le F1-score est utilisé à la place de l'accuracy à cause du déséquilibre des classes.
7. **Apprentissage non supervisé** — clustering K-Means (nombre de clusters choisi avec la méthode du coude) et DBSCAN, puis comparaison des clusters avec les vraies notes de qualité.
8. **Modèle final** — un perceptron multicouche (MLP), comparé aux modèles précédents.

### Technologies
Python, Pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Jupyter.

### Lancer le projet
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
jupyter notebook wine_analysis.ipynb
```

### Points clés
- Le déséquilibre des classes rend l'accuracy trompeuse ; le F1-score donne une évaluation plus juste.
- La mise à l'échelle des variables est indispensable pour le SVM, la PCA et les réseaux de neurones.
- Le taux d'alcool est le meilleur prédicteur individuel de la qualité dans ce dataset.
