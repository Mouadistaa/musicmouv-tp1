# tp1_musicmouv.py
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score

# ---------- Paramètres ----------
DATA_PATH = os.path.join(os.path.dirname(__file__), "all_features_and_emotions.csv")

# ---------- Utilitaires ----------
def ensure_cols(df, cols):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes: {missing}")

def micro_precision(y_true, y_pred):
    return precision_score(y_true, y_pred, average="micro")

def cv_scores(model, X, y, n_splits=5, seed=42):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = []
    for tr, te in kf.split(X):
        model.fit(X.iloc[tr], y.iloc[tr])
        pred = model.predict(X.iloc[te])
        scores.append(micro_precision(y.iloc[te], pred))
    return scores, float(np.mean(scores)), float(np.std(scores))

def run_and_print(title, model, X, y):
    scores, mean_, std_ = cv_scores(model, X, y)
    print(f"{title} -> scores: {np.round(scores,3)} | mean={mean_:.4f} | std={std_:.4f}")
    return mean_

# ---------- 0) Chargement ----------
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"⚠️ Fichier introuvable : {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

print("Aperçu du dataset :", df.head())
print("Valeurs uniques dans emotion :", df["emotion"].unique())

# 1) Distribution des émotions
plt.figure(figsize=(7,4))
df["emotion"].value_counts().plot(kind="bar", color="#4e79a7")
plt.title("Distribution des émotions")
plt.xlabel("Émotion")
plt.ylabel("Nombre de passations")
plt.tight_layout()
plt.show()

# 2) Distribution des chansons
df["song_id"] = df["artist_name"].astype(str) + " - " + df["track_name"].astype(str)
song_counts = df["song_id"].value_counts()
occurrence_counts = song_counts.value_counts().sort_index()
plt.figure(figsize=(7,4))
occurrence_counts.plot(kind="bar", color="#59a14f")
plt.title("Titres apparaissant 1, 2 ou 3 fois")
plt.xlabel("Nombre d'apparitions")
plt.ylabel("Nombre de titres")
plt.tight_layout()
plt.show()

# 3) Scatter: chansons apparaissant 3 fois
songs_3x = song_counts[song_counts == 3].index
subset_3x = df[df["song_id"].isin(songs_3x)]
counts_emo_song = subset_3x.groupby(["song_id", "emotion"]).size().reset_index(name="count")
plt.figure(figsize=(8,4))
for song in songs_3x:
    data = counts_emo_song[counts_emo_song["song_id"] == song]
    plt.scatter(data["emotion"], [song]*len(data), s=data["count"]*220, alpha=0.7, label=song)
plt.title("Émotions induites pour les chansons (3 apparitions)")
plt.xlabel("Émotion")
plt.ylabel("Chanson")
plt.legend(loc="best", fontsize=8)
plt.tight_layout()
plt.show()

# 4) Heatmap Spearman
quant_music = ['danceability','energy','loudness','speechiness','accousticness',
               'instrumentalness','liveness','valence','tempo']
quant_cols = [c for c in df.columns if c.startswith("EDA") or c.startswith("HRV")] + \
             [c for c in quant_music if c in df.columns]
num_cols = [c for c in quant_cols if pd.api.types.is_numeric_dtype(df[c])]
corr = df[num_cols].corr(method="spearman")
plt.figure(figsize=(12,10))
sns.heatmap(corr, cmap="coolwarm", center=0, linewidths=0.2)
plt.title("Corrélations (Spearman) des caractéristiques quantitatives")
plt.tight_layout()
plt.show()

# 5) Filtrage des émotions (joie/tension -> auto-détection)
# Normaliser en minuscule
df["emotion_norm"] = df["emotion"].str.lower().str.strip()
unique_emotions = df["emotion_norm"].unique()
print("Étiquettes normalisées dans le dataset :", unique_emotions)

# Chercher automatiquement 'joie' et 'tension'
targets = []
for emo in unique_emotions:
    if "joie" in emo or "joy" in emo:
        targets.append(emo)
    if "tension" in emo:
        targets.append(emo)

if not targets:
    raise ValueError("Impossible de trouver des émotions proches de 'joie' ou 'tension'.")

filtered = df[df["emotion_norm"].isin(targets)].copy()
X_all = filtered[num_cols].copy()
y = filtered["emotion_norm"].copy()

print(f"Filtrage -> {len(filtered)} lignes retenues, classes : {y.unique()}")

# 6) Préparer KFold
kf = KFold(n_splits=5, shuffle=True, random_state=42)

# ---------- 2) Modèles ----------

# A) Arbre de décision profondeur=3
dt_all = DecisionTreeClassifier(max_depth=3, criterion="entropy", random_state=42)
dt_all.fit(X_all, y)
plt.figure(figsize=(16,8))
plot_tree(dt_all, feature_names=X_all.columns, class_names=dt_all.classes_, filled=True, rounded=True)
plt.title("Arbre de décision (profondeur 3, entropie)")
plt.tight_layout()
plt.show()

# B) Validation croisée: DecisionTree
dt_cv = DecisionTreeClassifier(max_depth=3, criterion="entropy", random_state=42)
run_and_print("CV DecisionTree (toutes variables)", dt_cv, X_all, y)

# C) Validation croisée: RandomForest
rf_cv = RandomForestClassifier(n_estimators=100, random_state=42)
run_and_print("CV RandomForest (toutes variables)", rf_cv, X_all, y)

# D) Variantes: physiologiques vs musicales
physio_vars = [c for c in X_all.columns if c.startswith("EDA") or c.startswith("HRV")]
music_vars = [c for c in X_all.columns if c in quant_music]

X_phys = filtered[physio_vars].copy()
X_mus = filtered[music_vars].copy()

run_and_print("CV DecisionTree (physio)", DecisionTreeClassifier(max_depth=3, criterion="entropy", random_state=42), X_phys, y)
run_and_print("CV DecisionTree (musique)", DecisionTreeClassifier(max_depth=3, criterion="entropy", random_state=42), X_mus, y)
run_and_print("CV RandomForest (physio)", RandomForestClassifier(n_estimators=100, random_state=42), X_phys, y)
run_and_print("CV RandomForest (musique)", RandomForestClassifier(n_estimators=100, random_state=42), X_mus, y)

# E) Sélection de variables (anti-colinéarité)
example_feats = ['EDA Phasic Number of Peaks', 'danceability', 'speechiness']
example_feats = [f for f in example_feats if f in X_all.columns]
if len(example_feats) >= 2:
    run_and_print(f"CV RandomForest (exemple {example_feats})",
                  RandomForestClassifier(n_estimators=100, random_state=42),
                  filtered[example_feats], y)

abs_corr = corr.abs()
variances = X_all.var().sort_values(ascending=False)
candidate_order = list(variances.index)
selected = []
for c in candidate_order:
    if len(selected) >= 8:
        break
    if all(abs_corr.loc[c, s] < 0.6 for s in selected):
        selected.append(c)

if len(selected) >= 3:
    print(f"Features sélectionnées (anti-colinéarité): {selected}")
    best_mean = -1.0
    best_subset = None
    for k in range(3, min(6, len(selected))+1):
        subset = selected[:k]
        mean_ = run_and_print(f"CV RandomForest (subset k={k})",
                              RandomForestClassifier(n_estimators=100, random_state=42),
                              filtered[subset], y)
        if mean_ > best_mean:
            best_mean, best_subset = mean_, subset
    print(f"Meilleur subset={best_subset} | mean={best_mean:.4f}")
