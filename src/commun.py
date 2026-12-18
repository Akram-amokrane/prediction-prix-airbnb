"""
Fonctions communes du projet Airbnb.

Pour l'instant : les fonctions de nettoyage et de création de variables.
Elles sont ici (et pas dans le notebook) pour que le notebook 02 ET l'application
utilisent exactement le même code.

Chaque fonction travaille ligne par ligne : elle ne regarde ni les autres annonces
ni le prix. On peut donc les appliquer avant de séparer train et test, sans fuite de données.
"""

import json

import numpy as np
import pandas as pd

# Centre de chaque ville (latitude, longitude)
CENTRES = {
    "Paris": (48.8566, 2.3522),        # Hôtel de Ville
    "Lyon": (45.7578, 4.8320),         # Place Bellecour
    "Bordeaux": (44.8412, -0.5740),    # Place de la Bourse
    "Pays basque": (43.4832, -1.5586), # Biarritz (le centre touristique, sur la côte)
}

# Équipements importants : nom de la nouvelle colonne -> mot à chercher dans le nom de l'équipement
EQUIPEMENTS = {
    "has_ac": "air conditioning",
    "has_pool": "pool",
    "has_elevator": "elevator",
    "has_dishwasher": "dishwasher",
    "has_washer": "washer",
    "has_parking": "parking",
    "has_hot_tub": "hot tub",
    "has_balcony": "balcony",
    "has_view": "view",
    "has_gym": "gym",
    "has_tv": "tv",
    "has_workspace": "workspace",
}

# Mots qui contiennent le mot cherché mais qui ne sont pas le bon équipement
FAUX_AMIS = {
    "has_pool": ["pool table", "pool view"],   # un billard ou une vue sur piscine, ce n'est pas une piscine
    "has_washer": ["dishwasher"],              # un lave-vaisselle n'est pas un lave-linge
}


def nettoyer_prix(serie):
    """Transforme le texte "$1,234.50" en nombre 1234.5."""
    texte = serie.astype(str).str.replace(r"[^0-9.]", "", regex=True)
    return pd.to_numeric(texte, errors="coerce")


def extraire_salles_de_bain(texte):
    """
    À partir de bathrooms_text, renvoie 2 colonnes :
    - bathrooms   : le nombre de salles de bain ("1.5 baths" -> 1.5, "Half-bath" -> 0.5)
    - bath_shared : 1 si la salle de bain est partagée, sinon 0
    """
    nombre = texte.str.extract(r"(\d+(?:\.\d+)?)")[0].astype(float)
    demi = texte.str.contains("half", case=False, na=False)
    nombre = nombre.mask(demi & nombre.isna(), 0.5)
    nombre = nombre.mask(texte.str.contains("no bathroom", case=False, na=False), 0)
    partagee = texte.str.contains("shared", case=False, na=False).astype(int)
    return nombre, partagee


def ajouter_equipements(df):
    """
    À partir de la colonne amenities (une liste écrite en texte), ajoute :
    - n_amenities : le nombre d'équipements
    - une colonne 0/1 par équipement important (has_ac, has_pool, ...)
    """
    df = df.copy()
    listes = df["amenities"].apply(lambda s: [e.lower() for e in json.loads(s)] if isinstance(s, str) else [])
    df["n_amenities"] = listes.apply(len)

    for colonne, mot in EQUIPEMENTS.items():
        exclus = FAUX_AMIS.get(colonne, [])
        df[colonne] = listes.apply(
            lambda liste: int(any(mot in e and not any(x in e for x in exclus) for e in liste))
        )
    return df


def distance_centre(df):
    """Distance en km entre le logement et le centre de sa ville (formule de Haversine)."""
    lat_centre = df["city"].map(lambda v: CENTRES[v][0])
    lon_centre = df["city"].map(lambda v: CENTRES[v][1])

    lat1, lon1 = np.radians(df["latitude"]), np.radians(df["longitude"])
    lat2, lon2 = np.radians(lat_centre), np.radians(lon_centre)

    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))   # 6371 km = rayon de la Terre


def type_licence(serie):
    """Range la colonne license dans 4 catégories simples."""
    texte = serie.astype(str)
    resultat = pd.Series("numero", index=serie.index)          # un numéro d'enregistrement
    resultat[serie.isna()] = "aucune"
    resultat[texte.str.contains("mobility", case=False)] = "bail_mobilite"
    resultat[texte.str.contains("exempt", case=False)] = "exemption"
    return resultat


def regrouper_rares(serie, valeurs_gardees):
    """Garde les valeurs de la liste et remplace toutes les autres par "Other"."""
    return serie.where(serie.isin(valeurs_gardees), "Other")


# --- Le texte des annonces et la liste complète des équipements -------------------

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

COLONNES_TEXTE = ["texte", "equipements"]


def assembler_texte(titre, description):
    """Colle le titre et la description d'une annonce en un seul texte."""
    return titre.fillna("") + " . " + description.fillna("")


def liste_equipements(texte):
    """Transforme le texte '["Wifi", "Kitchen"]' en liste ['wifi', 'kitchen']."""
    return [e.lower() for e in json.loads(texte)]


def vectoriseur_texte(nb_mots=3000):
    """
    Transforme la colonne `texte` en colonnes de nombres (TF-IDF).

    On garde les `nb_mots` mots (ou paires de mots) les plus fréquents. Pour chaque annonce,
    un mot a un nombre plus grand s'il est présent dans l'annonce et rare dans les autres.
    À mettre dans un ColumnTransformer :  ("texte", vectoriseur_texte(), "texte")
    """
    return TfidfVectorizer(max_features=nb_mots, min_df=20, ngram_range=(1, 2), sublinear_tf=True)


def vectoriseur_equipements(nb_equipements=150):
    """
    Transforme la colonne `equipements` en colonnes 0/1 : une par équipement,
    pour les `nb_equipements` équipements les plus fréquents.
    À mettre dans un ColumnTransformer :  ("equipements", vectoriseur_equipements(), "equipements")
    """
    return CountVectorizer(tokenizer=liste_equipements, lowercase=False, token_pattern=None,
                           max_features=nb_equipements, binary=True)


# --- Les photos des annonces ---------------------------------------------------------

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

NB_NOMBRES_PHOTO = 128
COLONNES_PHOTOS = [f"photo_{i:03d}" for i in range(NB_NOMBRES_PHOTO)]


class ScorePhoto(BaseEstimator, TransformerMixin):
    """
    Transforme les 128 colonnes d'une photo en UNE seule colonne : un score entre 0 et 1
    qui dit si la photo ressemble à celle d'un logement cher.

    Comment ça marche :
    - Les logements « chers » sont les `part_chers` les plus chers du train (15 % par défaut,
      ce qui correspond à peu près aux logements à plus de 400 € la nuit).
    - Un classifieur (régression logistique) apprend à les reconnaître à partir de la photo.
      `class_weight="balanced"` donne le même poids total aux logements chers et aux autres,
      comme si on avait autant de photos des deux.
    - Pas de fuite de données : pendant l'entraînement, le score d'une annonce est donné par un
      classifieur qui n'a PAS vu cette annonce (on coupe le train en 5, comme une validation croisée).
    - Une annonce sans photo reçoit le score moyen.

    À mettre dans un ColumnTransformer :  ("photo", ScorePhoto(), COLONNES_PHOTOS)
    """

    def __init__(self, part_chers=0.15, C=0.02):
        self.part_chers = part_chers
        self.C = C

    def _classifieur(self):
        return make_pipeline(StandardScaler(),
                             LogisticRegression(C=self.C, max_iter=300, class_weight="balanced"))

    def _preparer(self, X, y):
        X = np.asarray(X, dtype="float32")
        y = np.asarray(y, dtype=float).ravel()
        a_photo = ~np.isnan(X).any(axis=1)
        cher = y > np.quantile(y, 1 - self.part_chers)
        return X, cher, a_photo

    def fit(self, X, y):
        X, cher, a_photo = self._preparer(X, y)
        self.classifieur_ = self._classifieur().fit(X[a_photo], cher[a_photo])
        self.score_moyen_ = float(self.classifieur_.predict_proba(X[a_photo])[:, 1].mean())
        return self

    def fit_transform(self, X, y):
        from sklearn.model_selection import KFold

        self.fit(X, y)
        X, cher, a_photo = self._preparer(X, y)
        scores = np.full(len(X), self.score_moyen_)
        lignes = np.flatnonzero(a_photo)
        for apprendre, noter in KFold(5, shuffle=True, random_state=0).split(lignes):
            modele = self._classifieur().fit(X[lignes[apprendre]], cher[lignes[apprendre]])
            scores[lignes[noter]] = modele.predict_proba(X[lignes[noter]])[:, 1]
        return scores.reshape(-1, 1)

    def transform(self, X):
        X = np.asarray(X, dtype="float32")
        a_photo = ~np.isnan(X).any(axis=1)
        scores = np.full(len(X), self.score_moyen_)
        if a_photo.any():
            scores[a_photo] = self.classifieur_.predict_proba(X[a_photo])[:, 1]
        return scores.reshape(-1, 1)

    def get_feature_names_out(self, input_features=None):
        return np.array(["score_photo"])


# ---------------------------------------------------------------------------
# Fonctions communes pour les modèles : mêmes données, même découpage,
# même façon de calculer les scores pour toute l'équipe.
# ---------------------------------------------------------------------------

from datetime import datetime
from pathlib import Path

from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate, train_test_split

ROOT = Path(__file__).resolve().parents[1]
FICHIER_DONNEES = ROOT / "data" / "processed" / "listings_clean.csv"
FICHIER_TEXTE = ROOT / "data" / "processed" / "listings_texte.csv.gz"
FICHIER_PHOTOS = ROOT / "data" / "processed" / "listings_photos.npz"
FICHIER_SCORES = ROOT / "resultats" / "scores.csv"

CIBLE = "price"
GRAINE = 42   # le même hasard pour tout le monde (random_state)


def charger_donnees(avec_texte=False, avec_photos=False):
    """
    Lit le fichier nettoyé créé par le notebook 02.

    avec_texte=True ajoute 2 colonnes de texte (voir COLONNES_TEXTE) :
    - texte       : le titre + la description de l'annonce
    - equipements : la liste complète des équipements
    Ces colonnes ne sont pas des nombres : il faut les transformer avec
    vectoriseur_texte() et vectoriseur_equipements() dans le pipeline.

    avec_photos=True ajoute 128 colonnes (voir COLONNES_PHOTOS) qui résument la photo
    principale de l'annonce. Elles sont vides (NaN) si l'annonce n'a pas de photo.
    À utiliser avec ScorePhoto() dans le pipeline, pas directement.
    """
    df = pd.read_csv(FICHIER_DONNEES)
    if avec_texte:
        texte = pd.read_csv(FICHIER_TEXTE, keep_default_na=False)
        assert len(texte) == len(df), "Les deux fichiers n'ont pas le même nombre de lignes : relancer le notebook 02."
        df[COLONNES_TEXTE] = texte[COLONNES_TEXTE]
    if avec_photos:
        z = np.load(FICHIER_PHOTOS)
        photos = pd.DataFrame(z["photos"].astype("float32"), index=z["lignes"], columns=COLONNES_PHOTOS)
        df = df.join(photos)   # les annonces sans photo restent vides
    return df


def decouper(df, enlever_extremes=True):
    """
    Sépare les données en train (80 %) et test (20 %).

    - Le découpage est toujours le même (GRAINE = 42).
    - Chaque ville garde la même proportion dans le train et dans le test (stratify).
    - Les prix extrêmes sont enlevés du TRAIN seulement : dans chaque ville, on enlève
      le 1 % le moins cher et le 1 % le plus cher. Le test n'est pas touché.

    Renvoie : X_train, X_test, y_train, y_test
    """
    train, test = train_test_split(df, test_size=0.2, random_state=GRAINE, stratify=df["city"])

    if enlever_extremes:
        bas = train.groupby("city")[CIBLE].transform(lambda p: p.quantile(0.01))
        haut = train.groupby("city")[CIBLE].transform(lambda p: p.quantile(0.99))
        train = train[(train[CIBLE] >= bas) & (train[CIBLE] <= haut)]

    return train.drop(columns=CIBLE), test.drop(columns=CIBLE), train[CIBLE], test[CIBLE]


def evaluer(y_vrai, y_pred):
    """Calcule les 3 scores (en euros pour MAE et RMSE)."""
    return {
        "mae": round(float(mean_absolute_error(y_vrai, y_pred)), 2),
        "rmse": round(float(root_mean_squared_error(y_vrai, y_pred)), 2),
        "r2": round(float(r2_score(y_vrai, y_pred)), 4),
    }


def valider(modele, X_train, y_train, n_jobs=None):
    """
    Validation croisée en 5 parties sur le train (le test n'est jamais utilisé ici).
    Renvoie la moyenne des 3 scores : c'est ce qu'on compare entre les modèles.

    n_jobs=5 entraîne les 5 parties en même temps (plus rapide pour les modèles lents).
    Les scores sont exactement les mêmes.
    """
    plis = KFold(n_splits=5, shuffle=True, random_state=GRAINE)
    cv = cross_validate(
        modele, X_train, y_train, cv=plis, n_jobs=n_jobs,
        scoring={"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"},
    )
    return {
        "mae": round(float(-cv["test_mae"].mean()), 2),
        "rmse": round(float(-cv["test_rmse"].mean()), 2),
        "r2": round(float(cv["test_r2"].mean()), 4),
    }


def enregistrer_score(modele, auteur, scores, parametres="", evaluation="cv"):
    """
    Ajoute une ligne dans resultats/scores.csv.

    modele      : nom du modèle, ex. "Random Forest"
    auteur      : "Akram", "Yasser" ou "Mohamed"
    scores      : le dictionnaire renvoyé par valider() ou evaluer()
    parametres  : les réglages importants, ex. "n_estimators=300, max_depth=20"
    evaluation  : "cv" (validation croisée sur le train) ou "test" (finale seulement)
    """
    ligne = pd.DataFrame([{
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "auteur": auteur,
        "modele": modele,
        "parametres": parametres,
        "evaluation": evaluation,
        **scores,
    }])
    FICHIER_SCORES.parent.mkdir(exist_ok=True)

    if FICHIER_SCORES.exists():
        tableau = pd.read_csv(FICHIER_SCORES, keep_default_na=False)
        # Si on relance le même essai, on remplace l'ancienne ligne au lieu d'en ajouter une
        meme = (
            (tableau["auteur"] == auteur) & (tableau["modele"] == modele)
            & (tableau["parametres"] == parametres) & (tableau["evaluation"] == evaluation)
        )
        tableau = pd.concat([tableau[~meme], ligne], ignore_index=True)
    else:
        tableau = ligne

    tableau.to_csv(FICHIER_SCORES, index=False)
    return tableau.sort_values("mae").reset_index(drop=True)
