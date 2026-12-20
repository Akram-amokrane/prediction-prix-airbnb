"""
Le catalogue des modèles de l'équipe.

Chaque modèle est reconstruit ici avec exactement les réglages retenus dans les notebooks
(03 et 06 pour Akram, 04 pour Yasser, 05 pour Mohamed). Le script `src/entrainer.py`
les entraîne sur tout le train et les enregistre dans `models/`. L'application les recharge.

Pourquoi un fichier à part ? Un modèle enregistré avec joblib garde seulement le NOM de ses
classes et de ses fonctions. Pour le recharger, Python doit pouvoir les retrouver dans un
fichier du projet : elles ne peuvent donc pas rester dans un notebook.

Tous les modèles reçoivent le même tableau (les 45 variables + le texte + les photos) et
choisissent eux-mêmes les colonnes dont ils ont besoin.
"""

import numpy as np
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src.arbres_comparables import CombinaisonForets
from src.commun import (COLONNES_PHOTOS, COLONNES_TEXTE, GRAINE, ScorePhoto, vectoriseur_equipements,
                        vectoriseur_texte)

CATEGORIES = ["city", "neighbourhood_cleansed", "room_type", "property_type", "license_type"]

# Les 40 colonnes de nombres du fichier nettoyé (tout sauf les catégories, le texte et les photos)
NUMERIQUES = [
    "accommodates", "bedrooms", "beds", "bathrooms", "minimum_nights", "latitude", "longitude",
    "dist_centre_km", "n_amenities", "availability_365", "number_of_reviews", "number_of_reviews_ltm",
    "reviews_per_month", "review_scores_rating", "review_scores_accuracy", "review_scores_cleanliness",
    "review_scores_checkin", "review_scores_communication", "review_scores_location", "review_scores_value",
    "calculated_host_listings_count", "hosts_time_as_host_years", "host_is_superhost",
    "host_identity_verified", "host_has_profile_pic", "bath_shared", "location_mois", "has_reviews",
    "has_ac", "has_pool", "has_elevator", "has_dishwasher", "has_washer", "has_parking", "has_hot_tub",
    "has_balcony", "has_view", "has_gym", "has_tv", "has_workspace",
]

# Les colonnes très étalées (quelques valeurs énormes) : on les passe en log pour les modèles linéaires
ETALEES = ["accommodates", "bedrooms", "beds", "bathrooms", "minimum_nights", "dist_centre_km",
           "number_of_reviews", "number_of_reviews_ltm", "reviews_per_month", "calculated_host_listings_count"]

# Pour KNN : les colonnes qui comptent double (la taille et le lieu)
IMPORTANTES = ["accommodates", "bedrooms", "beds", "bathrooms", "latitude", "longitude", "dist_centre_km"]


# --- Les petites briques ---------------------------------------------------------------

class MedianeParVille(RegressorMixin, BaseEstimator):
    """Le score de référence : toujours prédire le prix médian de la ville."""

    def fit(self, X, y):
        self.medianes_ = y.groupby(X["city"]).median()
        self.mediane_globale_ = float(y.median())
        return self

    def predict(self, X):
        return X["city"].map(self.medianes_).fillna(self.mediane_globale_).to_numpy()


def multiplier(X, poids):
    return X * poids


def _log():
    return FunctionTransformer(np.log1p, feature_names_out="one-to-one")


def en_log(modele):
    """Le modèle apprend le log du prix, puis la prédiction est remise en euros automatiquement."""
    return TransformedTargetRegressor(regressor=modele, func=np.log1p, inverse_func=np.expm1)


# --- Akram : modèles linéaires, KNN, réseaux de neurones (notebooks 03 et 06) ----------

def preparation_lineaire(texte=False, photo=False, creux=False):
    """Valeurs manquantes -> médiane, mise à l'échelle, colonnes étalées en log, catégories en 0/1."""
    etapes = [
        ("numeriques", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
         [c for c in NUMERIQUES if c not in ETALEES]),
        ("etalees", make_pipeline(SimpleImputer(strategy="median"), _log(), StandardScaler()), ETALEES),
        ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=creux), CATEGORIES),
    ]
    if texte:
        etapes.append(("texte", vectoriseur_texte(), "texte"))
        etapes.append(("equipements", vectoriseur_equipements(), "equipements"))
    if photo:
        etapes.append(("photo", make_pipeline(ScorePhoto(), StandardScaler()), COLONNES_PHOTOS))
    return ColumnTransformer(etapes, sparse_threshold=1.0 if creux else 0.3)


def preparation_knn(poids=2):
    """Comme preparation_lineaire(), mais les colonnes IMPORTANTES sont multipliées par `poids`."""
    autres = [c for c in NUMERIQUES if c not in IMPORTANTES]
    fois = FunctionTransformer(multiplier, kw_args={"poids": poids}, feature_names_out="one-to-one")
    remplir, echelle = SimpleImputer(strategy="median"), StandardScaler()
    return ColumnTransformer([
        ("normales", make_pipeline(remplir, echelle), [c for c in autres if c not in ETALEES]),
        ("etalees", make_pipeline(remplir, _log(), echelle), [c for c in autres if c in ETALEES]),
        ("importantes", make_pipeline(remplir, echelle, fois), [c for c in IMPORTANTES if c not in ETALEES]),
        ("importantes_etalees", make_pipeline(remplir, _log(), echelle, fois),
         [c for c in IMPORTANTES if c in ETALEES]),
        ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORIES),
    ])


REGLAGES_RESEAU = dict(hidden_layer_sizes=(256, 128), alpha=0.1, learning_rate_init=0.0003,
                       early_stopping=True, max_iter=200)


def reseau(nombre=1, enrichi=False):
    """Un réseau de neurones, ou la moyenne de `nombre` réseaux. enrichi=True ajoute texte, équipements, photo."""
    if nombre == 1:
        mlp = MLPRegressor(random_state=1, **REGLAGES_RESEAU)
    else:
        mlp = VotingRegressor([(f"reseau_{i}", MLPRegressor(random_state=i, **REGLAGES_RESEAU))
                               for i in range(nombre)])
    cible = make_pipeline(FunctionTransformer(np.log1p, inverse_func=np.expm1), StandardScaler())
    preparation = preparation_lineaire(texte=enrichi, photo=enrichi, creux=enrichi)
    return TransformedTargetRegressor(regressor=make_pipeline(preparation, mlp), transformer=cible)


# --- Yasser : arbre de décision et forêts (notebook 04) --------------------------------

def preparation_arbres():
    """Médiane + indicateur de valeur manquante pour les nombres, une colonne 0/1 par catégorie."""
    return ColumnTransformer([
        ("nombres", SimpleImputer(strategy="median", add_indicator=True), NUMERIQUES),
        ("categories", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), CATEGORIES),
    ])


def pipeline_arbre(arbre):
    return Pipeline([("preparation", preparation_arbres()), ("arbre", arbre)])


# --- Mohamed : boosting (notebook 05) ---------------------------------------------------

def preparation_boosting():
    """Un numéro par catégorie, pas de mise à l'échelle, + le score photo et les 150 équipements."""
    return ColumnTransformer([
        ("categories", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORIES),
        ("nombres", "passthrough", NUMERIQUES),
        ("photo", ScorePhoto(), COLONNES_PHOTOS),
        ("equipements", vectoriseur_equipements(), "equipements"),
    ], sparse_threshold=0)


def boosting(regresseur):
    return en_log(make_pipeline(preparation_boosting(), regresseur))


# --- Le catalogue -----------------------------------------------------------------------
# cle       : le nom du fichier dans models/
# score     : le nom exact de la ligne dans resultats/scores.csv (validation croisée)
# donnees   : ce que le modèle regarde, affiché dans l'application

BASE, EQUIP, TEXTE, PHOTO, VOISINS = "45 variables", "équipements", "texte", "photo", "prix des voisins"

CATALOGUE = [
    dict(cle="mediane_ville", nom="Médiane par ville", auteur="Akram", famille="Référence",
         score="Baseline : médiane par ville", donnees=["ville"],
         resume="Répond toujours le prix médian de la ville. C'est le score à battre.",
         reglages="aucun",
         construire=lambda: MedianeParVille()),
    dict(cle="regression_lineaire", nom="Régression linéaire", auteur="Akram", famille="Linéaire",
         score="Linear Regression", donnees=[BASE],
         resume="Chaque variable ajoute ou retire toujours le même pourcentage au prix.",
         reglages="log du prix, variables étalées en log",
         construire=lambda: en_log(make_pipeline(preparation_lineaire(), LinearRegression()))),
    dict(cle="ridge", nom="Ridge", auteur="Akram", famille="Linéaire",
         score="Ridge", donnees=[BASE],
         resume="Une régression linéaire avec un frein sur les coefficients trop grands.",
         reglages="alpha = 0,01, log du prix",
         construire=lambda: en_log(make_pipeline(preparation_lineaire(), Ridge(alpha=0.01)))),
    dict(cle="knn", nom="KNN", auteur="Akram", famille="Voisins",
         score="KNN", donnees=[BASE],
         resume="Fait la moyenne des prix des 15 annonces qui ressemblent le plus.",
         reglages="15 voisins, distance de Manhattan, poids ×2 sur la taille et le lieu",
         construire=lambda: en_log(make_pipeline(
             preparation_knn(2), KNeighborsRegressor(n_neighbors=15, p=1, weights="distance", n_jobs=-1)))),
    dict(cle="reseau", nom="Réseau de neurones", auteur="Akram", famille="Réseau de neurones",
         score="Réseau de neurones (MLP)", donnees=[BASE],
         resume="Deux couches de 256 et 128 neurones qui croisent les variables entre elles.",
         reglages="couches (256, 128), alpha = 0,1, taux 0,0003, arrêt anticipé",
         construire=lambda: reseau(1)),
    dict(cle="reseaux_enrichis", nom="5 réseaux enrichis", auteur="Akram", famille="Réseau de neurones",
         score="Moyenne de 5 réseaux + texte, équipements, photo", donnees=[BASE, TEXTE, EQUIP, PHOTO],
         resume="La moyenne de 5 réseaux qui lisent aussi le texte, les équipements et la photo.",
         reglages="5 × couches (256, 128), 3 452 colonnes en entrée",
         construire=lambda: reseau(5, enrichi=True)),   # fichier allégé, voir alleger()
    dict(cle="arbre", nom="Arbre de décision", auteur="Yasser", famille="Arbres",
         score="Arbre limité", donnees=[BASE],
         resume="Une suite de questions, puis le prix moyen des annonces de la feuille.",
         reglages="profondeur 12, au moins 10 annonces par feuille",
         construire=lambda: pipeline_arbre(
             DecisionTreeRegressor(max_depth=12, min_samples_leaf=10, random_state=GRAINE))),
    dict(cle="random_forest", nom="Random Forest", auteur="Yasser", famille="Arbres",
         score="Random Forest 5", donnees=[BASE],
         resume="64 arbres entraînés sur des tirages différents, puis la moyenne.",
         reglages="64 arbres, profondeur 18, 40 % des colonnes par séparation, log du prix",
         construire=lambda: en_log(pipeline_arbre(RandomForestRegressor(
             n_estimators=64, max_depth=18, min_samples_leaf=1, max_features=0.4,
             random_state=GRAINE, n_jobs=-1)))),
    dict(cle="forets_enrichies", nom="Forêts enrichies", auteur="Yasser", famille="Arbres",
         score="Arbres enrichis septembre - Combinaison avec 75 % de résidus",
         donnees=[BASE, VOISINS, TEXTE, EQUIP, PHOTO],
         resume="Des forêts qui reçoivent en plus le prix des voisins et deux indices Ridge.",
         reglages="25 % Extra Trees direct + 75 % forêts sur les résidus, 96 arbres par forêt",
         # 3 forêts de 96 arbres : trop lourd pour un seul fichier, `residus_` va dans un 2e fichier
         separer=["residus_"], compression=("lzma", 3),
         construire=lambda: CombinaisonForets(poids_residus=0.75, n_jobs=-1)),
    dict(cle="xgboost", nom="XGBoost", auteur="Mohamed", famille="Boosting",
         score="XGBoost réglé (Optuna)", donnees=[BASE, EQUIP, PHOTO],
         resume="Des arbres construits l'un après l'autre, chacun corrige les précédents.",
         reglages="3 262 arbres, profondeur 7, taux 0,025, réglé avec Optuna",
         construire=lambda: boosting(XGBRegressor(
             n_estimators=3262, learning_rate=0.025, tree_method="hist", n_jobs=4, random_state=GRAINE,
             max_depth=7, min_child_weight=4, subsample=0.736, colsample_bytree=0.709, reg_lambda=6.977))),
    dict(cle="lightgbm", nom="LightGBM", auteur="Mohamed", famille="Boosting",
         score="LightGBM réglé (Optuna)", donnees=[BASE, EQUIP, PHOTO],
         resume="Du boosting qui fait pousser ses arbres feuille par feuille.",
         reglages="5 877 arbres, 24 feuilles, taux 0,025, réglé avec Optuna",
         construire=lambda: boosting(LGBMRegressor(
             n_estimators=5877, learning_rate=0.025, subsample_freq=1, n_jobs=4, random_state=GRAINE,
             verbose=-1, num_leaves=24, min_child_samples=11, subsample=0.908, colsample_bytree=0.776,
             reg_lambda=10.88))),
    dict(cle="catboost", nom="CatBoost", auteur="Mohamed", famille="Boosting",
         score="CatBoost réglé (Optuna)", donnees=[BASE, EQUIP, PHOTO],
         resume="Du boosting avec des arbres symétriques, le meilleur modèle seul.",
         reglages="5 295 arbres, profondeur 7, taux 0,05, réglé avec Optuna",
         construire=lambda: boosting(CatBoostRegressor(
             iterations=5295, learning_rate=0.05, random_seed=GRAINE, verbose=0, thread_count=4,
             depth=7, l2_leaf_reg=14.448, rsm=0.44, bagging_temperature=0.514, allow_writing_files=False))),
    # Pas de fichier pour celui-ci : c'est la moyenne des prédictions des 3 modèles ci-dessus.
    dict(cle="moyenne_boosting", nom="Moyenne des 3 boostings", auteur="Mohamed", famille="Boosting",
         score="Moyenne XGBoost + LightGBM + CatBoost réglés", donnees=[BASE, EQUIP, PHOTO],
         resume="La moyenne de XGBoost, LightGBM et CatBoost : leurs erreurs se compensent un peu.",
         reglages="moyenne simple des 3 modèles réglés",
         composants=["xgboost", "lightgbm", "catboost"]),
]

# Les colonnes que tous les modèles attendent en entrée
COLONNES_ENTREE = NUMERIQUES + CATEGORIES + COLONNES_TEXTE + COLONNES_PHOTOS


# --- Enregistrer et recharger un modèle --------------------------------------------------
# GitHub refuse les fichiers de plus de 100 Mo. Deux astuces gardent chaque fichier en dessous :
# - on retire des réseaux ce qui ne sert qu'à l'entraînement (les prédictions ne changent pas) ;
# - un modèle très lourd est coupé en 2 fichiers, recollés au chargement.

import joblib


def alleger(objet, vus=None):
    """Retire de chaque réseau de neurones ce qui ne sert qu'à l'entraînement."""
    vus = set() if vus is None else vus
    if id(objet) in vus:
        return objet
    vus.add(id(objet))
    if isinstance(objet, MLPRegressor):
        # L'optimiseur Adam et la copie des meilleurs poids pèsent 3 fois les poids eux-mêmes
        for nom in ("_optimizer", "_best_coefs", "_best_intercepts"):
            if hasattr(objet, nom):
                delattr(objet, nom)
    for nom in ("regressor_", "estimators_", "steps"):
        contenu = getattr(objet, nom, None)
        if isinstance(contenu, list):
            for element in contenu:
                alleger(element[-1] if isinstance(element, tuple) else element, vus)
        elif contenu is not None:
            alleger(contenu, vus)
    return objet


def enregistrer_modele(entraine, dossier, fiche):
    """Écrit le modèle dans `dossier`. Renvoie la liste des fichiers créés."""
    alleger(entraine)
    compression = fiche.get("compression", 3)
    fichiers = [f"{fiche['cle']}.joblib"]
    a_part = {nom: getattr(entraine, nom) for nom in fiche.get("separer", [])}
    for numero, (nom, valeur) in enumerate(a_part.items(), 2):
        fichiers.append(f"{fiche['cle']}_{numero}.joblib")
        joblib.dump({nom: valeur}, dossier / fichiers[-1], compress=compression)
        delattr(entraine, nom)
    joblib.dump(entraine, dossier / fichiers[0], compress=compression)
    for nom, valeur in a_part.items():      # on rend l'objet comme on l'a reçu
        setattr(entraine, nom, valeur)
    return fichiers


def charger_modele(dossier, fichiers):
    """Relit un modèle enregistré par enregistrer_modele (et recolle ses morceaux)."""
    modele = joblib.load(dossier / fichiers[0])
    for fichier in fichiers[1:]:
        for nom, valeur in joblib.load(dossier / fichier).items():
            setattr(modele, nom, valeur)
    return modele
