"""Recherche de réglages pour le prix Airbnb sur les relevés français."""

from hashlib import sha256
from urllib.request import urlopen

import numpy as np
import pandas as pd
from joblib import cpu_count, parallel_backend
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.tree import DecisionTreeRegressor

from src.commun import (
    GRAINE, ROOT, ajouter_equipements, charger_donnees, decouper, distance_centre, extraire_salles_de_bain,
    nettoyer_prix, type_licence,
)

ZONES = {"bordeaux": "Bordeaux", "lyon": "Lyon", "paris": "Paris", "pays-basque": "Pays basque"}
MODELES = {
    "Decision Tree": DecisionTreeRegressor,
    "Random Forest": RandomForestRegressor,
    "Extra Trees": ExtraTreesRegressor,
}
NUMERIQUES = [
    "accommodates", "bedrooms", "beds", "minimum_nights", "latitude", "longitude",
    "availability_365", "number_of_reviews", "number_of_reviews_ltm", "reviews_per_month",
    "review_scores_rating", "review_scores_accuracy", "review_scores_cleanliness",
    "review_scores_checkin", "review_scores_communication", "review_scores_location",
    "review_scores_value", "calculated_host_listings_count", "hosts_time_as_host_years",
]
BOOLEENS = ["host_is_superhost", "host_identity_verified", "host_has_profile_pic"]
CATEGORIES = ["city", "room_type", "license_type", "trimestre"]
CATEGORIES_NOMBREUSES = ["neighbourhood_cleansed", "property_type"]
TRAVAILLEURS = min(7, cpu_count())


def _empreinte(chemin):
    digest = sha256()
    with chemin.open("rb") as flux:
        while bloc := flux.read(1024 * 1024):
            digest.update(bloc)
    return digest.hexdigest()


def _archive(releve, telecharger):
    fichier = ROOT / "data/raw/archives" / releve.zone / releve.date / "listings.csv.gz"
    if not fichier.exists():
        if not telecharger:
            raise FileNotFoundError(f"Archive absente : {fichier}. Activer le téléchargement dans le notebook.")
        if not releve.url.startswith("https://data.insideairbnb.com/france/"):
            raise ValueError(f"Source inattendue : {releve.url}")
        fichier.parent.mkdir(parents=True, exist_ok=True)
        temporaire = fichier.with_suffix(".part")
        with urlopen(releve.url, timeout=120) as reponse, temporaire.open("wb") as sortie:
            while bloc := reponse.read(1024 * 1024):
                sortie.write(bloc)
        if _empreinte(temporaire) != releve.sha256:
            temporaire.unlink()
            raise ValueError(f"Archive téléchargée différente du manifeste : {fichier}")
        temporaire.replace(fichier)
    elif _empreinte(fichier) != releve.sha256:
        raise ValueError(f"Archive différente du manifeste : {fichier}")
    return fichier


def charger_releves_france(telecharger=False, avec_texte=False):
    """Réunit les observations tarifées et vérifie chaque fichier du manifeste."""
    manifeste = pd.read_csv(ROOT / "resultats/archives_airbnb.csv")
    if set(manifeste.zone) != set(ZONES) or manifeste.duplicated(["zone", "date"]).any():
        raise ValueError("Le manifeste doit couvrir chaque zone sans répétition de date.")
    colonnes = set(NUMERIQUES + BOOLEENS + CATEGORIES_NOMBREUSES
                   + ["room_type", "license", "bathrooms_text", "amenities", "id", "price"])
    if avec_texte:
        colonnes.update(["name", "description"])
    tableaux = []
    for releve in manifeste.itertuples(index=False):
        fichier = _archive(releve, telecharger)
        donnees = pd.read_csv(fichier, usecols=lambda c: c in colonnes, dtype={"id": str}, low_memory=False)
        if len(donnees) != releve.annonces or donnees.price.count() != releve.prix:
            raise ValueError(f"Volumes inattendus pour {fichier}")
        donnees["price"] = nettoyer_prix(donnees.price)
        donnees = donnees.loc[donnees.price.gt(0) & np.isfinite(donnees.price)].copy()
        if donnees.empty:
            continue
        donnees["city"] = ZONES[releve.zone]
        donnees["date_releve"] = releve.date
        donnees["trimestre"] = str(pd.Timestamp(releve.date).quarter)
        donnees["bathrooms"], donnees["bath_shared"] = extraire_salles_de_bain(donnees.pop("bathrooms_text"))
        donnees["dist_centre_km"] = distance_centre(donnees)
        donnees["license_type"] = type_licence(donnees.pop("license"))
        donnees["has_reviews"] = donnees.number_of_reviews.gt(0).astype("int8")
        donnees["location_mois"] = donnees.minimum_nights.ge(28).astype("int8")
        if avec_texte:
            donnees["texte"] = donnees.pop("name").fillna("") + " . " + donnees.pop("description").fillna("")
            donnees["equipements"] = donnees.amenities.fillna("[]")
        donnees = ajouter_equipements(donnees).drop(columns="amenities")
        for nom in BOOLEENS:
            donnees[nom] = donnees[nom].map({"t": 1, "f": 0, True: 1, False: 0}).astype("float32")
        tableaux.append(donnees)
    france = pd.concat(tableaux, ignore_index=True)
    if france.id.isna().any() or france.duplicated(["id", "city", "date_releve"]).any():
        raise ValueError("Un relevé contient des identifiants absents ou répétés.")
    return france


def separer_logements(donnees):
    """Protège le test commun de septembre et une part des logements historiques."""
    commun = charger_donnees()
    train_commun, test_commun, y_commun, _ = decouper(commun, enlever_extremes=False)
    septembre = donnees.loc[donnees.date_releve.str.startswith("2026-09")]
    ordre = ["Paris", "Lyon", "Bordeaux", "Pays basque"]
    septembre = pd.concat([septembre.loc[septembre.city.eq(ville)] for ville in ordre],
                          ignore_index=True)
    assert len(septembre) == len(commun) and septembre.id.is_unique
    for colonne in ["city", "latitude", "longitude", "accommodates"]:
        pd.testing.assert_series_equal(septembre.loc[train_commun.index, colonne],
                                       train_commun[colonne], check_dtype=False)
    pd.testing.assert_series_equal(septembre.loc[y_commun.index, "price"], y_commun, check_dtype=False)
    reserves = septembre.loc[test_commun.index, "id"]
    autres_ids = donnees.loc[~donnees.id.isin(septembre.id), "id"].drop_duplicates()
    reserves = pd.concat([reserves, autres_ids.sample(frac=.2, random_state=GRAINE)])
    masque_test = donnees.id.isin(reserves)
    base = donnees.loc[~masque_test]
    decoupe = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=GRAINE)
    apprentissage, validation = next(decoupe.split(base, groups=base.id))
    ensembles = base.iloc[apprentissage], base.iloc[validation], donnees.loc[masque_test]
    groupes = [set(d.id) for d in ensembles]
    assert all(groupes[i].isdisjoint(groupes[j]) for i, j in [(0, 1), (0, 2), (1, 2)])
    assert all(set(d.city) == set(ZONES.values()) for d in ensembles)
    return ensembles


def _entrees(donnees):
    return donnees.drop(columns=["price", "id", "date_releve"]), donnees.price


def _pipeline(famille, configuration, colonnes, nombre_arbres, n_jobs):
    reglages = configuration.copy()
    cible_log = reglages.pop("log")
    limite = reglages.pop("encodage")
    etiquettes = CATEGORIES + CATEGORIES_NOMBREUSES
    codage = [("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32),
               CATEGORIES if limite else etiquettes)]
    if limite:
        codage.append(("quartier_type", OrdinalEncoder(handle_unknown="use_encoded_value",
                      unknown_value=-1, encoded_missing_value=-2, dtype=np.float32), CATEGORIES_NOMBREUSES))
    valeurs = [c for c in colonnes if c not in etiquettes]
    pretraitement = ColumnTransformer(
        [("nombres", SimpleImputer(strategy="median", add_indicator=True), valeurs)] + codage,
        verbose_feature_names_out=False,
    )
    if famille != "Decision Tree":
        reglages.update(n_estimators=nombre_arbres, n_jobs=n_jobs)
    arbre = MODELES[famille](random_state=GRAINE, **reglages)
    modele = Pipeline([("preparation", pretraitement), ("arbre", arbre)])
    if cible_log:
        return TransformedTargetRegressor(regressor=modele, func=np.log1p, inverse_func=np.expm1)
    return modele


def configurations(famille):
    """Variations autour d'un réglage de départ, avec quelques interactions."""
    base = dict(max_depth=18, min_samples_leaf=4, max_features=.55, log=True, encodage=True)
    if famille == "Decision Tree":
        base.update(max_depth=12, min_samples_leaf=10, max_features=1.)
        variations = [
            {}, {"log": False}, {"max_depth": 8}, {"max_depth": 18}, {"max_depth": 24},
            {"min_samples_leaf": 4}, {"min_samples_leaf": 25}, {"encodage": False},
            {"max_depth": 18, "min_samples_leaf": 6}, {"max_depth": 18, "min_samples_leaf": 20},
            {"max_depth": None, "min_samples_leaf": 1, "log": False},
        ]
    else:
        variations = [
            {}, {"log": False}, {"max_depth": 28}, {"max_depth": 36},
            {"min_samples_leaf": 1}, {"min_samples_leaf": 12},
            {"max_features": .3}, {"max_features": .9},
            {"max_depth": 26, "min_samples_leaf": 2, "max_features": .75},
            {"max_depth": 32, "min_samples_leaf": 4, "max_features": .3},
            {"encodage": False, "max_features": .35},
            {"encodage": False, "max_depth": 18, "min_samples_leaf": 1, "max_features": .4},
        ]
    return [dict(base, **variation) for variation in variations]


def _plis(x, y, ids, nombre):
    plis = list(GroupKFold(n_splits=nombre, shuffle=True, random_state=GRAINE).split(x, y, ids))
    assert all(set(ids.iloc[a]).isdisjoint(ids.iloc[v]) for a, v in plis)
    return plis


def _recherche(famille, donnees, candidats, nombre_arbres, nombre_plis, etape):
    x, y = _entrees(donnees)
    pipelines = [_pipeline(famille, c, x.columns, nombre_arbres, 1) for c in candidats]
    recherche = GridSearchCV(Pipeline([("modele", pipelines[0])]),
                             {"modele": pipelines},
                             cv=_plis(x, y, donnees.id, nombre_plis),
                             scoring="neg_mean_absolute_error", refit=False,
                             return_train_score=True, n_jobs=TRAVAILLEURS,
                             pre_dispatch=TRAVAILLEURS, error_score="raise")
    with parallel_backend("threading"):
        recherche.fit(x, y)
    r = recherche.cv_results_
    return pd.DataFrame([
        dict(modele=famille, etape=etape, essai=i + 1, n_arbres=nombre_arbres if famille != "Decision Tree" else 1,
             mae=-r["mean_test_score"][i], mae_train=-r["mean_train_score"][i],
             ecart_type=r["std_test_score"][i], configuration=c)
        for i, c in enumerate(candidats)
    ]).sort_values(["mae", "essai"], ignore_index=True)


def chercher_reglages(train, progres=print):
    """Présélection sur des groupes échantillonnés puis confirmation sur le train complet."""
    ids = train.id.drop_duplicates().sample(n=min(12000, train.id.nunique()), random_state=GRAINE)
    echantillon = train.loc[train.id.isin(ids)]
    journal, gagnants = [], {}
    for famille in MODELES:
        essais = _recherche(famille, echantillon, configurations(famille), 20, 2, "présélection")
        journal.append(essais)
        progres(f"{famille} — présélection : {essais.mae.iloc[0]:.2f} € sur {len(echantillon):,} lignes")
        candidats = essais.head(3).configuration.tolist()
        # Vérifier le réglage de départ sur le train complet afin de mesurer le gain.
        reference = configurations(famille)[0]
        if reference not in candidats:
            candidats.append(reference)
        resultat = _recherche(famille, train, candidats, 48, 3, "confirmation")
        journal.append(resultat)
        gagnants[famille] = resultat.iloc[0].configuration
        progres(f"{famille} — meilleur réglage confirmé : {resultat.mae.iloc[0]:.2f} €")
    return pd.concat(journal, ignore_index=True), gagnants


def _scores(y, prediction):
    return dict(mae=mean_absolute_error(y, prediction),
                rmse=root_mean_squared_error(y, prediction), r2=r2_score(y, prediction))


def comparer_finalistes(train, validation, gagnants):
    """Compare les familles réglées sur le même lot de validation indépendant."""
    x_train, y_train = _entrees(train)
    x_val, y_val = _entrees(validation)
    prix_medians = train.groupby("city").price.median()
    reference = "Médiane par zone"
    predictions = {reference: x_val.city.map(prix_medians).to_numpy()}
    etiquettes = {}
    for famille, configuration in gagnants.items():
        modele = _pipeline(famille, configuration, x_train.columns, 48, TRAVAILLEURS)
        modele.fit(x_train, y_train)
        predictions[famille] = modele.predict(x_val)
        etiquettes[famille] = modele
    classement = pd.DataFrame([{"modele": nom, **_scores(y_val, p)}
                              for nom, p in predictions.items()]).sort_values("mae", ignore_index=True)
    lignes = validation[["id", "city", "date_releve", "price"]].copy()
    for nom, prediction in predictions.items():
        lignes[nom] = np.abs(y_val.to_numpy() - prediction)
    resultat_geo = lignes.groupby("city").agg(n=("id", "size"), **{
        nom: (nom, "mean") for nom in predictions})
    resultat_date = lignes.groupby(lignes.date_releve.str[:7]).agg(n=("id", "size"), **{
        nom: (nom, "mean") for nom in predictions})
    return classement, etiquettes, lignes, resultat_geo, resultat_date


def intervalle_ecart(lignes, premier, deuxieme, repetitions=500):
    """Bootstrap apparié par logement pour la différence de MAE entre deux familles."""
    ecarts = lignes.assign(ecart=lignes[deuxieme] - lignes[premier]).groupby("id").ecart.agg(["sum", "size"])
    sommes, effectifs = ecarts["sum"].to_numpy(), ecarts["size"].to_numpy()
    hasard = np.random.default_rng(GRAINE)
    simulations = []
    for _ in range(repetitions):
        indices = hasard.integers(len(ecarts), size=len(ecarts))
        simulations.append(sommes[indices].sum() / effectifs[indices].sum())
    return np.percentile(simulations, [2.5, 97.5])
