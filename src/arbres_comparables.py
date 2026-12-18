"""Modèles à base d'arbres sur le découpage commun de septembre."""

import re
from time import perf_counter

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neighbors import KDTree
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.commun import (
    COLONNES_PHOTOS, COLONNES_TEXTE, GRAINE, charger_donnees, decouper, evaluer,
    vectoriseur_equipements,
)

# Colonnes de prix explicites écartées. On masque aussi les montants dans le texte.
MONTANT = re.compile(r"(?:[€$£]\s*\d[\d ,.]*|\d[\d ,.]*\s*(?:[€$£]|euros?\b|EUR\b))", re.I)


def _nettoyer_texte(donnees):
    return donnees.texte.fillna("").map(lambda texte: MONTANT.sub(" ", str(texte)))


class VariablesArbres:
    """Combine des variables tabulaires avec des scores de prix calculés hors pli."""

    def __init__(self, multimedia=True):
        self.multimedia = multimedia

    def _matrices(self, x, ajuster=False):
        if any(c in {"price", "estimated_revenue_l365d", "id"} or c.startswith("price_quote")
               for c in x.columns):
            raise ValueError("Retirer la cible, les colonnes dérivées du prix et l’identifiant des variables.")
        tab = x.drop(columns=COLONNES_TEXTE + COLONNES_PHOTOS, errors="ignore")
        if ajuster:
            categories = tab.select_dtypes(exclude=np.number).columns.tolist()
            quartier_type = [c for c in categories if c in ("neighbourhood_cleansed", "property_type")]
            autres = [c for c in categories if c not in quartier_type]
            nombres = tab.select_dtypes(include=np.number).columns.tolist()
            self.preparation_ = ColumnTransformer([
                ("nombres", SimpleImputer(strategy="median", add_indicator=True), nombres),
                ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), autres),
                ("quartier_type", OrdinalEncoder(handle_unknown="use_encoded_value",
                                                 unknown_value=-1, encoded_missing_value=-2), quartier_type),
            ])
        chiffres = (self.preparation_.fit_transform(tab) if ajuster
                    else self.preparation_.transform(tab)).astype("float32")
        geo = np.column_stack([
            tab.latitude.fillna(46.).to_numpy() * 111,
            tab.longitude.fillna(2.).to_numpy() * 74,
            tab.accommodates.fillna(2.).clip(1, 16).to_numpy(),
            tab.bedrooms.fillna(1.).clip(0, 12).to_numpy(),
            tab.room_type.ne("Entire home/apt").to_numpy().astype(float),
        ])
        if not self.multimedia:
            return chiffres, geo, None, None
        mots = _nettoyer_texte(x)
        a_des_photos = all(c in x.columns for c in COLONNES_PHOTOS)
        if ajuster:
            self.texte_ = TfidfVectorizer(max_features=14000, min_df=8, ngram_range=(1, 2),
                                         sublinear_tf=True, dtype=np.float32)
            self.equipements_ = vectoriseur_equipements(nb_equipements=300)
            self.photos_ = make_pipeline(SimpleImputer(strategy="mean", add_indicator=True), StandardScaler())
            self.standard_ = StandardScaler()
            self.texte_.fit(mots)
            self.equipements_.fit(x.equipements)
            if a_des_photos:
                self.photos_.fit(x[COLONNES_PHOTOS])
            self.standard_.fit(chiffres)
        mots = self.texte_.transform(mots)
        equipements = self.equipements_.transform(x.equipements).astype("float32")
        photos = self.photos_.transform(x[COLONNES_PHOTOS]).astype("float32") if a_des_photos else None
        tab_std = self.standard_.transform(chiffres)
        blocs = [tab_std * .15, mots * 3, equipements * .3]
        if photos is not None:
            blocs.append(photos * .11)
        complet = sparse.hstack(blocs, format="csr")
        return chiffres, geo, complet, photos

    def _fit_signaux(self, geo, texte, photo, log_prix):
        voisinages = []
        # Deux échelles de proximité, en tenant compte de la taille et du type.
        for poids in [np.array([1., 1., .30, .30, 2.]), np.array([1., 1., .95, .60, 4.])]:
            voisinages.append((poids, KDTree(geo * poids), log_prix))
        modeles = []
        for matrice, alpha in [(texte, 24.), (photo, 180.)]:
            if matrice is not None:
                modele = Ridge(alpha=alpha, solver="lsqr", tol=1e-4).fit(matrice, log_prix)
                modeles.append(modele)
        # Bornes des prix vus à l'entraînement : un indice Ridge ne doit pas en sortir.
        bornes = (log_prix.min(), log_prix.max())
        return voisinages, modeles, bornes

    def _signaux(self, geo, texte, photo, estimateurs):
        voisinages, modeles, bornes = estimateurs
        resultat = []
        for poids, arbre, cibles in voisinages:
            dist, indices = arbre.query(geo * poids, k=min(32, len(cibles)))
            for n in [8, 24]:
                poids_locaux = 1 / (.14 + dist[:, :n])
                resultat.append(np.average(cibles[indices[:, :n]], weights=poids_locaux, axis=1))
            resultat.append(np.log1p(dist[:, -1]))
        # Ridge est linéaire : une valeur aberrante (ex. 33 chambres) peut donner un indice
        # énorme, puis un prix absurde après l'exponentielle. On le ramène dans les bornes.
        resultat.extend(np.clip(m.predict(a), *bornes) for m, a in zip(modeles, (texte, photo)))
        return np.column_stack(resultat).astype("float32")

    def fit_transform(self, x, y, groupes=None):
        chiffres, geo, texte, photo = self._matrices(x, ajuster=True)
        log_prix = np.log1p(np.asarray(y, dtype=float))
        signaux = np.empty((len(x), 6 + int(texte is not None) + int(photo is not None)), dtype="float32")
        if groupes is None:
            plis = KFold(4, shuffle=True, random_state=GRAINE).split(x)
        else:
            plis = GroupKFold(4, shuffle=True, random_state=GRAINE).split(x, groups=groupes)
        for a, v in plis:
            estim = self._fit_signaux(geo[a], None if texte is None else texte[a],
                                      None if photo is None else photo[a], log_prix[a])
            signaux[v] = self._signaux(geo[v], None if texte is None else texte[v],
                                      None if photo is None else photo[v], estim)
        self.estimateurs_ = self._fit_signaux(geo, texte, photo, log_prix)
        return np.column_stack([chiffres, signaux])

    def transform(self, x):
        chiffres, geo, texte, photo = self._matrices(x)
        return np.column_stack([chiffres, self._signaux(geo, texte, photo, self.estimateurs_)])


def construire_arbre(famille, profondeur, feuille, fraction, n_arbres, n_jobs):
    reglages = dict(max_depth=profondeur, min_samples_leaf=feuille, max_features=fraction, random_state=GRAINE)
    if famille == "Decision Tree":
        return DecisionTreeRegressor(**reglages)
    classe = {"Random Forest": RandomForestRegressor, "Extra Trees": ExtraTreesRegressor}[famille]
    return classe(n_estimators=n_arbres, n_jobs=n_jobs, **reglages)


class ArbresComparables(RegressorMixin, BaseEstimator):
    """Prédicteur reproductible, utilisable par le notebook de finale de l'équipe."""

    def __init__(self, famille="Random Forest", profondeur=20, feuille=2, fraction=.7,
                 n_arbres=96, multimedia=True, n_jobs=6):
        self.famille = famille
        self.profondeur = profondeur
        self.feuille = feuille
        self.fraction = fraction
        self.n_arbres = n_arbres
        self.multimedia = multimedia
        self.n_jobs = n_jobs

    def fit(self, x, y, groupes=None):
        self.variables_ = VariablesArbres(self.multimedia)
        train = self.variables_.fit_transform(x, y, groupes=groupes)
        self.arbre_ = construire_arbre(self.famille, self.profondeur, self.feuille,
                                       self.fraction, self.n_arbres, self.n_jobs)
        self.arbre_.fit(train, np.log1p(y))
        return self

    def predict(self, x):
        return np.expm1(self.arbre_.predict(self.variables_.transform(x)))


def charger_entrainement():
    x, _, y, _ = decouper(charger_donnees(avec_texte=True, avec_photos=True))
    return x, y


def comparer(x, y, candidats, n_plis=5, n_jobs=6, progres=print):
    """Utilise les mêmes cinq plis d'apprentissage que commun.valider.

    Les variables sont calculées une seule fois par pli et par variante. Les
    prédictions du pli externe restent inconnues des deux niveaux d'entraînement.
    """
    lignes = []
    plis = KFold(5, shuffle=True, random_state=GRAINE)
    for pli, (a, v) in enumerate(plis.split(x), 1):
        depart = perf_counter()
        if pli > n_plis:
            break
        for multimedia in sorted({p[1] for p in candidats.values()}):
            prep = VariablesArbres(multimedia)
            xa, xv, ya, yv = x.iloc[a], x.iloc[v], y.iloc[a], y.iloc[v]
            train = prep.fit_transform(xa, ya)
            val = prep.transform(xv)
            for nom, (famille, media, profondeur, feuille, fraction, n_arbres) in candidats.items():
                if media != multimedia:
                    continue
                arbre = construire_arbre(famille, profondeur, feuille, fraction, n_arbres, n_jobs)
                arbre.fit(train, np.log1p(ya))
                pred = np.expm1(arbre.predict(val))
                scores_zone = {
                    ville: mean_absolute_error(yv.loc[xv.city.eq(ville)], pred[xv.city.eq(ville).to_numpy()])
                    for ville in xv.city.unique()
                }
                lignes.append(dict(essai=nom, modele=famille, pli=pli, **evaluer(yv, pred), **scores_zone))
        progres(f"Pli {pli} terminé en {perf_counter()-depart:.0f} s")
    return pd.DataFrame(lignes)


CANDIDATS_RAPIDES = {
    # Famille, texte/photos, profondeur, min. feuille, max. variables, arbres
    "Arbre simple": ("Decision Tree", True, 12, 12, 1., 1),
    "Arbre profond": ("Decision Tree", True, 18, 8, .8, 1),
    "RF structuré": ("Random Forest", False, 20, 2, .7, 48),
    "RF multimédia": ("Random Forest", True, 20, 2, .7, 48),
    "RF feuilles plus larges": ("Random Forest", True, 18, 5, .5, 48),
    "ET structuré": ("Extra Trees", False, 24, 2, .7, 48),
    "ET multimédia": ("Extra Trees", True, 24, 2, .7, 48),
    "ET feuilles plus larges": ("Extra Trees", True, 20, 5, .6, 48),
}


def choisir_finalistes(presel):
    """Retient le meilleur réglage par famille d'après les deux premiers plis."""
    classement = presel.groupby(["modele", "essai"]).mae.mean().sort_values()
    gagnants = {}
    for famille in ["Decision Tree", "Random Forest", "Extra Trees"]:
        nom = classement.loc[famille].idxmin()
        choix = CANDIDATS_RAPIDES[nom]
        gagnants[nom] = (*choix[:-1], 112 if famille != "Decision Tree" else 1)
        if famille != "Decision Tree":
            gagnants[nom + " (48 arbres)"] = choix
    return gagnants


CANDIDATS_FRANCE = {
    # Famille, profondeur, min. feuille, max. variables, arbres
    "Decision Tree voisinage": ("Decision Tree", 12, 25, 1., 1),
    "Random Forest voisinage": ("Random Forest", 18, 4, .55, 72),
    "Random Forest voisinage profond": ("Random Forest", 24, 2, .75, 72),
    "Extra Trees voisinage": ("Extra Trees", 28, 4, .55, 72),
}


CANDIDATS_FRANCE_TEXTE = {
    "Decision Tree voisinage + texte": ("Decision Tree", 12, 16, 1., 1),
    "Random Forest voisinage + texte": ("Random Forest", 18, 5, .55, 72),
    "Extra Trees voisinage + texte": ("Extra Trees", 24, 2, .7, 72),
}


def comparer_france_avec_voisinage(apprentissage, validation, n_jobs=4, progres=print, avec_texte=False):
    """Compare des candidats enrichis sur le découpage France existant, par logement."""
    prep = VariablesArbres(multimedia=avec_texte)
    xa = apprentissage.drop(columns=["price", "id", "date_releve"])
    xv = validation.drop(columns=["price", "id", "date_releve"])
    ya, yv = apprentissage.price, validation.price
    assert set(apprentissage.id).isdisjoint(validation.id)
    train = prep.fit_transform(xa, ya, groupes=apprentissage.id)
    val = prep.transform(xv)
    lignes = []
    candidats = CANDIDATS_FRANCE_TEXTE if avec_texte else CANDIDATS_FRANCE
    for nom, params in candidats.items():
        arbre = construire_arbre(*params, n_jobs=n_jobs).fit(train, np.log1p(ya))
        pred = np.expm1(arbre.predict(val))
        zones = {}
        for ville in xv.city.unique():
            masque = xv.city.eq(ville)
            zones[ville] = round(mean_absolute_error(yv.loc[masque], pred[masque.to_numpy()]), 2)
        ligne = dict(essai=nom, modele=params[0], **evaluer(yv, pred), **zones)
        lignes.append(ligne)
        progres(f"{nom} : {ligne['mae']:.2f} €")
    return pd.DataFrame(lignes).sort_values("mae", ignore_index=True)


# Les deux dernières colonnes sont les prédictions Ridge multimédia puis photo.
COLONNE_INDICE_MULTIMEDIA = -2
POIDS_INDICE_MULTIMEDIA = .75


def _forets_residus(train, y, n_jobs):
    """Entraîne deux forêts sur le résidu du log-prix estimé par Ridge."""
    correction = POIDS_INDICE_MULTIMEDIA * train[:, COLONNE_INDICE_MULTIMEDIA]
    base = np.log1p(y) - correction
    return [
        construire_arbre("Random Forest", 18, 5, .5, 96, n_jobs).fit(train, base),
        construire_arbre("Extra Trees", 24, 2, .7, 96, n_jobs).fit(train, base),
    ]


class MoyenneForetsResidus(RegressorMixin, BaseEstimator):
    """Moyenne en euros de deux forêts qui corrigent un indice de prix."""

    def __init__(self, n_jobs=6, famille=None):
        self.n_jobs = n_jobs
        self.famille = famille

    def fit(self, x, y):
        self.variables_ = VariablesArbres(multimedia=True)
        train = self.variables_.fit_transform(x, y)
        self.modeles_ = _forets_residus(train, y, self.n_jobs)
        return self

    def predict(self, x):
        val = self.variables_.transform(x)
        correction = POIDS_INDICE_MULTIMEDIA * val[:, COLONNE_INDICE_MULTIMEDIA]
        predictions = [np.expm1(arbre.predict(val) + correction) for arbre in self.modeles_]
        if self.famille is not None:
            return predictions[{"Random Forest": 0, "Extra Trees": 1}[self.famille]]
        return np.mean(predictions, axis=0)


def construire_finaliste(nom, reglages, n_jobs=6):
    """Renvoie un estimateur non entraîné pour la finale sur les données communes."""
    if nom in reglages:
        famille, media, profondeur, feuille, fraction, n_arbres = reglages[nom]
        return ArbresComparables(famille, profondeur, feuille, fraction, n_arbres, media, n_jobs)
    melanges = {"Combinaison avec 50 % de résidus": .5, "Combinaison avec 75 % de résidus": .75}
    if nom in melanges:
        return CombinaisonForets(poids_residus=melanges[nom], n_jobs=n_jobs)
    familles = {"RF résidus": "Random Forest", "ET résidus": "Extra Trees",
                "Moyenne des forêts sur résidus": None}
    return MoyenneForetsResidus(n_jobs=n_jobs, famille=familles[nom])


def comparer_residus(x, y, n_jobs=4, progres=print):
    """Évalue les deux forêts sur résidus et leur moyenne, sans réglage de la moyenne."""
    lignes = []
    plis = KFold(5, shuffle=True, random_state=GRAINE)
    for pli, (a, v) in enumerate(plis.split(x), 1):
        depart = perf_counter()
        prep = VariablesArbres(multimedia=True)
        xa, xv, ya, yv = x.iloc[a], x.iloc[v], y.iloc[a], y.iloc[v]
        train = prep.fit_transform(xa, ya)
        val = prep.transform(xv)
        modeles = _forets_residus(train, ya, n_jobs)
        pred = [np.expm1(m.predict(val) + POIDS_INDICE_MULTIMEDIA * val[:, COLONNE_INDICE_MULTIMEDIA]) for m in modeles]
        for nom, famille, estimation in [
            ("RF résidus", "Random Forest", pred[0]),
            ("ET résidus", "Extra Trees", pred[1]),
            ("Moyenne des forêts sur résidus", "Moyenne RF + ET", np.mean(pred, axis=0)),
        ]:
            par_zone = {ville: round(mean_absolute_error(yv.loc[xv.city.eq(ville)],
                         estimation[xv.city.eq(ville).to_numpy()]), 2) for ville in xv.city.unique()}
            lignes.append(dict(essai=nom, modele=famille, pli=pli, **evaluer(yv, estimation), **par_zone))
        progres(f"Pli des forêts sur résidus {pli} terminé en {perf_counter()-depart:.0f} s")
    return pd.DataFrame(lignes)


def _apprendre_combinaison(train, y, n_jobs):
    direct = construire_arbre("Extra Trees", 24, 2, .7, 96, n_jobs).fit(train, np.log1p(y))
    return direct, _forets_residus(train, y, n_jobs)


def _predictions_combinaison(val, direct, residus):
    pred_directe = np.expm1(direct.predict(val))
    correction = POIDS_INDICE_MULTIMEDIA * val[:, COLONNE_INDICE_MULTIMEDIA]
    pred_residus = np.mean([np.expm1(m.predict(val) + correction) for m in residus], axis=0)
    return pred_directe, pred_residus


class CombinaisonForets(RegressorMixin, BaseEstimator):
    """Combine en euros une forêt directe et deux forêts sur résidus."""

    def __init__(self, poids_residus=.5, n_jobs=6):
        self.poids_residus = poids_residus
        self.n_jobs = n_jobs

    def fit(self, x, y):
        self.variables_ = VariablesArbres(multimedia=True)
        a = self.variables_.fit_transform(x, y)
        self.direct_, self.residus_ = _apprendre_combinaison(a, y, self.n_jobs)
        return self

    def predict(self, x):
        val = self.variables_.transform(x)
        directe, residus = _predictions_combinaison(val, self.direct_, self.residus_)
        return (1-self.poids_residus)*directe + self.poids_residus*residus


def comparer_combinaisons(x, y, n_jobs=6, progres=print):
    """Compare deux moyennes fixées à l’avance sur les cinq plis communs."""
    lignes = []
    for pli, (a, v) in enumerate(KFold(5, shuffle=True, random_state=GRAINE).split(x), 1):
        depart = perf_counter()
        prep = VariablesArbres(multimedia=True)
        xa, xv, ya, yv = x.iloc[a], x.iloc[v], y.iloc[a], y.iloc[v]
        train = prep.fit_transform(xa, ya)
        val = prep.transform(xv)
        direct, residus = _predictions_combinaison(val, *_apprendre_combinaison(train, ya, n_jobs))
        for poids in (.5, .75):
            estimation = (1-poids)*direct + poids*residus
            par_zone = {ville: round(mean_absolute_error(yv.loc[xv.city.eq(ville)],
                         estimation[xv.city.eq(ville).to_numpy()]), 2) for ville in xv.city.unique()}
            lignes.append(dict(essai=f"Combinaison avec {int(100*poids)} % de résidus", modele="Combinaison de forêts",
                                pli=pli, **evaluer(yv, estimation), **par_zone))
        progres(f"Pli des combinaisons {pli} terminé en {perf_counter()-depart:.0f} s")
    return pd.DataFrame(lignes)
