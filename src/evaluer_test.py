"""
La finale : mesure chaque modèle enregistré sur le jeu de test (les 20 % mis de côté au début).

    python -m src.evaluer_test

Le test n'a servi à aucun réglage : c'est la première et la seule fois qu'on le regarde.
Attention : le test garde les prix extrêmes (on ne les a retirés que du train), donc quelques
annonces à plusieurs milliers d'euros font monter la MAE et surtout la RMSE. On ajoute donc
l'erreur médiane, et les mêmes scores sans le 1 % d'annonces le plus cher de chaque ville.

Résultat : resultats/scores_test.csv
"""

import json
import warnings

import numpy as np
import pandas as pd

from src.commun import ROOT, charger_donnees, decouper, evaluer
from src.modeles import COLONNES_ENTREE, charger_modele

DOSSIER = ROOT / "models"


def main():
    warnings.filterwarnings("ignore")
    df = charger_donnees(avec_texte=True, avec_photos=True)
    X_train, X_test, y_train, y_test = decouper(df)
    X = X_test[COLONNES_ENTREE]
    # Le plafond du train : dans chaque ville, le prix sous lequel se trouvent 99 % des annonces du train
    plafond = X_test["city"].map(y_train.groupby(X_train["city"]).max())
    courant = (y_test <= plafond).to_numpy()

    fiches = json.loads((DOSSIER / "catalogue.json").read_text())
    predictions = {}
    for cle, fiche in fiches.items():
        if "fichiers" in fiche:
            predictions[cle] = np.asarray(charger_modele(DOSSIER, fiche["fichiers"]).predict(X), dtype=float)
    for cle, fiche in fiches.items():
        if "composants" in fiche:
            predictions[cle] = np.mean([predictions[c] for c in fiche["composants"]], axis=0)

    lignes = []
    for cle, fiche in fiches.items():
        p, y = predictions[cle], y_test.to_numpy()
        tout, sans = evaluer(y, p), evaluer(y[courant], p[courant])
        lignes.append({
            "modele": fiche["nom"], "auteur": fiche["auteur"], "famille": fiche["famille"],
            "mae_cv": fiche["cv"]["mae"],
            "mae_test": tout["mae"], "rmse_test": tout["rmse"], "r2_test": tout["r2"],
            "erreur_mediane_test": round(float(np.median(np.abs(y - p))), 2),
            "mae_test_sans_extremes": sans["mae"], "rmse_test_sans_extremes": sans["rmse"],
            "r2_test_sans_extremes": sans["r2"],
        })
    tableau = pd.DataFrame(lignes).sort_values("mae_test").reset_index(drop=True)
    tableau.to_csv(ROOT / "resultats" / "scores_test.csv", index=False)
    print(f"{len(y_test)} annonces de test, dont {int((~courant).sum())} au-dessus du plafond du train")
    print(tableau.to_string(index=False))

    villes = pd.DataFrame({"ville": X_test["city"], "erreur": np.abs(y_test - predictions["moyenne_boosting"]),
                           "courant": courant})
    print("\nMoyenne des 3 boostings, par ville (MAE / erreur médiane / MAE sans extrêmes) :")
    print(villes.groupby("ville").apply(lambda g: pd.Series({
        "mae": g.erreur.mean(), "mediane": g.erreur.median(), "mae_sans_extremes": g.erreur[g.courant].mean(),
        "annonces": len(g)})).round(1).to_string())


if __name__ == "__main__":
    main()
