"""
Entraîne tous les modèles du catalogue sur le train et les enregistre dans models/.

    python -m src.entrainer              # tous les modèles
    python -m src.entrainer knn ridge    # seulement ceux-là

Pour chaque modèle, on enregistre :
- models/<cle>.joblib   : le modèle entraîné (préparation des colonnes comprise),
                          en 2 fichiers s'il est trop lourd pour GitHub
- models/catalogue.json : la fiche de chaque modèle (scores, réglages, taille, durée)

Le jeu de test n'est pas utilisé : les scores affichés sont ceux de la validation croisée,
lus dans resultats/scores.csv.
"""

import json
import sys
import time
import warnings
from datetime import datetime

import pandas as pd

from src.commun import FICHIER_SCORES, ROOT, charger_donnees, decouper
from src.modeles import CATALOGUE, COLONNES_ENTREE, enregistrer_modele

DOSSIER = ROOT / "models"
FICHIER_CATALOGUE = DOSSIER / "catalogue.json"


def scores_cv():
    """Les scores de validation croisée de chaque modèle, d'après resultats/scores.csv."""
    tableau = pd.read_csv(FICHIER_SCORES, keep_default_na=False).query("evaluation == 'cv'")
    return {ligne.modele: {"mae": float(ligne.mae), "rmse": float(ligne.rmse), "r2": float(ligne.r2)}
            for ligne in tableau.itertuples()}   # si un nom revient, la dernière ligne gagne


def main(choisis):
    warnings.filterwarnings("ignore")
    X_train, _, y_train, _ = decouper(charger_donnees(avec_texte=True, avec_photos=True))
    X_train = X_train[COLONNES_ENTREE]
    print(f"Train : {len(X_train)} annonces, {X_train.shape[1]} colonnes")

    fiches = json.loads(FICHIER_CATALOGUE.read_text()) if FICHIER_CATALOGUE.exists() else {}
    scores = scores_cv()

    for modele in CATALOGUE:
        cle = modele["cle"]
        if choisis and cle not in choisis:
            continue
        fiche = {k: modele[k] for k in ("cle", "nom", "auteur", "famille", "donnees", "resume", "reglages")}
        fiche["cv"] = scores[modele["score"]]
        fiche["ligne_scores"] = modele["score"]

        if "composants" in modele:      # une moyenne de modèles déjà enregistrés : rien à entraîner
            fiche["composants"] = modele["composants"]
            fiche["taille_mo"] = 0.0
            fiche["duree_s"] = 0.0
            print(f"{modele['nom']:28s} moyenne de {', '.join(modele['composants'])}")
        else:
            debut = time.time()
            entraine = modele["construire"]().fit(X_train, y_train)
            fiche["duree_s"] = round(time.time() - debut, 1)
            fiche["fichiers"] = enregistrer_modele(entraine, DOSSIER, modele)
            tailles = [(DOSSIER / f).stat().st_size / 1e6 for f in fiche["fichiers"]]
            fiche["taille_mo"] = round(sum(tailles), 1)
            assert max(tailles) < 95, f"{cle} : un fichier dépasse 95 Mo, GitHub le refusera"
            print(f"{modele['nom']:28s} entraîné en {fiche['duree_s']:6.0f} s   {fiche['taille_mo']:6.1f} Mo")

        fiche["entraine_le"] = datetime.now().strftime("%Y-%m-%d %H:%M")
        fiche["annonces"] = len(X_train)
        fiches[cle] = fiche
        # On écrit après chaque modèle : si le script s'arrête, ce qui est fait reste enregistré
        ordre = [m["cle"] for m in CATALOGUE if m["cle"] in fiches]
        FICHIER_CATALOGUE.write_text(json.dumps({c: fiches[c] for c in ordre}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
