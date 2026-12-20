# Prédiction du prix d'une nuitée Airbnb

Projet IA / Machine Learning — IPSSI.

À partir des caractéristiques d'une annonce (type de logement, quartier, capacité, équipements…), un modèle de régression prédit le prix d'une nuit. Le modèle est utilisable dans une application web Streamlit.

## Structure

```
prediction-prix-airbnb/
├── PLAN.md               ← plan de travail et répartition des tâches
├── data/
│   ├── raw/              ← les 4 fichiers bruts Inside Airbnb (pas sur GitHub)
│   └── processed/        ← listings_clean.csv, les données nettoyées (sur GitHub)
├── notebooks/
│   ├── 01_exploration.ipynb        analyse des données
│   ├── 02_preprocessing.ipynb      nettoyage + création de variables
│   ├── 02b_photos.ipynb            photos des annonces : CLIP et score « logement cher »
│   └── 03_modeles_lineaires.ipynb  score de référence + modèles linéaires
├── src/
│   └── commun.py         ← fonctions communes : données, découpage, scores
├── resultats/
│   └── scores.csv        ← tableau des scores de tous les modèles
├── models/               ← modèle final entraîné
├── app/
│   └── app.py            ← application Streamlit (front)
├── slides/               ← support de présentation
└── requirements.txt
```

## Installation

Python 3.10 ou plus récent.

```bash
git clone https://github.com/Akram-amokrane/prediction-prix-airbnb.git
cd prediction-prix-airbnb
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name projet-airbnb --display-name "Python (projet-airbnb)"
```

Sur Mac, XGBoost et LightGBM ont besoin d'une bibliothèque en plus :

```bash
brew install libomp
```

## Données

Les données viennent d'[Inside Airbnb](https://insideairbnb.com/get-the-data/) (relevés de septembre 2026) pour 4 villes : Paris, Lyon, Bordeaux et le Pays basque.

- **Données nettoyées** : `data/processed/listings_clean.csv` est dans le repo (64 686 annonces, 45 variables + le prix). C'est le fichier à utiliser pour entraîner les modèles.
- **Texte des annonces** : `data/processed/listings_texte.csv.gz` contient le titre + la description et la liste complète des équipements. Pour les utiliser : `charger_donnees(avec_texte=True)`, puis `vectoriseur_texte()` et `vectoriseur_equipements()` dans le pipeline (voir `src/commun.py`).
- **Photos des annonces** : `data/processed/listings_photos.npz` résume la photo principale de chaque annonce en 128 nombres (calculés avec CLIP). Pour les utiliser : `charger_donnees(avec_photos=True)`, puis `ScorePhoto()` dans le pipeline. Tout est expliqué dans `notebooks/02b_photos.ipynb`. Les photos elles-mêmes ne sont pas dans le repo.
- **Données brutes** : les 4 fichiers `listings <ville>.csv.gz` ne sont pas sur GitHub (trop lourds). Ils servent seulement à relancer les notebooks 01 et 02, et se placent dans `data/raw/`.

## Utilisation

Ouvrir les notebooks avec le kernel **Python (projet-airbnb)**.

Pour entraîner un modèle, tout le monde utilise les mêmes fonctions, pour que les scores soient comparables :

```python
from src.commun import charger_donnees, decouper, valider, enregistrer_score

df = charger_donnees()
X_train, X_test, y_train, y_test = decouper(df)

scores = valider(mon_modele, X_train, y_train)   # validation croisée sur le train
enregistrer_score("Nom du modèle", "Prénom", scores, parametres="...")
```

Le notebook `03_modeles_lineaires.ipynb` montre un exemple complet. Le jeu de test (`X_test`, `y_test`) ne sert qu'à la fin du projet.

## Les modèles enregistrés et l'application

Les 12 modèles entraînés de l'équipe sont dans `models/` (un fichier `.joblib` par modèle, deux pour les forêts enrichies, trop lourdes pour un seul fichier). `models/catalogue.json` contient la fiche de chaque modèle : scores de validation croisée, réglages, taille, durée d'entraînement. Un 13e modèle, la moyenne des 3 boostings, n'a pas de fichier : il se calcule à partir des trois autres.

Les modèles sont définis dans `src/modeles.py`, avec les réglages retenus dans les notebooks. Pour les réentraîner et les réenregistrer (environ 5 minutes) :

```bash
python -m src.entrainer
```

Lancer l'application depuis la racine du projet :

```bash
streamlit run app/app.py
```

L'application a deux pages, dans le menu de gauche :

- **Tableau de bord** : le classement des modèles, du meilleur au moins bon, et la fiche de chacun.
- **Estimer un prix** : on décrit un logement et les modèles estiment son prix.
  On peut ajouter la photo du logement : elle passe dans CLIP, puis dans le classifieur d'images, comme les photos des annonces. Il faut pour cela installer CLIP en plus : `pip install -r requirements-photos.txt`. Sans photo, le score photo moyen est utilisé.

Le thème (couleurs, menu) est dans `.streamlit/config.toml`.

## Livrables

- [ ] Lien du repo GitHub (déposé par un seul membre du groupe)
- [ ] Slides dans `slides/`
- [ ] Code de l'application (`app/`) et modèle entraîné (`models/`)
- [ ] Enregistrement de 15 à 20 min : expliquer le code et justifier les choix (ne pas lire les slides)

## Équipe

- …
