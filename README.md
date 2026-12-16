# Prédiction du prix d'une nuitée Airbnb

Projet IA / Machine Learning — IPSSI.

À partir des caractéristiques d'une annonce (type de logement, quartier, capacité, équipements…), un modèle de régression prédit le prix d'une nuit. Le modèle est utilisable dans une application web Streamlit.

## Structure

```
prediction-prix-airbnb/
├── data/
│   ├── raw/              ← datasets bruts (ex. listings.csv d'Inside Airbnb)
│   └── processed/        ← données nettoyées (générées par le notebook 02)
├── notebooks/
│   ├── 01_exploration.ipynb     analyse exploratoire
│   ├── 02_preprocessing.ipynb   nettoyage + création de variables
│   └── 03_modelisation.ipynb    comparaison des modèles, évaluation, sauvegarde
├── models/               ← modèle entraîné (généré par le notebook 03)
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

## Données

Les notebooks attendent le format [Inside Airbnb](https://insideairbnb.com/get-the-data/) : choisir une ville, télécharger `listings.csv.gz` (version détaillée), le décompresser et placer `listings.csv` dans `data/raw/`.

Les fichiers de `data/` ne sont pas versionnés (trop lourds pour GitHub), voir `.gitignore`.

## Utilisation

1. Ouvrir les notebooks avec le kernel **Python (projet-airbnb)** et les exécuter dans l'ordre : `01` → `02` → `03`.
2. Le notebook 03 sauvegarde le modèle entraîné dans `models/`.
3. Lancer l'application depuis la racine du projet :

```bash
streamlit run app/app.py
```

## Livrables

- [ ] Lien du repo GitHub (déposé par un seul membre du groupe)
- [ ] Slides dans `slides/`
- [ ] Code de l'application (`app/`) et modèle entraîné (`models/`)
- [ ] Enregistrement de 15 à 20 min : expliquer le code et justifier les choix (ne pas lire les slides)

## Équipe

- …
