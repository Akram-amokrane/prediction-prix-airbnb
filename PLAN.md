# Plan de travail — Prédiction du prix d'une nuitée Airbnb

**Équipe** : AMOKRANE Akram · Ezzonfari Yasser · Bouyabri Mohamed
**Objectif** : rendre le modèle le plus précis possible face aux autres groupes, et savoir justifier chaque choix dans l'enregistrement (15-20 min).

---

## 1. Ce que contiennent les données

4 fichiers Inside Airbnb (relevés de septembre 2026) dans `data/raw/`, **même format (90 colonnes)** :

| Ville | Annonces | Avec un prix | Prix médian |
|---|---:|---:|---:|
| Paris | 77 149 | 43 537 | 218 € |
| Pays basque | 11 785 | 8 358 | 140 € |
| Bordeaux | 12 063 | 7 722 | 108 € |
| Lyon | 9 201 | 5 069 | 110 € |
| **Total** | **110 198** | **64 686** | |

**Points clés**
- **41 % des annonces n'ont pas de prix.** Ce sont des annonces inactives : aucune disponibilité dans l'année et aucun avis récent. Sans prix, on ne peut pas s'en servir pour entraîner le modèle : on les retire.
- **Le prix est en euros**, même s'il s'affiche avec un « $ » (`"$75.81"`).
- **Le prix est celui d'un séjour de `minimum_nights` nuits**, réductions comprises. Les annonces avec un minimum d'au moins 28 nuits (11 %) sont des locations au mois : prix médian de 87 €, contre 195 € pour les autres.
- **Valeurs extrêmes** : à Paris, 99 % des prix sont sous 1 872 €, mais le maximum atteint 100 666 €.
- **Paris représente 67 % des annonces avec prix** : un score global reflète surtout Paris, donc il faut aussi regarder l'erreur ville par ville.
- **Ce qui influence le plus le prix** (corrélation de Spearman) : `accommodates` (0,55), `beds` (0,48), `bedrooms` (0,47), puis la ville, le quartier et le type de logement. Pour un logement entier, le prix médian est de 226 € à Paris contre 120 € à Lyon.

**Colonnes interdites : fuite de données.** Elles sont calculées à partir du prix, donc le modèle « tricherait » :
- `price_quote_price_per_night`, `price_quote_total_price`, `price_quote_raw` (identiques au prix) ;
- `estimated_revenue_l365d` (= prix × taux d'occupation).

**Colonnes vides à 100 %, à supprimer** :
- `bathrooms` → à reconstruire depuis `bathrooms_text` ;
- `instant_bookable`, `host_since` (remplacé par `hosts_time_as_host_years`) ;
- `host_response_rate`, `host_response_time`, `host_acceptance_rate`, `host_verifications` ;
- `neighbourhood`, `neighborhood_overview`, `calendar_updated`, `host_total_listings_count`.

**Données à transformer**
- `amenities` : une liste JSON par annonce, 30 équipements en moyenne et 8 466 équipements différents au total → nombre d'équipements, et une colonne par équipement important.
- `property_type` : 87 modalités, à regrouper.
- `neighbourhood_cleansed` : 236 quartiers ou communes (Paris 20, Lyon 9, Bordeaux 62, Pays basque 145).
- `license` : « bail mobilité », « exempté hôtel », numéro d'enregistrement ou vide → une catégorie.
- Avis : manquants pour 18 % des annonces (aucun avis encore) → créer un indicateur « a des avis ».


---

## 3. Règles communes

1. **Mêmes données** : `data/` n'est pas sur GitHub, donc Akram partage les 4 fichiers `.csv.gz` (Drive). Tout le monde part de `data/processed/listings_clean.csv`.
2. **Même découpage et même évaluation**, via `src/commun.py` (écrit par Akram) :
   - 80 % train / 20 % test, `random_state=42`, avec les mêmes proportions de chaque ville dans le train et le test (`stratify=city`) ;
   - validation croisée sur 5 plis pour comparer les modèles ;
   - le **jeu de test n'est utilisé qu'une fois**, à la fin (phase 3).
3. **Tableau des scores** : chaque essai sérieux est ajouté à `resultats/scores.csv` (modèle, auteur, paramètres, MAE, RMSE, R², date).
4. **Git** :
   - une branche par personne (`akram/...`, `yasser/...`, `mohamed/...`), fusionnée dans `main` par Pull Request ;
   - **un notebook par personne**, car deux personnes sur le même notebook provoquent des conflits Git ;
   - seul Akram modifie `requirements.txt`.

---

## 4. Répartition et ordre de travail

### Phase 1 — Base commune · **Akram (démarre seul, bloque les autres)**

- [x] Ajouter Yasser et Mohamed comme collaborateurs du repo GitHub
- [x] Partager les 4 fichiers de données avec l'équipe
- [x] `01_exploration.ipynb` : analyse des 4 villes (prix, valeurs manquantes, graphiques des points clés ci-dessus)
- [x] `02_preprocessing.ipynb` : données nettoyées **avec toutes les nouvelles variables**, pour que tout le monde entraîne ses modèles sur la même version complète dès le départ
  - Nettoyage :
    - [x] fusionner les 4 fichiers et ajouter une colonne `city`
    - [x] convertir le prix en nombre et retirer les annonces sans prix
    - [x] traiter les prix extrêmes (seuil par ville, appliqué au train uniquement)
    - [x] supprimer les colonnes vides, les colonnes de fuite, les identifiants, les URL et les noms
    - [x] convertir les colonnes `t`/`f` en 1/0
  - Création de variables :
    - [x] `bathrooms` (depuis `bathrooms_text`) et salle de bain partagée oui/non
    - [x] `n_amenities` et une colonne par équipement important (clim, parking, piscine, ascenseur, lave-vaisselle, vue…)
    - [x] `has_reviews` (l'annonce a-t-elle des avis ?)
    - [x] distance au centre de la ville
    - [x] catégorie de `license`
    - [x] indicateur « location au mois » (`minimum_nights` ≥ 28)
    - [x] regroupement des 87 modalités de `property_type`
  - [x] Sauvegarder `data/processed/listings_clean.csv`
- [x] `src/commun.py` : `charger_donnees()`, `decouper()`, `evaluer()`, `enregistrer_score()`, et les fonctions de création de variables (l'app les réutilisera en phase 4)
- [x] Baseline : prix médian par ville, premier score dans `scores.csv` (le score minimum à battre)
- [x] Mettre à jour le README (section Données : les 4 villes)
- [ ] Fusionner dans `main` et **prévenir l'équipe**

**En attendant**, Yasser et Mohamed préparent leur partie (voir ci-dessous) sans toucher aux données.

### Phase 2 — Modèles en parallèle

#### Akram — Modèles linéaires + réseaux de neurones
- [ ] `03_modeles_lineaires.ipynb` : Linear Regression, Ridge, Lasso, ElasticNet, KNN, en comparant prix brut et log du prix
- [ ] `06_reseaux_neurones.ipynb` : réseau de neurones `MLPRegressor` sur données standardisées
  - [ ] régler le nombre de couches et de neurones, la régularisation (`alpha`) et le taux d'apprentissage
  - [ ] arrêt anticipé (`early_stopping`) pour éviter le sur-apprentissage
  - [ ] (Bonus) réseau PyTorch avec des *embeddings* pour les 236 quartiers
- [ ] (Bonus, si le temps le permet) Variables tirées du texte : longueur de la description, mots-clés (« luxe », « vue », « terrasse »…). Une **seule** mise à jour des données, annoncée à l'équipe avant la phase 3 ; chacun relance alors son meilleur modèle.

#### Yasser — Modèles à base d'arbres
- *En attendant la phase 1* : se documenter sur les arbres de décision, Random Forest et Extra Trees, et préparer la structure de `04_arbres.ipynb`
- [ ] `04_arbres.ipynb` : Decision Tree (pour montrer le sur-apprentissage), Random Forest, Extra Trees
- [ ] Réglage des hyperparamètres (`RandomizedSearchCV`) et importance des variables

#### Mohamed — Boosting
- *En attendant la phase 1* : installer XGBoost, LightGBM, CatBoost et Optuna (à ajouter par Akram dans `requirements.txt`) ; préparer le gabarit des slides
- [ ] `05_boosting.ipynb` : HistGradientBoosting, XGBoost, LightGBM, CatBoost (gère directement les 236 quartiers sans encodage)
- [ ] Réglage avec Optuna, avec arrêt anticipé de l'entraînement (early stopping)
- [ ] Erreur par ville du meilleur modèle (Paris, Lyon, Bordeaux, Pays basque)

### Phase 3 — Finale · **Akram pilote**

- [ ] Chacun fournit son ou ses 2 meilleurs modèles, avec leurs paramètres
- [ ] `07_ensemble_final.ipynb` (Akram) :
  - [ ] évaluer une seule fois les finalistes sur le jeu de test
  - [ ] tester une moyenne et un stacking des meilleurs modèles
  - [ ] choisir le modèle final
- [ ] Sauvegarder `models/model.joblib` (moins de 100 Mo pour GitHub)
- [ ] Mohamed prépare les graphiques de comparaison des modèles pour les slides

### Phase 4 — Application Streamlit · **tous ensemble**

Une fois le modèle final choisi, on construit `app/app.py` ensemble :

- [ ] Formulaire : ville → quartier (liste filtrée selon la ville), type de logement, voyageurs, chambres, lits, salles de bain, équipements à cocher
- [ ] Recréer les nouvelles variables à partir de la saisie (distance au centre, colonnes d'équipements…) avec les fonctions de `src/`
- [ ] Charger `models/model.joblib` et afficher le prix estimé, avec une fourchette basée sur l'erreur moyenne du modèle
- [ ] (Bonus) Carte du logement et comparaison avec le prix médian du quartier
- [ ] Tester l'app sur quelques annonces réelles du jeu de test

### Phase 5 — Slides et enregistrement · **tous**

- [ ] Chacun fait les slides de sa partie ; Mohamed les assemble dans `slides/`
- [ ] Répétition à trois (expliquer le code et justifier, sans lire les slides)

| Ordre | Qui | Contenu | Durée |
|---|---|---|---|
| 1 | Akram | Problème, données, nettoyage, fuites évitées, création de variables, modèles linéaires | ~6 min |
| 2 | Yasser | Arbres, réglage des hyperparamètres, importance des variables | ~4 min |
| 3 | Mohamed | Boosting, Optuna, erreurs par ville | ~4 min |
| 4 | Akram | Réseaux de neurones, comparaison finale, ensemble, score retenu | ~3 min |
| 5 | Yasser | Démo de l'application | ~2 min |

---

## 5. Livrables (dépôt par un seul membre)

- [ ] Lien du repo GitHub
- [ ] Slides (`slides/`)
- [ ] Code de l'application (`app/`) + modèle entraîné (`models/`)
- [ ] Enregistrement de 15-20 min
