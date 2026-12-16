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
