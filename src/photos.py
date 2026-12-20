"""
Photos des annonces : téléchargement et transformation en nombres avec CLIP.

Ce fichier sert seulement à (re)créer data/processed/listings_photos.npz.
Pour UTILISER les photos dans un modèle, il n'y a pas besoin de le lancer :
le fichier .npz est déjà dans le repo, voir charger_donnees(avec_photos=True).

Utilisation (depuis la racine du projet) :
    pip install -r requirements-photos.txt
    python -m src.photos telecharger     # télécharge la photo principale de chaque annonce (petite taille)
    python -m src.photos encoder         # passe les photos dans CLIP, puis résume en 128 nombres et crée le fichier .npz
"""

import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.commun import ROOT, charger_donnees, nettoyer_prix

DOSSIER_PHOTOS = ROOT / "data" / "raw" / "photos"
FICHIER_PHOTOS = ROOT / "data" / "processed" / "listings_photos.npz"
FICHIERS_BRUTS = ["listings paris.csv.gz", "listings lyon.csv.gz", "listings bordeaux.csv.gz", "listings pays basque.csv.gz"]
FICHIER_ACP = ROOT / "models" / "acp_photos.joblib"
LARGEUR = 320      # largeur des photos téléchargées, en pixels
NB_NOMBRES = 128   # nombre de nombres gardés par photo


def liens_des_photos():
    """Renvoie le lien de la photo de chaque annonce, dans le même ordre que listings_clean.csv."""
    brut = pd.concat(
        [pd.read_csv(ROOT / "data" / "raw" / f, low_memory=False, usecols=["picture_url", "price", "latitude"])
         for f in FICHIERS_BRUTS], ignore_index=True)
    brut["price"] = nettoyer_prix(brut["price"])
    brut = brut[brut["price"] > 0].reset_index(drop=True)

    # Vérification : les lignes sont bien les mêmes que dans le fichier nettoyé
    clean = charger_donnees()
    assert len(brut) == len(clean) and np.allclose(brut["latitude"], clean["latitude"])
    return brut["picture_url"]


def telecharger_une(ligne, lien):
    """Télécharge une photo en petite taille. Le fichier s'appelle <numéro de ligne>.jpg."""
    fichier = DOSSIER_PHOTOS / f"{ligne}.jpg"
    if fichier.exists() and fichier.stat().st_size > 1000:
        return "déjà là"
    if not isinstance(lien, str) or "a0.muscache.com/pictures/" not in lien:
        return "lien inconnu"
    # "/im/" + "?im_w=320" demande au serveur une version réduite de la photo (10 Ko au lieu de 2 Mo)
    lien = lien.replace("a0.muscache.com/pictures/", "a0.muscache.com/im/pictures/") + f"?im_w={LARGEUR}"
    try:
        requete = urllib.request.Request(lien, headers={"User-Agent": "Mozilla/5.0"})
        contenu = urllib.request.urlopen(requete, timeout=20).read()
        if len(contenu) < 1000:
            return "pas une image"
        fichier.write_bytes(contenu)
        return "ok"
    except Exception as erreur:
        return f"erreur {getattr(erreur, 'code', type(erreur).__name__)}"


def telecharger():
    DOSSIER_PHOTOS.mkdir(parents=True, exist_ok=True)
    liens = liens_des_photos()
    debut = time.time()
    with ThreadPoolExecutor(6) as executeur:
        resultats = list(executeur.map(telecharger_une, liens.index, liens))
    print(Counter(resultats), f"en {time.time() - debut:.0f} s")


def encoder():
    """Passe chaque photo dans CLIP : une photo devient une liste de 512 nombres."""
    import open_clip
    import torch
    from PIL import Image

    modele, _, preparer = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
    appareil = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    modele.eval().to(appareil)

    fichiers = sorted(DOSSIER_PHOTOS.glob("*.jpg"), key=lambda f: int(f.stem))
    lignes, nombres = [], []
    with torch.no_grad():
        for i in range(0, len(fichiers), 64):
            images, gardees = [], []
            for f in fichiers[i:i + 64]:
                try:
                    images.append(preparer(Image.open(f).convert("RGB")))
                    gardees.append(int(f.stem))
                except Exception:
                    pass   # photo illisible : on la saute
            sortie = modele.encode_image(torch.stack(images).to(appareil))
            sortie = sortie / sortie.norm(dim=-1, keepdim=True)
            nombres.append(sortie.cpu().numpy())
            lignes += gardees

    complet = np.vstack(nombres)
    np.savez_compressed(DOSSIER_PHOTOS / "clip_complet.npz", lignes=np.array(lignes), photos=complet.astype("float16"))
    reduire(np.array(lignes), complet)


def reduire(lignes=None, complet=None):
    """
    Résume chaque photo en 128 nombres au lieu de 512 (ACP / PCA), pour un fichier 4 fois plus léger.
    Des tests ont montré que le classifieur est aussi bon avec 128 nombres.
    L'ACP est calculée sur les annonces du train seulement, puis appliquée à toutes.
    """
    import joblib
    from sklearn.decomposition import PCA

    from src.commun import decouper

    if complet is None:
        z = np.load(DOSSIER_PHOTOS / "clip_complet.npz")
        lignes, complet = z["lignes"], z["photos"].astype("float32")

    X_train, _, _, _ = decouper(charger_donnees())
    dans_train = np.isin(lignes, X_train.index)
    acp = PCA(n_components=NB_NOMBRES, random_state=42).fit(complet[dans_train])

    # float16 : deux fois moins lourd, sans perte utile de précision
    np.savez_compressed(FICHIER_PHOTOS, lignes=lignes, photos=acp.transform(complet).astype("float16"))
    joblib.dump(acp, FICHIER_ACP)   # l'application en aura besoin pour traiter une nouvelle photo
    print(len(lignes), "photos ->", FICHIER_PHOTOS.relative_to(ROOT),
          f"({FICHIER_PHOTOS.stat().st_size / 1e6:.0f} Mo) | variance gardée : {acp.explained_variance_ratio_.sum():.0%}")


_CLIP = {}   # CLIP est long à charger : on le garde en mémoire après le premier appel


def encoder_une_photo(image):
    """
    Pour l'application : transforme UNE photo en 128 nombres, exactement comme les photos
    des annonces (CLIP -> 512 nombres -> ACP enregistrée dans models/acp_photos.joblib).

    image : un fichier ou une image PIL. Renvoie un tableau de 128 nombres.
    """
    import joblib
    import open_clip
    import torch
    from PIL import Image

    if not _CLIP:
        modele, _, preparer = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
        _CLIP.update(modele=modele.eval(), preparer=preparer, acp=joblib.load(FICHIER_ACP))
    if not isinstance(image, Image.Image):
        image = Image.open(image)
    with torch.no_grad():
        sortie = _CLIP["modele"].encode_image(_CLIP["preparer"](image.convert("RGB")).unsqueeze(0))
        sortie = sortie / sortie.norm(dim=-1, keepdim=True)
    return _CLIP["acp"].transform(sortie.numpy())[0].astype("float32")


def une(fichier):
    """Pour l'application : affiche les 128 nombres de la photo `fichier` (python -m src.photos une photo.jpg)."""
    import json

    print(json.dumps(encoder_une_photo(fichier).tolist()))


if __name__ == "__main__":
    {"telecharger": telecharger, "encoder": encoder, "reduire": reduire, "une": une}[sys.argv[1]](*sys.argv[2:])
