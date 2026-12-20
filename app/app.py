"""
Application Streamlit : comparer les modèles de l'équipe et estimer le prix d'une nuit Airbnb.

    streamlit run app/app.py

Deux pages (menu à gauche) :
1. Tableau de bord : le classement des modèles et la fiche de chacun.
2. Estimer un prix : on décrit un logement et les modèles estiment son prix.

Les modèles sont lus dans models/ (créés par `python -m src.entrainer`).
"""

import html
import json
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.commun import COLONNES_PHOTOS, charger_donnees, distance_centre  # noqa: E402
from src.modeles import CATEGORIES, COLONNES_ENTREE, NUMERIQUES, charger_modele  # noqa: E402

DOSSIER_APP = Path(__file__).resolve().parent
DOSSIER_MODELES = ROOT / "models"
FICHIER_CATALOGUE = DOSSIER_MODELES / "catalogue.json"
DATE_CATALOGUE = FICHIER_CATALOGUE.stat().st_mtime if FICHIER_CATALOGUE.exists() else 0

COULEURS = {"Akram": "#2563EB", "Yasser": "#D97706", "Mohamed": "#0D9488"}

st.set_page_config(page_title="PrixNuit · modèles de prix Airbnb", page_icon=str(DOSSIER_APP / "logo_petit.svg"),
                   layout="wide")

# --- Le style ---------------------------------------------------------------------------

st.html("""
<style>
:root { --encre:#0F172A; --doux:#64748B; --trait:#E2E8F0; --fond:#F6F7F9; --carte:#FFFFFF; --marque:#E5484D; }
.block-container { padding-top:2.4rem; padding-bottom:3rem; max-width:1320px; }
[data-testid="stSidebarNav"] a { border-radius:8px; margin:2px 0; }
[data-testid="stSidebarNav"] span { font-weight:500; }
h1,h2,h3,h4 { letter-spacing:-.015em; }

.entete { display:flex; justify-content:space-between; align-items:flex-end; gap:16px; flex-wrap:wrap; margin-bottom:22px; }
.entete h1 { font-size:1.65rem; font-weight:700; margin:0; padding:0; color:var(--encre); }
.entete p { margin:4px 0 0; color:var(--doux); font-size:.95rem; }
.etat { display:inline-flex; align-items:center; gap:8px; background:var(--carte); border:1px solid var(--trait);
        border-radius:99px; padding:6px 12px; font-size:.8rem; color:var(--doux); font-weight:500; white-space:nowrap; }
.etat i { width:8px; height:8px; border-radius:50%; background:#16A34A; display:inline-block; }

.kpis { display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:14px; margin-bottom:6px; }
.kpi { background:var(--carte); border:1px solid var(--trait); border-radius:14px; padding:16px 18px;
       box-shadow:0 1px 2px rgba(15,23,42,.04); }
.kpi .lbl { font-size:.74rem; font-weight:600; letter-spacing:.06em; text-transform:uppercase; color:var(--doux); }
.kpi .val { font-size:1.75rem; font-weight:700; color:var(--encre); line-height:1.2; margin-top:6px;
            font-variant-numeric:tabular-nums; letter-spacing:-.02em; }
.kpi .sub { font-size:.82rem; color:var(--doux); margin-top:2px; }

.panneau { background:var(--carte); border:1px solid var(--trait); border-radius:14px; padding:20px 22px;
           box-shadow:0 1px 2px rgba(15,23,42,.04); }
.panneau h3 { font-size:1.15rem; font-weight:700; margin:0 0 2px; padding:0; color:var(--encre); }
.sur { font-size:.72rem; font-weight:600; letter-spacing:.07em; text-transform:uppercase; color:var(--doux); margin:0 0 8px; }
.etiq { display:inline-flex; align-items:center; gap:6px; font-size:.78rem; font-weight:500; color:#334155;
        background:#F1F5F9; border-radius:6px; padding:3px 8px; }
.etiq i { width:8px; height:8px; border-radius:2px; display:inline-block; }
.grand { font-size:2.4rem; font-weight:700; letter-spacing:-.03em; color:var(--encre); line-height:1.1;
         font-variant-numeric:tabular-nums; margin:14px 0 2px; }
.petit { font-size:.84rem; color:var(--doux); }
.petit b { color:#15803D; font-weight:600; }
.trio { display:grid; grid-template-columns:repeat(3,1fr); gap:10px; margin:16px 0; }
.trio div { background:#F8FAFC; border:1px solid var(--trait); border-radius:10px; padding:10px 12px; }
.trio span { display:block; font-size:.7rem; font-weight:600; letter-spacing:.05em; text-transform:uppercase; color:var(--doux); }
.trio b { font-size:1.05rem; color:var(--encre); font-variant-numeric:tabular-nums; }
.fiche .cle { font-size:.72rem; font-weight:600; letter-spacing:.05em; text-transform:uppercase; color:var(--doux); margin-top:12px; }
.fiche .valeur { margin:3px 0 0; font-size:.9rem; color:#1E293B; line-height:1.5; }
.puces { display:flex; flex-wrap:wrap; gap:6px; }
.puce { background:#F1F5F9; color:#334155; border-radius:6px; padding:3px 9px; font-size:.78rem; font-weight:500; }



.lignes { background:var(--carte); border:1px solid var(--trait); border-radius:14px; overflow:hidden;
          box-shadow:0 1px 2px rgba(15,23,42,.04); }
.ligne { display:grid; grid-template-columns:minmax(150px,1.2fr) 3fr 96px minmax(120px,auto); gap:16px; align-items:center;
         padding:13px 18px; border-bottom:1px solid #F1F5F9; }
.ligne:last-child { border-bottom:none; }
.ligne.tete { background:#F8FAFC; font-size:.7rem; font-weight:600; letter-spacing:.06em; text-transform:uppercase;
              color:var(--doux); padding:9px 18px; }
.ligne .nom { font-weight:600; color:var(--encre); font-size:.92rem; }
.ligne .nom small { display:block; font-weight:400; color:var(--doux); font-size:.76rem; margin-top:1px; }
.piste { position:relative; height:10px; background:#F1F5F9; border-radius:99px; }
.piste i { position:absolute; left:0; top:0; bottom:0; border-radius:99px; }
.montant { text-align:right; font-weight:700; font-size:1.02rem; color:var(--encre); font-variant-numeric:tabular-nums; }
.ecart { text-align:right; font-size:.82rem; font-weight:600; font-variant-numeric:tabular-nums; color:#334155; }
.estime { background:linear-gradient(135deg,#0B1220,#1E293B); border-radius:14px; padding:22px; color:#F8FAFC; margin-bottom:14px; }
.estime .sur { color:#94A3B8; }
.estime b { font-size:3rem; font-weight:700; letter-spacing:-.03em; line-height:1.05; font-variant-numeric:tabular-nums; }
.estime p { margin:6px 0 0; color:#CBD5E1; font-size:.88rem; }
.cadre { container-type:inline-size; }
@container (max-width:600px) {
  .ligne { grid-template-columns:1fr auto auto; row-gap:10px; column-gap:14px; }
  .ligne .piste { grid-column:1 / -1; order:5; }
  .ligne.tete { display:none; }
  .ecart { min-width:84px; }
}
@media (max-width:700px) { .block-container { padding-top:4.2rem; } }
</style>
""")


# --- Les données et les modèles ---------------------------------------------------------

@st.cache_data(show_spinner="Chargement des annonces…")
def charger():
    """Les annonces nettoyées : elles servent à remplir le formulaire (quartiers, valeurs habituelles)."""
    return charger_donnees()


@st.cache_data
def lire_catalogue(modifie_le):
    """Les fiches des modèles, triées de la plus petite erreur (MAE) à la plus grande.
    `modifie_le` sert seulement à relire le fichier quand il a changé."""
    fiches = list(json.loads(FICHIER_CATALOGUE.read_text()).values())
    disponibles = {f["cle"] for f in fiches
                   if f.get("fichiers") and all((DOSSIER_MODELES / n).exists() for n in f["fichiers"])}
    fiches = [f for f in fiches if f["cle"] in disponibles or set(f.get("composants", ["?"])) <= disponibles]
    return sorted(fiches, key=lambda f: f["cv"]["mae"])


@st.cache_resource(show_spinner=False)
def modele_entraine(cle, fichiers):
    return charger_modele(DOSSIER_MODELES, list(fichiers))


def predire(fiche, X):
    """Le prix prédit par un modèle. Une moyenne de modèles appelle ses composants."""
    if "composants" in fiche:
        parties = {f["cle"]: f for f in lire_catalogue(DATE_CATALOGUE) if f["cle"] in fiche["composants"]}
        return np.mean([predire(parties[c], X) for c in fiche["composants"]], axis=0)
    return np.asarray(modele_entraine(fiche["cle"], tuple(fiche["fichiers"])).predict(X), dtype=float)


def euros(x, decimales=0):
    return f"{x:,.{decimales}f}".replace(",", " ").replace(".", ",") + " €"


def nombre(x):
    return f"{x:,}".replace(",", " ")


def etiquette(auteur):
    return f'<span class="etiq"><i style="background:{COULEURS.get(auteur, "#94A3B8")}"></i>{html.escape(auteur)}</span>'


def entete(titre, sous_titre, fiches):
    st.html(f"""
    <div class="entete">
      <div><h1>{titre}</h1><p>{sous_titre}</p></div>
      <span class="etat"><i></i>{len(fiches)} modèles chargés · Inside Airbnb, sept. 2026</span>
    </div>""")


# --- Page 1 : le tableau de bord --------------------------------------------------------

def fiche_modele(fiche, rang, reference):
    cv = fiche["cv"]
    gain = 100 * (1 - cv["mae"] / reference)
    donnees = "".join(f'<span class="puce">{html.escape(d)}</span>' for d in fiche["donnees"])
    if fiche.get("fichiers"):
        fichier = f'{fiche["taille_mo"]:.1f} Mo'.replace(".", ",")
        if len(fiche["fichiers"]) > 1:
            fichier += f' en {len(fiche["fichiers"])} fichiers'
        duree = f'{fiche["duree_s"]:.0f} s sur {nombre(fiche["annonces"])} annonces'
    else:
        fichier, duree = "aucun : calculé à partir des 3 boostings", "—"
    sous = f"<b>−{gain:.0f} %</b> par rapport au score de référence" if gain > 0 else "c'est le score de référence"
    mae, rmse, r2 = (f"{cv['mae']:.2f}", f"{cv['rmse']:.1f}", f"{cv['r2']:.3f}")
    return f"""
    <div class="panneau">
      <p class="sur">Fiche du modèle · rang {rang}</p>
      <h3>{html.escape(fiche['nom'])}</h3>
      <div class="puces" style="margin-top:8px">{etiquette(fiche['auteur'])}<span class="puce">{html.escape(fiche['famille'])}</span></div>
      <div class="grand">{euros(cv['mae'], 2)}</div>
      <div class="petit">d'erreur moyenne · {sous}</div>
      <div class="trio"><div><span>MAE</span><b>{mae.replace('.', ',')}</b></div>
        <div><span>RMSE</span><b>{rmse.replace('.', ',')}</b></div>
        <div><span>R²</span><b>{r2.replace('.', ',')}</b></div></div>
      <div class="fiche">
        <div class="cle">Principe</div><div class="valeur">{html.escape(fiche['resume'])}</div>
        <div class="cle">Données utilisées</div><div class="valeur"><div class="puces">{donnees}</div></div>
        <div class="cle">Réglages</div><div class="valeur">{html.escape(fiche['reglages'])}</div>
        <div class="cle">Fichier enregistré</div><div class="valeur">{fichier}</div>
        <div class="cle">Entraînement</div><div class="valeur">{duree}</div>
      </div>
    </div>"""


def page_tableau_de_bord():
    fiches = lire_catalogue(DATE_CATALOGUE)
    meilleur = fiches[0]
    reference = max(f["cv"]["mae"] for f in fiches)
    seul = next(f for f in fiches if "composants" not in f)

    entete("Tableau de bord", "Les modèles de l'équipe, classés par erreur moyenne en validation croisée.", fiches)
    st.html(f"""
    <div class="kpis">
      <div class="kpi"><div class="lbl">Meilleure erreur moyenne</div><div class="val">{euros(meilleur['cv']['mae'], 2)}</div>
        <div class="sub">{html.escape(meilleur['nom'])}</div></div>
      <div class="kpi"><div class="lbl">Gain sur la référence</div><div class="val">−{100 * (1 - meilleur['cv']['mae'] / reference):.0f} %</div>
        <div class="sub">référence : {euros(reference, 2)} (médiane par ville)</div></div>
      <div class="kpi"><div class="lbl">Meilleur modèle seul</div><div class="val">{html.escape(seul['nom'])}</div>
        <div class="sub">{euros(seul['cv']['mae'], 2)} · {html.escape(seul['auteur'])}</div></div>
      <div class="kpi"><div class="lbl">Annonces d'entraînement</div><div class="val">{nombre(meilleur['annonces'])}</div>
        <div class="sub">Paris, Lyon, Bordeaux, Pays basque</div></div>
    </div>""")

    gauche, droite = st.columns([1.75, 1], gap="medium")
    with gauche:
        c1, c2 = st.columns([1, 1.3], vertical_alignment="center")
        c1.markdown("#### Classement")
        auteur = c2.segmented_control("Auteur", ["Tous"] + sorted(COULEURS), default="Tous", label_visibility="collapsed")
        visibles = [(rang, f) for rang, f in enumerate(fiches, 1) if auteur in (None, "Tous") or f["auteur"] == auteur]
        tableau = pd.DataFrame([{
            "#": rang, "Modèle": f["nom"], "Auteur": f["auteur"],
            "MAE": f["cv"]["mae"], "RMSE": f["cv"]["rmse"], "R²": f["cv"]["r2"],
        } for rang, f in visibles])
        st.dataframe(
            tableau, hide_index=True, use_container_width=True, height=38 + 35 * len(tableau),
            column_config={
                "#": st.column_config.NumberColumn(width=36),
                "Modèle": st.column_config.TextColumn(width=190),
                "Auteur": st.column_config.TextColumn(width=80),
                "MAE": st.column_config.ProgressColumn("MAE (€)", format="%.2f €", min_value=0, max_value=reference,
                                                       help="Erreur moyenne en euros : plus la barre est courte, mieux c'est."),
                "RMSE": st.column_config.NumberColumn(format="%.1f", width=64),
                "R²": st.column_config.NumberColumn(format="%.3f", width=64),
            })
        st.caption("Scores mesurés en validation croisée à 5 parties sur les mêmes 50 715 annonces ; "
                   "le jeu de test n'a pas servi.")
    with droite:
        nom = st.selectbox("Fiche du modèle", [f["nom"] for _, f in visibles], label_visibility="collapsed",
                           key=f"fiche_{auteur}")
        rang, fiche = next((r, f) for r, f in visibles if f["nom"] == nom)
        st.html(fiche_modele(fiche, rang, reference))

    st.markdown("#### Du score de référence au meilleur modèle")
    par_famille = {}
    for f in fiches:
        par_famille.setdefault(f["famille"], f)          # la liste est triée : le premier vu est le meilleur
    donnees = pd.DataFrame([{"Famille": fam, "Modèle": f["nom"], "Auteur": f["auteur"], "MAE": f["cv"]["mae"]}
                            for fam, f in par_famille.items()])
    base = alt.Chart(donnees).encode(
        y=alt.Y("Famille:N", sort="x", title=None,
                axis=alt.Axis(labelFontSize=13, labelColor="#0F172A", ticks=False, domain=False, labelPadding=10,
                              labelLimit=220)),
        x=alt.X("MAE:Q", title="Erreur moyenne du meilleur modèle de la famille (€)",
                axis=alt.Axis(grid=True, gridColor="#EEF2F6", domain=False, ticks=False, labelColor="#64748B",
                              titleColor="#64748B", titleFontWeight="normal")),
        tooltip=["Famille", "Modèle", "Auteur", alt.Tooltip("MAE:Q", format=".2f", title="MAE (€)")])
    barres = base.mark_bar(height=22, cornerRadiusEnd=4).encode(
        color=alt.Color("Auteur:N", scale=alt.Scale(domain=list(COULEURS), range=list(COULEURS.values())),
                        legend=alt.Legend(orient="top", title=None, labelColor="#334155")))
    valeurs = base.mark_text(align="left", dx=6, fontSize=13, fontWeight=600, color="#0F172A").encode(
        text=alt.Text("MAE:Q", format=".2f"))
    with st.container(border=True):
        st.altair_chart((barres + valeurs).properties(height=42 * len(donnees) + 40)
                        .configure_view(strokeWidth=0).configure(font="Inter"), use_container_width=True)


# --- Les résultats d'une prédiction ------------------------------------------------------

def choisir_modeles(fiches, cle):
    noms = [f["nom"] for f in fiches]
    choix = st.multiselect("Modèles à comparer", noms, default=noms[:4], key=cle,
                           help="La liste est classée du meilleur au moins bon.")
    return [f for f in fiches if f["nom"] in choix]


def calculer(choisis, X):
    with st.spinner("Les modèles calculent…"):
        return [(fiche, float(predire(fiche, X)[0])) for fiche in choisis]


def tableau_predictions(lignes, avec_photo=False):
    """Une ligne par modèle : le prix prédit et l'erreur habituelle du modèle (sa MAE)."""
    echelle = max(p for _, p in lignes) * 1.1
    blocs = ['<div class="ligne tete"><div>Modèle</div><div>Prix prédit</div><div style="text-align:right">Prix</div>'
             '<div style="text-align:right">Erreur habituelle</div></div>']
    for fiche, prix in lignes:
        blocs.append(f"""
        <div class="ligne">
          <div class="nom">{html.escape(fiche['nom'])}<small>{html.escape(fiche['auteur'])} · {html.escape(fiche['famille'])}{" · lit la photo" if avec_photo and "photo" in fiche["donnees"] else ""}</small></div>
          <div class="piste"><i style="width:{100 * prix / echelle:.1f}%;background:{COULEURS.get(fiche['auteur'], '#94A3B8')}"></i></div>
          <div class="montant">{euros(prix)}</div>
          <div class="ecart">± {euros(fiche["cv"]["mae"])}</div>
        </div>""")
    st.html(f'<div class="cadre"><div class="lignes">{"".join(blocs)}</div></div>')


# --- Page 2 : estimer un prix ------------------------------------------------------------

# Le nom affiché, la colonne 0/1, et le nom de l'équipement comme il est écrit dans les annonces
EQUIPEMENTS_FORMULAIRE = [
    ("Climatisation", "has_ac", "Air conditioning"), ("Piscine", "has_pool", "Pool"),
    ("Ascenseur", "has_elevator", "Elevator"), ("Lave-vaisselle", "has_dishwasher", "Dishwasher"),
    ("Lave-linge", "has_washer", "Washer"), ("Parking", "has_parking", "Free parking on premises"),
    ("Jacuzzi", "has_hot_tub", "Hot tub"), ("Balcon", "has_balcony", "Patio or balcony"),
    ("Vue", "has_view", "City skyline view"), ("Salle de sport", "has_gym", "Gym"),
    ("Télévision", "has_tv", "TV"), ("Espace de travail", "has_workspace", "Dedicated workspace"),
]
EQUIPEMENTS_DE_BASE = ["Wifi", "Kitchen", "Hot water", "Essentials", "Heating", "Hangers", "Bed linens"]


@st.cache_data(show_spinner="Lecture de la photo avec CLIP…")
def nombres_de_la_photo(contenu):
    """
    Les 128 nombres qui résument la photo (CLIP puis ACP), comme pour les annonces d'entraînement.

    CLIP tourne dans un programme à part (`python -m src.photos une <fichier>`) : sur Mac, PyTorch et
    les bibliothèques de boosting ne peuvent pas être chargés dans le même programme (il plante).
    """
    import subprocess
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".img") as fichier:
        fichier.write(contenu)
        fichier.flush()
        sortie = subprocess.run([sys.executable, "-m", "src.photos", "une", fichier.name], cwd=ROOT,
                                capture_output=True, text=True, timeout=180)
    if sortie.returncode != 0:
        if "No module named" in sortie.stderr:
            raise ImportError(sortie.stderr[-300:])
        raise ValueError(sortie.stderr[-300:])
    return np.array(json.loads(sortie.stdout.strip().splitlines()[-1]), dtype="float32")


def score_photo(photo):
    """
    Le score du classifieur d'images : la probabilité que la photo soit celle d'un logement cher.
    On reprend le classifieur enregistré dans le pipeline de CatBoost (le même calcul que dans
    tous les modèles qui utilisent la photo). Renvoie le score de la photo et le score moyen.
    """
    fiche = next(f for f in lire_catalogue(DATE_CATALOGUE) if f["cle"] == "catboost")
    preparation = modele_entraine(fiche["cle"], tuple(fiche["fichiers"])).regressor_[0]
    classifieur = preparation.named_transformers_["photo"]
    return float(classifieur.transform(photo.reshape(1, -1))[0, 0]), classifieur.score_moyen_


def construire_annonce(df, ville, quartier, saisie, equipements, texte, photo=None):
    """
    Fabrique une ligne de données à partir du formulaire.
    Ce que le formulaire ne demande pas (avis, hôte, disponibilité…) prend la valeur
    habituelle des annonces du même quartier : la médiane pour les nombres.
    """
    voisines = df[(df["city"] == ville) & (df["neighbourhood_cleansed"] == quartier)]
    ligne = {c: float(voisines[c].median()) for c in NUMERIQUES}
    ligne.update({c: voisines[c].mode().iat[0] for c in CATEGORIES})
    ligne.update(saisie)
    ligne["city"], ligne["neighbourhood_cleansed"] = ville, quartier
    ligne["location_mois"] = int(saisie["minimum_nights"] >= 28)
    for _, colonne, _ in EQUIPEMENTS_FORMULAIRE:
        ligne[colonne] = int(colonne in equipements)
    noms = EQUIPEMENTS_DE_BASE + [nom for _, colonne, nom in EQUIPEMENTS_FORMULAIRE if colonne in equipements]
    ligne["n_amenities"] = float(len(noms))
    ligne["equipements"] = json.dumps(noms)
    ligne["texte"] = texte
    # Sans photo, les colonnes restent vides : les modèles utilisent alors le score photo moyen
    ligne.update(dict(zip(COLONNES_PHOTOS, photo if photo is not None else [np.nan] * len(COLONNES_PHOTOS))))
    X = pd.DataFrame([ligne])
    X["dist_centre_km"] = distance_centre(X)
    return X[COLONNES_ENTREE]


def page_estimer():
    fiches = lire_catalogue(DATE_CATALOGUE)
    df = charger()
    entete("Estimer un prix", "Décris un logement : les modèles estiment le prix d'une nuit.", fiches)

    gauche, droite = st.columns([1.15, 1], gap="medium")
    with gauche, st.container(border=True):
        st.markdown("##### Le logement")
        c1, c2 = st.columns(2)
        ville = c1.selectbox("Ville", sorted(df["city"].unique()), index=2)
        quartiers = df.loc[df["city"] == ville, "neighbourhood_cleansed"].value_counts().index.tolist()
        quartier = c2.selectbox("Quartier ou commune", quartiers, key=f"quartier_{ville}")
        c1, c2 = st.columns(2)
        type_logement = c1.selectbox("Type de logement", df["room_type"].value_counts().index.tolist())
        types = df.loc[df["room_type"] == type_logement, "property_type"].value_counts().index.tolist()
        type_bien = c2.selectbox("Type de bien", types)
        c1, c2, c3, c4 = st.columns(4)
        voyageurs = c1.number_input("Voyageurs", 1, 16, 2)
        chambres = c2.number_input("Chambres", 0, 10, 1)
        lits = c3.number_input("Lits", 1, 16, 1)
        bains = c4.number_input("Salles de bain", 0.0, 6.0, 1.0, step=0.5)
        nuits = st.slider("Nuits minimum", 1, 60, 2, help="À partir de 28 nuits, c'est une location au mois.")
        choisis_equip = st.pills("Équipements", [nom for nom, _, _ in EQUIPEMENTS_FORMULAIRE], selection_mode="multi",
                                 default=["Télévision", "Lave-linge"])
        texte = st.text_area("Titre et description (lus par les modèles qui utilisent le texte)",
                             "Charmant appartement lumineux . Appartement calme et rénové, proche des transports et des commerces.",
                             height=96)
        fichier_photo = st.file_uploader("Photo principale du logement (facultatif)", type=["jpg", "jpeg", "png", "webp"],
                                         help="Utilisée par les modèles qui regardent la photo : boosting, 5 réseaux "
                                              "enrichis, forêts enrichies.")
        photo = None
        if fichier_photo is not None:
            try:
                photo = nombres_de_la_photo(fichier_photo.getvalue())
            except ImportError:
                st.warning("Pour lire une photo, il faut installer CLIP : `pip install -r requirements-photos.txt`. "
                           "En attendant, le score photo moyen est utilisé.")
            except Exception:
                st.warning("Cette photo n'a pas pu être lue. Le score photo moyen est utilisé.")

    equipements = {colonne for nom, colonne, _ in EQUIPEMENTS_FORMULAIRE if nom in (choisis_equip or [])}
    saisie = dict(room_type=type_logement, property_type=type_bien, accommodates=float(voyageurs),
                  bedrooms=float(chambres), beds=float(lits), bathrooms=float(bains), minimum_nights=float(nuits))
    X = construire_annonce(df, ville, quartier, saisie, equipements, texte, photo)

    with droite:
        choisis = choisir_modeles(fiches, "modeles_estimer")
        if not choisis:
            st.info("Choisis au moins un modèle.")
            return
        lignes = calculer(choisis, X)
        principal = lignes[0]                    # le mieux classé des modèles choisis
        prix = [p for _, p in lignes]
        fourchette = (f"Les {len(lignes)} modèles choisis donnent entre {euros(min(prix))} et {euros(max(prix))}."
                      if len(lignes) > 1 else f"Erreur habituelle de ce modèle : ± {euros(principal[0]['cv']['mae'])}.")
        st.html(f"""
        <div class="estime"><p class="sur">Prix estimé · {html.escape(principal[0]['nom'])}</p>
          <b>{euros(principal[1])}</b> <small style="color:#94A3B8">la nuit</small>
          <p>{html.escape(quartier)}, {html.escape(ville)} · {fourchette}</p></div>""")
        tableau_predictions(lignes, avec_photo=photo is not None)
        if photo is not None:
            score, moyen = score_photo(photo)
            niveau = "au-dessus" if score > moyen else "en dessous"
            c1, c2 = st.columns([1, 1.6], vertical_alignment="center")
            c1.image(fichier_photo, use_container_width=True)
            c2.html(f"""<div class="panneau"><p class="sur">Classifieur d'images</p>
                <div class="grand" style="margin-top:0">{score:.0%}</div>
                <div class="petit">de chances que ce soit la photo d'un logement cher, {niveau} de la moyenne
                des annonces ({moyen:.0%}). CLIP résume la photo en 128 nombres, puis une régression logistique
                donne ce score.</div></div>""")
        st.caption("Ce que le formulaire ne demande pas (avis, ancienneté de l'hôte, disponibilité) prend la valeur "
                   "habituelle du quartier."
                   + ("" if photo is not None else " Sans photo, les modèles utilisent le score photo moyen."))


# --- La navigation ----------------------------------------------------------------------

if not FICHIER_CATALOGUE.exists() or not lire_catalogue(DATE_CATALOGUE):
    st.error("Aucun modèle enregistré dans `models/`. Lance d'abord : `python -m src.entrainer`")
    st.stop()

st.logo(str(DOSSIER_APP / "logo.svg"), icon_image=str(DOSSIER_APP / "logo_petit.svg"), size="large")
page = st.navigation([
    st.Page(page_tableau_de_bord, title="Tableau de bord", icon=":material/leaderboard:", url_path="tableau-de-bord", default=True),
    st.Page(page_estimer, title="Estimer un prix", icon=":material/calculate:", url_path="estimer"),
])
with st.sidebar:
    st.caption("Projet de machine learning · IPSSI")
    st.caption("Akram Amokrane · Yasser Ezzonfari · Mohamed Bouyabri")
page.run()
