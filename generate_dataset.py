#!/usr/bin/env python3
"""
Générateur de cas synthétiques de valeur liquidative (VL), sur le modèle du dossier `dataset/`.

Chaque cas est un dossier contenant :
  - donnees_du_fonds.xlsx  : feuilles « Registre des souscriptions » et « Actif global »
  - fiche_vl_publiee.xlsx  : feuille « Valeurs liquidatives » (VL publiées par catégorie de parts)
  - prospectus.pdf         : paramètres du fonds (nominal, catégories, périodicité, frais...)

Deux populations sont générées aléatoirement :
  - cas sains     : VL publiées = VL recalculées à partir des données et du prospectus
  - cas avec erreur : une ou deux erreurs injectées dans le calcul ou la publication

Les deux populations sont mélangées (identifiants cas_XXXX tirés au hasard), puis on écrit :
  - labels.csv             : une ligne par cas, avec le label (0 = pas d'erreur, 1 = erreur) et le détail
  - anomalies_detail.csv   : une ligne par valeur publiée erronée (valeur publiée vs valeur attendue)
  - dataset_concatene.csv  : toutes les lignes de VL publiées de tous les cas, avec le label

Modèle de calcul (identique pour tous les cas, et décrit dans chaque prospectus) :
  À chaque date de calcul t > 0 :
    r      = (Actif global_t - Souscriptions_t) / Σ_k ActifNet_{k,t-1} - 1
    Brut_k = ActifNet_{k,t-1} * (1 + r) + Souscriptions_{k,t}
    Frais_k = taux_gestion * prorata * Assiette_k
            + taux_admin   * prorata * Brut_k
            + taux_spécifique_k * prorata * Brut_k
    ActifNet_k = arrondi(Brut_k - Frais_k, 2) ;  VL_k = arrondi(ActifNet_k / Parts_k, 2)
  Les souscriptions sont faites au prix de la dernière VL publiée de la catégorie
  (au nominal pour l'ouverture d'une catégorie).

Usage :
  python generate_dataset.py --n-sains 100 --n-anomalies 100 --seed 42 --out dataset_genere
"""

from __future__ import annotations

import argparse
import calendar
import copy
import csv
import math
import random
import shutil
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import openpyxl
from openpyxl.styles import Font
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

# --------------------------------------------------------------------------------------
# Paramètres du fonds
# --------------------------------------------------------------------------------------

NOMS_1 = ["Ravel", "Bastide", "Méridien", "Solstice", "Obsidienne", "Ménestrel", "Alizé", "Cobalt",
          "Héliade", "Orféo", "Sirocco", "Vermeil", "Azuré", "Calliope", "Equinoxe", "Garance",
          "Lumen", "Opale", "Pléiade", "Quartz", "Rubicon", "Sénéchal", "Tramontane", "Zénith"]
NOMS_2 = ["Capital", "Croissance", "Expansion", "Transmission", "Innovation", "Patrimoine",
          "Développement", "Avenir", "Horizon", "Entreprises", "Rendement"]
ROMAINS = ["", "", "", " II", " III", " IV", " V"]

FORMES = {
    "FPCI": "fonds professionnel de capital investissement de droit français",
    "FIVG": "fonds d'investissement à vocation générale de droit français",
}
CATEGORIES = ["A1C", "A1D", "A2C", "A2D", "A3C", "A3D", "A4C", "A4D"]
FREQUENCES = ["hebdomadaire", "mensuelle", "trimestrielle", "semestrielle"]
ASSIETTES = ["an_prec_plus_souscriptions", "actif_net_avant_frais", "nominal_x_parts",
             "vl_prec_x_parts", "actif_net_moyen"]
CONVENTIONS = ["exact/365", "exact/360", "30/360"]
MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre",
        "octobre", "novembre", "décembre"]


@dataclass
class Fonds:
    nom: str
    forme: str
    date_constitution: date
    nominal: float
    categories: list[str]
    minimums: dict[str, int]
    frequence: str
    taux_gestion: float          # en % annuel
    assiette: str
    convention: str
    taux_admin: float            # en % annuel, 0 si absent
    frais_specifiques: dict[str, float]  # catégorie -> % annuel
    delai_publication: int       # jours ouvrés entre date de calcul et publication
    libelle_prefixe: bool        # "Part A1C" plutôt que "A1C"
    rendement_annuel: float
    volatilite: float
    convention_ecrite: bool = True   # False : le prospectus ne précise pas la base de jours


def fmt_pct(x: float) -> str:
    s = f"{x:.2f}".rstrip("0").rstrip(".")
    return s.replace(".", ",")


def fmt_eur(x: float) -> str:
    return f"{int(x):,}".replace(",", " ")


def tirer_fonds(rng: random.Random) -> Fonds:
    n_cat = rng.choices([1, 2, 3, 4], weights=[35, 25, 20, 20])[0]
    cats = sorted(rng.sample(CATEGORIES, n_cat))
    frais_spe = {}
    if n_cat >= 2 and rng.random() < 0.4:
        frais_spe[rng.choice(cats)] = round(rng.uniform(0.1, 0.8), 2)
    return Fonds(
        nom=f"{rng.choice(NOMS_1)} {rng.choice(NOMS_2)}{rng.choice(ROMAINS)}",
        forme=rng.choice(list(FORMES)),
        date_constitution=date(rng.randint(2014, 2023), rng.randint(1, 12), 1),
        nominal=rng.choice([10, 100, 100, 1000, 1000, 1000]),
        categories=cats,
        minimums={c: rng.choice([100_000, 250_000, 1_000_000]) for c in cats},
        frequence=rng.choices(FREQUENCES, weights=[10, 45, 30, 15])[0],
        taux_gestion=round(rng.uniform(0.5, 2.5), 2),
        assiette=rng.choice(ASSIETTES),
        convention=rng.choice(CONVENTIONS),
        taux_admin=round(rng.uniform(0.05, 0.3), 2) if rng.random() < 0.4 else 0.0,
        frais_specifiques=frais_spe,
        delai_publication=rng.choice([0, 0, 0, 1, 2, 3]),
        libelle_prefixe=rng.random() < 0.15,
        rendement_annuel=rng.uniform(-0.05, 0.15),
        volatilite=rng.uniform(0.04, 0.25),
        convention_ecrite=rng.random() > 0.3,
    )


# --------------------------------------------------------------------------------------
# Calendrier
# --------------------------------------------------------------------------------------

def jour_ouvre_precedent(d: date) -> date:
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def ajouter_jours_ouvres(d: date, n: int) -> date:
    while n > 0:
        d += timedelta(days=1)
        if d.weekday() < 5:
            n -= 1
    return d


def fin_de_mois(y: int, m: int) -> date:
    return date(y, m, calendar.monthrange(y, m)[1])


def dates_de_calcul(f: Fonds, n: int) -> list[date]:
    """Date de constitution puis n dates de calcul périodiques."""
    d0 = f.date_constitution
    out = [d0]
    if f.frequence == "hebdomadaire":
        d = d0 + timedelta(days=(4 - d0.weekday()) % 7 or 7)
        while len(out) <= n:
            out.append(d)
            d += timedelta(days=7)
        return out
    mois_ok = {"mensuelle": range(1, 13), "trimestrielle": (3, 6, 9, 12),
               "semestrielle": (6, 12)}[f.frequence]
    y, m = d0.year, d0.month
    while len(out) <= n:
        if m in mois_ok:
            d = jour_ouvre_precedent(fin_de_mois(y, m))
            if d > d0:
                out.append(d)
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return out


def prorata(convention: str, d1: date, d2: date) -> float:
    if convention == "exact/365":
        return (d2 - d1).days / 365
    if convention == "exact/360":
        return (d2 - d1).days / 360
    # 30E/360
    j1, j2 = min(d1.day, 30), min(d2.day, 30)
    return (360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (j2 - j1)) / 360


# --------------------------------------------------------------------------------------
# Moteur de calcul de VL
# --------------------------------------------------------------------------------------

@dataclass
class Souscription:
    t: int            # indice de la date de calcul
    categorie: str
    parts: int
    prix: float
    montant: float


@dataclass
class Perturbations:
    """Altérations du calcul (au niveau du moteur : elles se propagent aux dates suivantes)."""
    taux_gestion: tuple[int, float] | None = None      # (à partir de t, taux utilisé)
    assiette: tuple[int, str] | None = None
    convention: tuple[int, str] | None = None
    frais_facteur: tuple[int, float] | None = None     # (t, facteur) : 2 = frais prélevés deux fois
    frais_spe_mal_affectes: tuple[int, str] | None = None  # (à partir de t, catégorie à tort)
    souscription_ignoree: int | None = None            # indice dans le registre


def calculer_vl(f: Fonds, dates: list[date], registre: list[Souscription],
                actif_global: list[float], p: Perturbations | None = None):
    """Retourne une liste par date de dict catégorie -> (parts, actif_net, vl)."""
    p = p or Perturbations()
    parts = {c: 0 for c in f.categories}
    an = {c: 0.0 for c in f.categories}
    vl = {c: None for c in f.categories}
    resultats = []
    for t, d in enumerate(dates):
        subs = {c: 0.0 for c in f.categories}
        for i, s in enumerate(registre):
            if s.t == t and i != p.souscription_ignoree:
                subs[s.categorie] += s.montant
                parts[s.categorie] += s.parts
        if t == 0:
            for c in f.categories:
                an[c] = round(subs[c], 2)
        else:
            tot_prev = sum(an.values())
            r = (actif_global[t] - sum(subs.values())) / tot_prev - 1
            dcf_ok = prorata(f.convention, dates[t - 1], d)
            conv = p.convention[1] if p.convention and t >= p.convention[0] else f.convention
            dcf = prorata(conv, dates[t - 1], d) if conv != f.convention else dcf_ok
            taux = p.taux_gestion[1] if p.taux_gestion and t >= p.taux_gestion[0] else f.taux_gestion
            assiette = p.assiette[1] if p.assiette and t >= p.assiette[0] else f.assiette
            spe = dict(f.frais_specifiques)
            if p.frais_spe_mal_affectes and t >= p.frais_spe_mal_affectes[0] and spe:
                spe = {p.frais_spe_mal_affectes[1]: next(iter(spe.values()))}
            nouveau = {}
            for c in f.categories:
                if parts[c] == 0:
                    nouveau[c] = 0.0
                    continue
                brut = an[c] * (1 + r) + subs[c]
                vl_ref = vl[c] if vl[c] else f.nominal
                base = {
                    "an_prec_plus_souscriptions": an[c] + subs[c],
                    "actif_net_avant_frais": brut,
                    "nominal_x_parts": f.nominal * parts[c],
                    "vl_prec_x_parts": vl_ref * parts[c],
                    "actif_net_moyen": (an[c] + subs[c] + brut) / 2,
                }[assiette]
                frais = (taux / 100 * dcf * base + f.taux_admin / 100 * dcf * brut
                         + spe.get(c, 0.0) / 100 * dcf * brut)
                if p.frais_facteur and p.frais_facteur[0] == t:
                    frais *= p.frais_facteur[1]
                nouveau[c] = round(brut - frais, 2)
            an = nouveau
        for c in f.categories:
            vl[c] = round(an[c] / parts[c], 2) if parts[c] else None
        resultats.append({c: (parts[c], an[c], vl[c] or 0.0) for c in f.categories})
    return resultats


def simuler_fonds(f: Fonds, rng: random.Random):
    """Simule le registre des souscriptions et l'actif global (données « vraies »)."""
    n = {"hebdomadaire": rng.randint(6, 14), "mensuelle": rng.randint(5, 12),
         "trimestrielle": rng.randint(4, 10), "semestrielle": rng.randint(4, 8)}[f.frequence]
    dates = dates_de_calcul(f, n)
    registre: list[Souscription] = []
    actif_global: list[float] = []
    ouvertes: set[str] = set()

    def montant_cible(c):
        lo = max(f.minimums[c], 100_000)
        return math.exp(rng.uniform(math.log(lo), math.log(max(lo * 3, 30_000_000))))

    # Closing initial : 1 ou 2 catégories au nominal
    for c in rng.sample(f.categories, min(len(f.categories), rng.choice([1, 1, 2]))):
        nb = math.ceil(montant_cible(c) / f.nominal)
        registre.append(Souscription(0, c, nb, float(f.nominal), round(nb * f.nominal, 2)))
        ouvertes.add(c)
    actif_global.append(round(sum(s.montant for s in registre), 2))

    for t in range(1, len(dates)):
        res = calculer_vl(f, dates[:t], registre, actif_global)[-1]
        # Nouvelles souscriptions à la date t
        for c in f.categories:
            proba = 0.45 if c not in ouvertes else 0.2
            if rng.random() < proba:
                prix = res[c][2] if c in ouvertes else float(f.nominal)
                nb = math.ceil(montant_cible(c) / prix)
                registre.append(Souscription(t, c, nb, prix, round(nb * prix, 2)))
                ouvertes.add(c)
        # Performance du portefeuille sur la période
        dt = (dates[t] - dates[t - 1]).days / 365
        r = rng.gauss(f.rendement_annuel * dt, f.volatilite * math.sqrt(dt))
        subs = sum(s.montant for s in registre if s.t == t)
        actif_global.append(round(sum(v[1] for v in res.values()) * (1 + r) + subs, 2))
    return dates, registre, actif_global


# --------------------------------------------------------------------------------------
# Anomalies
# --------------------------------------------------------------------------------------

# Uniquement des ERREURS (pas de fraude) : le label est 0 = pas d'erreur, 1 = erreur.
TYPES_ANOMALIES = {
    # type : description
    "taux_frais_errone": "Taux de frais de gestion appliqué différent du prospectus",
    "assiette_frais_erronee": "Assiette des frais de gestion différente du prospectus",
    "convention_jours_erronee": "Convention de décompte des jours différente du prospectus",
    "frais_doubles": "Frais de la période prélevés deux fois",
    "frais_specifiques_mal_affectes": "Frais propres à une catégorie imputés à une autre catégorie",
    "souscription_omise": "Souscription du registre non prise en compte dans les parts et l'actif net",
    "nombre_parts_errone": "Nombre de parts publié différent du registre",
    "inversion_chiffres": "Inversion de deux chiffres dans la VL publiée",
}


def appliquer_publication(type_a, publie, dates, f, rng):
    """Anomalies introduites au moment de la publication (pas de propagation)."""
    lignes = [(t, c) for t in range(1, len(dates)) for c in f.categories if publie[t][c][0] > 0]
    if type_a == "nombre_parts_errone":
        t, c = rng.choice(lignes)
        nb, an, _ = publie[t][c]
        delta = rng.choice([1, -1]) * rng.randint(10, max(11, int(nb * 0.05)))
        nb2 = max(1, nb + delta)
        publie[t][c] = (nb2, an, round(an / nb2, 2))
        return t, c
    if type_a == "inversion_chiffres":
        rng.shuffle(lignes)
        for t, c in lignes:
            nb, an, v = publie[t][c]
            s = f"{v:.2f}"
            pos = [i for i in range(len(s) - 1)
                   if s[i] != "." and s[i + 1] != "." and s[i] != s[i + 1] and not (i == 0 and s[1] == "0")]
            if pos:
                i = rng.choice(pos)
                s2 = s[:i] + s[i + 1] + s[i] + s[i + 2:]
                publie[t][c] = (nb, an, float(s2))
                return t, c
        return None
    raise ValueError(type_a)


def construire_perturbation(type_a, f, dates, registre, rng) -> tuple[Perturbations, int, str] | None:
    """Anomalies introduites dans le moteur de calcul (elles se propagent)."""
    T = len(dates)
    t0 = rng.randint(1, T - 1)
    p = Perturbations()
    cat = ""
    if type_a == "taux_frais_errone":
        choix = [f.taux_gestion * rng.uniform(1.2, 1.8), f.taux_gestion * rng.uniform(0.3, 0.8)]
        s = f"{f.taux_gestion:.2f}"
        if s[0] != s[2]:
            choix.append(float(s[2] + "." + s[0] + s[3]))  # inversion de chiffres dans le taux
        p.taux_gestion = (t0, round(rng.choice(choix), 2))
    elif type_a == "assiette_frais_erronee":
        p.assiette = (t0, rng.choice([a for a in ASSIETTES if a != f.assiette]))
    elif type_a == "convention_jours_erronee":
        p.convention = (t0, rng.choice([c for c in CONVENTIONS if c != f.convention]))
    elif type_a == "frais_doubles":
        p.frais_facteur = (t0, 2.0)
    elif type_a == "frais_specifiques_mal_affectes":
        if not f.frais_specifiques:
            return None
        c_spe = next(iter(f.frais_specifiques))
        cat = rng.choice([c for c in f.categories if c != c_spe])
        p.frais_spe_mal_affectes = (t0, cat)
    elif type_a == "souscription_omise":
        idx = [i for i, s in enumerate(registre) if s.t >= 1]
        if not idx:
            return None
        i = rng.choice(idx)
        # On ne peut pas omettre la seule souscription d'une catégorie qui serait alors vide
        p.souscription_ignoree = i
        t0, cat = registre[i].t, registre[i].categorie
    else:
        raise ValueError(type_a)
    return p, t0, cat


TYPES_PUBLICATION = {"nombre_parts_errone", "inversion_chiffres"}


def comparer(f, dates, publie, attendu):
    diffs = []
    for t in range(len(dates)):
        for c in f.categories:
            for j, champ in enumerate(["Nombre de parts", "Actif net", "Valeur liquidative"]):
                a, b = publie[t][c][j], attendu[t][c][j]
                if abs(a - b) > (0.005 if j else 0):
                    diffs.append((t, c, champ, a, b))
    return diffs


def generer_cas(rng: random.Random, avec_anomalie: bool, max_essais: int = 50):
    for _ in range(max_essais):
        f = tirer_fonds(rng)
        if not avec_anomalie:
            dates, registre, ag = simuler_fonds(f, rng)
            publie = calculer_vl(f, dates, registre, ag)
            return f, dates, registre, ag, publie, [], []

        n_types = 1 if rng.random() < 0.8 else 2
        types = rng.sample(list(TYPES_ANOMALIES), n_types)
        dates, registre, ag = simuler_fonds(f, rng)
        attendu = calculer_vl(f, dates, registre, ag)
        publie = copy.deepcopy(attendu)
        infos = []
        ok = True
        for type_a in sorted(types, key=lambda x: x in TYPES_PUBLICATION):
            if type_a in TYPES_PUBLICATION:
                res = appliquer_publication(type_a, publie, dates, f, rng)
                if res is None:
                    ok = False
                    break
                infos.append((type_a, res[0], res[1]))
            else:
                res = construire_perturbation(type_a, f, dates, registre, rng)
                if res is None:
                    ok = False
                    break
                p, t0, cat = res
                if any(i[0] not in TYPES_PUBLICATION for i in infos):
                    ok = False  # une seule perturbation moteur par cas
                    break
                publie = calculer_vl(f, dates, registre, ag, p)
                infos.append((type_a, t0, cat))
        if not ok:
            continue
        diffs = comparer(f, dates, publie, attendu)
        details = list(diffs)
        # L'erreur doit être détectable sur au moins une valeur publiée
        if not details:
            continue
        if any(i[0] == "souscription_omise" for i in infos) and any(
                publie[t][c][0] == 0 and attendu[t][c][0] > 0 for t in range(len(dates)) for c in f.categories):
            continue  # catégorie entièrement vidée : on évite ce cas dégénéré
        return f, dates, registre, ag, publie, infos, details
    raise RuntimeError("Impossible de générer un cas valide")


# --------------------------------------------------------------------------------------
# Écriture des fichiers
# --------------------------------------------------------------------------------------

def to_dt(d: date):
    from datetime import datetime
    return datetime(d.year, d.month, d.day)


def ecrire_xlsx(chemin: Path, feuilles: dict[str, tuple[list[str], list[list]]]):
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for nom, (entetes, lignes) in feuilles.items():
        ws = wb.create_sheet(nom)
        ws.append(entetes)
        for cell in ws[1]:
            cell.font = Font(bold=True)
        for l in lignes:
            ws.append(l)
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = max(14, len(str(col[0].value)) + 4)
            for cell in col[1:]:
                if hasattr(cell.value, "year"):
                    cell.number_format = "yyyy-mm-dd"
    wb.save(chemin)


def libelle(f: Fonds, c: str) -> str:
    return f"Part {c}" if f.libelle_prefixe else c


def ecrire_cas(dossier: Path, f, dates, registre, ag, publie, rng):
    dossier.mkdir(parents=True, exist_ok=True)
    ecrire_xlsx(dossier / "donnees_du_fonds.xlsx", {
        "Registre des souscriptions": (
            ["Date", "Catégorie de parts", "Nombre de parts", "Prix unitaire", "Montant souscrit"],
            [[to_dt(dates[s.t]), s.categorie, s.parts, s.prix, s.montant] for s in registre]),
        "Actif global": (
            ["Date d'arrêté", "Actif global du Fonds"],
            [[to_dt(d), a] for d, a in zip(dates, ag)]),
    })
    lignes = []
    for t, d in enumerate(dates):
        dp = d if t == 0 else ajouter_jours_ouvres(d, f.delai_publication)
        for c in f.categories:
            nb, an, v = publie[t][c]
            lignes.append([to_dt(dp), libelle(f, c), nb, an, v])
    ecrire_xlsx(dossier / "fiche_vl_publiee.xlsx", {
        "Valeurs liquidatives": (
            ["Date de publication", "Libellé de la part", "Nombre de parts", "Actif net", "Valeur liquidative"],
            lignes)})
    ecrire_prospectus(dossier / "prospectus.pdf", f, rng)


# --------------------------------------------------------------------------------------
# Prospectus
# --------------------------------------------------------------------------------------

TEXTE_ASSIETTE = {
    "an_prec_plus_souscriptions": [
        "l'actif net de la catégorie établi à la valeur liquidative précédente, augmenté des souscriptions "
        "intervenues depuis",
        "l'actif net de la catégorie au dernier arrêté, majoré des montants souscrits depuis cette date",
        "la somme de l'actif net de la précédente valeur liquidative et des apports reçus sur la période"],
    "actif_net_avant_frais": [
        "l'actif net de la catégorie avant imputation des frais de la période",
        "l'actif net de la catégorie à la date de calcul, avant déduction des frais courus sur la période",
        "la valeur de l'actif de la catégorie à la date d'arrêté, frais de la période non déduits"],
    "nominal_x_parts": [
        "la valeur liquidative d'origine (nominal) multipliée par le nombre de parts en circulation",
        "le montant nominal des parts en circulation",
        "le produit du nombre de parts émises et de leur valeur nominale"],
    "vl_prec_x_parts": [
        "la dernière valeur liquidative publiée de la catégorie multipliée par le nombre de parts en "
        "circulation à la date de calcul",
        "le produit de la valeur liquidative précédemment publiée par le nombre de parts existant à la date "
        "de calcul",
        "le nombre de parts en circulation valorisé à la dernière valeur liquidative connue"],
    "actif_net_moyen": [
        "l'actif net moyen de la période, défini comme la moyenne entre l'actif net de la catégorie à la valeur "
        "liquidative précédente augmenté des souscriptions de la période, et l'actif net de la catégorie avant "
        "imputation des frais",
        "la moyenne arithmétique de l'actif net de début de période (souscriptions de la période comprises) et "
        "de l'actif net de fin de période avant frais"],
}
TEXTE_CONVENTION = {
    "exact/365": [
        "prorata temporis, sur une base de trois cent soixante-cinq jours",
        "prorata temporis, jours exacts rapportés à 365",
        "au prorata du nombre de jours écoulés sur une année de 365 jours"],
    "exact/360": ["prorata temporis, sur la base exact/360",
                  "prorata temporis, jours exacts rapportés à 360",
                  "au prorata du nombre réel de jours écoulés, sur une année de 360 jours"],
    "30/360": ["prorata temporis, sur la base 30/360", "prorata temporis, selon la convention 30/360",
               "prorata temporis, en comptant des mois de trente jours et une année de trois cent soixante jours"],
    "non_ecrite": ["prorata temporis", "au prorata de la durée de la période", "prorata temporis, à chaque date "
                   "de calcul de la valeur liquidative"],
}
TEXTE_FREQUENCE = {
    "hebdomadaire": ["La valeur liquidative est calculée le vendredi de chaque semaine, selon une fréquence "
                     "hebdomadaire.",
                     "La valeur liquidative est déterminée chaque semaine, sur la base des cours du vendredi.",
                     "Une valeur liquidative est établie hebdomadairement, le dernier jour ouvré de la semaine."],
    "mensuelle": ["La valeur liquidative est établie selon une périodicité mensuelle, le dernier jour ouvré "
                  "de chaque mois civil.",
                  "La valeur liquidative est calculée le dernier jour ouvré du mois, selon une fréquence mensuelle.",
                  "La valeur liquidative est arrêtée à la fin de chaque mois, le dernier jour ouvré."],
    "trimestrielle": ["La valeur liquidative est calculée le dernier jour ouvré de mars, juin, septembre et "
                      "décembre, selon une fréquence trimestrielle.",
                      "La valeur liquidative est établie à la fin de chaque trimestre civil, le dernier jour ouvré.",
                      "Le Fonds publie une valeur liquidative trimestrielle, arrêtée au dernier jour ouvré du trimestre."],
    "semestrielle": ["La valeur liquidative est établie selon une périodicité semestrielle, le trente juin et "
                     "le trente-et-un décembre, ou le jour ouvré précédent.",
                     "La valeur liquidative est calculée deux fois par an, au dernier jour ouvré de chaque semestre "
                     "civil."],
}

DEFINITIONS = [
    ("Actif Net", "la valeur de l'ensemble des actifs du Fonds diminuée de ses dettes et engagements, telle "
                  "qu'arrêtée à une Date de Calcul."),
    ("Actif Global", "la valeur de l'ensemble des actifs du Fonds avant imputation des frais de la période, "
                     "telle que communiquée par le Dépositaire à chaque Date d'Arrêté."),
    ("Catégorie de Parts", "un ensemble de Parts auxquelles sont attachés des droits identiques, distincts de "
                           "ceux des autres catégories."),
    ("Closing", "une date à laquelle la Société de Gestion arrête les souscriptions reçues et procède à "
                "l'émission des Parts correspondantes."),
    ("Date d'Arrêté", "chaque date à laquelle les comptes du Fonds sont arrêtés en vue de l'établissement de la "
                      "Valeur Liquidative."),
    ("Date de Calcul", "la date à laquelle la Valeur Liquidative est établie, qui peut différer de la date à "
                       "laquelle elle est diffusée."),
    ("Dépositaire", "l'établissement auquel sont confiées la conservation des actifs du Fonds et la "
                    "surveillance de la régularité des décisions de la Société de Gestion."),
    ("Frais de Gestion", "la rémunération due à la Société de Gestion au titre de la gestion du Fonds, dont "
                         "l'assiette et le taux sont énoncés au présent prospectus."),
    ("Jour Ouvré", "tout jour autre qu'un samedi, un dimanche ou un jour férié légal en France."),
    ("Part", "une fraction du Fonds, émise au profit d'un Porteur en contrepartie de son Apport."),
    ("Porteur", "toute personne inscrite au registre des Parts du Fonds à raison des Parts qu'elle détient."),
    ("Prime d'Émission", "la somme acquittée par un souscripteur au-delà du nominal, destinée à l'égaliser avec "
                         "les souscripteurs antérieurs."),
    ("Registre", "le registre des Parts tenu par le teneur de registre désigné par la Société de Gestion."),
    ("Valeur Liquidative", "le montant obtenu en rapportant l'Actif Net d'une Catégorie de Parts au nombre de "
                           "Parts de cette catégorie en circulation."),
]
RISQUES = [
    "Risque de perte en capital. Le Fonds ne bénéficie d'aucune garantie ni protection du capital investi.",
    "Risque lié à la valorisation. Les actifs non cotés font l'objet d'évaluations reposant sur des hypothèses "
    "et des méthodes susceptibles d'évoluer.",
    "Risque d'illiquidité des actifs. Les participations détenues par le Fonds ne sont pas admises aux "
    "négociations sur un marché réglementé.",
    "Risque de concentration. Le portefeuille peut se trouver concentré sur un nombre restreint de participations.",
    "Risque de change. Les actifs libellés dans une devise autre que l'euro exposent le Fonds aux variations "
    "des parités.",
    "Risque opérationnel. Une défaillance des systèmes ou des prestataires peut entraîner des erreurs de "
    "traitement préjudiciables au Fonds.",
    "Risque de dilution. L'émission de Parts nouvelles lors de Closings ultérieurs modifie la quote-part des "
    "Porteurs existants dans l'Actif Net.",
    "Risque fiscal. L'évolution de la législation fiscale est susceptible de modifier le traitement des revenus "
    "et des plus-values du Fonds ou de ses Porteurs.",
    "Risque de durabilité. La survenance d'un événement environnemental, social ou de gouvernance peut affecter "
    "négativement la valeur d'un Investissement.",
]


def ecrire_prospectus(chemin: Path, f: Fonds, rng: random.Random):
    styles = getSampleStyleSheet()
    corps = ParagraphStyle("corps", parent=styles["Normal"], fontName="Helvetica", fontSize=10,
                           leading=13.5, alignment=TA_JUSTIFY, spaceAfter=6)
    titre = ParagraphStyle("titre", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=20)
    sous = ParagraphStyle("sous", parent=corps, alignment=TA_CENTER, fontName="Helvetica-Oblique")
    h = ParagraphStyle("h", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=12, spaceBefore=10)

    d = f.date_constitution
    jour = "1er" if d.day == 1 else str(d.day)
    date_txt = f"{jour} {MOIS[d.month - 1]} {d.year}"
    el = [Paragraph(f.nom, titre), Paragraph(f"{FORMES[f.forme]} — prospectus", sous), Spacer(1, 0.6 * cm)]
    n = 0

    def section(t, paras):
        nonlocal n
        n += 1
        el.append(Paragraph(f"{n}. {t}", h))
        for p in paras:
            el.append(Paragraph(p, corps))

    section("Caractéristiques générales", [rng.choice([
        f"Le Fonds est un {FORMES[f.forme]}, constitué le {date_txt}. Sa devise de référence est l'euro.",
        f"Constitué le {date_txt}, le Fonds revêt la forme d'un {FORMES[f.forme]}. Il est libellé en euros."])])
    section("Définitions", ["Pour les besoins du présent prospectus, les termes commençant par une majuscule ont "
                            "le sens qui leur est donné ci-après."]
            + [f"« {k} » désigne {v}" for k, v in DEFINITIONS])
    section("Acteurs du Fonds", [
        "La société de gestion assure la gestion du Fonds et la détermination de sa valeur liquidative. Elle est "
        "agréée par l'Autorité des marchés financiers.",
        "Le dépositaire assure la conservation des actifs du Fonds et communique l'actif global à chaque date "
        "d'arrêté.",
        "Le commissaire aux comptes certifie les comptes annuels du Fonds."])
    section("Facteurs de risque", rng.sample(RISQUES, rng.randint(5, len(RISQUES))))
    section("Stratégie d'investissement", [
        "Le Fonds investit à titre principal dans des sociétés non cotées établies dans l'Union européenne. "
        f"L'exposition à un même émetteur ne peut excéder {rng.choice([10, 15, 20])} % de l'actif.",
        f"Le Fonds peut détenir à titre accessoire des liquidités, dans la limite de {rng.choice([5, 10])} % de "
        "son actif."])
    parts_txt = [rng.choice([f"La valeur nominale d'une part est fixée à {fmt_eur(f.nominal)} euros.",
                             f"Chaque part est émise pour une valeur nominale de {fmt_eur(f.nominal)} euros."])]
    for c in f.categories:
        nature = ("capitalisent l'intégralité de leurs revenus" if c.endswith("C")
                  else "donnent lieu à distribution des sommes distribuables")
        parts_txt.append(f"Catégorie {c}. Ces parts {nature} et requièrent une souscription initiale d'au moins "
                         f"{fmt_eur(f.minimums[c])} euros.")
    parts_txt.append("Toute souscription postérieure à l'ouverture d'une catégorie est effectuée au prix de la "
                     "dernière valeur liquidative publiée de cette catégorie ; la première souscription d'une "
                     "catégorie est effectuée au nominal.")
    section("Parts du Fonds", parts_txt)
    pub = ("le jour même de la date de calcul" if f.delai_publication == 0
           else f"dans un délai de {f.delai_publication} jour(s) ouvré(s) suivant la date de calcul")
    section("Modalités de fonctionnement et de gestion", [
        rng.choice(TEXTE_FREQUENCE[f.frequence]),
        f"La valeur liquidative est publiée {pub}."])
    tx, assiette = fmt_pct(f.taux_gestion), rng.choice(TEXTE_ASSIETTE[f.assiette])
    prorata_txt = rng.choice(TEXTE_CONVENTION[f.convention if f.convention_ecrite else "non_ecrite"])
    frais = [rng.choice([
        f"Il est perçu par la société de gestion des frais de gestion de {tx} % par an, "
        f"calculés sur {assiette}. Le prélèvement intervient {prorata_txt}.",
        f"Les frais de gestion financière s'élèvent à {tx} % l'an. Ils ont pour assiette "
        f"{assiette}. Le calcul est conduit {prorata_txt}.",
        f"La commission de gestion revenant à la société de gestion est fixée à {tx} % par an. Son assiette est "
        f"{assiette}. Elle est décomptée {prorata_txt}.",
        f"La société de gestion perçoit une rémunération annuelle de {tx} %, assise sur {assiette}, "
        f"et calculée {prorata_txt}."])]
    if f.taux_admin:
        frais.append(f"Les frais administratifs externes sont assis sur l'actif net de la catégorie avant "
                     f"imputation des frais, au taux annuel de {fmt_pct(f.taux_admin)} %, selon le même prorata.")
    for c, tx in f.frais_specifiques.items():
        frais.append(f"Les parts de catégorie {c} supportent en outre des frais de tenue de compte de "
                     f"{fmt_pct(tx)} % par an, assis sur l'actif net de cette catégorie avant imputation des "
                     f"frais, qui leur sont directement affectés et ne sont pas répartis entre les autres catégories.")
    section("Frais et commissions", frais)
    section("Règles d'évaluation de l'actif", [
        "L'évaluation des actifs et passifs est conduite à la valeur actuelle, entendue comme la valeur probable "
        "de négociation hors frais de cession.",
        "À chaque date de calcul, la variation de l'actif global hors souscriptions de la période est répartie "
        "entre les catégories de parts au prorata de leur actif net à la valeur liquidative précédente. Les "
        "souscriptions de la période sont affectées à la catégorie souscrite. Les frais sont ensuite imputés "
        "à chaque catégorie.",
        "Pour chaque catégorie de parts, la valeur liquidative résulte de la division de la quote-part d'actif net "
        "correspondante par le nombre de parts en circulation dans cette catégorie. L'actif net et la valeur "
        "liquidative sont arrondis au centime d'euro."])
    section("Modalités de souscription et de rachat", [
        "Les parts sont nominatives et inscrites en compte auprès du teneur de registre.",
        "Le Fonds est fermé aux rachats pendant toute la durée de la période de blocage."])
    section("Régime fiscal", ["Le régime fiscal applicable aux porteurs dépend de leur situation personnelle et de "
                              "leur État de résidence."])
    section("Durée de vie et liquidation", [
        f"Le Fonds est constitué pour une durée de {rng.choice(['huit', 'dix', 'douze'])} ans à compter de sa "
        "constitution, prorogeable deux fois par période d'un an sur décision de la société de gestion."])
    section("Réclamations et médiation", [
        "Toute réclamation peut être adressée par écrit au service compétent de la société de gestion. En "
        "l'absence de réponse satisfaisante, le porteur peut saisir le médiateur de l'Autorité des marchés "
        "financiers."])

    def pied(canvas, doc):
        canvas.setFont("Helvetica", 9)
        canvas.drawCentredString(A4[0] / 2, A4[1] - 1.2 * cm, f"- {doc.page} -")

    doc = SimpleDocTemplate(str(chemin), pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm,
                            topMargin=2 * cm, bottomMargin=2 * cm, title=f.nom, author=f.nom)
    doc.build(el, onFirstPage=pied, onLaterPages=pied)


# --------------------------------------------------------------------------------------
# Programme principal
# --------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-sains", type=int, default=100, help="nombre de cas sans anomalie")
    ap.add_argument("--n-anomalies", type=int, default=100, help="nombre de cas avec erreur")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "dataset_genere")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True)

    # 1) Deux datasets générés séparément
    sains = [generer_cas(rng, False) for _ in range(args.n_sains)]
    anomalies = [generer_cas(rng, True) for _ in range(args.n_anomalies)]

    # 2) Concaténation et mélange
    tous = [(0, c) for c in sains] + [(1, c) for c in anomalies]
    rng.shuffle(tous)

    labels, details_rows, concat_rows = [], [], []
    for k, (label, (f, dates, registre, ag, publie, infos, details)) in enumerate(tous, start=1):
        id_cas = f"cas_{k:04d}"
        ecrire_cas(args.out / "cas" / id_cas, f, dates, registre, ag, publie, rng)
        types = [i[0] for i in infos]
        lignes_err = {(t, c) for t, c, *_ in details}
        labels.append({
            "id_cas": id_cas,
            "label": label,
            "types_anomalies": "|".join(types),
            "description": " | ".join(TYPES_ANOMALIES[t] for t in types),
            "dates_anomalies": "|".join(dates[i[1]].isoformat() for i in infos),
            "categories_anomalies": "|".join(i[2] for i in infos),
            "nb_valeurs_erronees": len(details),
            "nom_fonds": f.nom,
            "forme": f.forme,
            "date_constitution": f.date_constitution.isoformat(),
            "nominal": f.nominal,
            "categories": "|".join(f.categories),
            "frequence_vl": f.frequence,
            "taux_frais_gestion_pct": f.taux_gestion,
            "assiette_frais": f.assiette,
            "convention_jours": f.convention,
            "convention_dans_prospectus": int(f.convention_ecrite),
            "taux_frais_admin_pct": f.taux_admin,
            "frais_specifiques": "|".join(f"{c}:{v}" for c, v in f.frais_specifiques.items()),
            "nb_dates_vl": len(dates),
            "nb_souscriptions": len(registre),
        })
        for t, c, champ, val_pub, val_att in details:
            details_rows.append({"id_cas": id_cas, "date_arrete": dates[t].isoformat(), "categorie": c,
                                 "champ": champ, "valeur_publiee": val_pub, "valeur_attendue": val_att,
                                 "ecart": round(val_pub - val_att, 2)})
        for t, d in enumerate(dates):
            subs = {c: (0, 0.0) for c in f.categories}
            for s in registre:
                if s.t == t:
                    p0, m0 = subs[s.categorie]
                    subs[s.categorie] = (p0 + s.parts, round(m0 + s.montant, 2))
            for c in f.categories:
                nb, an, v = publie[t][c]
                concat_rows.append({
                    "id_cas": id_cas, "label_cas": label,
                    "ligne_anormale": int((t, c) in lignes_err),
                    "date_arrete": d.isoformat(),
                    "date_publication": (d if t == 0 else ajouter_jours_ouvres(d, f.delai_publication)).isoformat(),
                    "categorie": c, "nombre_parts_publie": nb, "actif_net_publie": an, "vl_publiee": v,
                    "actif_global_fonds": ag[t], "parts_souscrites": subs[c][0], "montant_souscrit": subs[c][1],
                    "nominal": f.nominal, "frequence_vl": f.frequence, "taux_frais_gestion_pct": f.taux_gestion,
                    "assiette_frais": f.assiette, "convention_jours": f.convention,
                    "taux_frais_admin_pct": f.taux_admin,
                    "taux_frais_specifiques_pct": f.frais_specifiques.get(c, 0.0),
                })

    def ecrire_csv(nom, rows):
        with open(args.out / nom, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter=";")
            w.writeheader()
            w.writerows(rows)

    ecrire_csv("labels.csv", labels)
    if details_rows:
        ecrire_csv("anomalies_detail.csv", details_rows)
    ecrire_csv("dataset_concatene.csv", concat_rows)
    print(f"{len(tous)} cas écrits dans {args.out} "
          f"({args.n_sains} sans erreur, {args.n_anomalies} avec erreur)")


if __name__ == "__main__":
    main()
