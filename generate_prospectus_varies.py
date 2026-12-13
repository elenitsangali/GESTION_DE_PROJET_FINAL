#!/usr/bin/env python3
"""
Génère des prospectus VRAIMENT DIFFÉRENTS de ceux de generate_dataset.py, pour mesurer à quel point
l'extraction des règles résiste à des documents qu'elle n'a jamais vus.

generate_dataset.py écrit toujours le même document : mêmes 13 sections numérotées « 1. Titre », mêmes phrases
à quelques variantes près. Un modèle entraîné dessus peut apprendre ces gabarits par cœur au lieu de
comprendre les règles. Ici, tout change :

  Mise en page (« style »)
    articles     règlement juridique : « TITRE III », « Article 21 – Rémunération », sous-articles 21.1, 21.2...
                 La règle des frais est ÉCLATÉE sur plusieurs sous-articles.
    tableau      fiche signalétique en tableau (taux, assiette, périodicité dans des cellules), puis du texte
    faq          questions-réponses en langage courant (« Combien coûte la gestion du fonds ? »)
    definitions  l'assiette est définie dans le glossaire ; la section des frais ne fait qu'y RENVOYER
    puces        listes à puces « • Taux annuel : 1,35 % HT », sans phrases complètes
  Options ajoutées au hasard
    deux_colonnes  texte sur deux colonnes (l'ordre de lecture du PDF devient piégeux)
    scan           pages transformées en images légèrement penchées et bruitées : il faut l'OCR
  Contenu
    - formulations nouvelles de l'assiette, de la fréquence et de la base de jours (aucune n'est reprise de
      generate_dataset.py) ;
    - modalités rares : VL quotidienne, bimensuelle, annuelle ; assiette « VL du jour × parts » ;
    - nombres écrits autrement : « 1.5% », « 1,50 pour cent », « 150 points de base », « EUR 1 000 », « mille
      euros » ;
    - DISTRACTEURS : autres pourcentages (droits d'entrée, frais de constitution, carried interest, TFAM...),
      autres montants (souscription minimale...), autres périodicités (rapport semestriel, lettre trimestrielle...),
      ancien taux de frais remplacé par un nouveau.

Chaque prospectus est annoté (vérité terrain) au même format que dataset/annotations_reelles.json, avec en plus
son style et la liste de ses difficultés, pour analyser les erreurs par difficulté (evaluer.py --protocoles E3).

Usage :
    python generate_prospectus_varies.py --n 100 --seed 7 --out dataset_varie
"""
from __future__ import annotations

import argparse
import io
import json
import random
import shutil
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4, letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (BaseDocTemplate, Frame, PageTemplate, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

STYLES = ["articles", "tableau", "faq", "definitions", "puces"]

NOMS_1 = ["Atlas", "Boréal", "Cassiopée", "Dauphiné", "Estuaire", "Faubourg", "Granit", "Hermine", "Iroise",
          "Jade", "Kerguelen", "Lagune", "Mistral", "Nacre", "Orion", "Presqu'île", "Ressac", "Sémaphore",
          "Tanagra", "Ubac", "Vauban", "Ysée"]
NOMS_2 = ["Ventures", "Impact", "Santé", "Régions", "Innovation PME", "Infrastructures", "Proximité",
          "Transition", "Industrie", "Selection", "Opportunités", "Mezzanine"]
FORMES = {"FCPR": "fonds commun de placement à risques", "FCPI": "fonds commun de placement dans l'innovation",
          "FIP": "fonds d'investissement de proximité", "FPCI": "fonds professionnel de capital investissement",
          "SLP": "société de libre partenariat"}
SDG = ["Cassini Gestion", "Hauteville Partners", "Lanterne Capital", "Rivoli Asset Management",
       "Sablons Investissement", "Montsouris Gestion"]
CATEGORIES = ["A", "B", "C", "I", "R", "A1", "A2", "B1", "P"]

# --------------------------------------------------------------------------------------
# Formulations NOUVELLES (aucune n'apparaît dans generate_dataset.py)
# --------------------------------------------------------------------------------------
ASSIETTES = {
    "prev_nav_plus_subscriptions": [
        "l'actif net constaté lors de la précédente valorisation, auquel s'ajoutent les capitaux souscrits depuis lors",
        "la dernière évaluation de l'actif net, complétée des apports libérés au cours de la période",
        "l'actif net d'ouverture de la période, souscriptions nouvelles incluses"],
    "average_nav": [
        "la moyenne de l'actif net observé en début et en fin de période",
        "la demi-somme de l'actif net d'ouverture et de l'actif net de clôture de la période",
        "l'encours moyen du fonds sur la période considérée"],
    "nav_before_period_fees": [
        "l'actif net de clôture de la période, avant prise en compte des frais qui s'y rapportent",
        "l'actif net brut de frais à la date de valorisation",
        "la valeur des actifs nets à la date de calcul, hors frais courus sur la période"],
    "initial_nav_x_units": [
        "le montant des souscriptions libérées, évalué à la valeur d'origine des parts",
        "le capital souscrit, soit le nombre de parts émises multiplié par leur valeur d'origine",
        "les engagements des porteurs retenus pour leur valeur initiale"],
    "last_nav_x_units": [
        "le nombre de parts en circulation multiplié par la valeur liquidative de la période précédente",
        "la valorisation des parts existantes sur la base de la dernière valeur liquidative arrêtée",
        "l'encours de parts évalué à la valeur liquidative antérieure"],
    "current_nav_x_units": [
        "le nombre de parts en circulation multiplié par la valeur liquidative établie à la date de calcul",
        "la valeur liquidative du jour appliquée à l'ensemble des parts existantes"],
}
ASSIETTE_COURTE = {   # pour les cellules de tableau et les puces
    "prev_nav_plus_subscriptions": ["actif net précédent + souscriptions de la période",
                                    "dernier actif net publié, majoré des apports"],
    "average_nav": ["actif net moyen de la période", "moyenne début / fin de période de l'actif net"],
    "nav_before_period_fees": ["actif net avant frais de la période", "actif net brut de frais"],
    "initial_nav_x_units": ["valeur d'origine × nombre de parts", "montant souscrit à la valeur initiale"],
    "last_nav_x_units": ["dernière VL × nombre de parts", "parts en circulation × VL précédente"],
    "current_nav_x_units": ["VL du jour × nombre de parts", "VL de la date de calcul × parts en circulation"],
}
FREQUENCES = {
    "weekly": ["La valorisation intervient chaque vendredi, ou le jour ouvré qui le précède.",
               "Les parts sont valorisées sur une base hebdomadaire.",
               "Une valeur des parts est déterminée une fois par semaine."],
    "monthly": ["La valeur liquidative est arrêtée le dernier jour calendaire de chaque mois.",
                "Les parts sont valorisées douze fois par an, en fin de mois.",
                "La valeur des parts est déterminée mensuellement."],
    "quarterly": ["La valeur des parts est déterminée quatre fois par an, aux 31 mars, 30 juin, 30 septembre et "
                  "31 décembre.",
                  "La valorisation a lieu à chaque fin de trimestre civil.",
                  "La valeur liquidative est établie tous les trois mois."],
    "semiannual": ["La valeur liquidative est établie deux fois l'an, aux 30 juin et 31 décembre.",
                   "La valorisation intervient à la clôture de chaque semestre civil.",
                   "La valeur des parts est déterminée tous les six mois."],
    "annual": ["La valeur liquidative est établie une fois par an, à la date de clôture de l'exercice.",
               "Les parts ne font l'objet que d'une valorisation annuelle, au 31 décembre."],
    "daily": ["La valeur liquidative est calculée chaque jour de bourse ouvré à Paris.",
              "Les parts sont valorisées quotidiennement."],
    "semimonthly": ["La valeur liquidative est calculée deux fois par mois, le 15 et le dernier jour ouvré du mois.",
                    "Les parts sont valorisées tous les quinze jours."],
}
FREQ_COURTE = {"weekly": "Hebdomadaire (vendredi)", "monthly": "Mensuelle (fin de mois)",
               "quarterly": "Trimestrielle", "semiannual": "Semestrielle (30/06 et 31/12)",
               "annual": "Annuelle (31/12)", "daily": "Quotidienne", "semimonthly": "Bimensuelle (15 et fin de mois)"}
JOURS = {
    365: ["sur la base d'une année de 365 jours", "selon la convention Exact/365",
          "au prorata du nombre de jours calendaires rapporté à 365"],
    360: ["selon la convention Exact/360", "sur une base ACT/360",
          "au prorata du nombre de jours réels, l'année comptant 360 jours"],
    "30/360": ["selon la convention 30/360", "sur une base 30E/360, chaque mois comptant trente jours"],
    None: ["prorata temporis", "au prorata de la durée écoulée", "à chaque valorisation"],
}
JOURS_COURT = {365: "Exact/365", 360: "Exact/360", "30/360": "30/360", None: "prorata temporis"}

DISTRACTEURS_FREQ = [
    "Un rapport de gestion est adressé aux porteurs chaque semestre.",
    "La composition de l'actif est publiée trimestriellement sur le site de la société de gestion.",
    "Les comptes du fonds sont arrêtés annuellement et certifiés par le commissaire aux comptes.",
    "Une lettre d'information trimestrielle est envoyée aux porteurs.",
    "Les ordres de souscription sont centralisés chaque mois par le dépositaire.",
]
RISQUES = [
    "Le capital investi n'est pas garanti : le porteur peut perdre tout ou partie de sa mise.",
    "Les participations non cotées sont peu liquides et leur cession peut prendre plusieurs années.",
    "La valorisation des sociétés non cotées repose sur des hypothèses susceptibles d'être révisées.",
    "Le fonds peut être exposé à un petit nombre de participations, ce qui accroît le risque de perte.",
    "Les évolutions de la fiscalité peuvent remettre en cause les avantages attendus par les porteurs.",
    "Les taux d'intérêt influencent la valeur des titres obligataires détenus à titre accessoire.",
]


# --------------------------------------------------------------------------------------
# Tirage des paramètres et des formats
# --------------------------------------------------------------------------------------

def virgule(x: float, dec: int = 2) -> str:
    return f"{x:.{dec}f}".replace(".", ",")


def milliers(x: float, sep: str = " ") -> str:
    return f"{int(x):,}".replace(",", sep)


NOMBRES_LETTRES = {10: "dix", 20: "vingt", 50: "cinquante", 100: "cent", 150: "cent cinquante",
                   250: "deux cent cinquante", 500: "cinq cents", 1000: "mille", 5000: "cinq mille",
                   10000: "dix mille"}


def tirer(rng: random.Random) -> dict:
    p = {"style": rng.choice(STYLES), "difficultes": []}
    D = p["difficultes"]
    p["nom"] = f"{rng.choice(NOMS_1)} {rng.choice(NOMS_2)}"
    p["forme"] = rng.choice(list(FORMES))
    p["sdg"] = rng.choice(SDG)
    p["categories"] = sorted(rng.sample(CATEGORIES, rng.choice([1, 1, 2, 3])))
    p["taux"] = round(rng.uniform(0.4, 3.2), rng.choice([1, 2, 2]))
    p["nominal"] = rng.choice([10, 20, 50, 100, 150, 250, 500, 1000, 1000, 5000, 10000])
    p["assiette"] = rng.choices(list(ASSIETTES), weights=[20, 20, 18, 18, 14, 10])[0]
    p["jours"] = rng.choices([365, 360, "30/360", None], weights=[30, 20, 15, 35])[0]
    p["frequence"] = rng.choices(list(FREQUENCES), weights=[14, 26, 22, 18, 7, 6, 7])[0]
    if p["assiette"] == "current_nav_x_units" or p["frequence"] in ("annual", "daily", "semimonthly"):
        D.append("modalite_rare")

    # Format du taux
    f = rng.choices(["virgule", "virgule_courte", "point", "pour_cent", "lettres", "points_de_base"],
                    weights=[30, 15, 15, 15, 10, 15])[0]
    t = p["taux"]
    p["taux_txt"] = {
        "virgule": f"{virgule(t)} %",
        "virgule_courte": f"{virgule(t, 1 if round(t, 1) == t else 2)} %",
        "point": f"{t:.2f}%",
        "pour_cent": f"{virgule(t)} pour cent",
        "lettres": f"{virgule(t)} % (soit {int(t)} virgule {round(t * 100) % 100:02d} pour cent)",
        "points_de_base": f"{round(t * 100)} points de base",
    }[f]
    if f in ("point", "points_de_base", "pour_cent"):
        D.append(f"taux_format_{f}")
    p["taxe"] = rng.choice(["", " TTC", " HT", " nets de toutes taxes"])

    # Format du nominal
    n = p["nominal"]
    g = rng.choices(["espace", "point", "euro_symbole", "eur_devant", "decimales", "lettres"],
                    weights=[25, 15, 20, 15, 10, 15])[0]
    p["nominal_txt"] = {
        "espace": f"{milliers(n)} euros",
        "point": f"{milliers(n, '.')} euros",
        "euro_symbole": f"{milliers(n)} €",
        "eur_devant": f"EUR {milliers(n)}",
        "decimales": f"{milliers(n)},00 €",
        "lettres": f"{NOMBRES_LETTRES[n]} ({milliers(n)}) euros",
    }[g]
    if g in ("eur_devant", "lettres"):
        D.append(f"nominal_format_{g}")

    p["assiette_txt"] = rng.choice(ASSIETTES[p["assiette"]])
    p["assiette_court"] = rng.choice(ASSIETTE_COURTE[p["assiette"]])
    p["freq_txt"] = rng.choice(FREQUENCES[p["frequence"]])
    p["jours_txt"] = rng.choice(JOURS[p["jours"]])

    # Distracteurs
    p["ancien_taux"] = None
    if rng.random() < 0.2:
        p["ancien_taux"] = round(p["taux"] + rng.choice([-0.4, -0.25, 0.3, 0.5]), 2)
        if p["ancien_taux"] <= 0.1:
            p["ancien_taux"] = None
        else:
            D.append("ancien_taux_mentionne")
    p["distr_freq"] = rng.sample(DISTRACTEURS_FREQ, rng.choice([0, 1, 2]))
    if p["distr_freq"]:
        D.append("distracteurs_frequence")
    p["droits_entree"] = rng.choice([2, 3, 4, 5])
    p["constitution"] = round(rng.uniform(0.3, 1.0), 2)
    p["carried"] = rng.choice([10, 15, 20])
    p["hurdle"] = rng.choice([5, 6, 8])
    p["tfam"] = round(p["taux"] + rng.uniform(0.8, 2.0), 2)
    p["admin"] = round(rng.uniform(0.05, 0.4), 2) if rng.random() < 0.6 else None
    p["minimum"] = rng.choice([1000, 5000, 100_000, 500_000])
    p["deux_colonnes"] = rng.random() < 0.2
    p["scan"] = rng.random() < 0.2
    if p["deux_colonnes"]:
        D.append("deux_colonnes")
    if p["scan"]:
        D.append("scan")
    D.insert(0, f"style_{p['style']}")
    return p


def phrase_ancien_taux(p) -> list[str]:
    if not p["ancien_taux"]:
        return []
    return [f"Le taux de {virgule(p['ancien_taux'])} % applicable jusqu'au 31 décembre 2022 a été modifié par "
            f"décision de la société de gestion ; le taux en vigueur est celui indiqué ci-dessus."]


def phrases_autres_frais(p, rng) -> list[str]:
    out = [f"Des droits d'entrée d'au plus {p['droits_entree']} % du montant souscrit peuvent être prélevés ; ils "
           f"ne sont pas acquis au fonds.",
           f"Les frais de constitution, prélevés une seule fois, sont plafonnés à {virgule(p['constitution'])} % "
           f"du montant total des souscriptions.",
           f"Le total des frais annuels moyens (TFAM) supportés par le porteur ne pourra excéder "
           f"{virgule(p['tfam'])} %.",
           f"Les porteurs de parts de carried interest ont droit à {p['carried']} % des plus-values réalisées, "
           f"au-delà d'un rendement prioritaire de {p['hurdle']} % par an."]
    if p["admin"]:
        out.insert(0, f"Les frais de fonctionnement (dépositaire, commissaire aux comptes, délégataire comptable) "
                      f"sont estimés à {virgule(p['admin'])} % par an de l'actif net.")
    rng.shuffle(out)
    return out


def phrase_nominal(p, rng) -> str:
    return rng.choice([
        f"La valeur d'origine de chaque part est de {p['nominal_txt']}.",
        f"Les parts sont émises à un prix initial de {p['nominal_txt']} chacune.",
        f"Lors de la constitution du fonds, une part vaut {p['nominal_txt']}.",
    ])


def phrase_minimum(p) -> str:
    return f"Le montant minimum de souscription est de {milliers(p['minimum'])} euros."


# --------------------------------------------------------------------------------------
# Rédaction selon le style : liste de blocs (« titre », texte) | (« para », texte) | (« table », lignes)
# --------------------------------------------------------------------------------------

def blocs_articles(p, rng):
    sdg = "la Société de Gestion"
    B = [("titre", "TITRE I – CONSTITUTION ET OBJET"),
         ("para", f"Article 1 – Forme. Il est constitué, à l'initiative de {p['sdg']}, un {FORMES[p['forme']]} "
                  f"régi par le présent règlement."),
         ("para", "Article 2 – Objet. Le fonds a pour objet la constitution d'un portefeuille de participations "
                  "dans des petites et moyennes entreprises."),
         ("titre", "TITRE II – LES PARTS"),
         ("para", f"Article 7 – Catégories. Les parts sont réparties en {len(p['categories'])} catégorie(s) : "
                  f"{', '.join(p['categories'])}."),
         ("para", f"Article 8 – Valeur d'origine. {phrase_nominal(p, rng)} {phrase_minimum(p)}"),
         ("titre", "TITRE III – FONCTIONNEMENT"),
         ("para", f"Article 14 – Valeur liquidative. {p['freq_txt']} Elle est communiquée à tout porteur qui en "
                  f"fait la demande.")]
    B += [("para", x) for x in p["distr_freq"]]
    B += [("titre", "TITRE IV – FRAIS"),
          ("para", f"Article 21 – Rémunération de {sdg}."),
          ("para", f"21.1 Taux. {sdg.capitalize()} perçoit une rémunération annuelle de {p['taux_txt']}{p['taxe']}."),
          ("para", f"21.2 Base de calcul. Cette rémunération est assise sur {p['assiette_txt']}."),
          ("para", f"21.3 Modalités. Elle est provisionnée à chaque valorisation, {p['jours_txt']}, et payée "
                   f"trimestriellement à terme échu.")]
    B += [("para", x) for x in phrase_ancien_taux(p)]
    B += [("para", f"Article 22 – Autres frais. {x}") if i == 0 else ("para", x)
          for i, x in enumerate(phrases_autres_frais(p, rng))]
    B += [("titre", "TITRE V – RISQUES"), *[("para", r) for r in rng.sample(RISQUES, 4)]]
    return B


def blocs_tableau(p, rng):
    lignes = [["Rubrique", "Caractéristique"],
              ["Forme juridique", FORMES[p["forme"]]],
              ["Société de gestion", p["sdg"]],
              ["Catégories de parts", ", ".join(p["categories"])],
              ["Valeur d'origine de la part", p["nominal_txt"]],
              ["Souscription minimale", f"{milliers(p['minimum'])} €"],
              ["Périodicité de la valeur liquidative", FREQ_COURTE[p["frequence"]]],
              ["Frais de gestion annuels", f"{p['taux_txt']}{p['taxe']}"],
              ["Assiette des frais de gestion", p["assiette_court"]],
              ["Décompte des frais", JOURS_COURT[p["jours"]]],
              ["Droits d'entrée (maximum)", f"{p['droits_entree']} %"],
              ["TFAM maximal", f"{virgule(p['tfam'])} %"]]
    if p["admin"]:
        lignes.insert(9, ["Frais de fonctionnement", f"{virgule(p['admin'])} % par an"])
    B = [("titre", "FICHE SIGNALÉTIQUE"), ("table", lignes),
         ("titre", "OBJECTIF ET POLITIQUE D'INVESTISSEMENT"),
         ("para", "Le fonds vise à réaliser des plus-values en investissant dans des entreprises régionales en "
                  "croissance, principalement non cotées."),
         ("titre", "INFORMATIONS COMPLÉMENTAIRES")]
    B += [("para", x) for x in p["distr_freq"] + phrase_ancien_taux(p)]
    B += [("para", x) for x in phrases_autres_frais(p, rng)]
    B += [("titre", "PROFIL DE RISQUE"), *[("para", r) for r in rng.sample(RISQUES, 3)]]
    return B


def blocs_faq(p, rng):
    B = [("titre", "Qu'est-ce que ce fonds ?"),
         ("para", f"C'est un {FORMES[p['forme']]} géré par {p['sdg']}. Il investit dans des entreprises non cotées."),
         ("titre", "Combien vaut une part au départ ?"),
         ("para", f"{phrase_nominal(p, rng)} Vous devez investir au moins {milliers(p['minimum'])} euros."),
         ("titre", "À quel rythme la valeur de mes parts est-elle calculée ?"),
         ("para", p["freq_txt"])]
    B += [("para", x) for x in p["distr_freq"]]
    B += [("titre", "Combien coûte la gestion du fonds ?"),
          ("para", rng.choice([
              f"Chaque année, {p['sdg']} prélève {p['taux_txt']}{p['taxe']} pour gérer le fonds. Ce pourcentage "
              f"s'applique à {p['assiette_txt']}, {p['jours_txt']}.",
              f"Pour sa gestion, {p['sdg']} reçoit {p['taux_txt']}{p['taxe']} par an, calculés sur "
              f"{p['assiette_txt']} ; le décompte se fait {p['jours_txt']}."]))]
    B += [("para", x) for x in phrase_ancien_taux(p)]
    B += [("titre", "Y a-t-il d'autres frais ?")] + [("para", x) for x in phrases_autres_frais(p, rng)]
    B += [("titre", "Quels sont les risques ?")] + [("para", r) for r in rng.sample(RISQUES, 4)]
    return B


def blocs_definitions(p, rng):
    defs = [("Actif Net", "la valeur des actifs du fonds diminuée de ses dettes."),
            ("Assiette de Calcul", p["assiette_txt"] + "."),
            ("Date de Valorisation", "chaque date à laquelle la valeur liquidative est établie."),
            ("Porteur", "toute personne détenant des parts du fonds."),
            ("Rendement Prioritaire", f"un taux de rendement annuel de {p['hurdle']} %.")]
    rng.shuffle(defs)
    B = [("titre", "1. Définitions"),
         ("para", "Les termes ci-dessous, lorsqu'ils commencent par une majuscule, ont le sens suivant.")]
    B += [("para", f"« {k} » : {v}") for k, v in defs]
    B += [("titre", "2. Présentation"),
          ("para", f"Le fonds est un {FORMES[p['forme']]} géré par {p['sdg']}. {phrase_nominal(p, rng)}"),
          ("para", phrase_minimum(p)),
          ("titre", "3. Valorisation"), ("para", p["freq_txt"])]
    B += [("para", x) for x in p["distr_freq"]]
    B += [("titre", "4. Frais"),
          ("para", rng.choice([
              f"La rémunération de {p['sdg']} est égale à {p['taux_txt']}{p['taxe']} l'an de l'Assiette de Calcul, "
              f"décomptée {p['jours_txt']}.",
              f"{p['sdg']} perçoit annuellement {p['taux_txt']}{p['taxe']} de l'Assiette de Calcul ; ces frais "
              f"sont calculés {p['jours_txt']}."]))]
    B += [("para", x) for x in phrase_ancien_taux(p) + phrases_autres_frais(p, rng)]
    B += [("titre", "5. Risques")] + [("para", r) for r in rng.sample(RISQUES, 3)]
    return B


def blocs_puces(p, rng):
    B = [("titre", "Caractéristiques"),
         ("para", f"• Forme : {FORMES[p['forme']]}"),
         ("para", f"• Gestionnaire : {p['sdg']}"),
         ("para", f"• Parts : {', '.join(p['categories'])} – valeur d'origine {p['nominal_txt']}"),
         ("para", f"• Minimum de souscription : {milliers(p['minimum'])} €"),
         ("titre", "Valorisation"),
         ("para", f"• Périodicité : {FREQ_COURTE[p['frequence']].lower()}"),
         ("para", f"• {p['freq_txt']}")]
    B += [("para", f"• {x}") for x in p["distr_freq"]]
    B += [("titre", "Frais de gestion"),
          ("para", f"• Taux annuel : {p['taux_txt']}{p['taxe']}"),
          ("para", f"• Base de calcul : {p['assiette_txt']}"),
          ("para", f"• Décompte : {p['jours_txt']}")]
    B += [("para", f"• {x}") for x in phrase_ancien_taux(p)]
    B += [("titre", "Autres frais")] + [("para", f"• {x}") for x in phrases_autres_frais(p, rng)]
    B += [("titre", "Risques")] + [("para", f"• {r}") for r in rng.sample(RISQUES, 3)]
    return B


REDACTEURS = {"articles": blocs_articles, "tableau": blocs_tableau, "faq": blocs_faq,
              "definitions": blocs_definitions, "puces": blocs_puces}


# --------------------------------------------------------------------------------------
# Mise en page PDF
# --------------------------------------------------------------------------------------

def ecrire_pdf(chemin: Path, p: dict, blocs: list, rng: random.Random):
    police, gras = rng.choice([("Helvetica", "Helvetica-Bold"), ("Times-Roman", "Times-Bold"),
                               ("Courier", "Courier-Bold")])
    taille = rng.choice([9, 10, 11])
    corps = ParagraphStyle("c", fontName=police, fontSize=taille, leading=taille * 1.35,
                           alignment=rng.choice([TA_JUSTIFY, TA_LEFT]), spaceAfter=5)
    titre_doc = ParagraphStyle("t", fontName=gras, fontSize=17, leading=21, alignment=TA_CENTER, spaceAfter=4)
    sous = ParagraphStyle("s", parent=corps, alignment=TA_CENTER, fontName=police)
    h = ParagraphStyle("h", fontName=gras, fontSize=taille + 1.5, leading=(taille + 1.5) * 1.3, spaceBefore=9,
                       spaceAfter=4, textColor=rng.choice([colors.black, colors.HexColor("#1f3a68")]))
    cell = ParagraphStyle("cell", fontName=police, fontSize=taille - 0.5, leading=(taille - 0.5) * 1.25)
    titre_principal = {"articles": "RÈGLEMENT", "tableau": "DOCUMENT D'INFORMATIONS CLÉS",
                       "faq": "NOTICE D'INFORMATION", "definitions": "PROSPECTUS",
                       "puces": "NOTE DE PRÉSENTATION"}[p["style"]]
    el = [Paragraph(p["nom"], titre_doc), Paragraph(f"{titre_principal} – {p['forme']}", sous),
          Spacer(1, 0.5 * cm)]
    for kind, contenu in blocs:
        if kind == "titre":
            el.append(Paragraph(contenu, h))
        elif kind == "para":
            el.append(Paragraph(contenu, corps))
        else:
            t = Table([[Paragraph(a, cell), Paragraph(b, cell)] for a, b in contenu], colWidths=[6.5 * cm, 9 * cm])
            t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                                   ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8edf5")),
                                   ("VALIGN", (0, 0), (-1, -1), "TOP")]))
            el.append(t)
    taille_page = rng.choice([A4, A4, letter])

    def pied(canvas, doc):
        canvas.setFont(police, 8)
        canvas.drawRightString(taille_page[0] - 1.5 * cm, 1.0 * cm, f"{p['nom']} – page {doc.page}")

    if p["deux_colonnes"]:
        doc = BaseDocTemplate(str(chemin), pagesize=taille_page, title=p["nom"])
        m, g = 1.8 * cm, 0.8 * cm
        w = (taille_page[0] - 2 * m - g) / 2
        hh = taille_page[1] - 2 * m
        doc.addPageTemplates([PageTemplate(frames=[Frame(m, m, w, hh), Frame(m + w + g, m, w, hh)], onPage=pied)])
        doc.build(el)
    else:
        doc = SimpleDocTemplate(str(chemin), pagesize=taille_page, leftMargin=2 * cm, rightMargin=2 * cm,
                                topMargin=2 * cm, bottomMargin=2 * cm, title=p["nom"])
        doc.build(el, onFirstPage=pied, onLaterPages=pied)


def scanner(chemin: Path, rng: random.Random):
    """Remplace chaque page par une image légèrement penchée, grisée et bruitée (simule un scan)."""
    import pymupdf
    from PIL import Image, ImageFilter
    src = pymupdf.open(chemin)
    out = pymupdf.open()
    for page in src:
        pix = page.get_pixmap(dpi=150, colorspace=pymupdf.csGRAY)
        img = Image.frombytes("L", (pix.width, pix.height), pix.samples)
        img = img.rotate(rng.uniform(-1.2, 1.2), expand=False, fillcolor=255, resample=Image.BICUBIC)
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 0.6)))
        bruit = Image.effect_noise(img.size, rng.uniform(8, 18))
        img = Image.blend(img, bruit, 0.06)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        np_ = out.new_page(width=page.rect.width, height=page.rect.height)
        np_.insert_image(np_.rect, stream=buf.getvalue())
    src.close()
    out.save(chemin, garbage=3, deflate=True)
    out.close()


# --------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=100, help="nombre de prospectus")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "dataset_varie")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    if a.out.exists():
        shutil.rmtree(a.out)
    a.out.mkdir(parents=True)
    annotations = []
    for k in range(1, a.n + 1):
        p = tirer(rng)
        dossier = f"cas_{k:04d}"
        (a.out / dossier).mkdir()
        pdf = a.out / dossier / "prospectus.pdf"
        ecrire_pdf(pdf, p, REDACTEURS[p["style"]](p, rng), rng)
        if p["scan"]:
            scanner(pdf, rng)
        annotations.append({
            "dossier": dossier, "fonds": p["nom"], "style": p["style"], "difficultes": p["difficultes"],
            "regles": {"management_fee.rate_pct": p["taux"], "nominal": float(p["nominal"]),
                       "management_fee.basis": p["assiette"], "management_fee.day_count": p["jours"],
                       "vl_schedule.frequency": p["frequence"], "share_classes.codes": p["categories"]}})
    (a.out / "annotations.json").write_text(json.dumps(annotations, ensure_ascii=False, indent=1))
    styles = {s: sum(x["style"] == s for x in annotations) for s in STYLES}
    print(f"{a.n} prospectus écrits dans {a.out} ; styles : {styles} ; "
          f"scans : {sum('scan' in x['difficultes'] for x in annotations)}")


if __name__ == "__main__":
    main()
