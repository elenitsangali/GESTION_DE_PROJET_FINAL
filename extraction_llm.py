#!/usr/bin/env python3
"""
MÉTHODE RETENUE : extraction des règles par un LLM local, encadré par des garde-fous déterministes.

Point de départ : la méthode LLM de hugging_face/vl_audit.py (« hf_llm »), meilleure méthode du comparatif E3.
Améliorations, chacune motivée par une erreur observée de hf_llm :

    1. VOCABULAIRE COMPLET. hf_llm n'avait que 4 assiettes : « VL d'origine × parts » et « VL du jour × parts »
       lui étaient impossibles. Ici : les 6 assiettes, 7 fréquences, 4 bases de jours, chacune définie.
    2. CONSIGNES CONTRE LES PIÈGES. Le taux cherché est celui des frais de GESTION de la société de gestion
       (pas frais de fonctionnement, TFAM, droits d'entrée, frais de constitution, carried interest, ancien taux) ;
       le nominal est la valeur d'ORIGINE d'une part (pas la souscription minimale). Formats : points de base,
       « EUR 1 000 », nombres en lettres.
    3. TEXTE COMPLET quand il tient dans le contexte (sinon les passages filtrés par mots-clés, élargis) : un
       tableau ou une liste à puces n'a pas les mots-clés attendus par le filtre d'origine.
    4. GARDE-FOUS DÉTERMINISTES après le LLM (aucun chiffre n'est accepté sans preuve dans le texte) :
       - le taux et le nominal doivent apparaître dans leur citation ; sinon on relit la citation (un seul
         pourcentage / montant -> on le prend), sinon la valeur est rejetée ;
         si la citation ne prouve rien, on cherche la preuve AILLEURS dans le prospectus : une phrase qui
         contient ce nombre près de « gestion » (taux) ou de « nominal / valeur d'origine » (nominal) ;
       - 0 ou une valeur absurde = « non trouvé » ;
       - la base de jours n'est acceptée que si elle est ÉCRITE dans le passage des frais (lexique fermé
         365 / 360 / 30/360) ; sinon « non précisée », même si le LLM propose une valeur ;
       - si la réponse du LLM est illisible (il répète une phrase en boucle), un 2e essai avec un texte plus
         court (passages filtrés par mots-clés) et une pénalité de répétition ;
       - chaque règle garde sa citation et l'indicateur « citation_verifiee » (la citation existe dans le texte).
    5. ASSIETTE EN DEUX TEMPS. Choisir directement parmi 6 codes proches est trop dur pour un petit modèle.
       a) Passage : la phrase du taux de gestion (fiable à ~98 %), les 3 phrases suivantes de la même section,
          et les définitions qui parlent d'assiette ou de base de calcul.
       b) LECTURE GUIDÉE : le LLM répond à des questions simples sur l'assiette (moyenne ? nombre de parts ?
          quelle valeur par part ? souscriptions ajoutées ? avant frais ?) et recopie la phrase qui la décrit.
          Les questions le forcent à lire attentivement ; on n'utilise QUE la phrase recopiée, car les réponses
          oui / non d'un petit modèle sont peu fiables.
       c) L'ENCODEUR de phrases (multilingual-e5-small, celui de la v4) compare cette phrase aux descriptions des
          6 assiettes et retient la plus proche par le sens.
       Jeu de développement (40 prospectus), assiettes justes : LLM qui choisit le code 35 % ; questions oui / non
       + arbre de décision 48 % ; phrase seule demandée + encodeur 62 % ; lecture guidée + encodeur 80 %.

Le modèle tourne en local (Ollama), rien ne sort de la machine : VL_MODELE_LLM=qwen2.5:3b par défaut.

Résultats (règles justes / prospectus dont les 5 règles sont justes) :
    développement, 40 variés (réglages)       91,0 % / 62,5 %   (hf_llm d'origine : 75,5 % / 17,5 %)
    TEST, 100 variés jamais vus               89,2 % / 64,0 %   (hf_llm d'origine : 65,4 % / 10,0 %)
    12 prospectus réels                       93,3 % / 66,7 %   (hf_llm d'origine : 88,3 % / 50,0 %)
"""
from __future__ import annotations

import os
import re

from methodes_externes import classes_du_fonds, flat, ollama_json, passages, texte_complet, vide
from socle import CHAMPS, Doc, montants, norm, normaliser_jours, pourcentages

MODELE = os.environ.get("VL_MODELE_LLM", "qwen2.5:3b")
LIMITE_TEXTE = 14000          # caractères envoyés au LLM (contexte de 12 288 jetons)

ASSIETTES = {
    "actif_net_precedent_plus_souscriptions": ("prev_nav_plus_subscriptions",
        "actif net à la valeur liquidative PRÉCÉDENTE (ou d'ouverture, ou dernier arrêté), AUGMENTÉ des "
        "souscriptions / apports de la période"),
    "actif_net_moyen": ("average_nav",
        "actif net MOYEN de la période (moyenne, demi-somme ou encours moyen entre début et fin de période)"),
    "actif_net_avant_frais": ("nav_before_period_fees",
        "actif net de la date de calcul (de clôture), AVANT déduction des frais de la période (brut de frais)"),
    "valeur_origine_x_parts": ("initial_nav_x_units",
        "valeur d'ORIGINE / nominale / initiale des parts multipliée par le nombre de parts (capital souscrit, "
        "montant des souscriptions à la valeur initiale)"),
    "derniere_vl_x_parts": ("last_nav_x_units",
        "valeur liquidative PRÉCÉDENTE / dernière VL connue multipliée par le nombre de parts en circulation"),
    "vl_du_jour_x_parts": ("current_nav_x_units",
        "valeur liquidative DU JOUR / de la date de calcul multipliée par le nombre de parts"),
}
FREQUENCES = {"quotidienne": "daily", "hebdomadaire": "weekly", "bimensuelle": "semimonthly",
              "mensuelle": "monthly", "trimestrielle": "quarterly", "semestrielle": "semiannual",
              "annuelle": "annual"}
JOURS = {"365": 365, "360": 360, "30/360": "30/360", "non_precisee": None}

SYSTEME = f"""Tu es contrôleur de valorisation de fonds d'investissement. On te donne le texte d'un prospectus.
Extrais 5 règles de calcul de la valeur liquidative (VL). Recopie pour chacune la phrase EXACTE du prospectus
(citation mot pour mot). N'invente rien : ce qui n'est pas écrit est null / non_precisee.

1. taux_frais_gestion_pct : taux ANNUEL des frais (commission, rémunération) de GESTION perçus par la société de
   gestion, en pourcentage : « 1,65 % » -> 1.65 ; « 1.5% » -> 1.5 ; « 150 points de base » -> 1.5.
   PIÈGES à ignorer : frais de fonctionnement, frais administratifs, dépositaire, droits d'entrée, frais de
   constitution, TFAM (total des frais), carried interest, rendement prioritaire, ratios d'investissement,
   ANCIEN taux remplacé (prendre le taux en vigueur).
2. nominal_euros : valeur d'ORIGINE (nominale, initiale, prix d'émission initial) d'UNE part, en euros :
   « 1 000 euros », « 1.000 € », « EUR 1 000 », « mille euros » -> 1000.
   PIÈGE à ignorer : montant minimum de souscription, actif minimum, plafonds.
3. assiette : sur quel montant le taux de gestion est appliqué. Codes :
{chr(10).join(f"   - {k} : {v[1]}" for k, v in ASSIETTES.items())}
   Si les frais renvoient à un terme défini ailleurs (ex. « l'Assiette de Calcul »), lis sa définition.
4. base_jours : décompte du prorata des frais. « 365 », « Exact/365 », « ACT/365 », « trois cent soixante-cinq
   jours » -> 365 ; « Exact/360 », « ACT/360 », « année de 360 jours » -> 360 ; « 30/360 », « 30E/360 », « mois de
   trente jours » -> 30/360 ; seulement « prorata temporis » sans nombre de jours -> non_precisee.
5. frequence_vl : fréquence de CALCUL de la valeur liquidative (pas celle des rapports, lettres d'information,
   comptes ou centralisation des ordres) : quotidienne (chaque jour), hebdomadaire (chaque semaine, vendredi),
   bimensuelle (deux fois par mois, le 15 et fin de mois), mensuelle, trimestrielle (quatre fois par an),
   semestrielle (deux fois par an, 30 juin et 31 décembre), annuelle (une fois par an)."""


def schema() -> dict:
    s = {"type": "string"}
    nombre = {"type": ["number", "null"]}

    def regle(valeur):
        return {"type": "object", "additionalProperties": False, "required": ["valeur", "citation"],
                "properties": {"valeur": valeur, "citation": s}}
    return {"type": "object", "additionalProperties": False,
            "required": ["taux_frais_gestion_pct", "nominal_euros", "assiette", "base_jours", "frequence_vl"],
            "properties": {
                "taux_frais_gestion_pct": regle(nombre),
                "nominal_euros": regle(nombre),
                "assiette": regle({"type": "string", "enum": list(ASSIETTES)}),
                "base_jours": regle({"type": "string", "enum": list(JOURS)}),
                "frequence_vl": regle({"type": "string", "enum": list(FREQUENCES)})}}


# ---------- garde-fous déterministes

PB_RX = re.compile(r"(\d+)\s*points? de base")
MONTANT_DEVANT_RX = re.compile(r"(?:eur|€)\s*(\d{1,3}(?:[ .  ]\d{3})+|\d+)")
LETTRES = {"dix": 10, "vingt": 20, "cinquante": 50, "cent": 100, "cent cinquante": 150, "deux cent cinquante": 250,
           "cinq cents": 500, "mille": 1000, "cinq mille": 5000, "dix mille": 10000}


def taux_dans(citation: str) -> list[float]:
    n = norm(citation)
    out = [v for v, *_ in pourcentages(n)]
    out += [int(m.group(1)) / 100 for m in PB_RX.finditer(n)]
    return out


def montants_dans(citation: str) -> list[float]:
    n = norm(citation)
    out = [v for v, *_ in montants(n)]
    out += [float(re.sub(r"\D", "", m.group(1))) for m in MONTANT_DEVANT_RX.finditer(n)]
    out += [v for mot, v in LETTRES.items() if re.search(rf"\b{mot}\b(?: \(|\s+euros?)", n)]
    return out


def verifier_nombre(valeur, citation: str, lecteur, plausible) -> tuple[float | None, bool]:
    """Le nombre doit apparaître dans sa citation. Sinon : s'il n'y a qu'un candidat plausible dans la citation,
    on le prend ; sinon on rejette la valeur (règle « ne jamais deviner »)."""
    cands = [c for c in lecteur(citation) if plausible(c)]
    if isinstance(valeur, (int, float)) and plausible(valeur):
        if any(abs(valeur - c) < 1e-6 for c in cands):
            return float(valeur), True
        for c in cands:                               # erreur de virgule : 0.291 pour 2.91
            if any(abs(valeur * k - c) < 1e-6 for k in (10, 100, 0.1, 0.01)):
                return c, True
    if len(set(cands)) == 1:
        return cands[0], True
    return None, False


MOTIF_PREUVE = {"taux": re.compile(r"gestion|commission|remuneration"),
                "nominal": re.compile(r"nominal|valeur d'origine|valeur initiale|prix initial|valeur d'emission|"
                                      r"emises? (?:a|pour)|une part vaut")}


def preuve_ailleurs(doc: Doc, valeur, lecteur, motif) -> str | None:
    """Phrase du prospectus qui contient `valeur` (lue par `lecteur`) et le motif attendu, ou None."""
    if not isinstance(valeur, (int, float)):
        return None
    for _, phrase, _ in doc.phrases:
        if motif.search(norm(phrase)) and any(abs(valeur - c) < 1e-6 for c in lecteur(phrase)):
            return phrase
    return None


LECTURE_ASSIETTE = """On te donne un passage d'un prospectus sur les frais de gestion. Réponds à des questions
sur l'ASSIETTE des frais de gestion, c'est-à-dire le montant auquel le taux annuel est appliqué. Ne regarde que ce
qui décrit ce montant (pas les autres frais). Recopie la phrase qui décrit l'assiette (citation mot pour mot).
- moyenne : le montant est-il une MOYENNE (actif net moyen, moyenne ou demi-somme début / fin de période, encours
  moyen) ?
- nombre_de_parts : le montant est-il un nombre de parts multiplié par une valeur par part ?
- valeur_par_part : si oui, quelle valeur par part : origine (valeur d'origine, nominale, initiale), precedente
  (VL précédente, dernière VL connue / arrêtée, antérieure), du_jour (VL du jour, de la date de calcul) ;
  sans_objet sinon.
- souscriptions_ajoutees : l'actif net de début de période (précédent, d'ouverture, dernier arrêté) est-il
  AUGMENTÉ des souscriptions / apports / capitaux souscrits de la période ?
- date_de_calcul_avant_frais : le montant est-il l'actif net de la date de calcul / de clôture, AVANT ou HORS
  frais de la période (brut de frais) ?"""


def schema_lecture() -> dict:
    b = {"type": "boolean"}
    return {"type": "object", "additionalProperties": False,
            "required": ["citation", "moyenne", "nombre_de_parts", "valeur_par_part", "souscriptions_ajoutees",
                         "date_de_calcul_avant_frais"],
            "properties": {"citation": {"type": "string"}, "moyenne": b, "nombre_de_parts": b,
                           "valeur_par_part": {"type": "string",
                                               "enum": ["origine", "precedente", "du_jour", "sans_objet"]},
                           "souscriptions_ajoutees": b, "date_de_calcul_avant_frais": b}}


_PROTOS = None


def classer_assiette(citation: str) -> str:
    """Code d'assiette dont la description est la plus proche, par le sens, de la phrase citée.
    Descriptions : prototypes génériques de la v4 + définitions du prompt de la méthode retenue."""
    global _PROTOS
    from encodeur import Encodeur
    from extraction_semantique import PROTOTYPES
    if _PROTOS is None:
        enc = Encodeur()
        _PROTOS = (enc, {c: enc.encoder(textes + [d for _, (code, d) in ASSIETTES.items() if code == c])
                         for c, textes in PROTOTYPES["management_fee.basis"].items()})
    enc, P = _PROTOS
    e = enc.encoder([citation])
    sim = {c: float((e @ V.T).max()) for c, V in P.items()}
    return max(sim, key=sim.get)


def passage_assiette(doc: Doc, citation_taux: str) -> str:
    """Phrase du taux de gestion + 3 suivantes de la même section + définitions d'assiette / base de calcul."""
    ph = doc.phrases
    cle = norm(citation_taux)[:60]
    i = next((k for k, (_, p, _) in enumerate(ph) if cle and (cle in norm(p) or norm(p)[:60] in norm(citation_taux))),
             None)
    morceaux = []
    if i is not None:
        sec = ph[i][0]
        morceaux = [p for s, p, _ in ph[i:i + 4] if s == sec]
    morceaux += [p for _, p, _ in ph if re.search(r"assiette|base de calcul", norm(p)) and p not in morceaux]
    return "\n".join(morceaux)[:4000]


def extraire_llm(doc: Doc) -> dict:
    texte = texte_complet(doc)
    if len(flat(texte)) > LIMITE_TEXTE:
        texte = passages(texte, classes_du_fonds(doc), limit=LIMITE_TEXTE)
    r = ollama_json(SYSTEME, f"Fonds : {doc.fonds}\n\nTexte du prospectus :\n{texte}", schema(),
                    f"llm_retenu:{MODELE}")
    if not r.get("ok"):          # 2e essai : texte plus court + pénalité de répétition (le modèle bouclait)
        court = passages(texte_complet(doc), classes_du_fonds(doc), limit=8000)
        r = ollama_json(SYSTEME, f"Fonds : {doc.fonds}\n\nTexte du prospectus :\n{court}", schema(),
                        f"llm_retenu_court:{MODELE}", options={"repeat_penalty": 1.3})
    out = vide()
    j = r.get("json") if r.get("ok") else None
    if not isinstance(j, dict):
        return out
    source = norm(texte_complet(doc))

    def lire(cle):
        e = j.get(cle) or {}
        cit = e.get("citation") or ""
        return e.get("valeur"), cit, bool(cit) and norm(cit)[:80] in source

    v, cit, ok = lire("taux_frais_gestion_pct")
    taux, preuve = verifier_nombre(v, cit, taux_dans, lambda x: 0.05 <= x <= 6)
    if taux is None and (ailleurs := preuve_ailleurs(doc, v, taux_dans, MOTIF_PREUVE["taux"])):
        taux, cit, ok = float(v), ailleurs, True
    if taux is not None:
        out["management_fee.rate_pct"] = {"valeur": round(taux, 4), "phrase": cit, "citation_verifiee": ok}
    v, cit, ok = lire("nominal_euros")
    nominal, preuve = verifier_nombre(v, cit, montants_dans, lambda x: 1 <= x <= 1_000_000)
    if nominal is None and (ailleurs := preuve_ailleurs(doc, v, montants_dans, MOTIF_PREUVE["nominal"])):
        nominal, cit, ok = float(v), ailleurs, True
    if nominal is not None:
        out["nominal"] = {"valeur": nominal, "phrase": cit, "citation_verifiee": ok}
    v, cit, ok = lire("assiette")
    code = ASSIETTES[v][0] if v in ASSIETTES else None
    passage = passage_assiette(doc, (j.get("taux_frais_gestion_pct") or {}).get("citation") or "")
    if passage:
        q = ollama_json(LECTURE_ASSIETTE, f"Passage :\n{passage}", schema_lecture(), f"assiette:{MODELE}",
                        num_ctx=4096)
        if q.get("ok") and isinstance(q.get("json"), dict) and q["json"].get("citation"):
            cit = q["json"]["citation"]
            ok = norm(cit)[:80] in source
    if cit:
        code = classer_assiette(cit)
    if code:
        out["management_fee.basis"] = {"valeur": code, "phrase": cit, "citation_verifiee": ok}
    v, cit, ok = lire("base_jours")
    # Preuve écrite exigée : passage des frais + citation du LLM si elle parle bien de frais / prorata
    zone = passage + (" " + cit if re.search(r"frais|prorata|commission|remuneration|decompt|base", norm(cit))
                      else "")
    jours = normaliser_jours(zone)                     # None = « non précisée » (jamais deviné)
    out["management_fee.day_count"] = {"valeur": jours, "phrase": cit, "citation_verifiee": ok,
                                       "proposition_llm": JOURS.get(v)}
    v, cit, ok = lire("frequence_vl")
    if v in FREQUENCES:
        out["vl_schedule.frequency"] = {"valeur": FREQUENCES[v], "phrase": cit, "citation_verifiee": ok}
    return {c: out.get(c) for c in CHAMPS}
