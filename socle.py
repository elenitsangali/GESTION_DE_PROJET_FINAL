#!/usr/bin/env python3
"""
Socle commun de la version 4 : tout ce qui ne dépend pas de la méthode d'extraction.

    - lecture des prospectus (texte PyMuPDF, OCR Apple Vision pour les pages scannées), mise en cache ;
    - corpus annotés : 12 prospectus réels (dataset/annotations_reelles.json), prospectus synthétiques
      (dataset_genere/labels.csv, produits par generate_dataset.py), fonds validés du registre ;
    - supervision distante : étiquetage automatique des phrases à partir de la vérité terrain ;
    - méthodes de référence reprises de la v3 : « regex » (mots-clés) et « tfidf » (TF-IDF + régression logistique) ;
    - normalisation des valeurs (base de jours) et contrôle de plausibilité ;
    - registre des règles (stockage, versions, validation, bibliothèque de formulations).

Les méthodes nouvelles sont dans extraction_semantique.py (sans entraînement) et extraction_setfit.py (fine-tuning).
"""
from __future__ import annotations

import csv
import hashlib
import json
import pickle
import random
import re
import unicodedata
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")

ICI = Path(__file__).resolve().parent
CACHE = ICI / "cache"
REGISTRE = ICI / "registre_regles"
RESULTATS = ICI / "resultats"
MODELES_DIR = ICI / "modeles"

CHAMPS = ["management_fee.rate_pct", "nominal", "management_fee.basis",
          "management_fee.day_count", "vl_schedule.frequency"]
CHAMPS_NUM = {"management_fee.rate_pct": "frais_gestion", "nominal": "nominal"}
CHAMPS_CAT = {"management_fee.basis": ("frais_gestion", "prorata"),
              "management_fee.day_count": ("frais_gestion", "prorata"),
              "vl_schedule.frequency": ("frequence",)}
ABSENT = "non_precise"

# ======================================================================================
# Lecture des prospectus
# ======================================================================================


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s.replace(" ", " ").replace(" ", " ")).strip()


HEADING = re.compile(r"^(\d{1,2})\s*[.)]\s+([A-ZÉÈÀÂ][^.;:]{2,90})$")
PAGE_MARK = re.compile(r"^-\s*\d+\s*-$")
# Confusions typiques de l'OCR, corrigées seulement quand il n'y a pas d'ambiguïté
CORRECTIONS_OCR = [
    (re.compile(r"\b([A-Z])[Il|]([CD])\b"), r"\g<1>1\2"),              # AIC -> A1C (codes de parts)
    (re.compile(r"\b[lI]er(?=\s+[a-zéû]+\s+\d{4})"), "1er"),            # ler août 2020 -> 1er août 2020
    (re.compile(r"\b[Il](?=[,.]\d+\s*%)"), "1"),                        # l,65 % -> 1,65 %
    (re.compile(r"(?<=\d)[Oo](?=[\d\s,.%])|(?<=[\s\d])[Oo](?=\d)"), "0"),  # 1 O00 -> 1 000
]


def _ocr_page(page) -> list[str]:
    """OCR d'une page scannée avec Apple Vision (macOS, gratuit, local). Lignes de haut en bas."""
    try:
        import Vision
        from Foundation import NSData
    except ImportError:
        warnings.warn("Page scannée mais OCR indisponible : pip install pyobjc-framework-Vision (macOS)")
        return []
    png = page.get_pixmap(dpi=300).tobytes("png")
    handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(
        NSData.dataWithBytes_length_(png, len(png)), None)
    req = Vision.VNRecognizeTextRequest.alloc().init()
    req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    req.setRecognitionLanguages_(["fr-FR"])
    req.setUsesLanguageCorrection_(True)
    handler.performRequests_error_([req], None)
    obs = sorted(req.results() or [], key=lambda o: -o.boundingBox().origin.y)
    lignes = []
    for o in obs:
        txt = str(o.topCandidates_(1)[0].string())
        for rx, repl in CORRECTIONS_OCR:
            txt = rx.sub(repl, txt)
        lignes.append(txt)
    return lignes


def _decouper(texte: str, pages: list[tuple[int, int]]):
    """Découpe en phrases ; chaque phrase garde la page où elle commence."""
    out, debut = [], 0
    for m in re.finditer(r"(?<=[.;])\s+(?=[A-ZÉÈÀ«(])|$", texte):
        phrase = texte[debut:m.start()].strip()
        if len(phrase) > 3:
            page = max((pg for off, pg in pages if off <= debut), default=pages[0][1] if pages else 1)
            out.append((phrase, page))
        debut = m.end()
    return out


def lire_document(pdf: Path) -> dict:
    """{"fonds": nom (1re ligne), "phrases": [(section, phrase, page)], "ocr": bool}. Texte PyMuPDF, ou OCR
    pour les pages sans texte (scans). Les lignes d'une même section sont recollées avant le découpage."""
    import pymupdf
    sections, ocr, fonds = [["preambule", "", []]], False, None
    with pymupdf.open(pdf) as doc:
        for page_no, page in enumerate(doc, start=1):
            txt = page.get_text("text")
            if txt.strip():
                lignes = txt.splitlines()
            else:
                lignes, ocr = _ocr_page(page), True
            for ligne in lignes:
                ligne = ligne.strip()
                if not ligne or PAGE_MARK.match(ligne):
                    continue
                fonds = fonds or ligne
                m = HEADING.match(ligne)
                if m:
                    sections.append([m.group(2).strip(), "", []])
                    continue
                sec = sections[-1]
                if not sec[2] or sec[2][-1][1] != page_no:
                    sec[2].append((len(sec[1]), page_no))
                sec[1] += (" " if sec[1] else "") + ligne
    phrases = [(titre, ph, pg) for titre, texte, pages in sections for ph, pg in _decouper(texte, pages)]
    return {"fonds": fonds or Path(pdf).parent.name, "phrases": phrases, "ocr": ocr}


def lire_cache(pdf: Path) -> dict:
    pdf = Path(pdf).resolve()
    cle = hashlib.md5(b"v4:" + pdf.read_bytes()).hexdigest()     # clé = contenu du fichier
    fichier = CACHE / f"{cle}.pkl"
    if fichier.exists():
        return pickle.loads(fichier.read_bytes())
    d = lire_document(pdf)
    CACHE.mkdir(exist_ok=True)
    fichier.write_bytes(pickle.dumps(d))
    return d


def lire_phrases(pdf: Path) -> list[tuple[str, str, int]]:
    """[(titre de section, phrase, page)], mis en cache sur disque (l'OCR n'est fait qu'une fois)."""
    return lire_cache(pdf)["phrases"]


# ======================================================================================
# Corpus annotés (vérité terrain)
# ======================================================================================

@dataclass
class Doc:
    id: str
    source: str                 # reel | synth_local | valide
    pdf: Path
    fonds: str
    attendu: dict
    _phrases: list | None = field(default=None, repr=False)
    infos: dict = field(default_factory=dict)      # style, difficultés (prospectus variés)

    @property
    def phrases(self):
        if self._phrases is None:
            self._phrases = lire_phrases(self.pdf)
        return self._phrases


def charger_reels(fichier: Path = ICI / "dataset" / "annotations_reelles.json") -> list[Doc]:
    """Les 12 prospectus réels fournis (dossier dataset/) et leurs règles annotées à la main."""
    if not fichier.exists():
        return []
    return [Doc(f"reel:{a['dossier']}", "reel", fichier.parent / a["dossier"] / "prospectus.pdf", a["fonds"],
                a["regles"]) for a in json.loads(fichier.read_text())]


def charger_varies(dossier: Path = ICI / "dataset_varie") -> list[Doc]:
    """Prospectus volontairement différents (generate_prospectus_varies.py) : servent UNIQUEMENT de test (E3)."""
    f = dossier / "annotations.json"
    if not f.exists():
        return []
    return [Doc(f"varie:{a['dossier']}", "varie", dossier / a["dossier"] / "prospectus.pdf", a["fonds"],
                a["regles"], infos={"style": a["style"], "difficultes": a["difficultes"]})
            for a in json.loads(f.read_text())]


ASSIETTE_LOCAL = {"an_prec_plus_souscriptions": "prev_nav_plus_subscriptions",
                  "actif_net_avant_frais": "nav_before_period_fees",
                  "nominal_x_parts": "initial_nav_x_units",
                  "vl_prec_x_parts": "last_nav_x_units",
                  "actif_net_moyen": "average_nav"}
JOURS_LOCAL = {"exact/365": 365, "exact/360": 360, "30/360": "30/360"}
FREQ_LOCAL = {"hebdomadaire": "weekly", "mensuelle": "monthly", "trimestrielle": "quarterly",
              "semestrielle": "semiannual"}


def charger_synth_local(dossier: Path = ICI / "dataset_genere") -> list[Doc]:
    f = dossier / "labels.csv"
    if not f.exists():
        return []
    docs = []
    with open(f, encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh, delimiter=";"):
            docs.append(Doc(f"synthL:{r['id_cas']}", "synth_local", dossier / "cas" / r["id_cas"] / "prospectus.pdf",
                            r["nom_fonds"], {
                                "management_fee.rate_pct": float(r["taux_frais_gestion_pct"]),
                                "management_fee.basis": ASSIETTE_LOCAL[r["assiette_frais"]],
                                "management_fee.day_count": (JOURS_LOCAL[r["convention_jours"]]
                                                             if r.get("convention_dans_prospectus", "1") == "1"
                                                             else None),
                                "nominal": float(r["nominal"]),
                                "vl_schedule.frequency": FREQ_LOCAL[r["frequence_vl"]],
                                "share_classes.codes": r["categories"].split("|")}))
    return docs


def charger_valides() -> list[Doc]:
    """Fonds dont les règles ont été relues et validées : ils deviennent des données d'entraînement."""
    docs = []
    for f in sorted((REGISTRE / "fonds").glob("*.json")):
        fiche = json.loads(f.read_text())
        v = fiche["versions"][-1]
        if v["statut"] == "valide" and Path(v["prospectus"]).exists():
            docs.append(Doc(f"valide:{f.stem}", "valide", Path(v["prospectus"]), fiche["fonds"],
                            {k: r["valeur"] for k, r in v["regles"].items()}))
    return docs


# ======================================================================================
# Supervision distante : étiquetage automatique des phrases à partir de la vérité terrain
# ======================================================================================

PCT_RX = re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:%|pour cent)")
MONTANT_RX = re.compile(r"(\d{1,3}(?:[ .]\d{3})+|\d+)(?:,(\d+))?\s*(?:euros?|eur\b|€)")
FREQ_MOTS = {
    "weekly": r"hebdomadaire|chaque semaine|vendredi",
    "monthly": r"mensuel|chaque mois|du mois|mois civil|tous les mois",
    "quarterly": r"trimestr|mars, juin, septembre",
    "semiannual": r"semestr|trente juin|30 juin",
    "annual": r"\bannuel",
    "daily": r"quotidien",
    "semimonthly": r"bimensuel|quinze jours",
}
JOURS_RX = re.compile(r"prorata|365|360|trois cent soixante|jours exacts|base exact")


def pourcentages(n: str):
    for m in PCT_RX.finditer(n):
        yield float(m.group(1).replace(",", ".")), m.start(), m.end()


def montants(n: str):
    for m in MONTANT_RX.finditer(n):
        ent = re.sub(r"[ .]", "", m.group(1))
        yield float(ent + ("." + m.group(2) if m.group(2) else "")), m.start(), m.end()


def egal(a, b) -> bool:
    try:
        return abs(float(a) - float(b)) < 1e-9
    except (TypeError, ValueError):
        return a == b


def etiqueter(phrase: str, attendu: dict) -> str:
    n = norm(phrase)
    taux = attendu.get("management_fee.rate_pct")
    if taux is not None and re.search(r"frais|commission|remuneration", n) \
            and any(egal(v, taux) for v, *_ in pourcentages(n)):
        return "frais_gestion"
    nominal = attendu.get("nominal")
    if nominal is not None and "nominal" in n and any(egal(v, nominal) for v, *_ in montants(n)):
        return "nominal"
    freq = attendu.get("vl_schedule.frequency")
    if freq in FREQ_MOTS and re.search(r"valeur liquidative|\bvl\b", n) and re.search(FREQ_MOTS[freq], n):
        return "frequence"
    if JOURS_RX.search(n) and re.search(r"frais|prelevement|calcul|prorata|commission", n):
        return "prorata"
    return "autre"


def texte_phrase(section: str, phrase: str) -> str:
    return f"[{norm(section)}] {norm(phrase)}"



# ======================================================================================
# Normalisation des valeurs et plausibilité
# ======================================================================================

def normaliser_jours(texte: str):
    """Base de jours écrite dans un passage -> 365, 360, "30/360" ou None (non précisée).
    C'est un lexique fermé de valeurs (pas de la détection de passage) : le passage, lui, est trouvé par le modèle."""
    n = norm(texte)
    if re.search(r"30\s*e?\s*/\s*360|trente jours sur (?:trois cent soixante|360)|mois (?:de|a) (?:trente|30) jours", n):
        return "30/360"
    if re.search(r"\b365\b|trois cent soixante[- ]cinq", n):
        return 365
    if re.search(r"\b360\b|trois cent soixante\b", n):
        return 360
    return None


def taux_plausible(v: float) -> bool:
    """Un taux annuel de frais de gestion est presque toujours compris entre 0,05 % et 5 %."""
    return 0.05 <= v <= 5


def contexte_nombre(phrase_brute: str, debut: int, fin: int, champ: str, largeur: int = 110) -> str:
    """Contexte naturel d'un nombre candidat pour un encodeur de phrases : le nombre est masqué
    (« X % », « X euros ») pour que le modèle apprenne le rôle du nombre et non sa valeur."""
    masque = "X %" if champ == "management_fee.rate_pct" else "X euros"
    return (phrase_brute[max(0, debut - largeur):debut] + masque + phrase_brute[fin:fin + largeur]).strip()


def candidats_bruts(phrase: str, champ: str):
    """[(valeur, début, fin)] des nombres candidats, positions dans la phrase d'origine (accents conservés)."""
    out = []
    rx = PCT_RX_BRUT if champ == "management_fee.rate_pct" else MONTANT_RX_BRUT
    for m in rx.finditer(phrase):
        if champ == "management_fee.rate_pct":
            v = float(m.group(1).replace(",", "."))
        else:
            ent = re.sub(r"[\s.  ]", "", m.group(1))
            v = float(ent + ("." + m.group(2) if m.group(2) else ""))
        out.append((v, m.start(), m.end()))
    return out


PCT_RX_BRUT = re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:%|pour\s?cent)", re.I)
MONTANT_RX_BRUT = re.compile(r"(\d{1,3}(?:[\s.  ]\d{3})+|\d+)(?:,(\d+))?\s*(?:euros?|EUR\b|€)", re.I)


def passage_brut(doc, i: int, suivantes: int = 2) -> str:
    """Comme passage(), mais en texte d'origine (pour les encodeurs, qui préfèrent les accents)."""
    sec = doc.phrases[i][0]
    morceaux = [doc.phrases[i][1]]
    for s, p, _ in doc.phrases[i + 1:i + 1 + suivantes]:
        if s != sec:
            break
        morceaux.append(p)
    return " ".join(morceaux)


def propositions(texte: str) -> list[str]:
    """Découpe un passage en propositions (le critère d'assiette n'occupe souvent qu'une proposition)."""
    morceaux = [m.strip() for m in re.split(r"[.;:]\s+|,\s+(?=(?:calcul|assis|ils|elle|elles|il|sur|le|la|les|au|aux|"
                                           r"selon|soit|majore|augmente|multipli|rapport|base)\b)", texte) if m]
    return [m for m in morceaux if len(m) > 12] or [texte]


# ======================================================================================
# Méthode de référence « tfidf » (meilleur modèle classique de la v3, régression logistique)
# ======================================================================================

def vectoriseur():
    return FeatureUnion([
        ("mots", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
        ("car", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, max_features=60000)),
    ])


# Classifieurs comparés en v3 (code_v3/ml_regles.py), tous sur les mêmes vecteurs TF-IDF
MODELES_V3 = {
    "logreg": lambda: LogisticRegression(max_iter=3000, C=5, class_weight="balanced"),
    "svm": lambda: LinearSVC(C=0.5, class_weight="balanced"),
    "naive_bayes": lambda: ComplementNB(alpha=0.3),
    "random_forest": lambda: RandomForestClassifier(n_estimators=150, class_weight="balanced_subsample",
                                                    n_jobs=-1, random_state=0),
    "knn": lambda: KNeighborsClassifier(n_neighbors=3, metric="cosine", weights="distance"),
}


def nouveau_classifieur(nom: str = "logreg"):
    return make_pipeline(vectoriseur(), MODELES_V3[nom]())


def scores(clf, textes, classe):
    """Score (plus grand = plus probable) de `classe` pour chaque texte, quel que soit le modèle
    (probabilité si le modèle en donne, sinon distance à la frontière, comme pour le SVM linéaire)."""
    classes = list(clf.classes_)
    if classe not in classes:
        return np.full(len(textes), -np.inf)
    if hasattr(clf, "predict_proba"):
        try:
            return clf.predict_proba(textes)[:, classes.index(classe)]
        except AttributeError:
            pass
    d = clf.decision_function(textes)
    return d if d.ndim == 1 and len(classes) == 2 and classe == classes[1] else \
        (-d if d.ndim == 1 else d[:, classes.index(classe)])


def fenetre(section: str, n: str, debut: int, fin: int, valeur: float, champ: str) -> str:
    gauche, droite = n[max(0, debut - 90):debut], n[fin:fin + 90]
    if champ == "management_fee.rate_pct":
        indice = "__taux_plausible__" if 0.05 <= valeur <= 5 else "__taux_hors_plage__"
    else:
        indice = f"__mag{len(str(int(valeur)))}__"
    return f"[{norm(section)}] {gauche} __NUM__ {droite} {indice}"


def candidats(doc: Doc, champ: str):
    out = []
    extracteur = pourcentages if champ == "management_fee.rate_pct" else montants
    for section, phrase, page in doc.phrases:
        n = norm(phrase)
        for v, d, f in extracteur(n):
            out.append((v, fenetre(section, n, d, f, v, champ), phrase, page))
    return out


def passage(doc: Doc, i: int, suivantes: int = 2) -> str:
    sec = doc.phrases[i][0]
    morceaux = [doc.phrases[i][1]]
    for s, p, _ in doc.phrases[i + 1:i + 1 + suivantes]:
        if s != sec:
            break
        morceaux.append(p)
    return " ".join(norm(m) for m in morceaux)


def label_cat(doc: Doc, champ: str) -> str:
    v = doc.attendu.get(champ)
    return ABSENT if v is None else str(v)


def valeur_cat(pred: str):
    return None if pred == ABSENT else (int(pred) if pred.isdigit() else pred)


class ExtracteurTFIDF:
    """Méthode v3 : classifieur de phrases + classeur de candidats + classifieur de passages (TF-IDF + logreg)."""

    def __init__(self, modele: str = "logreg", max_autres_par_doc: int = 15, graine: int = 0):
        self.modele = modele
        self.max_autres = max_autres_par_doc
        self.rng = random.Random(graine)

    def entrainer(self, docs: list[Doc]):
        # 1) phrases étiquetées (on sous-échantillonne la classe « autre », très majoritaire)
        X, y = [], []
        self.passages = {c: ([], []) for c in CHAMPS_CAT}
        cand = {c: ([], []) for c in CHAMPS_NUM}
        for doc in docs:
            etiq = [(s, p, pg, etiqueter(p, doc.attendu)) for s, p, pg in doc.phrases]
            autres = [e for e in etiq if e[3] == "autre"]
            garde = [e for e in etiq if e[3] != "autre"] + self.rng.sample(autres, min(len(autres), self.max_autres))
            X += [texte_phrase(s, p) for s, p, _, _ in garde]
            y += [e[3] for e in garde]
            # 2) passages de référence pour les champs catégoriels (même construction qu'au test)
            for champ, classes in CHAMPS_CAT.items():
                if champ in doc.attendu:
                    i = next((k for k, e in enumerate(etiq) if e[3] == classes[0]), None)
                    if i is not None:
                        self.passages[champ][0].append(passage(doc, i))
                        self.passages[champ][1].append(label_cat(doc, champ))
            # 3) candidats numériques : positif si la valeur est la bonne
            for champ in CHAMPS_NUM:
                if doc.attendu.get(champ) is None:
                    continue
                for v, ctx, *_ in candidats(doc, champ):
                    cand[champ][0].append(ctx)
                    cand[champ][1].append("oui" if egal(v, doc.attendu[champ]) else "non")
        self.phrases_clf = nouveau_classifieur(self.modele).fit(X, y)
        self.cand_clf = {}
        for champ, (Xc, yc) in cand.items():
            if len(set(yc)) == 2:
                self.cand_clf[champ] = nouveau_classifieur(self.modele).fit(Xc, yc)
        self.cat_clf = {}
        for champ, (Xp, yp) in self.passages.items():
            if len(set(yp)) >= 2:
                self.cat_clf[champ] = nouveau_classifieur(self.modele).fit(Xp, yp)
        return self

    def extraire(self, doc: Doc) -> dict:
        res = {}
        textes = [texte_phrase(s, p) for s, p, _ in doc.phrases]
        if not textes:
            return {c: None for c in CHAMPS}
        sc = {c: scores(self.phrases_clf, textes, c) for c in ("frais_gestion", "prorata", "frequence", "nominal")}
        for champ in CHAMPS_NUM:
            cands = candidats(doc, champ)
            if not cands or champ not in self.cand_clf:
                res[champ] = None
                continue
            s = scores(self.cand_clf[champ], [c[1] for c in cands], "oui")
            i = int(np.argmax(s))
            res[champ] = {"valeur": cands[i][0], "phrase": cands[i][2], "page": cands[i][3],
                          "score": round(float(s[i]), 4)}
        for champ, classes in CHAMPS_CAT.items():
            if champ not in self.cat_clf:
                res[champ] = None
                continue
            i = int(np.argmax(sc[classes[0]]))      # phrase la plus probable (frais de gestion / fréquence)
            txt = passage(doc, i)
            clf = self.cat_clf[champ]
            pred = clf.predict([txt])[0]
            conf = float(np.max(scores(clf, [txt], pred)))
            valeur = None if pred == ABSENT else (int(pred) if pred.isdigit() else pred)
            res[champ] = {"valeur": valeur, "phrase": txt, "page": doc.phrases[i][2], "score": round(conf, 4)}
        return res



# ---------- Méthode de référence « regex » : mots-clés et motifs écrits à la main, sans apprentissage
# Attention : écrite en regardant les 12 prospectus réels, donc biaisée en sa faveur sur ces 12 documents.

FEE_RX = re.compile(r"(?:frais|commission)s? (?:de (?:fonctionnement et de )?gestion|de gestion financiere)"
                    r"|remuneration annuelle|commission de gestion")
FREQ_ORDRE = ["weekly", "semiannual", "quarterly", "monthly", "semimonthly", "daily", "annual"]
ASSIETTE_RX = [   # ordre important : du plus spécifique au plus général
    ("average_nav", r"\bmoyen"),
    ("nav_before_period_fees", r"avant (?:imputation|deduction) des frais|frais de la periode non deduits"),
    ("initial_nav_x_units", r"nominal|valeur liquidative d'origine|valeur nominale"),
    ("prev_nav_plus_subscriptions", r"(?:anterieur|precedent|dernier arrete|derniere valeur|debut de periode)"
                                    r".{0,120}(?:souscri|apports|montants souscrits)"),
    ("last_nav_x_units", r"(?:derniere|precedente|precedemment|en vigueur|connue).{0,80}nombre de parts"
                         r"|nombre de parts.{0,80}(?:derniere|precedente|connue)"),
    ("current_nav_x_units", r"valeur liquidative.{0,60}nombre de parts"),
]


def extraire_regex(doc: Doc) -> dict:
    """Règles écrites à la main : 1re phrase « frais de gestion » avec un %, puis mots-clés sur son passage."""
    res = {c: None for c in CHAMPS}
    phrases = doc.phrases
    ordre = sorted(range(len(phrases)), key=lambda i: (0 if "frais" in norm(phrases[i][0]) else 1, i))
    for i in ordre:
        n = norm(phrases[i][1])
        pcts = list(pourcentages(n))
        if FEE_RX.search(n) and pcts:
            res["management_fee.rate_pct"] = {"valeur": pcts[0][0], "phrase": phrases[i][1], "page": phrases[i][2]}
            txt = passage(doc, i)
            for code, rx in ASSIETTE_RX:
                if re.search(rx, txt):
                    res["management_fee.basis"] = {"valeur": code, "phrase": txt, "page": phrases[i][2]}
                    break
            jc = ("30/360" if re.search(r"30/360|mois de trente", txt) else
                  365 if re.search(r"365|trois cent soixante-cinq", txt) else
                  360 if re.search(r"360|trois cent soixante", txt) else None)
            res["management_fee.day_count"] = {"valeur": jc, "phrase": txt, "page": phrases[i][2]}
            break
    for sec, ph, pg in phrases:
        n = norm(ph)
        if res["nominal"] is None and "nominal" in n:
            m = list(montants(n))
            if m:
                res["nominal"] = {"valeur": m[0][0], "phrase": ph, "page": pg}
        if res["vl_schedule.frequency"] is None and re.search(r"valeur liquidative|\bvl\b", n):
            for f in FREQ_ORDRE:
                if re.search(FREQ_MOTS[f], n):
                    res["vl_schedule.frequency"] = {"valeur": f, "phrase": ph, "page": pg}
                    break
    return res


# ======================================================================================
# Évaluation
# ======================================================================================

def correct(champ, pred, attendu) -> bool:
    v = pred["valeur"] if pred else None
    return egal(v, attendu) if champ in CHAMPS_NUM else str(v) == str(attendu)


# ======================================================================================
# Registre des règles (stockage et accumulation)
# ======================================================================================

def slug(nom: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", norm(nom)).strip("-")


def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def enregistrer(fonds: str, pdf: Path, regles: dict, methode: str) -> Path:
    """Ajoute une version de règles au registre. Une nouvelle version n'est créée que si le prospectus a changé."""
    (REGISTRE / "fonds").mkdir(parents=True, exist_ok=True)
    f = REGISTRE / "fonds" / f"{slug(fonds)}.json"
    fiche = json.loads(f.read_text()) if f.exists() else {"fonds": fonds, "versions": []}
    h = sha256(pdf)
    version = {"date_extraction": datetime.now().isoformat(timespec="seconds"), "prospectus": str(Path(pdf).resolve()),
               "sha256": h, "methode": methode, "statut": "a_valider", "regles": regles}
    if fiche["versions"] and fiche["versions"][-1]["sha256"] == h and fiche["versions"][-1]["statut"] == "valide":
        print("  Ce prospectus a déjà des règles validées : nouvelle extraction ajoutée pour comparaison.")
    fiche["versions"].append(version)
    f.write_text(json.dumps(fiche, ensure_ascii=False, indent=2, default=str))
    return f


def cmd_valider(slug_fonds: str, corrections: list[str]):
    f = REGISTRE / "fonds" / f"{slug_fonds}.json"
    fiche = json.loads(f.read_text())
    v = fiche["versions"][-1]
    for c in corrections or []:
        champ, val = c.split("=", 1)
        val = None if val.lower() in ("none", "absent", ABSENT) else val
        if val is not None and re.fullmatch(r"-?\d+(\.\d+)?", val) and champ != "management_fee.day_count":
            val = float(val)
        elif val is not None and val.isdigit():
            val = int(val)
        v["regles"].setdefault(champ, {})["valeur"] = val
        v["regles"][champ]["corrige"] = True
    for r in v["regles"].values():
        r["statut"] = "valide"
    v["statut"] = "valide"
    v["date_validation"] = datetime.now().isoformat(timespec="seconds")
    f.write_text(json.dumps(fiche, ensure_ascii=False, indent=2, default=str))
    # Bibliothèque de formulations : chaque phrase validée enrichit le corpus d'entraînement
    with open(REGISTRE / "bibliotheque_formulations.jsonl", "a", encoding="utf-8") as fh:
        for champ, r in v["regles"].items():
            if r.get("phrase"):
                fh.write(json.dumps({"fonds": fiche["fonds"], "champ": champ, "valeur": r["valeur"],
                                     "phrase": r["phrase"], "page": r.get("page")}, ensure_ascii=False) + "\n")
    print(f"{fiche['fonds']} validé. Il sera utilisé comme donnée d'entraînement à la prochaine exécution.")

