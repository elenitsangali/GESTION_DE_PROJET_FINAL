#!/usr/bin/env python3
"""
Extraction SÉMANTIQUE des règles (sans entraînement) : alternative aux regex qui généralise aux formulations
jamais vues.

Principe : « retrouver puis lire » (retrieve-then-read).
    1. RETROUVER le passage : chaque phrase du prospectus est encodée en vecteur ; on la compare (cosinus) à des
       REQUÊTES écrites en langage naturel (« taux annuel des frais de gestion perçus par la société de gestion »).
       Le titre de section est ajouté devant la phrase (« Frais de gestion. ... »), ce qui aide beaucoup.
    2. LIRE la valeur :
       - nombres (taux, nominal) : chaque nombre candidat est remplacé par « X % » / « X euros » et son contexte
         est comparé à la requête : on garde le nombre dont le contexte ressemble le plus à la requête ;
       - catégories (assiette, fréquence) : le passage est découpé en propositions, chaque proposition est comparée
         à des PROTOTYPES de classe (descriptions courtes de chaque modalité) ; la classe la plus proche l'emporte ;
       - base de jours : lexique fermé de valeurs (365 / 360 / 30/360) lu dans le passage retrouvé.

Pourquoi c'est plus robuste qu'une regex : une regex exige les mots exacts (« actif net moyen ») ; un encodeur
reconnaît aussi « la moyenne des actifs nets constatés sur la période » car le sens est proche.

Deux variantes :
    zeroshot   requêtes et prototypes seuls : aucune donnée d'entraînement (utilisable dès le 1er fonds) ;
    memoire    + « mémoire » : les passages des fonds déjà annotés/validés servent de prototypes supplémentaires
               (plus proches voisins). Chaque fonds validé améliore la suivante sans réentraîner quoi que ce soit.

Attention à l'honnêteté de l'évaluation : les requêtes et prototypes ci-dessous ont été écrits à partir du
vocabulaire réglementaire usuel (AMF), mais par quelqu'un qui avait vu les 12 prospectus réels. Le biais est
plus faible que pour la regex (pas de motif exact) mais pas nul : le vrai test est un 13e prospectus nouveau.
"""
from __future__ import annotations

import random

import numpy as np

TEMPERATURE = 0.03     # pour transformer des similarités cosinus en probabilités (softmax)


def softmax_dict(sc: dict[str, float], t: float = TEMPERATURE) -> dict[str, float]:
    v = np.array(list(sc.values())) / t
    e = np.exp(v - v.max())
    return dict(zip(sc, (e / e.sum()).round(4).tolist()))

from socle import (ABSENT, CHAMPS, Doc, candidats_bruts, contexte_nombre, etiqueter, label_cat,
                   normaliser_jours, passage_brut, propositions, taux_plausible, valeur_cat)

# --------------------------------------------------------------------------------------
# Requêtes : à quoi ressemble la phrase qui contient l'information ?
# --------------------------------------------------------------------------------------
REQUETES = {
    "frais_gestion": [
        "Frais de gestion. La société de gestion perçoit une commission de gestion annuelle égale à un pourcentage "
        "de l'actif net du fonds.",
        "Rémunération de la société de gestion : taux annuel des frais de gestion financière et de fonctionnement.",
    ],
    "nominal": [
        "Valeur nominale d'une part : prix d'émission d'origine d'une part lors de la constitution du fonds, en euros.",
        "Les parts sont émises à une valeur initiale de souscription exprimée en euros.",
    ],
    # pour la fréquence, les requêtes sont les prototypes de classes eux-mêmes (voir plus bas) : une phrase qui
    # fixe la périodicité ressemble forcément à l'une des descriptions « calculée chaque mois / trimestre... ».
    # Une requête générique (« la VL est établie à une date régulière ») attirait des définitions (« Date d'Arrêté »).
}
# Requêtes pour le contexte d'un nombre (le nombre est masqué par « X % » ou « X euros »)
REQUETES_NOMBRE = {
    "management_fee.rate_pct": ["frais de gestion annuels de X % de l'actif net, perçus par la société de gestion",
                                "commission de gestion au taux annuel de X %"],
    "nominal": ["valeur nominale d'une part fixée à X euros", "part émise à une valeur d'origine de X euros"],
}

# --------------------------------------------------------------------------------------
# Prototypes de classes : une description courte et générique de chaque modalité
# --------------------------------------------------------------------------------------
PROTOTYPES = {
    "management_fee.basis": {
        "prev_nav_plus_subscriptions": [
            "assiette : actif net à la valeur liquidative précédente, augmenté des souscriptions reçues depuis",
            "calculés sur le dernier actif net publié majoré des nouvelles souscriptions de la période",
        ],
        "average_nav": [
            "calculés sur l'actif net moyen de la période",
            "assiette : moyenne des actifs nets constatés sur l'exercice",
        ],
        "nav_before_period_fees": [
            "calculés sur l'actif net avant déduction des frais de la période",
            "assiette : actif net brut, frais de l'exercice non encore imputés",
        ],
        "initial_nav_x_units": [
            "calculés sur la valeur nominale multipliée par le nombre de parts souscrites",
            "assiette : montant initial des souscriptions, valeur d'origine des parts fois le nombre de parts",
        ],
        "last_nav_x_units": [
            "calculés sur la dernière valeur liquidative connue multipliée par le nombre de parts",
            "assiette : valeur liquidative précédente fois le nombre de parts en circulation",
        ],
        "current_nav_x_units": [
            "calculés sur la valeur liquidative du jour multipliée par le nombre de parts",
            "assiette : valeur liquidative de la date de calcul fois le nombre de parts",
        ],
    },
    "vl_schedule.frequency": {
        "daily": ["la valeur liquidative est calculée chaque jour ouvré, quotidiennement"],
        "weekly": ["la valeur liquidative est calculée chaque semaine, de façon hebdomadaire",
                   "valeur liquidative établie le dernier jour de bourse de chaque semaine"],
        "semimonthly": ["la valeur liquidative est calculée deux fois par mois, tous les quinze jours"],
        "monthly": ["la valeur liquidative est calculée chaque mois, de façon mensuelle",
                    "valeur liquidative établie le dernier jour ouvré de chaque mois"],
        "quarterly": ["la valeur liquidative est calculée chaque trimestre, de façon trimestrielle",
                      "valeur liquidative établie fin mars, fin juin, fin septembre et fin décembre"],
        "semiannual": ["la valeur liquidative est calculée chaque semestre, deux fois par an",
                       "valeur liquidative établie au 30 juin et au 31 décembre"],
        "annual": ["la valeur liquidative est calculée une fois par an, à la clôture de l'exercice"],
    },
}


MARGE_POIDS = 1.0


REQUETES["frequence"] = [t for protos in PROTOTYPES["vl_schedule.frequency"].values() for t in protos]


def texte_encodeur(section: str, phrase: str) -> str:
    return phrase if section == "preambule" else f"{section}. {phrase}"


class ExtracteurSemantique:
    def __init__(self, enc, memoire: list[Doc] | None = None, max_memoire_par_classe: int = 60, graine: int = 0):
        self.enc = enc
        rng = random.Random(graine)
        self.Q = {k: enc.encoder(v) for k, v in REQUETES.items()}
        self.QN = {k: enc.encoder(v) for k, v in REQUETES_NOMBRE.items()}
        self.P = {champ: {c: enc.encoder(t) for c, t in protos.items()} for champ, protos in PROTOTYPES.items()}
        # Mémoire : phrases et passages étiquetés des fonds déjà connus (plus proches voisins)
        self.memoire = memoire is not None
        self.M_req = {k: [] for k in REQUETES}          # phrases positives par type de phrase
        self.M_cat = {c: {} for c in PROTOTYPES}         # passages par champ et par classe
        self.M_num = {c: [] for c in REQUETES_NOMBRE}    # contextes de la bonne valeur
        for doc in memoire or []:
            etiq = [etiqueter(p, doc.attendu) for _, p, _ in doc.phrases]
            for k in REQUETES:
                i = next((j for j, e in enumerate(etiq) if e == k), None)
                if i is None:
                    continue
                s, p, _ = doc.phrases[i]
                self.M_req[k].append(texte_encodeur(s, p))
                if k == "frais_gestion" and doc.attendu.get("management_fee.basis") is not None:
                    self.M_cat["management_fee.basis"].setdefault(label_cat(doc, "management_fee.basis"), []) \
                        .append(passage_brut(doc, i))
                if k == "frequence" and doc.attendu.get("vl_schedule.frequency") is not None:
                    self.M_cat["vl_schedule.frequency"].setdefault(label_cat(doc, "vl_schedule.frequency"), []) \
                        .append(p)
                champ = {"frais_gestion": "management_fee.rate_pct", "nominal": "nominal"}.get(k)
                if champ and doc.attendu.get(champ) is not None:
                    for v, d, f in candidats_bruts(p, champ):
                        if abs(v - float(doc.attendu[champ])) < 1e-9:
                            self.M_num[champ].append(contexte_nombre(p, d, f, champ))
        # sous-échantillonnage (les docs réels/validés sont placés en premier par l'appelant : on les garde)
        cap = max_memoire_par_classe
        self.M_req = {k: enc.encoder(v[:cap * 3]) for k, v in self.M_req.items()}
        self.M_num = {k: enc.encoder(v[:cap * 3]) for k, v in self.M_num.items()}
        self.M_cat = {champ: {c: enc.encoder(v[:cap]) for c, v in d.items()} for champ, d in self.M_cat.items()}
        _ = rng

    # ---------- outils de similarité
    @staticmethod
    def _topk(sim: np.ndarray, k: int = 3) -> np.ndarray:
        """moyenne des k plus grandes similarités par ligne (plus stable que le max seul)."""
        if sim.shape[1] == 0:
            return np.full(sim.shape[0], np.nan)
        k = min(k, sim.shape[1])
        return np.sort(sim, axis=1)[:, -k:].mean(axis=1)

    def _score_requete(self, E: np.ndarray, k: str) -> np.ndarray:
        s = (E @ self.Q[k].T).max(axis=1)
        if self.memoire and len(self.M_req[k]):
            s = np.maximum(s, self._topk(E @ self.M_req[k].T))
        return s

    def _score_classes(self, champ: str, textes_desc: list[str], texte_mem: str) -> dict[str, float]:
        """Score de chaque classe : max sur les propositions de la similarité aux prototypes,
        + (variante mémoire) similarité moyenne aux 3 passages connus les plus proches de cette classe."""
        Ed = self.enc.encoder(textes_desc)
        sc = {c: float((Ed @ P.T).max()) for c, P in self.P[champ].items()}
        if self.memoire and any(len(m) for m in self.M_cat[champ].values()):
            em = self.enc.encoder([texte_mem])
            mem = {c: float(self._topk(em @ M.T)[0]) for c, M in self.M_cat[champ].items() if len(M)}
            plancher = min(mem.values())
            sc = {c: sc[c] + mem.get(c, plancher) for c in sc}
        return sc

    def _meilleur_nombre(self, doc, champ, ordre, score_phrase, n_phrases=3):
        """Parmi les nombres des n meilleures phrases : contexte le plus proche de la requête « nombre »."""
        cands = []
        for i in ordre[:n_phrases]:
            s, p, pg = doc.phrases[i]
            for v, d, f in candidats_bruts(p, champ):
                cands.append((v, contexte_nombre(p, d, f, champ), i))
        if not cands:
            return None
        E = self.enc.encoder([c[1] for c in cands])
        s_ctx = (E @ self.QN[champ].T).max(axis=1)
        if self.memoire and len(self.M_num[champ]):
            s_ctx = np.maximum(s_ctx, self._topk(E @ self.M_num[champ].T))
        total = s_ctx + np.array([score_phrase[c[2]] for c in cands])
        if champ == "management_fee.rate_pct":
            total -= np.array([0 if taux_plausible(c[0]) else 0.3 for c in cands])
        j = int(np.argmax(total))
        v, ctx, i = cands[j]
        return {"valeur": v, "phrase": doc.phrases[i][1], "page": doc.phrases[i][2], "score": round(float(total[j]), 4)}

    # ---------- extraction
    def extraire(self, doc: Doc) -> dict:
        res = {c: None for c in CHAMPS}
        if not doc.phrases:
            return res
        E = self.enc.encoder([texte_encodeur(s, p) for s, p, _ in doc.phrases])
        sc = {k: self._score_requete(E, k) for k in REQUETES}

        # Taux de frais : phrases les plus proches de la requête, parmi celles qui contiennent un pourcentage
        avec_pct = [i for i, (_, p, _) in enumerate(doc.phrases) if candidats_bruts(p, "management_fee.rate_pct")]
        ordre = sorted(avec_pct, key=lambda i: -sc["frais_gestion"][i])
        res["management_fee.rate_pct"] = self._meilleur_nombre(doc, "management_fee.rate_pct", ordre,
                                                               sc["frais_gestion"])
        # Nominal
        avec_eur = [i for i, (_, p, _) in enumerate(doc.phrases) if candidats_bruts(p, "nominal")]
        ordre_n = sorted(avec_eur, key=lambda i: -sc["nominal"][i])
        res["nominal"] = self._meilleur_nombre(doc, "nominal", ordre_n, sc["nominal"], n_phrases=5)

        # Assiette et base de jours : lues dans le passage « frais de gestion » retrouvé
        if ordre:
            i = ordre[0]
            txt = passage_brut(doc, i)
            cl = self._score_classes("management_fee.basis", propositions(txt), txt)
            best = sorted(cl, key=cl.get, reverse=True)
            res["management_fee.basis"] = {"valeur": best[0], "phrase": txt, "page": doc.phrases[i][2],
                                           "score": round(cl[best[0]] - cl[best[1]], 4),
                                           "distribution": softmax_dict(cl)}
            res["management_fee.day_count"] = {"valeur": normaliser_jours(txt), "phrase": txt,
                                               "page": doc.phrases[i][2], "score": None}

        # Fréquence : parmi les 3 phrases les plus proches de la requête, couple (phrase, classe) le plus sûr
        meilleur = None
        for i in np.argsort(-sc["frequence"])[:3]:
            p = doc.phrases[i][1]
            cl = self._score_classes("vl_schedule.frequency", [p], p)
            ordre_c = sorted(cl, key=cl.get, reverse=True)
            c = ordre_c[0]
            # une phrase qui exprime vraiment une périodicité a une classe nettement devant les autres :
            # on combine pertinence de la phrase et netteté de la classe (écart 1re - 2e classe)
            total = sc["frequence"][i] + MARGE_POIDS * (cl[c] - cl[ordre_c[1]])
            if meilleur is None or total > meilleur[0]:
                meilleur = (total, c, int(i), cl)
        if meilleur:
            _, c, i, cl = meilleur
            res["vl_schedule.frequency"] = {"valeur": c, "phrase": doc.phrases[i][1], "page": doc.phrases[i][2],
                                            "score": round(float(meilleur[0]), 4), "distribution": softmax_dict(cl)}
        for champ in ("management_fee.basis", "vl_schedule.frequency"):
            if res[champ] and res[champ]["valeur"] == ABSENT:
                res[champ]["valeur"] = valeur_cat(ABSENT)
        return res
