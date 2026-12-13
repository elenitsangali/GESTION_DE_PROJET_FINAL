#!/usr/bin/env python3
"""
Extraction par FINE-TUNING (SetFit) : l'encodeur de phrases multilingue est ajusté sur nos prospectus annotés,
puis de petites têtes de classification (régressions logistiques) sont entraînées sur ses embeddings.

Cinq tâches partagent le même encodeur ajusté :
    phrase     type de phrase : frais_gestion / nominal / frequence / prorata / autre (supervision distante)
    assiette   passage « frais de gestion » -> assiette des frais (6 modalités)
    frequence  phrase « périodicité » -> fréquence de la VL
    taux       contexte d'un pourcentage (« ... X % ... ») -> est-ce le taux de frais de gestion ? oui / non
    nominal    contexte d'un montant (« ... X euros ... ») -> est-ce le nominal ? oui / non
La base de jours est lue (lexique fermé 365 / 360 / 30/360) dans le passage retrouvé par la tâche « phrase ».

Pourquoi SetFit plutôt qu'un fine-tuning complet (CamemBERT + couche de classification) ?
    - il apprend avec peu d'exemples par classe (ici quelques dizaines), ce qui correspond à notre situation ;
    - les paires positives/négatives multiplient les exemples (n textes -> ~n² paires possibles) ;
    - il tourne sur un portable en quelques minutes, sur CPU ;
    - le modèle de départ est déjà multilingue et « sémantique » : il part de la méthode zéro-shot et l'améliore.

Échantillonnage : les exemples des prospectus RÉELS (et validés) sont toujours gardés ; les synthétiques
complètent jusqu'à `par_classe` exemples par classe, pour éviter que le modèle n'apprenne seulement les
gabarits de generate_dataset.py.
"""
from __future__ import annotations

import pickle
import random
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from encodeur import MODELE_DEFAUT, Encodeur, fine_tuner
from extraction_semantique import PROTOTYPES, texte_encodeur
from socle import (CHAMPS, Doc, candidats_bruts, contexte_nombre, egal, etiqueter, label_cat, normaliser_jours,
                   passage_brut, taux_plausible, valeur_cat)

TACHES_NUM = {"taux": "management_fee.rate_pct", "nominal": "nominal"}


class ExtracteurSetFit:
    def __init__(self, nom_encodeur: str = MODELE_DEFAUT, par_classe: int = 32, epoques: int = 1,
                 n_par_texte: int = 3, graine: int = 0, verbeux: bool = True):
        self.nom = nom_encodeur
        self.par_classe = par_classe
        self.epoques = epoques
        self.n_par_texte = n_par_texte
        self.graine = graine
        self.verbeux = verbeux

    # ---------- données d'entraînement
    def exemples(self, docs: list[Doc], facteur: int = 1) -> dict[str, list[tuple[str, str]]]:
        """Exemples (texte, classe) par tâche, équilibrés : `par_classe * facteur` maximum par classe,
        prospectus réels / validés prioritaires."""
        rng = random.Random(self.graine)
        brut = {t: {"prio": [], "synth": []} for t in ("phrase", "assiette", "frequence", "taux", "nominal")}
        for doc in docs:
            cle = "synth" if doc.source == "synth_local" else "prio"
            etiq = [etiqueter(p, doc.attendu) for _, p, _ in doc.phrases]
            autres = [i for i, e in enumerate(etiq) if e == "autre"]
            garde = [i for i, e in enumerate(etiq) if e != "autre"] + rng.sample(autres, min(4, len(autres)))
            for i in garde:
                s, p, _ = doc.phrases[i]
                brut["phrase"][cle].append((texte_encodeur(s, p), etiq[i]))
            i_fg = next((i for i, e in enumerate(etiq) if e == "frais_gestion"), None)
            if i_fg is not None and "management_fee.basis" in doc.attendu:
                brut["assiette"][cle].append((passage_brut(doc, i_fg), label_cat(doc, "management_fee.basis")))
            i_fr = next((i for i, e in enumerate(etiq) if e == "frequence"), None)
            if i_fr is not None and "vl_schedule.frequency" in doc.attendu:
                brut["frequence"][cle].append((doc.phrases[i_fr][1], label_cat(doc, "vl_schedule.frequency")))
            for tache, champ in TACHES_NUM.items():
                if doc.attendu.get(champ) is None:
                    continue
                for _, p, _ in doc.phrases:
                    for v, d, f in candidats_bruts(p, champ):
                        brut[tache][cle].append((contexte_nombre(p, d, f, champ),
                                                 "oui" if egal(v, doc.attendu[champ]) else "non"))
        # Descriptions de classes (prototypes de la méthode sémantique) ajoutées comme exemples prioritaires :
        # elles ancrent chaque classe sur son SENS et non sur les gabarits du générateur, et couvrent les
        # modalités absentes des données synthétiques (ex. current_nav_x_units).
        for tache, champ in (("assiette", "management_fee.basis"), ("frequence", "vl_schedule.frequency")):
            for classe, textes in PROTOTYPES[champ].items():
                brut[tache]["prio"] += [(t, classe) for t in textes] * 2
        cap = self.par_classe * facteur
        out = {}
        for tache, d in brut.items():
            par_classe: dict[str, list] = {}
            for src in ("prio", "synth"):
                ex = d[src][:]
                rng.shuffle(ex)
                for t, c in ex:
                    lst = par_classe.setdefault(c, [])
                    if src == "prio" or len(lst) < cap:
                        lst.append((t, c))
            out[tache] = [e for lst in par_classe.values() for e in lst]
        return out

    # ---------- entraînement
    def entrainer(self, docs: list[Doc]):
        ex_ft = self.exemples(docs)                 # petit jeu équilibré pour le fine-tuning (coûteux)
        ex_tete = self.exemples(docs, facteur=4)    # jeu plus large pour les têtes (peu coûteux)
        if self.verbeux:
            print("    exemples de fine-tuning : " + ", ".join(f"{t}={len(e)}" for t, e in ex_ft.items()), flush=True)
        self.enc = Encodeur(self.nom)
        fine_tuner(self.enc, ex_ft, epoques=self.epoques, n_par_texte=self.n_par_texte, graine=self.graine,
                   verbeux=self.verbeux)
        self.tetes = {}
        for tache, ex in ex_tete.items():
            if len({c for _, c in ex}) >= 2:
                X = self.enc.encoder([t for t, _ in ex])
                self.tetes[tache] = LogisticRegression(max_iter=2000, C=2.0, class_weight="balanced") \
                    .fit(X, [c for _, c in ex])
        return self

    def _proba(self, tache: str, E: np.ndarray, classe: str) -> np.ndarray:
        clf = self.tetes.get(tache)
        if clf is None or classe not in clf.classes_:
            return np.zeros(len(E))
        return clf.predict_proba(E)[:, list(clf.classes_).index(classe)]

    # ---------- extraction
    def extraire(self, doc: Doc) -> dict:
        res = {c: None for c in CHAMPS}
        if not doc.phrases:
            return res
        E = self.enc.encoder([texte_encodeur(s, p) for s, p, _ in doc.phrases])
        p_phrase = {k: self._proba("phrase", E, k) for k in ("frais_gestion", "nominal", "frequence")}

        for tache, champ in TACHES_NUM.items():
            type_phrase = "frais_gestion" if tache == "taux" else "nominal"
            cands = [(v, contexte_nombre(p, d, f, champ), i) for i, (_, p, _) in enumerate(doc.phrases)
                     for v, d, f in candidats_bruts(p, champ)]
            if not cands:
                continue
            Ec = self.enc.encoder([c[1] for c in cands])
            s = 0.5 * self._proba(tache, Ec, "oui") + 0.5 * p_phrase[type_phrase][[c[2] for c in cands]]
            if champ == "management_fee.rate_pct":
                s -= np.array([0 if taux_plausible(c[0]) else 0.3 for c in cands])
            j = int(np.argmax(s))
            v, _, i = cands[j]
            res[champ] = {"valeur": v, "phrase": doc.phrases[i][1], "page": doc.phrases[i][2],
                          "score": round(float(s[j]), 4)}

        # passage « frais de gestion » : la phrase la plus probable parmi celles qui contiennent un pourcentage
        avec_pct = [i for i, (_, p, _) in enumerate(doc.phrases) if candidats_bruts(p, "management_fee.rate_pct")]
        if avec_pct:
            i = max(avec_pct, key=lambda k: p_phrase["frais_gestion"][k])
            txt = passage_brut(doc, i)
            res["management_fee.day_count"] = {"valeur": normaliser_jours(txt), "phrase": txt,
                                               "page": doc.phrases[i][2], "score": None}
            if "assiette" in self.tetes:
                res["management_fee.basis"] = self._classer("assiette", txt, doc.phrases[i][2])
        if "frequence" in self.tetes:
            i = int(np.argmax(p_phrase["frequence"]))
            res["vl_schedule.frequency"] = self._classer("frequence", doc.phrases[i][1], doc.phrases[i][2])
        return res

    def _classer(self, tache, txt, page):
        clf = self.tetes[tache]
        pr = clf.predict_proba(self.enc.encoder([txt]))[0]
        k = int(np.argmax(pr))
        return {"valeur": valeur_cat(str(clf.classes_[k])), "phrase": txt, "page": page, "score": round(float(pr[k]), 4),
                "distribution": {str(c): round(float(x), 4) for c, x in zip(clf.classes_, pr)}}

    # ---------- sauvegarde (pour regles.py extraire)
    def sauver(self, dossier: Path):
        dossier = Path(dossier)
        dossier.mkdir(parents=True, exist_ok=True)
        self.enc.sauver(dossier / "encodeur")
        (dossier / "tetes.pkl").write_bytes(pickle.dumps({"nom": self.nom, "tetes": self.tetes}))

    @classmethod
    def charger(cls, dossier: Path):
        dossier = Path(dossier)
        meta = pickle.loads((dossier / "tetes.pkl").read_bytes())
        ext = cls(meta["nom"])
        ext.enc = Encodeur(meta["nom"], chemin=str(dossier / "encodeur"))
        ext.tetes = meta["tetes"]
        return ext
