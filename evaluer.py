#!/usr/bin/env python3
"""
Compare les méthodes d'extraction des règles sur les mêmes documents et la même vérité terrain.

Méthodes (toutes les versions du projet, sur le même banc d'essai) :
  code_v3 (ml_regles.py)
    regex             mots-clés et motifs écrits à la main (biaisée : écrite en voyant les 12 prospectus réels)
    tfidf             TF-IDF (mots + caractères) + régression logistique (« logreg » de la v3)
    v3_svm, v3_naive_bayes, v3_random_forest, v3_knn
                      même chaîne TF-IDF, autre classifieur
    v3_hybride        regex quand elle trouve une valeur, sinon logreg
  hugging_face (vl_audit.py) — voir methodes_externes.py
    hf_regex          extraction regex de vl_audit.py
    hf_llm            prompt et schéma JSON de vl_audit.py, LLM local qwen2.5:3b (Ollama)      [--avec-llm]
  controle-vl-main — voir methodes_externes.py
    cvl_llm           agent lecteur-prospectus (citations, statuts, vocabulaire fermé), qwen2.5:3b [--avec-llm]
                      la fiche n'a pas de nominal : ce champ n'est pas compté pour cette méthode
  code_v4
    llm_retenu        MÉTHODE RETENUE (extraction_llm.py) : hf_llm amélioré (vocabulaire complet, consignes contre
                      les pièges, texte complet, garde-fous déterministes)                          [--avec-llm]
    zeroshot          encodeur multilingue + requêtes et prototypes en langage naturel, AUCUN entraînement
    memoire           zeroshot + plus proches voisins parmi les passages des fonds d'entraînement
    setfit            encodeur ajusté par fine-tuning contrastif (SetFit) + têtes logistiques
    ensemble          setfit pour les nombres ; pour l'assiette et la fréquence, moyenne des probabilités de
                      setfit et de memoire

Protocoles :
    E0  synthétique -> synthétique (80/20 sur --max-synth docs)  : contrôle, trop optimiste
    E1  synthétique -> 12 réels                                 : généralisation à des formats jamais vus
    E2  validation croisée sur les réels (--plis plis), entraînement = synthétiques + autres réels
        (--plis 12 = leave-one-out, comme en v3, mais 12 fine-tunings : compter ~30-40 min sur CPU)
    E3  synthétiques + 12 réels -> prospectus VARIÉS (dataset_varie/, generate_prospectus_varies.py) :
        mises en page, formulations, formats de nombres et distracteurs jamais vus. Résultats détaillés
        par difficulté (style, scan, deux colonnes, modalité rare...).

Précision d'une règle = part des prospectus testés pour lesquels la valeur extraite est exactement la bonne
(taux et nominal : égalité numérique ; catégories : même modalité ; base de jours absente = None attendu).
Prospectus entier = part des prospectus dont les 5 règles sont TOUTES justes (une seule erreur suffit à fausser
le recalcul de la VL).

Usage :
    python evaluer.py                                   # E1 + E2 (4 plis), toutes les méthodes
    python evaluer.py --protocoles E1 --methodes zeroshot memoire regex
    python evaluer.py --protocoles E2 --plis 12         # leave-one-out complet
    python evaluer.py --protocoles E3                   # test sur les prospectus variés
    python evaluer.py --protocoles E3 --avec-llm        # + méthodes LLM (~1 h 30 la 1re fois, puis cache)
"""
from __future__ import annotations

import argparse
import csv
import random
import time

import numpy as np

from extraction_llm import extraire_llm
from methodes_externes import EXTRACTEURS_EXTERNES, NON_COUVERT
from socle import (CHAMPS, RESULTATS, ExtracteurTFIDF, charger_reels, charger_synth_local, charger_varies,
                   correct, extraire_regex)

V3_ML = {"tfidf": "logreg", "v3_svm": "svm", "v3_naive_bayes": "naive_bayes",
         "v3_random_forest": "random_forest", "v3_knn": "knn", "v3_hybride": "logreg"}
METHODES_LLM = ["hf_llm", "cvl_llm", "llm_retenu"]
METHODES = (["regex", *V3_ML, "hf_regex", *METHODES_LLM, "zeroshot", "memoire", "setfit", "ensemble"])
EXTRACTEURS = {**EXTRACTEURS_EXTERNES, "llm_retenu": extraire_llm}
ORIGINE = {**{m: "code_v3" for m in ["regex", *V3_ML]}, "hf_regex": "hugging_face", "hf_llm": "hugging_face",
           "cvl_llm": "controle-vl-main", "llm_retenu": "code_v4 (retenue)", **{m: "code_v4" for m in ["zeroshot", "memoire", "setfit", "ensemble"]}}


def fusionner(sf: dict, mem: dict) -> dict:
    """Ensemble : nombres et base de jours de setfit ; pour l'assiette et la fréquence, moyenne des probabilités
    de setfit et de memoire (deux méthodes d'erreurs différentes : l'une apprise, l'autre par similarité)."""
    p = dict(sf)
    for champ in ("management_fee.basis", "vl_schedule.frequency"):
        a, b = sf.get(champ), mem.get(champ)
        if not a or not b:
            p[champ] = a or b
            continue
        da, db = a.get("distribution", {}), b.get("distribution", {})
        fusion = {c: 0.5 * da.get(c, 0) + 0.5 * db.get(c, 0) for c in set(da) | set(db)}
        c = max(fusion, key=fusion.get)
        source = a if a["valeur"] == c else b
        p[champ] = {**source, "valeur": c, "score": round(fusion[c], 4), "distribution": fusion}
    return p


def plan_protocoles(protocoles, reels, synth, plis, varies=()):
    plans = []
    if "E0" in protocoles:
        k = int(len(synth) * 0.8)
        plans.append(("E0", synth[:k], synth[k:]))
    if "E1" in protocoles:
        plans.append(("E1", synth, reels))
    if "E2" in protocoles:
        idx = list(range(len(reels)))
        random.Random(0).shuffle(idx)
        for p in range(plis):
            test = [reels[i] for i in idx[p::plis]]
            autres = [d for d in reels if d not in test]
            plans.append(("E2", autres + synth, test))       # réels d'abord : prioritaires en mémoire
    if "E3" in protocoles and varies:
        plans.append(("E3", reels + synth, list(varies)))
    return plans


def precision_par_doc(lignes) -> dict[str, bool]:
    """doc -> True si toutes ses règles sont justes."""
    out = {}
    for l in lignes:
        out[l["doc"]] = out.get(l["doc"], True) and bool(l["correct"])
    return out


def detail_difficultes(lignes, docs, methodes):
    """E3 : précision moyenne et prospectus entièrement justes, par difficulté."""
    infos = {d.id: d.infos for d in docs}
    diffs = sorted({x for d in docs for x in d.infos.get("difficultes", [])})
    print("\n=== E3 : précision moyenne des règles / prospectus entièrement justes, par difficulté ===")
    print("(cellule : précision moyenne des règles / part des prospectus entièrement justes)")
    print(f"{'difficulté':28s} {'n':>4s} " + " ".join(f"{m[:13]:>13s}" for m in methodes))
    out = []
    for diff in ["(tous)"] + diffs:
        ids = {i for i, inf in infos.items() if diff == "(tous)" or diff in inf.get("difficultes", [])}
        cellules = []
        for m in methodes:
            ls = [l for l in lignes if l["protocole"] == "E3" and l["methode"] == m and l["doc"] in ids]
            if not ls:
                cellules.append(f"{'–':>13s}")
                continue
            acc = sum(l["correct"] for l in ls) / len(ls)
            entier = precision_par_doc(ls)
            ent = sum(entier.values()) / len(entier)
            cellules.append(f"{acc:5.0%}/{ent:4.0%}  ")
            out.append({"difficulte": diff, "methode": m, "n_docs": len(ids), "precision_regles": round(acc, 3),
                        "prospectus_entiers": round(ent, 3)})
        print(f"{diff:28s} {len(ids):4d} " + " ".join(cellules))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocoles", nargs="+", default=["E1", "E2"], choices=["E0", "E1", "E2", "E3"])
    ap.add_argument("--methodes", nargs="+", default=None, choices=METHODES,
                    help="défaut : toutes, sauf les méthodes LLM (ajoutées par --avec-llm)")
    ap.add_argument("--avec-llm", action="store_true", help="ajoute les méthodes LLM (Ollama, qwen2.5:3b)")
    ap.add_argument("--dossier-varie", default="dataset_varie",
                    help="E3 : dataset_varie (TEST final) ou dataset_varie_dev (réglages)")
    ap.add_argument("--max-synth", type=int, default=300, help="nb max de prospectus synthétiques")
    ap.add_argument("--plis", type=int, default=4, help="nombre de plis pour E2 (12 = leave-one-out)")
    ap.add_argument("--encodeur", default=None, help="modèle Hugging Face (défaut : multilingual-e5-small)")
    ap.add_argument("--par-classe", type=int, default=32, help="SetFit : exemples par classe pour le fine-tuning")
    ap.add_argument("--epoques", type=int, default=1, help="SetFit : époques de fine-tuning")
    a = ap.parse_args()
    if a.methodes is None:
        a.methodes = [m for m in METHODES if a.avec_llm or m not in METHODES_LLM]

    from encodeur import MODELE_DEFAUT, Encodeur
    from extraction_semantique import ExtracteurSemantique
    from extraction_setfit import ExtracteurSetFit
    nom_enc = a.encodeur or MODELE_DEFAUT

    reels = [d for d in charger_reels() if d.pdf.exists()]
    synth = charger_synth_local()
    random.Random(0).shuffle(synth)
    synth = synth[:a.max_synth]
    from socle import ICI
    varies = charger_varies(ICI / a.dossier_varie) if "E3" in a.protocoles else []
    if "E3" in a.protocoles and not varies:
        print("E3 demandé mais dataset_varie/ absent : python generate_prospectus_varies.py")
    print(f"Corpus : {len(reels)} prospectus réels annotés, {len(synth)} synthétiques, {len(varies)} variés ; "
          f"encodeur : {nom_enc}")
    print("Lecture des PDF (OCR des scans au premier passage, puis cache)...", flush=True)
    for d in reels + synth + varies:
        _ = d.phrases

    enc_base = Encodeur(nom_enc) if {"zeroshot", "memoire", "ensemble"} & set(a.methodes) else None
    zeroshot = ExtracteurSemantique(enc_base) if enc_base else None
    lignes, regex_cache, durees = [], {}, {}
    for proto, train, test in plan_protocoles(a.protocoles, reels, synth, a.plis, varies):
        print(f"\n--- {proto} : {len(train)} docs d'entraînement, {len(test)} docs de test", flush=True)
        preds = {m: {} for m in a.methodes}
        memoire = setfit = None
        for m in a.methodes:
            t0 = time.time()
            if m == "regex":
                for d in test:
                    regex_cache.setdefault(d.id, extraire_regex(d))
                    preds[m][d.id] = regex_cache[d.id]
            elif m in V3_ML:
                cle = f"_v3_{V3_ML[m]}"
                if cle not in preds:
                    ext = ExtracteurTFIDF(V3_ML[m]).entrainer(train)
                    preds[cle] = {d.id: ext.extraire(d) for d in test}
                preds[m] = dict(preds[cle])              # copie : l'hybride ne doit pas modifier logreg
                if m == "v3_hybride":
                    for d in test:
                        regex_cache.setdefault(d.id, extraire_regex(d))
                        rx, ml = regex_cache[d.id], preds[cle][d.id]
                        preds[m][d.id] = {c: (rx[c] if rx[c] and rx[c]["valeur"] is not None else ml[c])
                                          for c in CHAMPS}
            elif m in EXTRACTEURS:
                for k, d in enumerate(test, 1):
                    preds[m][d.id] = EXTRACTEURS[m](d)
                    if m in METHODES_LLM and k % 10 == 0:
                        print(f"    {m} : {k}/{len(test)} ({time.time() - t0:.0f} s)", flush=True)
            elif m == "zeroshot":
                preds[m] = {d.id: zeroshot.extraire(d) for d in test}
            elif m in ("memoire", "ensemble") and memoire is None:
                memoire = ExtracteurSemantique(enc_base, memoire=train)
            if m == "memoire":
                preds[m] = {d.id: memoire.extraire(d) for d in test}
            if m in ("setfit", "ensemble") and setfit is None:
                setfit = ExtracteurSetFit(nom_enc, par_classe=a.par_classe, epoques=a.epoques).entrainer(train)
                preds.setdefault("_setfit", {d.id: setfit.extraire(d) for d in test})
            if m == "setfit":
                preds[m] = preds["_setfit"]
            if m == "ensemble":
                for d in test:
                    sf, mem = preds["_setfit"][d.id], memoire.extraire(d)
                    preds[m][d.id] = fusionner(sf, mem)
            durees[(proto, m)] = durees.get((proto, m), 0) + time.time() - t0
            print(f"  {m:17s} {time.time() - t0:6.1f} s", flush=True)
        for m in a.methodes:
            for d in test:
                for champ in CHAMPS:
                    if champ not in d.attendu or champ in NON_COUVERT.get(m, ()):
                        continue
                    p = preds[m][d.id].get(champ)
                    lignes.append({"protocole": proto, "methode": m, "origine": ORIGINE[m], "doc": d.id,
                                   "champ": champ,
                                   "attendu": d.attendu[champ], "predit": p["valeur"] if p else None,
                                   "correct": int(correct(champ, p, d.attendu[champ])),
                                   "phrase_source": ((p or {}).get("phrase") or "")[:400]})

    RESULTATS.mkdir(exist_ok=True)
    suffixe = "_".join(a.protocoles) + ("" if a.dossier_varie == "dataset_varie" else f"_{a.dossier_varie}")
    with open(RESULTATS / f"predictions_{suffixe}.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(lignes[0]), delimiter=";")
        w.writeheader()
        w.writerows(lignes)
    synthese = []
    for proto in a.protocoles:
        print(f"\n=== {proto} : précision par règle (part des valeurs exactes) ===")
        print(f"{'méthode':17s} {'origine':17s} " + " ".join(f"{c.split('.')[-1]:>10s}" for c in CHAMPS)
              + "   moyenne  prospectus entiers   temps")
        for m in a.methodes:
            ls = [l for l in lignes if l["protocole"] == proto and l["methode"] == m]
            accs = []
            for c in CHAMPS:
                lc = [l["correct"] for l in ls if l["champ"] == c]
                accs.append(sum(lc) / len(lc) if lc else float("nan"))
            moy = float(np.nanmean(accs))
            entier = precision_par_doc(ls)
            ent = sum(entier.values()) / max(1, len(entier))
            t = durees.get((proto, m), 0)
            print(f"{m:17s} {ORIGINE[m]:17s} " + " ".join("         –" if np.isnan(x) else f"{x:10.0%}" for x in accs)
                  + f"   {moy:6.1%}  {ent:17.1%}  {t:6.0f} s")
            synthese.append({"protocole": proto, "methode": m, "origine": ORIGINE[m],
                             **{c: round(x, 3) for c, x in zip(CHAMPS, accs)},
                             "moyenne": round(moy, 3), "prospectus_entiers": round(ent, 3),
                             "n_docs": len({l["doc"] for l in ls}), "secondes": round(t, 1)})
    with open(RESULTATS / f"benchmark_{suffixe}.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(synthese[0]), delimiter=";")
        w.writeheader()
        w.writerows(synthese)
    if "E3" in a.protocoles and varies:
        par_diff = detail_difficultes(lignes, varies, a.methodes)
        with open(RESULTATS / f"benchmark_varies_{suffixe}.csv", "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(par_diff[0]), delimiter=";")
            w.writeheader()
            w.writerows(par_diff)
        print(f"Par difficulté : {RESULTATS / f"benchmark_varies_{suffixe}.csv"}")
    print(f"\nDétail : {RESULTATS / f'predictions_{suffixe}.csv'}   Synthèse : {RESULTATS / f'benchmark_{suffixe}.csv'}")


if __name__ == "__main__":
    main()
