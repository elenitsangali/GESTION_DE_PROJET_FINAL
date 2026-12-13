#!/usr/bin/env python3
"""
Étapes 2-3 du projet : recalculer la VL, la comparer à celle de la société de gestion, puis utiliser le
machine learning pour détecter et qualifier les erreurs. Les données ne contiennent que deux situations :
pas d'erreur (label 0) ou erreur (label 1) ; il n'y a pas de catégorie « fraude ».

Jeux de données (un cas = un fonds : registre, actif global, fiche VL publiée), tous issus de generate_dataset.py :
  ENTRAÎNEMENT       80 % des cas de dataset_genere/
  TEST INTERNE       les 20 % restants de dataset_genere/ (cas jamais vus à l'entraînement)
  TEST INDÉPENDANT   dataset_test/ : une autre génération (autre graine aléatoire), donc d'autres fonds,
                     d'autres dates et d'autres erreurs. Créé par :
                         python generate_dataset.py --n-sains 200 --n-anomalies 200 --seed 2027 --out dataset_test
  Limite : les deux tests viennent du même générateur ; ils ne mesurent pas la robustesse à des données d'un
  autre « style » (autres moteurs de calcul, fonds réels).

Pour chaque cas, la VL attendue (recalculée avec les vraies règles) est comparée à la VL publiée, et les écarts
sont résumés en indicateurs explicables (ampleur, persistance, signe, cohérence VL = actif net / parts, écart
rapporté aux frais de la période, chiffres inversés...).

Tâches de classification :
  detection  le cas contient-il une erreur ? (2 classes : erreur / pas d'erreur)
  type       type précis d'erreur (8 classes, sur les cas avec erreur)
  famille    famille d'erreur (frais, parts, vl) : regroupement des 8 types

Modèles comparés : classe majoritaire (référence naïve), règle « seuil » (détection), régression logistique,
k plus proches voisins, SVM, arbre de décision, forêt aléatoire, extra-trees, gradient boosting (scikit-learn),
HistGradientBoosting, CatBoost, XGBoost et LightGBM (si installés), réseau de neurones (MLP).

Métriques (voir aussi le README) :
  accuracy           = nb de cas bien classés / nb de cas
  balanced accuracy  = moyenne, sur les classes, de la part de cas bien classés dans chaque classe
  F1 macro           = moyenne sur les classes du F1 (moyenne harmonique précision / rappel)
  CV 5 plis          = accuracy moyenne ± écart-type sur 5 découpages du jeu d'entraînement

Usage :
    python ml_anomalies.py
    python ml_anomalies.py --bruit-regles 0.2      # simule des règles mal extraites (étape 1 imparfaite)
"""
from __future__ import annotations

import argparse
import random
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (ExtraTreesClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import generate_dataset as g

warnings.filterwarnings("ignore")
ICI = Path(__file__).resolve().parent
TOL_VL, TOL_AN = 0.01, 0.05          # tolérances d'audit : 1 centime de VL, 5 centimes d'actif net

# Familles d'erreurs (regroupement des 8 types de generate_dataset.py)
FAMILLE = {
    "taux_frais_errone": "frais", "assiette_frais_erronee": "frais", "convention_jours_erronee": "frais",
    "frais_doubles": "frais", "frais_specifiques_mal_affectes": "frais",
    "nombre_parts_errone": "parts", "souscription_omise": "parts",
    "inversion_chiffres": "vl",
}


# ======================================================================================
# Représentation commune d'un cas (quel que soit le générateur ou le moteur de calcul)
# ======================================================================================

@dataclass
class Cas:
    id: str
    source: str                     # interne | independant
    categories: list
    actif_global: list              # par date d'arrêté
    lignes: dict                    # (t, cat) -> (parts_att, an_att, vl_att, parts_pub, an_pub, vl_pub)
    souscriptions: list             # (t, cat, prix unitaire)
    label: int                      # 0 = pas d'erreur, 1 = erreur
    type: str = ""
    famille: str = ""
    regle_faussee: int = 0
    extra: dict = field(default_factory=dict)


# ---------- générateur principal (generate_dataset.py)

def regles_depuis_labels(L: dict) -> g.Fonds:
    spe = {} if not L["frais_specifiques"] else {
        x.split(":")[0]: float(x.split(":")[1]) for x in L["frais_specifiques"].split("|")}
    return g.Fonds(nom=L["nom_fonds"], forme=L["forme"], date_constitution=None, nominal=float(L["nominal"]),
                   categories=L["categories"].split("|"), minimums={}, frequence=L["frequence_vl"],
                   taux_gestion=float(L["taux_frais_gestion_pct"]), assiette=L["assiette_frais"],
                   convention=L["convention_jours"], taux_admin=float(L["taux_frais_admin_pct"]),
                   frais_specifiques=spe, delai_publication=0, libelle_prefixe=False,
                   rendement_annuel=0, volatilite=0)


def bruiter(f: g.Fonds, p: float, rng: random.Random) -> bool:
    """Simule une règle mal extraite à l'étape 1 (taux, assiette ou base de jours)."""
    if rng.random() >= p:
        return False
    quoi = rng.choice(["taux", "assiette", "convention"])
    if quoi == "taux":
        f.taux_gestion = round(f.taux_gestion * rng.choice([0.5, 0.8, 1.25, 2.0]), 2)
    elif quoi == "assiette":
        f.assiette = rng.choice([a for a in g.ASSIETTES if a != f.assiette])
    else:
        f.convention = rng.choice([c for c in g.CONVENTIONS if c != f.convention])
    return True


def charger(dossier: Path, source: str, bruit: float, graine: int) -> list[Cas]:
    rng = random.Random(graine)
    labels = pd.read_csv(dossier / "labels.csv", sep=";", dtype=str, keep_default_na=False)
    out = []
    for L in labels.to_dict("records"):
        f = regles_depuis_labels(L)
        faussee = bruiter(f, bruit, rng)
        d = dossier / "cas" / L["id_cas"]
        reg = pd.read_excel(d / "donnees_du_fonds.xlsx", sheet_name="Registre des souscriptions")
        ag = pd.read_excel(d / "donnees_du_fonds.xlsx", sheet_name="Actif global")
        fiche = pd.read_excel(d / "fiche_vl_publiee.xlsx", sheet_name="Valeurs liquidatives")
        dates = [x.date() for x in ag["Date d'arrêté"]]
        idx = {x: i for i, x in enumerate(dates)}
        registre = [g.Souscription(idx[r[0].date()], r[1], int(r[2]), float(r[3]), float(r[4]))
                    for r in reg.itertuples(index=False)]
        AG = [float(x) for x in ag["Actif global du Fonds"]]
        att = g.calculer_vl(f, dates, registre, AG)
        cats, lignes = f.categories, {}
        for i, r in enumerate(fiche.itertuples(index=False)):
            t, k = divmod(i, len(cats))
            c = cats[k]
            pa, aa, va = att[t][c]
            if pa == 0 and int(r[2]) == 0:
                continue
            lignes[(t, c)] = (pa, aa, va, int(r[2]), float(r[3]), float(r[4]))
        type_ = L["types_anomalies"].split("|")[0] or "aucune"
        out.append(Cas(L["id_cas"], source, cats, AG, lignes, [(s.t, s.categorie, s.prix) for s in registre],
                       int(L["label"]), type_, FAMILLE.get(type_, "aucune"), int(faussee)))
    return out


# ======================================================================================
# Indicateurs d'écart (features)
# ======================================================================================

def chiffres_permutes(a: float, b: float) -> bool:
    sa, sb = f"{a:.2f}", f"{b:.2f}"
    return sa != sb and sorted(sa) == sorted(sb)


def indicateurs(cas: Cas) -> dict:
    T = len(cas.actif_global)
    ex_vl, ex_an, d_parts, incoh, signes = [], [], [], [], []
    dates_ecart, isolees, coherents = [], 0, 0
    ratio_frais, dispersion, ecart_total = [], [], []
    permut = 0
    ecart_ligne = {}
    for t in range(1, T):
        rel_cat, tot_att, tot_pub = [], 0.0, 0.0
        for c in cas.categories:
            L = cas.lignes.get((t, c))
            if L is None:
                continue
            pa, aa, va, pp, ap, vp = L
            tot_att += aa
            tot_pub += ap
            ex_vl.append(max(0.0, abs(vp - va) - TOL_VL) / va if va else 0.0)
            ex_an.append(max(0.0, abs(ap - aa) - TOL_AN) / aa if aa else 0.0)
            d_parts.append(abs(pp - pa) / pa if pa else (1.0 if pp else 0.0))
            rel_cat.append((vp - va) / va if va else 0.0)
            inc = max(0.0, abs(vp - ap / pp) - TOL_VL) / vp if pp and vp else 0.0
            incoh.append(inc)
            ecart = abs(ap - aa) > TOL_AN or abs(vp - va) >= TOL_VL or abs(pp - pa) > 0.5
            ecart_ligne[(t, c)] = ecart
            if ecart:
                signes.append(np.sign(vp - va) if abs(vp - va) >= TOL_VL else np.sign(ap - aa))
                dates_ecart.append(t)
                coherents += inc == 0.0
            permut += chiffres_permutes(vp, va)
        if tot_att:
            ecart_total.append((tot_pub - tot_att) / tot_att)
            frais = cas.actif_global[t] - tot_att
            if abs(tot_pub - tot_att) > TOL_AN and abs(frais) > 1e-5 * tot_att:
                ratio_frais.append(np.clip((tot_pub - tot_att) / frais, -10, 10))
        if len(rel_cat) >= 2:
            dispersion.append(max(rel_cat) - min(rel_cat))
    for (t, c), e in ecart_ligne.items():        # écart isolé : ni la date d'avant ni celle d'après
        if e and not ecart_ligne.get((t - 1, c)) and not ecart_ligne.get((t + 1, c)):
            isolees += 1

    d_ecart = sorted(set(dates_ecart))
    n_ecart = len(signes)
    return {
        "max_ecart_vl_rel": max(ex_vl, default=0), "moy_ecart_vl_rel": float(np.mean(ex_vl)) if ex_vl else 0,
        "max_ecart_an_rel": max(ex_an, default=0), "max_ecart_parts_rel": max(d_parts, default=0),
        "part_lignes_ecart": n_ecart / max(1, len(ex_vl)), "nb_lignes_ecart": n_ecart,
        "nb_dates_ecart": len(d_ecart),
        "persistance": len(d_ecart) / (T - d_ecart[0]) if d_ecart else 0.0,
        "part_ecarts_isoles": isolees / max(1, n_ecart),
        "premiere_date_ecart_rel": d_ecart[0] / T if d_ecart else 1.0,
        "signe_moyen": float(np.mean(signes)) if signes else 0.0,
        "max_incoherence_vl": max(incoh, default=0),
        "part_ecarts_vl_coherente": coherents / max(1, n_ecart),
        "ecart_actif_net_max": max(ecart_total, default=0), "ecart_actif_net_min": min(ecart_total, default=0),
        "ratio_ecart_sur_frais": float(np.median(ratio_frais)) if ratio_frais else 0.0,
        "dispersion_categories": max(dispersion, default=0), "chiffres_permutes": permut,
        "nb_categories": len(cas.categories), "nb_dates": T,
    }


def regle_seuil(X: pd.DataFrame) -> np.ndarray:
    """Règle d'audit déterministe : erreur dès qu'une ligne dépasse la tolérance."""
    return ((X["nb_lignes_ecart"] > 0) | (X["max_incoherence_vl"] > 0)).astype(int).values


# ======================================================================================
# Modèles
# ======================================================================================

def modeles() -> dict:
    m = {
        "classe_majoritaire": DummyClassifier(strategy="most_frequent"),
        "regression_logistique": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000,
                                                                                    class_weight="balanced")),
        "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7, weights="distance")),
        "svm_rbf": make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", class_weight="balanced")),
        "arbre_decision": DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=0),
        "random_forest": RandomForestClassifier(n_estimators=400, class_weight="balanced", random_state=0,
                                                n_jobs=-1),
        "extra_trees": ExtraTreesClassifier(n_estimators=400, class_weight="balanced", random_state=0, n_jobs=-1),
        "gradient_boosting": GradientBoostingClassifier(random_state=0),
        "hist_gradient_boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                                 class_weight="balanced", random_state=0),
        "mlp": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=3000,
                                                             random_state=0)),
    }
    try:
        from catboost import CatBoostClassifier
        m["catboost"] = CatBoostClassifier(iterations=400, depth=6, learning_rate=0.08, verbose=0,
                                           random_seed=0, auto_class_weights="Balanced", thread_count=-1,
                                           allow_writing_files=False)
    except Exception:
        pass
    try:
        from xgboost import XGBClassifier
        m["xgboost"] = XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.08, subsample=0.9,
                                     random_state=0, n_jobs=-1)
    except Exception:
        pass
    try:
        from lightgbm import LGBMClassifier
        m["lightgbm"] = LGBMClassifier(n_estimators=400, learning_rate=0.05, class_weight="balanced",
                                       random_state=0, verbose=-1)
    except Exception:
        pass
    return m


def metriques(y, pred) -> dict:
    return {"accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
            "f1_macro": f1_score(y, pred, average="macro", zero_division=0)}


def evaluer_tache(nom, Xtr, ytr, tests: dict, avec_seuil=False):
    """CV 5 plis sur l'entraînement + évaluation sur chaque jeu de test. tests : {nom: (X, y)}."""
    enc = LabelEncoder().fit(ytr)          # classes 0..k-1 (exigé par XGBoost)
    ytr_e = enc.transform(ytr)
    n_min = pd.Series(ytr).value_counts().min()
    cv = StratifiedKFold(min(5, n_min), shuffle=True, random_state=0)
    lignes, preds = [], {}
    if avec_seuil:
        r = {"tache": nom, "modele": "regle_seuil", "cv_accuracy": np.nan, "cv_ecart_type": np.nan}
        for tn, (X, y) in tests.items():
            for k, v in metriques(y, regle_seuil(X).astype(str)).items():
                r[f"{tn}_{k}"] = v
        lignes.append(r)
    for mn, modele in modeles().items():
        cv_acc = cross_val_score(clone(modele), Xtr, ytr_e, cv=cv, scoring="accuracy")
        fit = clone(modele).fit(Xtr, ytr_e)
        r = {"tache": nom, "modele": mn, "cv_accuracy": cv_acc.mean(), "cv_ecart_type": cv_acc.std()}
        for tn, (X, y) in tests.items():
            p = enc.inverse_transform(np.asarray(fit.predict(X)).ravel().astype(int))
            preds[(mn, tn)] = p
            for k, v in metriques(y, p).items():
                r[f"{tn}_{k}"] = v
        lignes.append(r)
    df = pd.DataFrame(lignes)
    afficher(nom, df, list(tests))
    return df, preds


def afficher(nom, df, tests):
    print(f"\n=== Tâche « {nom} » ===")
    entete = f"{'modèle':24s} {'CV 5 plis (train)':>18s}"
    for tn in tests:
        entete += f" | {tn + ' acc':>14s} {'bal.acc':>7s} {'F1m':>5s}"
    print(entete)
    for r in df.itertuples():
        cv = "—" if np.isnan(r.cv_accuracy) else f"{r.cv_accuracy:.1%} ± {r.cv_ecart_type:.1%}"
        s = f"{r.modele:24s} {cv:>18s}"
        for tn in tests:
            s += (f" | {getattr(r, f'{tn}_accuracy'):14.1%} {getattr(r, f'{tn}_balanced_accuracy'):7.1%}"
                  f" {getattr(r, f'{tn}_f1_macro'):5.2f}")
        print(s)


def matrice(y, pred, titre):
    classes = sorted(set(y) | set(pred))
    m = pd.DataFrame(confusion_matrix(y, pred, labels=classes), index=[f"vrai {c}" for c in classes],
                     columns=[f"prédit {c}" for c in classes])
    print(f"\n{titre}\n{m.to_string()}")


# ======================================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=ICI / "dataset_genere")
    ap.add_argument("--test-independant", type=Path, default=ICI / "dataset_test")
    ap.add_argument("--bruit-regles", type=float, default=0.0)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--graine", type=int, default=42)
    a = ap.parse_args()

    print("Chargement et recalcul des VL...")
    tous = charger(a.dataset, "interne", a.bruit_regles, a.graine)
    if (a.test_independant / "labels.csv").exists():
        tous += charger(a.test_independant, "independant", a.bruit_regles, a.graine + 1)
    F = pd.DataFrame([indicateurs(c) for c in tous])
    meta = pd.DataFrame([{"id": c.id, "source": c.source, "label": c.label, "type": c.type,
                          "famille": c.famille, "regle_faussee": c.regle_faussee} for c in tous])
    suffixe = f"bruit{int(a.bruit_regles * 100)}"
    out = ICI / "resultats"
    out.mkdir(exist_ok=True)
    pd.concat([meta, F], axis=1).to_csv(out / f"features_anomalies_{suffixe}.csv", sep=";", index=False)

    # Séparation entraînement / test interne, stratifiée sur le type pour garder toutes les classes
    i_int = meta.index[meta.source == "interne"]
    i_tr, i_te = train_test_split(i_int, test_size=a.test_size, stratify=meta.loc[i_int, "type"],
                                  random_state=a.graine)
    i_ind = meta.index[meta.source == "independant"]
    print(f"Entraînement : {len(i_tr)} cas | test interne : {len(i_te)} | test indépendant : {len(i_ind)}"
          + ("" if len(i_ind) else "  (dataset_test/ absent : voir l'aide pour le créer)"))

    def jeu(idx, col):
        return F.loc[idx], meta.loc[idx, col].astype(str).values

    def tests_pour(col, filtre=lambda i: True):
        t = {"interne": jeu([i for i in i_te if filtre(i)], col)}
        ind = [i for i in i_ind if filtre(i)]
        if ind:
            t["independant"] = jeu(ind, col)
        return t

    resultats = []
    # (a) détection
    df, _ = evaluer_tache("detection", *jeu(i_tr, "label"), tests_pour("label"), avec_seuil=True)
    resultats.append(df)
    if a.bruit_regles:
        te = meta.loc[i_te]
        fp = te[(te.label == 0) & (regle_seuil(F.loc[i_te]) == 1)]
        print(f"  Règle seuil, test interne : {len(fp)} cas sains signalés à tort, dont "
              f"{int(fp.regle_faussee.sum())} à cause d'une règle mal extraite.")

    # (b) type, (c) famille : sur les seuls cas avec erreur
    anormal = lambda i: meta.label[i] == 1
    ano_tr = [i for i in i_tr if anormal(i)]
    for tache in ("type", "famille"):
        df, preds = evaluer_tache(tache, *jeu(ano_tr, tache), tests_pour(tache, anormal))
        resultats.append(df)
        if tache == "type":
            cle = "independant" if len(i_ind) else "interne"
            best = df.sort_values(f"{cle}_f1_macro").iloc[-1].modele
            idx = [i for i in (i_ind if len(i_ind) else i_te) if anormal(i)]
            matrice(meta.loc[idx, "type"].values, preds[(best, cle)],
                    f"Matrice de confusion, type ({best}, test {cle}) — lignes : vrai type, colonnes : prédiction")

    f = out / f"comparaison_modeles_{suffixe}.csv"
    pd.concat(resultats).round(4).to_csv(f, sep=";", index=False)
    print(f"\nTableau complet : {f}")


if __name__ == "__main__":
    main()
