#!/usr/bin/env python3
"""
Outil de production : extraire les règles d'un NOUVEAU prospectus, les stocker dans le registre, les valider.

    python regles.py entrainer                       # fine-tune SetFit sur tous les fonds annotés/validés (~5 min)
    python regles.py extraire chemin/prospectus.pdf  # extrait, compare deux méthodes, enregistre « a_valider »
    python regles.py valider <slug> [--corriger management_fee.day_count=360]

Double contrôle à l'extraction : deux méthodes de nature différente donnent chacune leur valeur
    setfit   (modèle ajusté, sauvegardé dans modeles/setfit par « entrainer ») ;
    memoire  (sémantique zéro-shot + plus proches voisins des fonds connus, sans entraînement).
    OK = elles concordent ; !! = elles divergent (à trancher en priorité) ; ?? = une seule a trouvé une valeur.
La valeur retenue est celle de la méthode « ensemble » (fusion des probabilités setfit et memoire).

Accumulation : « valider » passe le fonds en statut valide ; il devient alors
    - une donnée d'entraînement pour le prochain « entrainer » (SetFit) ;
    - un exemple de la mémoire, utilisé immédiatement par la méthode « memoire » (sans réentraîner).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from socle import (CHAMPS, MODELES_DIR, Doc, charger_reels, charger_synth_local, charger_valides, cmd_valider,
                   egal, enregistrer, extraire_regex, lire_cache)

DOSSIER_SETFIT = MODELES_DIR / "setfit"


def corpus(exclure: Path | None = None, max_synth: int = 300):
    docs = charger_valides() + charger_reels() + charger_synth_local()[:max_synth]   # connus d'abord
    return [d for d in docs if d.pdf.exists() and (exclure is None or d.pdf.resolve() != exclure.resolve())]


def cmd_entrainer(max_synth: int):
    from extraction_setfit import ExtracteurSetFit
    docs = corpus(max_synth=max_synth)
    print(f"Fine-tuning SetFit sur {len(docs)} prospectus (réels, validés, synthétiques)...")
    ext = ExtracteurSetFit().entrainer(docs)
    ext.sauver(DOSSIER_SETFIT)
    print(f"Modèle sauvegardé : {DOSSIER_SETFIT}")


def cmd_extraire(pdf: Path):
    from encodeur import Encodeur
    from evaluer import fusionner
    from extraction_semantique import ExtracteurSemantique
    from extraction_setfit import ExtracteurSetFit
    pdf = Path(pdf)
    if not (DOSSIER_SETFIT / "tetes.pkl").exists():
        print("Pas de modèle SetFit : lancez d'abord  python regles.py entrainer")
        return
    doc = Doc("nouveau", "nouveau", pdf, "", {})
    fonds = lire_cache(pdf)["fonds"]
    sf = ExtracteurSetFit.charger(DOSSIER_SETFIT).extraire(doc)
    mem = ExtracteurSemantique(Encodeur(), memoire=corpus(exclure=pdf)).extraire(doc)
    rx = extraire_regex(doc)
    ens = fusionner(sf, mem)
    regles = {}
    print(f"\nFonds : {fonds}")
    print(f"     {'règle':26s} {'retenue':22s} {'setfit':22s} {'memoire':22s} {'regex (info)':14s} page")
    for champ in CHAMPS:
        a, b = sf.get(champ), mem.get(champ)
        va, vb = (a or {}).get("valeur"), (b or {}).get("valeur")
        retenu = ens.get(champ)
        if va is None or vb is None:
            marque, statut = "?? ", "a_valider (une seule méthode a une valeur)"
        elif egal(va, vb):
            marque, statut = "OK ", "a_valider (setfit et memoire concordent)"
        else:
            marque, statut = "!! ", "a_revoir (setfit et memoire divergent)"
        if champ == "management_fee.day_count" and va is None and vb is None:
            marque, statut = "OK ", "a_valider (aucune base de jours écrite)"
        v = (retenu or {}).get("valeur")
        regles[champ] = {"valeur": v, "valeur_setfit": va, "valeur_memoire": vb,
                         "valeur_regex": (rx.get(champ) or {}).get("valeur"), "statut": statut,
                         "phrase": (retenu or {}).get("phrase"), "page": (retenu or {}).get("page"),
                         "score": (retenu or {}).get("score")}
        print(f"  {marque}{champ:26s} {v!s:22s} {va!s:22s} {vb!s:22s} {regles[champ]['valeur_regex']!s:14s} "
              f"p.{regles[champ]['page']}")
    print("  (OK = concordance, !! = divergence à trancher, ?? = une seule méthode a trouvé une valeur)")
    f = enregistrer(fonds, pdf, regles, "ensemble (setfit + memoire)")
    print(f"\nRègles enregistrées (statut « a_valider ») : {f}")
    print(f"Après relecture : python regles.py valider {f.stem} [--corriger champ=valeur ...]")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("entrainer", help="fine-tune SetFit sur tous les fonds connus et le sauvegarde")
    e.add_argument("--max-synth", type=int, default=300)
    x = sub.add_parser("extraire", help="extrait les règles d'un prospectus et les enregistre")
    x.add_argument("pdf", type=Path)
    v = sub.add_parser("valider", help="valide les règles d'un fonds après relecture")
    v.add_argument("slug")
    v.add_argument("--corriger", nargs="*", help="champ=valeur, ex. management_fee.day_count=360")
    a = ap.parse_args()
    if a.cmd == "entrainer":
        cmd_entrainer(a.max_synth)
    elif a.cmd == "extraire":
        cmd_extraire(a.pdf)
    else:
        cmd_valider(a.slug, a.corriger)


if __name__ == "__main__":
    main()
