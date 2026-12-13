#!/usr/bin/env python3
"""
Encodeur de phrases (modèle de langue multilingue) et fine-tuning contrastif à la SetFit.

Un encodeur transforme une phrase en un vecteur (embedding) de 384 nombres : deux phrases de même sens ont
des vecteurs proches (cosinus élevé), même si elles n'ont aucun mot en commun. C'est ce qui permet de
reconnaître une formulation jamais vue, là où une regex ou un TF-IDF ne voient que des mots.

Modèle par défaut : intfloat/multilingual-e5-small (118 M paramètres, ~470 Mo, multilingue dont le français).
Il est téléchargé une seule fois depuis Hugging Face puis gardé en cache (~/.cache/huggingface).
Autre choix possible : --encodeur sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2

Fine-tuning SetFit (Tunstall et al., 2022, « Efficient Few-Shot Learning Without Prompts ») :
    1. on forme des paires de textes : (même classe -> cible 1) ou (classes différentes -> cible 0) ;
    2. on ajuste TOUT l'encodeur pour que cos(u, v) se rapproche de la cible (perte « CosineSimilarityLoss ») ;
    3. on entraîne ensuite une simple régression logistique (la « tête ») sur les embeddings du modèle ajusté.
SetFit marche avec quelques dizaines d'exemples par classe : adapté à un projet où l'on n'a que 12 prospectus
réels annotés. Il est beaucoup plus léger qu'un fine-tuning complet de CamemBERT (pas de prompt, pas de GPU requis).
L'algorithme est réimplémenté ici en ~40 lignes de PyTorch pour rester lisible et indépendant des versions de la
bibliothèque « setfit ».
"""
from __future__ import annotations

import os
import random

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")     # opérations non supportées par la puce -> CPU
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np

MODELE_DEFAUT = "intfloat/multilingual-e5-small"


def appareil() -> str:
    """cpu par défaut ; cuda si une carte NVIDIA est présente. La puce Apple (« mps ») s'active avec
    VL_DEVICE=mps : elle est plus rapide mais plante avec les torch récents sur macOS < 15, d'où ce choix prudent."""
    import torch
    if os.environ.get("VL_DEVICE"):
        return os.environ["VL_DEVICE"]
    return "cuda" if torch.cuda.is_available() else "cpu"


class Encodeur:
    """Encode des textes en vecteurs normalisés (norme 1 : produit scalaire = cosinus), avec cache mémoire."""

    def __init__(self, nom: str = MODELE_DEFAUT, chemin: str | None = None, longueur_max: int = 160):
        from sentence_transformers import SentenceTransformer
        self.nom = nom
        self.st = SentenceTransformer(chemin or nom, device=appareil())
        self.st.max_seq_length = longueur_max
        # les modèles e5 attendent un préfixe ; « query: » pour les comparaisons symétriques
        self.prefixe = "query: " if "e5" in nom.lower() else ""
        self.cache: dict[str, np.ndarray] = {}

    @property
    def dim(self) -> int:
        return self.st.get_sentence_embedding_dimension()

    def encoder(self, textes: list[str]) -> np.ndarray:
        manquants = [t for t in dict.fromkeys(textes) if t not in self.cache]
        if manquants:
            E = self.st.encode([self.prefixe + t for t in manquants], batch_size=32, normalize_embeddings=True,
                               convert_to_numpy=True, show_progress_bar=False)
            self.cache.update(zip(manquants, E))
        if not textes:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self.cache[t] for t in textes])

    def sauver(self, dossier):
        self.st.save(str(dossier))


# ======================================================================================
# Fine-tuning contrastif (étape 1 de SetFit)
# ======================================================================================

def paires_setfit(exemples: dict[str, list[tuple[str, str]]], n_par_texte: int, rng: random.Random):
    """exemples[tâche] = [(texte, classe)]. Pour chaque texte : n paires positives et n négatives, DANS sa tâche
    (une phrase « assiette » n'est jamais comparée à une phrase « fréquence »)."""
    paires = []
    for tache, ex in exemples.items():
        par_classe: dict[str, list[str]] = {}
        for t, c in ex:
            par_classe.setdefault(c, []).append(t)
        classes = list(par_classe)
        if len(classes) < 2:
            continue
        for t, c in ex:
            autres = [k for k in classes if k != c]
            for _ in range(n_par_texte):
                if len(par_classe[c]) > 1:
                    paires.append((t, rng.choice(par_classe[c]), 1.0))
                paires.append((t, rng.choice(par_classe[rng.choice(autres)]), 0.0))
    rng.shuffle(paires)
    return paires


def fine_tuner(enc: Encodeur, exemples: dict[str, list[tuple[str, str]]], epoques: int = 1,
               n_par_texte: int = 4, taille_lot: int = 16, lr: float = 2e-5, graine: int = 0,
               verbeux: bool = True) -> Encodeur:
    """Ajuste l'encodeur (en place) par CosineSimilarityLoss sur des paires positives / négatives."""
    import torch
    import torch.nn.functional as F
    rng = random.Random(graine)
    torch.manual_seed(graine)
    paires = paires_setfit(exemples, n_par_texte, rng)
    st, dev = enc.st, enc.st.device
    st.train()
    opt = torch.optim.AdamW(st.parameters(), lr=lr, weight_decay=0.01)
    n_etapes = epoques * ((len(paires) + taille_lot - 1) // taille_lot)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda k: min(1.0, (k + 1) / max(1, n_etapes // 10)) * max(0.0, 1 - k / max(1, n_etapes)))

    def plonger(textes):
        prep = getattr(st, "preprocess", None) or st.tokenize     # « tokenize » avant sentence-transformers 6
        f = prep([enc.prefixe + t for t in textes])
        f = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in f.items()}
        return st(f)["sentence_embedding"]

    etape = 0
    for ep in range(epoques):
        rng.shuffle(paires)
        pertes = []
        for i in range(0, len(paires), taille_lot):
            lot = paires[i:i + taille_lot]
            a = plonger([p[0] for p in lot])
            b = plonger([p[1] for p in lot])
            cible = torch.tensor([p[2] for p in lot], device=dev, dtype=a.dtype)
            perte = F.mse_loss(F.cosine_similarity(a, b), cible)
            opt.zero_grad()
            perte.backward()
            torch.nn.utils.clip_grad_norm_(st.parameters(), 1.0)
            opt.step()
            sched.step()
            pertes.append(perte.item())
            etape += 1
            if verbeux and (etape % 50 == 0 or etape == n_etapes):
                print(f"    fine-tuning : étape {etape}/{n_etapes}  perte {np.mean(pertes[-50:]):.4f}", flush=True)
    st.eval()
    enc.cache.clear()      # les anciens vecteurs ne sont plus valables
    return enc
