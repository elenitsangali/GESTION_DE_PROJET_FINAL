# Projet VL : version 4 (extraction sémantique et fine-tuning)

La v3 extrayait les règles de calcul de la VL avec des regex (mots-clés) et des modèles TF-IDF. Ces deux
approches reposent sur les **mots** du prospectus. Elles se dégradent donc dès qu'un prospectus formule la même
règle autrement. La v4 garde tout le reste (générateur, détection d'erreurs, registre) et remplace l'extraction
par deux méthodes fondées sur le **sens** des phrases.

| Méthode | Principe | Entraînement |
|---|---|---|
| `zeroshot` | encodeur de phrases multilingue + requêtes et prototypes écrits en français | aucun |
| `memoire` | `zeroshot` + plus proches voisins parmi les passages des fonds déjà validés | aucun (on ajoute des exemples) |
| `setfit` | fine-tuning contrastif de l'encodeur (SetFit) + têtes logistiques | quelques minutes sur CPU |
| `ensemble` | `setfit` pour les nombres ; assiette et fréquence : moyenne des probabilités `setfit` et `memoire` | idem |
| `regex`, `tfidf` | méthodes de la v3, gardées comme références | – |

`evaluer.py` compare aussi les méthodes des **autres versions du projet**, sur les mêmes prospectus et avec la
même notation :

| Méthode | Origine | Principe |
|---|---|---|
| `regex`, `tfidf` (= logreg), `v3_svm`, `v3_naive_bayes`, `v3_random_forest`, `v3_knn`, `v3_hybride` | `code_v3/ml_regles.py` | mots-clés ; TF-IDF + classifieur ; hybride = regex si elle trouve, sinon logreg |
| `hf_regex`, `hf_llm` | `hugging_face/vl_audit.py` | regex de vl_audit ; même prompt et même schéma JSON avec un LLM local |
| `cvl_llm` | `controle-vl-main` | agent `lecteur-prospectus` automatisé : citation mot pour mot, statut TROUVE / AMBIGU / ABSENT, vocabulaire fermé, vérification déterministe des citations |

Les méthodes LLM tournent en local avec `qwen2.5:3b` (Ollama) : rien ne sort de la machine. Les originaux
utilisaient des modèles plus gros (Qwen3.5-9B pour hugging_face, Claude Sonnet pour controle-vl-main) : leurs
scores ici sont donc une borne basse. La fiche de controle-vl-main ne contient pas de nominal : ce champ n'est pas
compté pour `cvl_llm`. Code des méthodes reprises : `methodes_externes.py`.

## Méthode retenue : LLM local encadré (`extraction_llm.py`, méthode `llm_retenu`)

C'est la méthode présentée. Elle part de la meilleure méthode du comparatif (l'extraction LLM de
`hugging_face/vl_audit.py`) et corrige ses erreurs observées :

```
prospectus.pdf ─► texte (PyMuPDF, OCR si scan)
              ─► 1. LLM local (qwen2.5:3b, Ollama) : taux, nominal, assiette, base de jours, fréquence
                    + citation mot pour mot pour chaque règle (sortie JSON contrainte)
              ─► 2. Assiette en deux temps : passage des frais ─► le LLM recopie la phrase de l'assiette
                    ─► l'encodeur de phrases la classe parmi les 6 assiettes (comparaison de sens)
              ─► 3. Garde-fous déterministes : aucun nombre sans preuve écrite dans le texte ;
                    base de jours acceptée seulement si elle est écrite ; sinon « non précisée »
              ─► règles + citations ─► validation humaine ─► moteur de calcul
```

| Jeu | Rôle | Règles justes | Prospectus entièrement justes | LLM d'origine (hf_llm) |
|---|---|---|---|---|
| 40 prospectus variés (graine 11) | réglages | 91,0 % | 62,5 % | 75,5 % / 17,5 % |
| **100 prospectus variés (graine 7)** | **test final, jamais vu pendant les réglages** | **89,2 %** | **64,0 %** | 65,4 % / 10,0 % |
| 12 prospectus réels | contrôle | 93,3 % | 66,7 % | 88,3 % / 50,0 % |

Détail sur le test : taux 92 %, nominal 96 %, assiette 79 %, base de jours 97 %, fréquence 82 %. Point faible
restant : l'assiette (79 % sur le test, 67 % sur les réels). Temps : ~30 s par prospectus sur un Mac M1 8 Go.

```bash
ollama pull qwen2.5:3b
python evaluer.py --protocoles E3 --methodes llm_retenu --avec-llm                      # test final
python evaluer.py --protocoles E3 --methodes llm_retenu --dossier-varie dataset_varie_dev   # réglages
```

## Ouvrir et installer

```bash
code ~/Downloads/code_v4            # ouvre le dossier dans une nouvelle fenêtre VS Code
cd ~/Downloads/code_v4
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # déjà fait : le .venv est prêt
```

VS Code prend automatiquement `.venv` comme interpréteur (voir `.vscode/settings.json`). Au premier lancement,
l'encodeur `intfloat/multilingual-e5-small` (~470 Mo) est téléchargé depuis Hugging Face puis gardé en cache.
Les calculs se font sur CPU. La puce Apple (`VL_DEVICE=mps`) fait planter torch 2.15 sur macOS 14.

## Commandes

```bash
# 1. Comparer les méthodes d'extraction (E1 : synthétique -> 12 réels ; E2 : validation croisée sur les réels)
python evaluer.py                                    # ~15-20 min (5 fine-tunings SetFit)
python evaluer.py --protocoles E1 --methodes zeroshot memoire regex tfidf   # rapide (~1 min), sans fine-tuning
python evaluer.py --protocoles E2 --plis 12          # leave-one-out complet (~40 min)
python evaluer.py --protocoles E3                    # prospectus VARIÉS jamais vus (~15 min, voir plus bas)
python evaluer.py --protocoles E3 --avec-llm         # + méthodes LLM (ollama pull qwen2.5:3b ; ~1 h 30 la 1re fois)

# 2. Utilisation sur un nouveau fonds
python regles.py entrainer                           # fine-tune SetFit sur tout le corpus connu (~5 min)
python regles.py extraire dataset/cas_0001/prospectus.pdf
python regles.py valider <slug> --corriger management_fee.day_count=360

# 3. Données et détection d'erreurs (uniquement « erreur » / « pas d'erreur », pas de catégorie fraude)
python generate_dataset.py --n-sains 500 --n-anomalies 500 --seed 42 --out dataset_genere
python generate_dataset.py --n-sains 200 --n-anomalies 200 --seed 2027 --out dataset_test
python ml_anomalies.py --dataset dataset_genere --test-independant dataset_test

# 4. Prospectus volontairement différents, pour tester l'extraction (protocole E3)
python generate_prospectus_varies.py --n 100 --seed 7 --out dataset_varie
```

Résultats : `resultats/benchmark_<protocoles>.csv` (précision par méthode × règle, prospectus entièrement justes,
temps) et `resultats/predictions_<protocoles>.csv` (détail de chaque prédiction avec la phrase source). Un fichier
par combinaison de protocoles (ex. `benchmark_E3.csv`) : lancer E3 n'écrase plus les résultats E1/E2. Les
réponses des LLM sont gardées dans `cache/llm/`, donc un second lancement est immédiat.

## Fichiers

| Fichier | Rôle |
|---|---|
| `socle.py` | lecture des PDF (texte + OCR Apple Vision), corpus annotés, supervision distante, références `regex`/`tfidf`, registre |
| `encodeur.py` | encodeur de phrases (sentence-transformers) et fine-tuning contrastif SetFit (réimplémenté, ~40 lignes) |
| `extraction_semantique.py` | méthodes `zeroshot` et `memoire` : requêtes, prototypes, plus proches voisins |
| `extraction_setfit.py` | méthode `setfit` : 5 tâches, un seul encodeur ajusté, têtes logistiques |
| `evaluer.py` | protocoles E0/E1/E2/E3, comparatif de toutes les méthodes (v3, hugging_face, controle-vl-main, v4), prospectus entièrement justes, temps, détail par difficulté |
| `methodes_externes.py` | méthodes reprises de hugging_face et de controle-vl-main, LLM local via Ollama (avec cache) |
| `regles.py` | production : entrainer / extraire (double contrôle setfit vs memoire) / valider |
| `generate_dataset.py`, `ml_anomalies.py` | données synthétiques et détection d'erreurs (8 types d'erreur, plus de fraude) |
| `generate_prospectus_varies.py` | 100 prospectus de test aux mises en page, formulations et distracteurs nouveaux (E3) |

## Comment ça marche

### 1. Encodeur de phrases

Un modèle de langue multilingue (`multilingual-e5-small`, 118 M paramètres, pré-entraîné sur des centaines de
millions de paires de phrases) transforme chaque phrase en un vecteur de 384 nombres. Deux phrases de même sens
ont des vecteurs proches (cosinus élevé), même sans mot commun. Par exemple, *« calculés sur l'actif net moyen »*
et *« assiette : moyenne des actifs nets de la période »* sont proches, alors qu'une regex `\bmoyen` ne reconnaît
pas la seconde.

### 2. Extraction sémantique zéro-shot (« retrouver puis lire »)

1. **Retrouver** : chaque phrase est préfixée par son titre de section, puis comparée à des *requêtes* en langage
   naturel (« la société de gestion perçoit une commission de gestion annuelle… »). La phrase la plus proche est
   retenue. Une contrainte de structure s'ajoute : la phrase des frais doit contenir un pourcentage.
2. **Lire** :
   - *nombres* (taux, nominal) : chaque nombre candidat est masqué (« X % ») et son contexte est comparé à la
     requête. Un taux hors de [0,05 % ; 5 %] est pénalisé.
   - *catégories* (assiette, fréquence) : le passage est découpé en propositions, et chaque proposition est
     comparée à des *prototypes* de classe (deux descriptions courtes par modalité). La classe la plus proche
     l'emporte.
   - *base de jours* : lexique fermé (365 / 360 / 30/360) lu dans le passage retrouvé. Ce sont des valeurs, pas
     des formulations, donc le lexique ne limite pas la généralisation.

Avantage : la méthode fonctionne **dès le premier fonds**, sans aucune donnée annotée. Une nouvelle modalité
(ex. `current_nav_x_units`, absente du générateur) se traite en ajoutant une description, sans réentraîner.

### 3. Variante `memoire`

Les passages des fonds déjà annotés ou validés deviennent des prototypes supplémentaires (plus proches voisins).
Le score d'une classe combine la similarité aux descriptions et la similarité moyenne aux 3 passages connus les plus
proches. Chaque fonds validé améliore l'extraction suivante **sans réentraîner** : c'est l'accumulation des règles
demandée par le sujet.

### 4. Fine-tuning SetFit

SetFit (Tunstall et al., 2022) adapte l'encodeur à notre vocabulaire en deux étapes :

1. **Fine-tuning contrastif** : on forme des paires de textes d'une même tâche, avec la cible 1 si les deux textes
   sont de même classe (deux passages « actif net moyen ») et 0 sinon. Tous les poids de l'encodeur sont ajustés
   pour que le cosinus se rapproche de la cible (perte *CosineSimilarityLoss*).
2. **Têtes** : une régression logistique par tâche sur les vecteurs de l'encodeur ajusté.

Cinq tâches partagent le même encodeur ajusté : type de phrase, assiette, fréquence, « ce pourcentage est-il le
taux ? », « ce montant est-il le nominal ? ».

Pourquoi SetFit plutôt qu'un fine-tuning complet de CamemBERT :

- **peu d'exemples** : 32 par classe suffisent, et les paires multiplient les exemples (n textes donnent n² paires) ;
- **pas de GPU** : quelques minutes sur CPU ;
- **point de départ** : il part d'un modèle déjà sémantique, donc il ne peut pas faire beaucoup moins bien que
  zéro-shot sur les formulations nouvelles ;
- **pas de sur-apprentissage des gabarits** : les exemples des prospectus réels/validés sont toujours gardés, et les
  synthétiques sont plafonnés par classe.

## Résultats

Mesuré sur les 12 prospectus réels. La précision est la part des prospectus où la valeur extraite est exactement
la bonne. E1 : entraînement sur 300 prospectus synthétiques seulement. E2 : validation croisée en 4 plis
(entraînement sur les synthétiques et 9 réels, test sur les 3 autres).

| Méthode | E1 moyenne | E2 moyenne | Assiette E1 / E2 | Fréquence E1 / E2 | Entraînement |
|---|---|---|---|---|---|
| regex (v3, biaisée) | 98,3 % | 98,3 % | 100 / 100 % | 100 / 100 % | – |
| tfidf (v3) | 90,0 % | 91,7 % | 58 / 67 % | 100 / 100 % | 3 s |
| zeroshot | 88,3 % | 88,3 % | 83 / 83 % | 67 / 67 % | aucun |
| memoire | 93,3 % | 93,3 % | 75 / 75 % | 92 / 92 % | aucun |
| setfit | 91,7 % | **95,0 %** | 58 / 75 % | 100 / 100 % | ~10-13 min (CPU) |
| ensemble | 91,7 % | **95,0 %** | 58 / 75 % | 100 / 100 % | idem |

Le taux de frais, le nominal et la base de jours sont à 100 % pour `memoire`, `setfit` et `ensemble` dans les
deux protocoles. Toutes les erreurs restantes portent sur l'assiette et la fréquence.

Lecture :

- **Sans aucune donnée réelle (E1),** `zeroshot` atteint 88 % sans aucun entraînement, et `memoire` atteint 93 %.
  C'est mieux que le TF-IDF entraîné (90 %). Sur l'assiette, la méthode sémantique est bien meilleure
  (75-83 % contre 58 %) : TF-IDF et SetFit entraînés sur le synthétique apprennent les gabarits du générateur.
- **Quand on ajoute des réels (E2),** SetFit progresse le plus (92 → 95 %) : le fine-tuning profite des
  vrais exemples, ce qui illustre l'accumulation.
- **Erreurs restantes :**
  - `current_nav_x_units` n'existe que dans un seul fonds (cas_0008) ;
  - « valeur liquidative d'origine × nombre de parts » est confondu avec « dernière VL × parts » ;
  - zéro-shot confond semestriel et trimestriel/mensuel.
- **La regex reste en tête sur ces 12 documents,** mais elle a été écrite en les lisant. Sur un prospectus
  d'une autre société de gestion, on s'attend à ce que les méthodes sémantiques se dégradent moins.

## Test sur des prospectus vraiment différents (E3)

`generate_prospectus_varies.py` écrit 100 prospectus auxquels rien dans l'entraînement ne ressemble : 5 mises en page
(règlement en articles, fiche signalétique en tableau, questions-réponses, glossaire auquel les frais renvoient,
listes à puces), 16 % sur deux colonnes, 24 % scannés (OCR), modalités rares (VL quotidienne, bimensuelle,
annuelle ; assiette « VL du jour × parts »), nombres écrits autrement (« 1.5% », « 150 points de base »,
« EUR 1 000 », « mille euros ») et distracteurs (frais de fonctionnement, droits d'entrée, TFAM, carried interest,
souscription minimale, rapport semestriel, ancien taux). Entraînement : 300 synthétiques + 12 réels.

| Méthode | Taux | Nominal | Assiette | Base jours | Fréquence | Moyenne | Prospectus entiers |
|---|---|---|---|---|---|---|---|
| regex | 47 % | 0 % | 14 % | 74 % | 37 % | 34 % | 0 % |
| tfidf | 64 % | 61 % | 49 % | 78 % | 37 % | 58 % | 4 % |
| zeroshot | 32 % | 62 % | 50 % | 64 % | 43 % | 50 % | 13 % |
| memoire | 27 % | 61 % | 41 % | 55 % | 47 % | 46 % | 7 % |
| setfit | 58 % | 62 % | 41 % | 81 % | 30 % | 54 % | 4 % |
| ensemble | 58 % | 62 % | 41 % | 81 % | 44 % | 57 % | 10 % |

Lecture :

- **Toutes les méthodes s'effondrent** (de 88-98 % sur les 12 réels à 34-58 %). Les scores E1/E2 mesuraient
  surtout la capacité à lire des documents proches de ceux déjà vus.
- **La regex tombe à 34 % et 0 prospectus entier** : elle était écrite pour les 12 réels. Les méthodes apprises
  ou sémantiques se dégradent moins, comme attendu.
- **Cause principale : le mauvais passage est retenu.** Les « frais de fonctionnement de 0,23 % » sont pris pour
  les frais de gestion, la « souscription minimale de 500 000 euros » pour le nominal. L'assiette et la base de
  jours sont ensuite lues dans ce mauvais passage. Le générateur d'entraînement ne contient presque aucun
  distracteur : le modèle n'a jamais appris à les rejeter.
- **Points faibles :** fiche en tableau (22-27 % pour les méthodes sémantiques), taux en points de base (non
  reconnus comme pourcentages), nominal en lettres ou « EUR 1 000 ». **Points forts :** règlement en articles
  (zeroshot 80 %), questions-réponses (setfit/ensemble ~80 %).
- Détail par difficulté : `resultats/benchmark_varies.csv`.

### Comparatif de toutes les versions du projet sur ces 100 prospectus

| Méthode | Origine | Taux | Nominal | Assiette | Base jours | Fréquence | Moyenne | Prospectus entiers | Temps |
|---|---|---|---|---|---|---|---|---|---|
| hf_llm (qwen2.5:3b) | hugging_face | **80 %** | **78 %** | 36 % | 58 % | **75 %** | **65 %** | 10 % | 34 min |
| v3_hybride | code_v3 | 65 % | 61 % | 45 % | **88 %** | 57 % | 63 % | 8 % | < 1 s |
| tfidf (logreg) | code_v3 | 64 % | 61 % | 49 % | 78 % | 37 % | 58 % | 4 % | 5 s |
| ensemble | code_v4 | 58 % | 62 % | 41 % | 81 % | 44 % | 57 % | 10 % | 10 min |
| v3_svm | code_v3 | 64 % | 65 % | 37 % | 75 % | 40 % | 56 % | 3 % | 6 s |
| setfit | code_v4 | 58 % | 62 % | 41 % | 81 % | 30 % | 54 % | 4 % | 10 min |
| v3_knn | code_v3 | 65 % | 72 % | 28 % | 47 % | 43 % | 51 % | 3 % | 11 s |
| zeroshot | code_v4 | 32 % | 62 % | **50 %** | 64 % | 43 % | 50 % | **13 %** | 13 s |
| v3_random_forest | code_v3 | 62 % | 57 % | 27 % | 60 % | 43 % | 50 % | 3 % | 23 s |
| v3_naive_bayes | code_v3 | 56 % | 62 % | 40 % | 50 % | 31 % | 48 % | 1 % | 5 s |
| memoire | code_v4 | 27 % | 61 % | 41 % | 55 % | 47 % | 46 % | 7 % | 9 s |
| cvl_llm (qwen2.5:3b) | controle-vl-main | **85 %** | – | 4 % | 34 % | 46 % | 42 % | 2 % | 33 min |
| regex | code_v3 | 47 % | 0 % | 14 % | 74 % | 37 % | 34 % | 0 % | < 1 s |
| hf_regex | hugging_face | 0 % | 0 % | 15 % | 46 % | 30 % | 18 % | 0 % | < 1 s |

- **Le LLM lit le mieux les nombres** (taux 80-85 %, nominal 78 %), y compris en tableau, en puces, en points de
  base ou en lettres : il comprend la phrase au lieu de chercher un motif.
- **Mais personne ne dépasse 65 % de règles justes ni 13 % de prospectus entièrement justes.** L'assiette reste
  le point dur pour toutes les méthodes (≤ 50 %).
- **`cvl_llm` refuse plus qu'il ne se trompe** : 95 % des assiettes et 99 % des bases de jours sont rendues
  « AMBIGU, valeur null ». C'est la prudence voulue par la méthode (ne jamais deviner), poussée à l'extrême par un
  petit modèle de 3 milliards de paramètres. Avec le modèle prévu (Claude Sonnet), le résultat serait différent.
- **Les deux regex s'effondrent** (18-34 %) : elles étaient écrites pour des prospectus connus.
- **L'hybride v3** (regex quand elle est sûre, sinon ML) est la meilleure méthode sans LLM, pour un coût nul.

Pistes directes : ajouter des distracteurs et d'autres mises en page dans les données d'entraînement (sans
réutiliser `dataset_varie/`, qui doit rester un test), reconnaître « points de base » et « EUR X », traiter les
lignes de tableau comme des paires « rubrique : valeur ».

## Limites et suites

- **Seulement 12 prospectus réels.** Avec 3 documents par pli en E2, un document vaut 8 à 33 points sur une règle.
  Les écarts de quelques points entre méthodes ne sont pas significatifs.
- **Biais de développement.** Les requêtes et prototypes ont été écrits par quelqu'un qui avait lu les 12
  prospectus. Le biais est plus faible que pour la regex (aucun motif exact n'est recopié), mais il n'est pas nul.
  Le vrai test reste un prospectus nouveau, idéalement d'une autre société de gestion.
- **Encodeur « small ».** Il distingue mal des modalités proches (semestriel / trimestriel, « dernière VL » /
  « VL du jour »). Un encodeur plus grand (`intfloat/multilingual-e5-base`, `BAAI/bge-m3`) s'essaie avec
  `--encodeur` et demande plus de temps.
- **Tableaux et annexes.** Les règles écrites dans des tableaux ou réparties sur plusieurs sections échappent au
  découpage en phrases.
- **Pistes :**
  - *cross-encoder* (CamemBERT qui lit la requête et la phrase ensemble) pour reclasser les 5 meilleurs passages ;
  - extraction par un grand modèle de langage (LLM) avec un schéma JSON. Elle est très robuste aux formats variés,
    mais pour un cabinet d'audit, envoyer les prospectus à un service externe pose une question de
    confidentialité. Il faudrait un modèle local ou un accord de traitement des données ;
  - apprentissage actif : faire valider en priorité les fonds où `setfit` et `memoire` divergent (`!!`).
