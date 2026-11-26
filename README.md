<div align="center">

# LibZork 2.0

**Un petit modèle de langage (0,5 B) qui apprend à jouer à des jeux d'aventure textuels.**

![LibZork 2.0 et le modèle de base sur le même jeu de test](assets/demo.gif)

*Le même jeu de test, jamais vu à l'entraînement. Le modèle de base tourne en rond entre deux pièces ;
LibZork 2.0 trouve la clé et ouvre le coffre en 6 coups, plus court que l'expert qu'il imite (10 coups).*

</div>

---

Qwen2.5-0.5B-Instruct, fine-tuné en LoRA, joue à des jeux [TextWorld](https://github.com/microsoft/TextWorld)
qu'il n'a jamais vus. Il ne reçoit que le texte du jeu (objectif, description de la pièce, inventaire, réponses du jeu)
et répond une commande à chaque tour, en texte libre. Pas de carte, pas de liste de commandes possibles, un seul point
à la toute fin. Projet EPITA ING3, cours d'apprentissage par renforcement.

| | Qwen2.5-0.5B de base | **LibZork 2.0** |
|---|---|---|
| Parties gagnées (99 jeux de test, grands mondes, objectif bref) | 0 % | **83 %** |
| Commandes invalides | 39 % | **21 %** (5 % avec DAgger ciblé) |
| Coups par victoire (expert : 10,3) | — | **11,5** |
| Petits mondes du niveau 1, jamais vus à l'entraînement | 0 % | **91 %** |

Le tout en n'entraînant que **0,9 % des poids** (adaptateur LoRA de 17 Mo, fourni dans `models/LibZork2.0/`).

## Essayer en 30 secondes

```bash
uv sync
uv run streamlit run src/project/viewer_app.py    # rejoue les parties de test, sans GPU ni jeu à générer
```

Le viewer met côte à côte, pour chaque jeu de test, l'expert, l'agent aléatoire, le modèle de base, BC et DAgger :
commandes invalides en rouge, commandes du plan de l'expert en vert, réponse du jeu au clic. On peut filtrer les jeux
(gagnés par BC mais pas par le modèle de base, boucles…) et rejouer une partie tour par tour.

Pour voir le modèle jouer en direct, coup par coup, ou taper ses propres commandes (il faut les jeux de `data/`,
voir [Reproduire](#reproduire), et idéalement un GPU) :

```bash
uv run streamlit run src/project/demo_app.py
```

## Comment ça marche

```
TextWorld ──▶ Expert ──▶ ~5 000 parties ──▶ Fine-tuning LoRA ──▶ Évaluation
(génère les   (suit le    (historique,       (Qwen2.5-0.5B,       (jeux jamais vus :
 jeux)         plan de     commande)          perte sur les        victoires, coups,
               la quête)                      seules commandes)    invalides)
```

1. **Behavior cloning.** TextWorld fournit le plan de chaque quête ; l'expert le suit et gagne toujours. Le modèle
   apprend à prédire la commande de l'expert à partir de tout l'historique de la partie. Le texte du jeu est masqué
   dans la perte : seules les commandes comptent.
2. **LoRA.** Les poids du modèle sont gelés ; seules deux petites matrices de rang 8 par couche linéaire sont
   entraînées.
3. **Au-delà de l'imitation.** L'expert ne se trompe jamais, donc le modèle n'a jamais vu comment se rattraper d'une
   erreur. On le fait apprendre sur ses propres parties : RL (GRPO avec reward shaping) et DAgger.

## Les expériences

Chaque expérience répond à une question. Les chiffres sont des taux de victoire sur les jeux de test de
large-linear-brief (99 jeux jamais vus, 35 coups au plus), sauf mention contraire.

| # | Question | Résultat |
|---|---|---|
| 1 | Objectif détaillé ou bref : le modèle sait-il explorer ? | Entraîné sur l'objectif détaillé, il n'explore pas (20 % sur le bref). **Il apprend la tâche de ses données.** |
| 2 | Plus d'epochs ou plus de données ? | Plafond à 6 epochs (66 %) ; 5 fois plus de parties : **83 %** |
| 3 | Niveau 2 : faut-il ré-entraîner pour les sous-quêtes ? | Oui pour l'objectif bref : 16 % → **51 %** |
| 4 | Des noms jamais vus ? | −12 à −23 points : le modèle s'appuie en partie sur les noms qu'il connaît |
| 5 | Montrer des erreurs (expert bruité) ? | ❌ 39 % → 32 % : il imite aussi les erreurs |
| 6 | RL (GRPO) avec la victoire seule, puis avec un bonus de progression | Victoire seule : rien. Bonus de progression : **+9 points** |
| 7 | DAgger naïf | ❌ 83 % → 68 % : l'expert « corrige » aussi les raccourcis du modèle |
| 8 | DAgger ciblé : ne corriger que les coups qui n'avancent pas, et rejouer BC | ✅ Autant de victoires (écart non significatif), **4 fois moins de commandes invalides** |

![Victoires sur les jeux de test](figures/01-main-result.png)

Les slides de la soutenance, avec toutes les explications et les notes de l'orateur :
[`presentation/LibZork2.0.pptx`](presentation/LibZork2.0.pptx) ([PDF](presentation/LibZork2.0.pdf)).
L'analyse complète est dans [`notebooks/results.ipynb`](notebooks/results.ipynb), les figures dans
[`notebooks/figures.ipynb`](notebooks/figures.ipynb).

## Résultats du modèle final (LibZork2.0)

Taux de complétion sur des jeux jamais vus, limités à 35 coups (25 pour small) :

| Jeux | Aléatoire | Modèle de base | LibZork2.0 (bc-all-6ep) |
|---|---|---|---|
| large-linear-brief (test, 99 jeux) | 2 % | 0 % | 82,8 % |
| large-linear-brief (val + test, 148 jeux) | | | 85,1 % |
| large-linear-detailed | 2 % | | 100 % |
| sous-quêtes, objectif bref | 0 % | | 51,4 % |
| sous-quêtes, objectif détaillé | 0 % | | 100 % |
| large-linear-brief, noms inédits | | | 59,6 % |
| small-linear-brief | 24,2 % | 0 % | 90,9 % |

## Le dépôt

| Chemin | Contenu |
|---|---|
| `src/project/` | Le code (voir ci-dessous) |
| `models/LibZork2.0/` | L'adaptateur LoRA du modèle final (run `bc-all-6ep`) et ses réglages (`run_config.json`). Le modèle de base est téléchargé depuis Hugging Face au premier chargement |
| `metrics/` | Les métriques de toutes les évaluations, avec leurs réglages : `<origine>/<dataset>/<run>_<split>.metrics.json`. `main/` : premiers runs (BC 1 epoch, RL et DAgger qui en partent) ; `pilots/` : runs pilotes ; `night/` : runs suivants (seeds, sous-quêtes, données, modèle final, DAgger) et baselines |
| `viewer/` | Les parties jouées sur les jeux de test et de validation, pour `viewer_app.py` |
| `notebooks/` | `results.ipynb` (analyse complète), `figures.ipynb` (figures de `figures/`), `datasets.ipynb` (les jeux), `example.ipynb` (faire jouer un modèle) |
| `experiments/README.md` | La commande de chaque dataset et de chaque modèle, avec la question que chaque expérience teste |
| `presentation/` | Les slides et leur plan |

| Fichier de `src/project/` | Rôle |
|---|---|
| `core.py` | Boucle de jeu, format des prompts (identique en collecte, entraînement et évaluation), correctifs de TextWorld |
| `generate_games.py` | Génère les jeux train / val / test d'un dataset, avec des graines disjointes et un résumé dans `data/<dataset>/summary.json`. Avec `--timeout`, une graine trop lente est abandonnée et remplacée (nécessaire avec les sous-quêtes combinées) |
| `process_games.py` | Fait jouer l'expert (le plan de la quête fourni par TextWorld : gagnant, mais pas toujours le plus court) et sauve les trajectoires. Les jeux impossibles à gagner sont écartés |
| `train.py` | Behavior cloning : LoRA, entropie croisée sur les seules actions, prompt masqué |
| `evaluate.py` | Joue les jeux d'un split et calcule le taux de complétion, le nombre moyen de coups et le taux d'actions invalides |
| `policies.py` | Politiques : aléatoire, expert, expert bruité, LLM (génération par lots) |
| `rl.py` | GRPO avec reward shaping (pénalités par coup et par action invalide, bonus de progression) |
| `dagger.py` | DAgger : le modèle joue, l'expert étiquette les états atteints |
| `viewer.py` | Exporte les parties de l'expert et des runs évalués dans `viewer/<dataset>_<split>.json.gz` |
| `viewer_app.py` | Application Streamlit qui rejoue les parties côte à côte |
| `demo_app.py` | Application Streamlit qui fait jouer un modèle en direct |

## Reproduire

```bash
uv sync
```

Tous les scripts se lancent depuis la racine du projet. Ils lisent les jeux dans `data/`, écrivent les modèles dans
`checkpoints/<run>/` et les résultats dans `results/<dataset>/`. Aucun script n'écrase une sortie existante : il
s'arrête, sauf avec `--overwrite`.

Les jeux (`data/`) ne sont pas versionnés : il faut d'abord les générer (étape 1). Leurs graines sont fixées, donc on
retrouve les mêmes jeux. Seule exception : avec `--timeout`, les graines abandonnées dépendent de la vitesse de la
machine (celles de nos runs sont dans `failed_seeds`, dans le `summary.json` de chaque dataset), donc quelques jeux à
sous-quêtes peuvent différer.

**1. Données.** Les graines et paramètres de chaque dataset sont dans `data/<dataset>/summary.json`.

```bash
# niveau 1 : petits mondes (5 pièces, quêtes de 1 à 10 actions)
python src/project/generate_games.py custom --name small-linear-brief --goal brief --world-size 5 --nb-objects 10 \
    --quest-min-length 1 --quest-max-length 10 --first-seed 483334 --test-first-seed 900000
# niveau 2 : grands mondes (8 pièces, 20 objets, quêtes de 10 à 15 actions)
python src/project/generate_games.py custom --name large-linear-brief --goal brief --world-size 8 --nb-objects 20 \
    --quest-min-length 10 --quest-max-length 15 --first-seed 437337 --test-first-seed 910000
# test seulement, avec des noms inédits (vocabulaire absent de l'entraînement)
python src/project/generate_games.py custom --name large-linear-brief-novel --goal brief --world-size 8 --nb-objects 20 \
    --quest-min-length 10 --quest-max-length 15 --vocabulary novel --train 0 --val 0 --test 100 \
    --first-seed 910000 --test-first-seed 910000
# niveau 2 : sous-quêtes combinées. TextWorld ne termine jamais certaines graines : --timeout les abandonne
# (les autres datasets sont dans experiments/README.md)
python src/project/generate_games.py custom --name large-subquests-brief --goal brief --quest-breadth 2 --world-size 8 \
    --nb-objects 20 --quest-min-length 10 --quest-max-length 15 --timeout 45 --workers 6 \
    --first-seed 700000 --test-first-seed 930000 --train 300 --val 55 --test 115

python src/project/process_games.py large-linear-brief     # trajectoires de l'expert
```

Les versions `detailed` utilisent `--goal detailed`, avec les graines de leur `summary.json`.

**2. Modèle final, LibZork2.0 (run bc-all-6ep)** : behavior cloning, 6 epochs, sur 10 datasets (environ 5 000 jeux,
linéaires et à sous-quêtes, objectif bref et détaillé).

```bash
python src/project/train.py large-linear-detailed large-linear-brief large-subquests-detailed large-subquests-brief large-linear-detailed-extra1 large-linear-brief-extra1 \
    large-linear-detailed-extra2 large-linear-brief-extra2 large-subquests-detailed-extra1 large-subquests-brief-extra1 \
    --run-name bc-all-6ep --examples game --epochs 6 --eval-steps 320
```

Les réglages par défaut sont LoRA r=8 et alpha=32 sur toutes les couches linéaires, avec lr 2e-4 et un lot effectif
de 8. Avec `--examples game`, chaque partie forme une séquence, où seules les actions de l'expert comptent dans la
perte.

**3. Évaluation**

```bash
python src/project/evaluate.py large-linear-brief finetuned --adapter models/LibZork2.0 \
    --run-name bc-all-6ep --split test --max-steps 35
python src/project/evaluate.py large-linear-brief random --max-steps 35     # baseline
python src/project/viewer.py     # exporte les parties évaluées dans viewer/ pour viewer_app.py
```

**4. Techniques avancées**

```bash
# RL (GRPO) avec bonus de progression (bc-large-1ep+rl-progress-large-brief-70it), depuis bc-large-1ep
python src/project/rl.py large-linear-brief --run-name bc-large-1ep+rl-progress-large-brief-70it --adapter checkpoints/bc-large-1ep/final \
    --iterations 70 --progress-weight 0.5 --val-games 49
# DAgger ciblé depuis bc-all-6ep, sur des jeux qu'il n'a jamais vus (bc-all-6ep+dagger-progress-2it) : seuls les coups qui
# n'avancent pas sont corrigés, et les données de BC sont rejouées. Commande complète : experiments/README.md
python src/project/dagger.py large-subquests-brief-dagger large-linear-brief-dagger --run-name bc-all-6ep+dagger-progress-2it \
    --adapter models/LibZork2.0 --iterations 6 --games 64 --rollout-batch 64 --replay 64 --eval-every 2 \
    --progress-agrees --val-datasets large-linear-brief large-subquests-brief --replay-datasets <datasets de bc-all-6ep>
```

## Références

- Côté et al., *TextWorld: A Learning Environment for Text-based Games*, 2018
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, 2021
- Ross et al., *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning* (DAgger), 2011
- Shao et al., *DeepSeekMath* (GRPO), 2024
- Qwen Team, *Qwen2.5 Technical Report*, 2024
