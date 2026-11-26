# Fine-tuner un petit modèle de langage pour jouer à TextWorld

Projet EPITA ING3, cours de RL. On fine-tune Qwen2.5-0.5B-Instruct avec LoRA pour jouer à des jeux textuels générés par TextWorld. Le modèle ne voit que le texte du jeu, avec l'objectif et l'inventaire, et répond par une commande à chaque tour.

## Installation

```bash
uv sync
```

Tous les scripts se lancent depuis la racine du projet. Ils lisent les jeux dans `data/`, écrivent les modèles dans `checkpoints/<run>/` et les résultats dans `results/<dataset>/`. Aucun script n'écrase une sortie existante : il s'arrête, sauf avec `--overwrite`.

## Code (`src/project/`)

| Fichier | Rôle |
|---|---|
| `core.py` | Boucle de jeu, format des prompts (fixé, identique en collecte, entraînement et évaluation), correctifs de TextWorld |
| `generate_games.py` | Génère les jeux train / val / test d'un dataset, avec des graines disjointes et un résumé dans `data/<dataset>/summary.json`. Avec `--timeout`, une graine trop lente est abandonnée et remplacée (nécessaire avec les sous-quêtes combinées) |
| `process_games.py` | Fait jouer l'expert (le plan de la quête fourni par TextWorld : gagnant, mais pas toujours le plus court) et sauve les trajectoires. Les jeux impossibles à gagner sont écartés |
| `train.py` | Behavior cloning : LoRA, cross-entropy sur les seules actions, prompt masqué |
| `evaluate.py` | Joue les jeux d'un split et calcule le taux de complétion, le nombre moyen de coups et le taux d'actions invalides |
| `policies.py` | Politiques : aléatoire, expert, expert bruité, LLM (génération par lots) |
| `rl.py` | GRPO avec reward shaping (pénalités par coup et par action invalide, bonus de progression) |
| `dagger.py` | DAgger : le modèle joue, l'expert étiquette les états atteints |
| `viewer.py` | Exporte les parties de l'expert et des runs évalués dans `viewer/<dataset>_<split>.json.gz` |
| `viewer_app.py` | Application Streamlit qui rejoue les parties côte à côte |

`experiments/README.md` donne la commande de chaque dataset et de chaque modèle, avec la question que chaque expérience teste.

## Fournis dans le dépôt

- `models/LibZork2.0/` contient l'adaptateur LoRA du modèle final, **LibZork2.0** (run `bc-all-6ep` dans les expériences, 17 Mo) et ses réglages d'entraînement (`run_config.json`). Le modèle de base, Qwen2.5-0.5B-Instruct, est téléchargé depuis Hugging Face au premier chargement.
- `metrics/` contient les métriques de toutes les évaluations, avec les réglages qui les ont produites. Le chemin d'un fichier est `<origine>/<dataset>/<run>_<split>.metrics.json` :
  - `main/` : les premiers runs (BC sur 1 epoch, RL et DAgger qui en partent) ;
  - `pilots/` : les runs pilotes (3 et 6 epochs, explorateur scripté, résumé d'état) ;
  - `night/` : les runs suivants (seeds, sous-quêtes, données, modèle final, DAgger) et les baselines.
- `notebooks/figures.ipynb` produit les figures de la présentation dans `figures/`, à partir de `metrics/` et `viewer/` (une section par question, avec la réponse calculée).
- `viewer/` contient les parties jouées sur les jeux de test et de validation. Pour les rejouer : `uv run streamlit run src/project/viewer_app.py` (aucun GPU ni jeu à générer). Pour chaque jeu, l'expert, l'agent aléatoire, le modèle de base, BC et DAgger sont côte à côte, avec les commandes invalides en rouge et celles du plan de l'expert en vert. Un clic sur une commande affiche la réponse du jeu. On peut filtrer les jeux (gagnés par BC mais pas par le modèle de base, boucles…) et rejouer une partie tour par tour.
- `src/project/demo_app.py` fait jouer un modèle en direct, coup par coup, sur un jeu de test (on peut aussi taper ses propres commandes) : `uv run streamlit run src/project/demo_app.py`, depuis la racine du projet. Il faut les jeux de `data/` et, pour aller vite, un GPU.

Les jeux (`data/`) ne sont pas versionnés. Il faut d'abord les générer (étape 1 ci-dessous). Leurs graines sont fixées, donc on retrouve les mêmes jeux. Seule exception : avec `--timeout`, les graines abandonnées dépendent de la vitesse de la machine (celles de nos runs sont dans `failed_seeds`, dans le `summary.json` de chaque dataset), donc quelques jeux à sous-quêtes peuvent différer.

## Reproduire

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

**2. Modèle final, LibZork2.0 (run bc-all-6ep)** : behavior cloning, 6 epochs, sur 10 datasets (environ 5 000 jeux, linéaires et à sous-quêtes, objectif bref et détaillé).

```bash
python src/project/train.py large-linear-detailed large-linear-brief large-subquests-detailed large-subquests-brief large-linear-detailed-extra1 large-linear-brief-extra1 \
    large-linear-detailed-extra2 large-linear-brief-extra2 large-subquests-detailed-extra1 large-subquests-brief-extra1 \
    --run-name bc-all-6ep --examples game --epochs 6 --eval-steps 320
```

Les réglages par défaut sont LoRA r=8 et alpha=32 sur toutes les couches linéaires, avec lr 2e-4 et un lot effectif de 8. Avec `--examples game`, chaque partie forme une séquence, où seules les actions de l'expert comptent dans la perte.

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

## Résultats du modèle final (LibZork2.0)

Taux de complétion sur des jeux jamais vus, limités à 35 coups (25 pour small) :

| Jeux | Aléatoire | Modèle de base | LibZork2.0 (bc-all-6ep) |
|---|---|---|---|
| large-linear-brief (val + test, 148 jeux) | 2 % (test) | 0 % (test) | 85,1 % |
| large-linear-detailed | | | 100 % |
| sous-quêtes, objectif bref | 0 % | | 51,4 % |
| sous-quêtes, objectif détaillé | 0 % | | 100 % |
| large-linear-brief, noms inédits | | | 59,6 % |
| small-linear-brief | 24,2 % | 0 % | 90,9 % |
