# Expériences

Les commandes qui ont produit chaque dataset et chaque modèle. Toutes se lancent depuis la racine du projet. Les modèles sont écrits dans `checkpoints/<run>/`, et l'adaptateur entraîné est dans `checkpoints/<run>/final/`. Les métriques de chaque évaluation sont dans `metrics/`.

## Datasets

### Petits et grands mondes : `generate_games.py`, sans limite de temps

Les splits par défaut sont 500 jeux d'entraînement, 50 de validation et 100 de test.

```bash
G=src/project/generate_games.py
SMALL="--world-size 5 --nb-objects 10 --quest-min-length 1 --quest-max-length 10"
LARGE="--world-size 8 --nb-objects 20 --quest-min-length 10 --quest-max-length 15"

python $G custom --name small-linear-detailed $SMALL --goal detailed --first-seed 791416 --test-first-seed 900000
python $G custom --name small-linear-brief    $SMALL --goal brief    --first-seed 483334 --test-first-seed 900000
python $G custom --name large-linear-detailed $LARGE --goal detailed --first-seed 310298 --test-first-seed 910000
python $G custom --name large-linear-brief    $LARGE --goal brief    --first-seed 437337 --test-first-seed 910000

# test seulement, sur les mêmes mondes que le test, avec des noms inédits
for goal in detailed brief; do
  python $G custom --name small-linear-$goal-novel $SMALL --goal $goal --vocabulary novel --train 0 --val 0 --test 100 --first-seed 900000 --test-first-seed 900000
  python $G custom --name large-linear-$goal-novel $LARGE --goal $goal --vocabulary novel --train 0 --val 0 --test 100 --first-seed 910000 --test-first-seed 910000
done
```

### Datasets supplémentaires : grands mondes avec `--timeout`

Avec les sous-quêtes combinées (`--quest-breadth 2`), TextWorld ne termine jamais certaines graines. Une graine qui dépasse 45 s est abandonnée et remplacée par la suivante.

```bash
GT="python src/project/generate_games.py custom $LARGE --timeout 45 --workers 6"
```

| Dataset | Quête | Objectif | `--first-seed` | `--test-first-seed` | train / val / test |
|---|---|---|---|---|---|
| large-subquests-brief | 2 sous-quêtes | brief | 700000 | 930000 | 300 / 55 / 115 |
| large-subquests-detailed | 2 sous-quêtes | detailed | 710000 | 930000 | 300 / 55 / 115 |
| large-linear-brief-extra1 | linéaire | brief | 720000 | 940000 | 500 / 10 / 5 |
| large-linear-detailed-extra1 | linéaire | detailed | 730000 | 940000 | 500 / 10 / 5 |
| large-subquests-brief-extra1 | 2 sous-quêtes | brief | 740000 | 950000 | 450 / 10 / 5 |
| large-subquests-detailed-extra1 | 2 sous-quêtes | detailed | 745000 | 950000 | 450 / 10 / 5 |
| large-linear-brief-extra2 | linéaire | brief | 760000 | 960000 | 800 / 10 / 5 |
| large-linear-detailed-extra2 | linéaire | detailed | 770000 | 960000 | 800 / 10 / 5 |
| large-subquests-brief-dagger | 2 sous-quêtes | brief | 780000 | 970000 | 200 / 15 / 5 |
| large-linear-brief-dagger | linéaire | brief | 790000 | 980000 | 150 / 15 / 5 |

Exemple pour la première ligne :

```bash
$GT --name large-subquests-brief --goal brief --quest-breadth 2 --first-seed 700000 --test-first-seed 930000 --train 300 --val 55 --test 115
```

Les datasets `-extra1`, `-extra2` et `-dagger` ne servent qu'à l'entraînement : leurs 5 jeux de test ne sont jamais évalués. Les sous-quêtes sont évaluées sur le test de `large-subquests-*`.

### Trajectoires de l'expert

```bash
python src/project/process_games.py <dataset> --workers 4
# expert bruité (bc-large-1ep-noisy) : ajoute train_noise0.2.jsonl
python src/project/process_games.py large-linear-detailed --splits train --noise 0.2
python src/project/process_games.py large-linear-brief --splits train --noise 0.2
```

## Modèles

### Behavior cloning : `train.py`

Tous les runs utilisent `--examples game`. Les autres réglages sont les valeurs par défaut : LoRA r=8 et alpha=32 sur toutes les couches linéaires, lr 2e-4 et un lot effectif de 8.

```bash
python src/project/train.py <datasets> --run-name <run> --examples game <options>
```

| Run | Datasets | Options | Question |
|---|---|---|---|
| bc-small-detailed-1ep | small-linear-detailed | `--epochs 1` | Niveau 1, objectif détaillé |
| bc-small-brief-1ep | small-linear-brief | `--epochs 1` | Niveau 1, objectif bref |
| bc-large-1ep | large-linear-detailed large-linear-brief | `--epochs 1` | Premier modèle sur les grands mondes |
| bc-large-1ep-noisy | large-linear-detailed large-linear-brief | `--epochs 1 --noise 0.2` | Expert bruité : apprendre à se rattraper d'une erreur |
| bc-large-1ep-rerun | large-linear-detailed large-linear-brief | `--epochs 1` | Prévu avec `--noise 0.2 --invalid-share 1`, mais lancé sans bruit : c'est une deuxième exécution de bc-large-1ep |
| bc-large-3ep | large-linear-detailed large-linear-brief | `--epochs 3` | Plus d'epochs |
| bc-large-3ep-s43 | large-linear-detailed large-linear-brief | `--epochs 3 --seed 43` | Réplication de bc-large-3ep |
| bc-large-6ep | large-linear-detailed large-linear-brief | `--epochs 6` | Plus d'epochs |
| bc-large-6ep-s43 | large-linear-detailed large-linear-brief | `--epochs 6 --seed 43` | Réplication de bc-large-6ep |
| bc-large-10ep | large-linear-detailed large-linear-brief | `--epochs 10` | Encore plus d'epochs |
| bc-large+small-6ep | large-linear-detailed large-linear-brief small-linear-detailed small-linear-brief | `--epochs 6` | Contrôle du RL sur small : un BC qui a vu les mêmes jeux |
| bc-large+sub-6ep | large-linear-detailed large-linear-brief large-subquests-detailed large-subquests-brief | `--epochs 6` | Niveau 2 : ré-entraîner avec les sous-quêtes |
| bc-large+sub-6ep-s43 | idem bc-large+sub-6ep | `--epochs 6 --seed 43` | Réplication de bc-large+sub-6ep |
| bc-large+sub+extra1-6ep | bc-large+sub-6ep + large-linear-detailed-extra1 large-linear-brief-extra1 | `--epochs 6` | Plus de données |
| bc-large+sub+extra1-6ep-s43 | idem bc-large+sub+extra1-6ep | `--epochs 6 --seed 43` | Réplication de bc-large+sub+extra1-6ep |
| **bc-all-6ep** | bc-large+sub+extra1-6ep + large-linear-detailed-extra2 large-linear-brief-extra2 large-subquests-detailed-extra1 large-subquests-brief-extra1 | `--epochs 6` | **Modèle final (LibZork2.0, dans `models/LibZork2.0/`)** : deux fois plus de données |

### RL (GRPO) : `rl.py`, et DAgger : `dagger.py`

| Run | Commande | Question |
|---|---|---|
| bc-large-1ep+rl-win-large-brief-30it | `rl.py large-linear-brief --adapter checkpoints/bc-large-1ep/final --iterations 70` | RL avec la seule récompense de victoire. Arrêté après 39 itérations ; l'adaptateur évalué est `iteration-0030` |
| bc-large-1ep+rl-win-small-brief-50it | `rl.py small-linear-brief --adapter checkpoints/bc-large-1ep/final --iterations 50 --max-steps 25 --val-games 50` | RL sur les petits jeux |
| bc-large-1ep+rl-progress-large-brief-70it | `rl.py large-linear-brief --adapter checkpoints/bc-large-1ep/final --iterations 70 --progress-weight 0.5 --val-games 49` | RL avec bonus de progression |
| bc-large-6ep+rl-progress-large-brief-30it | `rl.py large-linear-brief --adapter checkpoints/bc-large-6ep/final --iterations 30 --progress-weight 0.5 --val-games 49 --no-save-rollouts` | Le RL aide-t-il encore après un BC bien entraîné ? |
| bc-large-1ep+rl-progress-large-brief-70it+dagger-5it | `dagger.py large-linear-brief --adapter checkpoints/bc-large-1ep+rl-progress-large-brief-70it/final --iterations 30` | DAgger depuis bc-large-1ep+rl-progress-large-brief-70it. Arrêté après 8 itérations (validation : de 53 % à 25 %) |
| bc-all-6ep+dagger-20it | `dagger.py large-subquests-brief-dagger large-linear-brief-dagger --adapter checkpoints/bc-all-6ep/final --iterations 20 --eval-every 5` | DAgger depuis bc-all-6ep, sur des jeux qu'il n'a jamais vus |
| bc-all-6ep+dagger-progress-2it | voir ci-dessous | DAgger ciblé depuis bc-all-6ep : ne corriger que les coups qui n'avancent pas, sans oublier les données de BC. L'adaptateur évalué est `iteration-0002` |

**bc-all-6ep+dagger-progress-2it.** bc-all-6ep+dagger-20it perdait 15 points sur large-linear-brief. Deux causes probables : il corrigeait des coups qui avançaient bien vers le but, mais autrement que l'expert (dont le plan n'est pas toujours le plus court), et il n'était entraîné que sur ses propres parties, au risque d'oublier ce que BC avait appris. D'où trois options de `dagger.py` :

- `--progress-agrees` : un coup qui fait avancer (moins de commandes restantes dans le plan de l'expert, ou la victoire) est appris tel quel ; seuls les autres coups (invalides, boucles, détours) reçoivent la commande de l'expert ;
- `--replay-datasets` : les trajectoires de l'expert des 10 datasets de bc-all-6ep entrent dans le buffer de rejeu ;
- `--val-datasets` : la validation se fait sur les val de large-linear-brief et large-subquests-brief, pas sur ceux des datasets `-dagger`.

```bash
python src/project/dagger.py large-subquests-brief-dagger large-linear-brief-dagger --run-name bc-all-6ep+dagger-progress-2it \
    --adapter models/LibZork2.0 --iterations 6 --games 64 --rollout-batch 64 --replay 64 --eval-every 2 \
    --progress-agrees --val-datasets large-linear-brief large-subquests-brief \
    --replay-datasets large-linear-detailed large-linear-brief large-subquests-detailed large-subquests-brief \
                      large-linear-detailed-extra1 large-linear-brief-extra1 large-linear-detailed-extra2 \
                      large-linear-brief-extra2 large-subquests-detailed-extra1 large-subquests-brief-extra1
```

Validation (102 jeux) : 66,7 % avant l'entraînement, puis 61,8 % à l'itération 2, 43,1 % à l'itération 4 et 53,9 % à l'itération 6. L'adaptateur évalué est celui de l'itération 2, choisi sur la validation. Sur les jeux de test :

| Test | bc-all-6ep : gagnés / invalides | bc-all-6ep+dagger-20it | bc-all-6ep+dagger-progress-2it |
|---|---|---|---|
| large-linear-brief (99 jeux) | 82,8 % / 21,2 % | 67,7 % / 2,3 % | 79,8 % / 4,5 % |
| large-subquests-brief (111 jeux) | 51,4 % / 45,2 % | 38,7 % / 7,4 % | 57,7 % / 13,5 % |

Sur les mêmes jeux, les écarts avec bc-all-6ep ne sont pas significatifs (test de signe : 12 jeux gagnés seulement par BC contre 9, p = 0,66 ; 11 contre 18 sur les sous-quêtes, p = 0,26). bc-all-6ep+dagger-progress-2it gagne donc autant que BC, avec 4 fois moins de commandes invalides.

Un premier DAgger depuis bc-all-6ep a été lancé sur `large-subquests-brief large-subquests-brief-extra1 large-linear-brief`, puis arrêté au bout de 5 minutes. bc-all-6ep avait mémorisé ces jeux d'entraînement : il les gagnait à 100 %, et seuls 0,8 % des coups étaient à corriger.

## Évaluations

```bash
python src/project/evaluate.py <dataset> finetuned --adapter checkpoints/<run>/final --run-name <run> --split test --max-steps <N>
python src/project/evaluate.py <dataset> random --max-steps <N>    # ou base : le modèle sans adaptateur
```

- **Nombre de coups :** 35 pour les grands mondes, 25 pour les petits, et 20 pour small-linear-detailed-novel. Sur large-linear-brief, les modèles entraînés après bc-large-1ep sont aussi évalués sur `--split val`, pour comparer sur 148 jeux.
- **Deux évaluations particulières de bc-all-6ep :**
  - le checkpoint de l'epoch 3, avec `--adapter checkpoints/bc-all-6ep/checkpoint-1860 --run-name bc-all-6ep-epoch3` ;
  - les sous-quêtes en objectif bref avec 50 coups, avec `--max-steps 50 --run-name bc-all-6ep-50steps`.
- **bc-all-6ep+dagger-progress-2it**, sur large-linear-brief et large-subquests-brief : `--adapter checkpoints/bc-all-6ep+dagger-progress-2it/iteration-0002 --run-name bc-all-6ep+dagger-progress-2it`.
- **bc-large-1ep+rl-progress-large-brief-70it avec température 0.3**, sur large-linear-brief et small-linear-brief : `--temperature 0.3 --run-name bc-large-1ep+rl-progress-large-brief-70it-t0.3`.
