# Expériences

Les scripts qui ont produit les modèles `p*` (pilotes), `n*` (nuit et jour) et leurs évaluations. Les runs `w*`, plus anciens, ont été lancés à la main : leurs commandes sont dans le README racine, et leurs réglages exacts dans `checkpoints/<run>/final/run_config.json` (ou `checkpoints/<run>/run_config.json` pour le RL et DAgger).

## Lancer une voie

Chaque script est une « voie » : CPU (génération de données) ou GPU (entraînements et évaluations). Une voie GPU qui attend des données vérifie que la voie CPU tourne encore via son nom d'unité systemd. Il faut donc les lancer avec ces noms :

```bash
for lane in night-cpu night-gpu; do
  systemd-run --user --unit=$lane systemd-inhibit --what=sleep:idle:handle-lid-switch --mode=block \
    /bin/bash $PWD/experiments/${lane/-/_}.sh
done
tail -f checkpoints/night/logs/status.log
```

- Tout est écrit sous `checkpoints/night/` : les modèles dans `checkpoints/`, les résultats dans `results/` et les logs dans `logs/`. Seuls les nouveaux jeux vont dans le `data/` du projet, puisque `checkpoints/night/data` est un lien vers lui.
- Chaque étape terminée laisse un marqueur `logs/.done-<étape>`. Relancer une voie saute les étapes déjà faites et reprend après la dernière.
- Rien n'est écrasé : `train.py`, `evaluate.py` et `generate_breadth.py` s'arrêtent si leur sortie existe déjà.

## Ordre et contenu

| Script | Question | Produit |
|---|---|---|
| `night_cpu.sh` | Données de niveau 2 : sous-quêtes combinées (largeur de quête 2), mêmes mondes que large | `large-subquests-brief`, `large-subquests-detailed`, baselines aléatoires |
| `night_gpu.sh` | Le gain des 6 epochs est-il stable ? 10 epochs ? Le modèle généralise-t-il aux sous-quêtes ? Faut-il ré-entraîner ? Le RL aide-t-il encore après un bon BC ? | bc-large-6ep-s43 (6 epochs, seed 43), bc-large+small-6ep (contrôle BC avec small), bc-large-10ep (10 epochs), bc-large+sub-6ep (large + q2), rl-progress-large-brief-from-6ep (RL depuis bc-large-6ep) |
| `night2_cpu.sh` | Plus de données linéaires | `large-linear-brief-extra1`, `large-linear-detailed-extra1` (500 jeux chacun) |
| `night2_gpu.sh` | bc-large+sub-6ep est-il stable selon la seed ? Plus de données aide-t-il ? | bc-large+sub-6ep-s43, bc-large+sub+extra1-6ep (6 datasets) |
| `day_cpu.sh` | Doubler les données, avec plus de sous-quêtes | `large3-*` (800 + 800), `large-q2b-*` (450 + 450) |
| `day_gpu.sh` | Réplication de bc-large+sub+extra1-6ep, puis le modèle final sur deux fois plus de données | bc-large+sub+extra1-6ep-s43 (bc-large+sub+extra1-6ep, seed 43), **bc-final-6ep (modèle final)** |
| `day_n7_evals.sh`, `day_fill_evals.sh` | Évaluations lancées pendant que le GPU attendait les données | — |
| `day_ep3.sh` | Avec environ 5 000 jeux, 3 epochs suffisent-ils ? | bc-final-6ep au checkpoint de l'epoch 3 |
| `day_dagger_aborted.sh` | bc-final-6ep avec 50 coups au lieu de 35, puis DAgger sur les jeux d'entraînement de bc-final-6ep (arrêté : jeux mémorisés, rien à corriger) | résultat à 50 coups |
| `day_dagger2.sh` | DAgger depuis bc-final-6ep, sur des jeux qu'il n'a jamais vus | `large-subquests-brief-dagger`, `large-linear-brief-dagger`, dagger-final |

Les datasets de base (`small-*`, `large-*`, `*-novel`) viennent de `generate_games.py`. Leurs graines et paramètres sont dans `data/<dataset>/summary.json`, et les commandes dans le README racine.

## Pilotes (`checkpoints/pilots/`)

Leurs modèles et résultats sont dans `checkpoints/pilots/`. Ils ont été lancés depuis un dossier dont le `data/` contenait `explorer-brief` et des liens vers les datasets du projet :

| Run | Commande |
|---|---|
| bc-explorer+detailed-1ep | `train.py explorer-brief large-linear-detailed --examples game --eval-steps 20` |
| bc-explorer-3ep | `train.py explorer-brief --examples game --epochs 3 --eval-steps 40` |
| bc-explorer-tracker-3ep | `pilots/tracked.py train explorer-brief --examples game --epochs 3 --eval-steps 40` |
| bc-large-3ep | `train.py large-linear-detailed large-linear-brief --examples game --epochs 3 --eval-steps 40` |
| bc-large-3ep-s43 | idem bc-large-3ep, `--seed 43` |
| bc-large-6ep | `train.py large-linear-detailed large-linear-brief --examples game --epochs 6 --eval-steps 80` |
| bc-large-tracker-3ep | `pilots/tracked.py train large-linear-detailed large-linear-brief --examples game --epochs 3 --eval-steps 40` |

- `pilots/explorer.py` est un agent scripté. Il ne connaît pas la carte et explore la frontière la plus proche.
- `pilots/collect.py` garde ses parties gagnées sur large-linear-brief pour en faire le dataset `explorer-brief`.
- `pilots/tracked.py` ajoute à chaque message un résumé d'état construit depuis le texte du jeu : pièces visitées, sorties connues, objets fermés ou verrouillés. Ce n'est pas le format de prompt fixé, seulement une expérience.
