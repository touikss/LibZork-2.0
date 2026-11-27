# Plan des slides (15 min)

Les slides : `LibZork2.0.pptx` (et `LibZork2.0.pdf`). Le texte de l’oral, mot pour mot, est dans les notes de l’orateur de chaque slide.

## Message

> Un petit modèle de langage apprend très bien à jouer en imitant un expert. Mais il apprend exactement ce qu'on lui
> montre, et les méthodes « par interaction » (RL, DAgger) ne l'améliorent que si l'on définit soigneusement ce
> qu'est un bon ou un mauvais coup.

## Règles de cohérence

- **Un jeu fil rouge** : `large-linear-brief-910036` (ouvrir le coffre du *Cubicle* avec la clé posée dans le
  *Workshop*). Il revient aux slides 1, 2, 3, 8, 10 et 12, toujours avec la même carte de 6 pièces, reconstruite à partir
  des coups réels :

  ```
  Canteen ── Cookery (départ)
     │          │
  Cubicle ── Scullery        coffre : Cubicle
     │          │            clé :    Workshop
  Workshop ── Closet
  ```

  | Politique | Sur ce jeu |
  |---|---|
  | Expert | gagne en 10 coups : Cookery → Canteen → Cubicle → Scullery → Closet → Workshop (clé) → Closet → Scullery → Cubicle (coffre) |
  | BC | gagne en 6 coups : Cookery → Canteen → Cubicle → **Workshop** (raccourci, coup 3 : `go south` au lieu de `go east`) → Cubicle |
  | Base model | perd : `go south` / `go north` entre Scullery et Closet pendant 35 coups |
  | DAgger (ciblé) | gagne en 8 coups |

- **Mêmes chiffres partout** : jeux de test de large-linear-brief (99 jeux jamais vus, 35 coups au maximum), sauf
  mention contraire. BC = `bc-all-6ep` (83 %), DAgger = `bc-all-6ep+dagger-progress-2it` (80 %), DAgger naïf =
  `bc-all-6ep+dagger-20it` (68 %). Le README cite aussi 85,1 % (validation + test) : on ne mélange pas les deux.
- **Graphiques natifs** : les graphiques des slides sont des graphiques PowerPoint, construits avec les mêmes données
  que `notebooks/figures.ipynb` (`metrics/` et `viewer/`).
- **Ordre des notions** : chaque notion est définie juste avant de servir (TextWorld et récompense en 2, données et expert
  en 3, BC et LoRA en 4, décalage de distribution en 8, GRPO et reward shaping en 9, DAgger en 10).
- **DAgger n'apparaît qu'à partir de la slide 10.**

## Style : thème « Agent Data RGB »

- **Les slides sont un support** : un titre de 1 à 4 mots, une image principale (graphique, schéma, carte), quelques
  étiquettes et chiffres. Pas de phrases, pas d'encadrés d'explication : tout le reste se dit à l'oral.
- 16:9, fond blanc, Arial partout, typographie française. Surtitre en majuscules, pied de page avec les trois points
  rouge / vert / bleu, fond « aurore » sur la couverture, la démo et la conclusion.
- **Une couleur = un rôle** : Expert noir, Aléatoire gris clair, Qwen2.5 de base cyan, BC bleu, DAgger violet, RL vert.
  Vert pour ce qui marche, rouge pour les échecs, ambre pour les réserves.

## Slides

| # | Titre | Visuel | Temps |
|---|---|---|---|
| 1 | LibZork 2.0 | Une vraie partie du jeu fil rouge | 0:45 |
| 2 | Le problème | Boucle TextWorld → observation → modèle → commande, 1 point à la fin ; la carte que le modèle ne voit jamais | 1:00 |
| 3 | Construire les données | TextWorld → expert → 4 958 parties ; un coup enregistré : observation, action, récompense | 1:15 |
| 4 | Imiter l'expert | Texte du jeu (lu) et commandes (apprises) ; LoRA 0,9 % | 1:30 |
| 5 | Ça marche | 0 % → 83 % ; barres Expert / LibZork 2.0 / base / aléatoire | 1:00 |
| 6 | Ce que montrent les données | Matrice appris / testé (détaillé, bref) ; sous-quêtes 16 → 45 → 51 % | 1:30 |
| 7 | Epochs ou données ? | Deux courbes | 0:45 |
| 8 | Limites | Noms jamais vus 83 → 60 % ; la boucle du modèle de base sur la carte | 1:30 |
| 9 | RL (GRPO) | Schéma GRPO (8 parties, moyenne) ; avant / après RL | 1:30 |
| 10 | DAgger naïf | 83 % → 68 % ; carte : détour de l'expert, raccourci de BC, coup 3 entouré | 1:15 |
| 11 | DAgger ciblé | Invalides 21 % → 5 % ; victoires 83 % → 80 % (non significatif) | 1:15 |
| 12 | Un même jeu, quatre joueurs | Les coups du jeu fil rouge pour chaque politique ; démo | 1:30 |
| 13 | Ce qu'on retient | 3 idées ; limites | 0:45 |
| A1 | Comment les parties sont perdues | Boucle / invalides / errance | — |
| A2 | Le modèle bat parfois l'expert | Plus court / aussi long / plus long | — |
| A3 | BC et DAgger ciblé, sur les mêmes jeux | Tests de signe | — |
