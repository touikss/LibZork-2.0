# Plan des slides (15 min)

Les slides : `LibZork2.0.pptx` (et `LibZork2.0.pdf`). Le texte de l’oral, mot pour mot, est dans les notes de l’orateur de chaque slide.

## Message

> Un petit modèle de langage apprend très bien à jouer en imitant un expert. Mais il apprend exactement ce qu'on lui
> montre, et les méthodes « par interaction » (RL, DAgger) ne l'améliorent que si l'on définit soigneusement ce
> qu'est un bon ou un mauvais coup.

## Règles de cohérence

- **Un jeu fil rouge** : `large-linear-brief-910036` (ouvrir le coffre du *Cubicle* avec la clé posée dans le
  *Workshop*). Il revient aux slides 1, 2, 4, 14 et 17, toujours avec la même carte de 6 pièces, reconstruite à partir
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
- **Ordre des notions** : chaque notion est définie juste avant de servir (TextWorld et récompense en 2, environnement et
  trajectoires en 4, BC et LoRA en 5, décalage de distribution en 12, GRPO et reward shaping en 13, DAgger en 14).
- **DAgger n'apparaît qu'à partir de la slide 12** (sauf dans la carte des expériences, slide 7, et le texte caché de la slide 4).

## Style : thème « Agent Data RGB »

- 16:9 (13,33 × 7,5 in), fond blanc, Arial partout, typographie française (espaces insécables).
- Surtitre en majuscules gris en haut à gauche, titre 28 pt gras, pied de page avec les trois points rouge / vert / bleu.
- Fond « aurore » (taches floues RGB) sur la couverture, la démo et la conclusion.
- Cartes arrondies à bordure fine et ombre douce ou halo coloré, pastilles d’icônes Lucide de couleur, encadrés de conclusion teintés (vert = ça marche, rouge = limite, bleu = constat). Chaque slide porte des touches rouge, vert, bleu ; peu de texte, un visuel par slide.
- **Une couleur = un rôle** : Expert noir, Aléatoire gris clair, Qwen2.5 de base cyan, BC bleu, DAgger violet, RL vert.
  Vert pour ce qui marche, rouge pour les échecs, ambre pour les réserves (« non significatif », « partiel »).

## Slides

| # | Titre | Visuel | Temps |
|---|---|---|---|
| 1 | LibZork 2.0 | Une vraie partie du jeu fil rouge (objectif, réponses du jeu, commandes de BC, victoire) ; 0 % → 83 % | 0:45 |
| 2 | Un jeu textuel, vu par le modèle | Boucle TextWorld → observation → modèle → commande ; les 3 difficultés ; la carte « que le modèle ne voit jamais » | 1:00 |
| 3 | Des jeux de plus en plus durs | Niveau 1 (petits mondes), niveau 2 (grands mondes, sous-quêtes) ; objectif détaillé / bref ; noms inédits | 1:00 |
| 4 | Du jeu TextWorld au jeu de données | Générer → filtrer → wrapper gym → collecter ; un coup enregistré (observation, action, récompense, et ce qui est caché au modèle) ; le dataset en chiffres (4 958 parties, 54 792 commandes) | 1:15 |
| 5 | La méthode : imiter un expert | Pipeline en 5 étapes ; masque de la perte (prompt masqué, commandes apprises) ; schéma LoRA (0,9 % des poids) | 1:30 |
| 6 | Le fine-tuning marche | 0 % → 83 % ; invalides 39 % → 21 % ; barres Expert / LibZork 2.0 / base / aléatoire | 1:00 |
| 7 | 8 expériences, une question chacune | Carte des expériences avec leur résultat (ça marche, échec, partiel) | 0:45 |
| 8 | Objectif détaillé ou objectif bref ? | Pourquoi + conclusion ; barres croisées entraînement / test | 1:00 |
| 9 | Plus d'epochs ou plus de données ? | Deux courbes ; « 98 à 100 % sur ses jeux d'entraînement » | 0:45 |
| 10 | Sous-quêtes : faut-il ré-entraîner ? | Barres linéaire / sous-quêtes, détaillé / bref | 1:00 |
| 11 | Lit-il le jeu, ou reconnaît-il des noms ? | Noms connus / inédits, du 1-epoch au modèle final | 0:45 |
| 12 | La limite de l'imitation | Schéma du décalage de distribution ; tentative : expert bruité (39 % → 32 %) ; deux pistes : RL, DAgger | 1:15 |
| 13 | RL : récompenser ses propres parties | Schéma GRPO (8 parties, avantage) ; formule de la récompense ; avant / après GRPO | 1:30 |
| 14 | DAgger naïf | Boucle DAgger ; 83 % → 68 % ; carte : détour de l'expert, raccourci de BC, coup 3 entouré | 1:15 |
| 15 | DAgger ciblé | La règle (le coup avance ? gardé : expert) + rejeu de BC ; victoires et invalides ; écart non significatif | 1:15 |
| 16 | Comment les parties sont perdues | Barres empilées boucle / invalides / errance ; nouvelle commande invalide après un refus : 92 / 79 / 27 % | 1:00 |
| 17 | Un même jeu, quatre joueurs | Les coups du jeu fil rouge pour chaque politique ; commandes du viewer et de la démo | 1:00 (démo) |
| 18 | Ce qu'on retient | 3 cartes (imitation, données, définir l'erreur) ; limites | 0:45 |
| A1 | Annexe : aussi court que l'expert | Parties gagnées plus courtes / aussi longues / plus longues ; victoires selon la longueur de la solution | — |
| A2 | Annexe : les principaux runs | Tableau run / question / résultat | — |
