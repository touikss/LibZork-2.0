# Plan des slides (15 min)

## Message

> Un petit modèle de langage apprend très bien à jouer en imitant un expert. Mais il apprend exactement ce qu'on lui
> montre, et les méthodes « par interaction » (RL, DAgger) ne l'améliorent que si l'on définit soigneusement ce
> qu'est un bon ou un mauvais coup.

## Règles de cohérence

- **Un jeu fil rouge** : `large-linear-brief-910036` (ouvrir le coffre du *cubicle* avec la clé posée dans le
  *workshop*). Il revient aux slides 1, 2, 7, 9 et 10, toujours avec la même carte de 6 pièces, reconstruite à partir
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
  mention contraire. BC = `bc-all-6ep` (83 %), DAgger = `bc-all-6ep+dagger-progress-2it` (80 %), DAgger naïf = `bc-all-6ep+dagger-20it`
  (68 %). Le README cite 85,1 % (validation + test) : on ne mélange pas les deux.
- **Mêmes noms et couleurs que les figures** : Expert gris foncé, Random gris clair, Base model orange, BC bleu,
  DAgger violet, RL vert. Sur les slides, les politiques gardent le nom de la légende des figures.
- **Ordre des notions** : chaque notion est définie juste avant de servir, en une phrase (BC et LoRA en 3, décalage
  de distribution en 7, reward shaping en 8, DAgger en 9).
- **DAgger n'apparaît qu'à partir de la slide 9** : la figure 01 ne le montre pas.
- Slides en français, figures en anglais (titres d'axes et légendes).

## Style

16:9, fond blanc, police Inter (commandes du jeu en JetBrains Mono), titre court de 1 à 4 mots en haut à gauche
(gras) : les slides sont un support, le message se dit à l'oral (notes de l'orateur), quelques étiquettes et chiffres seulement, une image principale par slide, une seule couleur d'accent par
slide (celle de la politique dont on parle), numéro discret en bas à droite. Pas d'icône, de dégradé ni d'ombre.

## Slides

Le texte des colonnes « Texte » est le maximum : la version publiée en garde moins (étiquettes courtes), le reste est dans les notes de l'orateur.

| # | Titre | Visuel | Texte en plus du titre | Temps |
|---|---|---|---|---|
| 1 | Apprendre à un petit modèle de langage à jouer à des jeux textuels | Transcription du jeu fil rouge : l'objectif, la pièce de départ, puis les 3 premiers coups de BC (`go west`, `go south`, `go south`) et les réponses du jeu, en chasse fixe | sous-titre : Qwen2.5-0.5B, LoRA, TextWorld ; nom, EPITA ING3, cours de RL | 0:45 |
| 2 | Le problème | La carte du jeu fil rouge, en gris clair, légendée « ce que le modèle ne voit jamais » | 3 lignes : pas de carte, il faut explorer · commandes en texte libre, souvent invalides · 1 seul point, à la fin. Pied : « mesure : % de jeux gagnés sur 99 jeux de test, 35 coups max » | 1:00 |
| 3 | Imitation d'un expert | Schéma en 5 boîtes : jeux TextWorld → expert (plan de TextWorld) → parties (historique, commande) → fine-tuning LoRA → évaluation sur jeux jamais vus. Sous « fine-tuning » : un mini-exemple, prompt en gris, commande en bleu | « on n'apprend que la commande » · « LoRA : 1 % des poids entraînés » | 1:30 |
| 4 | Résultat principal | « 0 % → 83 % » en très grand (orange → bleu), figure 01 en dessous | aucun | 1:00 |
| 5 | Ce que montrent les données | Figure 02 (BC entraîné sur objectif détaillé / bref) à gauche, figure 04 (sous-quêtes) à droite | une légende par figure : « détaillé = suivre des instructions, bref = explorer » · « sous-quêtes : il faut en montrer » | 1:30 |
| 6 | Epochs ou données ? | Figure 03 | aucun | 0:45 |
| 7 | Limites | Figure 05 à gauche ; à droite, la carte du jeu fil rouge avec la boucle du Base model entre Scullery et Closet (orange) | « il n'a jamais vu ses propres erreurs : l'expert n'en fait pas » | 2:00 (démo) |
| 8 | RL (GRPO) | À gauche, deux lignes : « victoire seule : 1 point à la fin » / « + bonus de progression : à chaque coup qui rapproche du but » ; à droite, figure 06 | pied : « RL lancé depuis des BC plus faibles (39 % et 62 %) » | 1:30 |
| 9 | DAgger naïf | « 83 % → 68 % » ; la carte du jeu fil rouge, détour de l'expert en gris pointillé, raccourci de BC en bleu, le coup 3 entouré | « DAgger : le modèle joue, l'expert corrige chaque coup » · « ici, il aurait remplacé le raccourci `go south` par `go east` » | 1:30 |
| 10 | DAgger ciblé | Figure 07 ; au-dessus, deux chiffres : « invalides 21 % → 5 % » et « victoires 83 % → 80 % (écart non significatif) » | « ne corriger que les coups qui n'avancent pas, et rejouer les données de BC » | 1:15 |
| 11 | Conclusion | 3 lignes numérotées en grand, une ligne de limites en gris | 1. l'imitation fait l'essentiel · 2. le modèle apprend ce qu'on lui montre · 3. pour apprendre en jouant, il faut bien définir l'erreur. Limites : un modèle de 0,5 B, un expert pas toujours optimal, une seule seed pour la plupart des runs | 1:00 |
| A1 | Annexe : comment les parties sont perdues | Figure 09 | aucun | — |
| A2 | Annexe : le modèle bat parfois l'expert | Figure 10 | aucun | — |
| A3 | Annexe : écarts BC / DAgger ciblé sur les mêmes jeux | Tableau des tests de signe (12 contre 9, p = 0,66 ; 11 contre 18, p = 0,26) | aucun | — |

Total des slides 1 à 11 : 13 min 45 s, une minute de marge.

## Ce que dit l'oral (fil des transitions)

1. « Voici une vraie partie : le modèle lit ce texte et répond une commande. »
2. « Ce qu'il ne voit pas, c'est cette carte. Il doit l'explorer, en texte libre, avec un seul point à la fin. »
3. « Première idée, la plus simple : imiter un expert qui connaît la solution. »
4. « Ça marche : le modèle de base ne gagne aucune partie, le modèle imité 83 %. »
5. « Mais il apprend la tâche de ses données : entraîné à suivre des instructions, il n'explore pas ; sans exemples de sous-quêtes, il ne les résout pas. »
6. « Et c'est la quantité de données qui compte, pas la durée d'entraînement. »
7. « Deux limites : il s'appuie sur les noms qu'il connaît, et il peut tourner en rond. Démo. Il n'a jamais appris à se sortir d'une erreur, puisque l'expert n'en fait pas. D'où l'idée de le faire jouer. »
8. « Le RL : récompenser ses propres parties. Avec la victoire seule, rien ; avec un bonus de progression, +9 points. »
9. « DAgger : faire corriger ses parties par l'expert. Naïvement, on perd 15 points : sur notre partie, BC prend un raccourci que l'expert ne connaît pas, et DAgger l'aurait corrigé. »
10. « En ne corrigeant que les coups qui n'avancent pas, on garde les victoires et on divise les invalides par 3 à 5. »
11. Les trois idées.
