# Enedis – Reboucher les trous des courbes de consommation Linky

Challenge Data de l'ENS, proposé par Enedis.

## Contexte

Le compteur Linky mesure la consommation d'électricité d'un foyer toutes les 30 minutes. Ces courbes ont parfois des trous : une mesure ratée, une transmission perdue. Or Enedis s'en sert pour équilibrer l'offre et la demande d'électricité. Il faut donc compléter les trous.

Les courbes du challenge sont synthétiques : elles imitent de vraies courbes, pour protéger les clients.

## Objectif et évaluation

Il faut reconstruire les valeurs manquantes des courbes trouées, en s'aidant des autres
courbes.

La note est l'erreur absolue moyenne (MAE), en watts : plus elle est basse, mieux c'est.

## Données

Le challenge fournit des courbes de consommation : une valeur toutes les 30 minutes, du 9 au 31 janvier 2023, soit 1 057 instants par courbe.

### Les courbes : `X_train.csv` et `X_test.csv`

Une ligne par instant, une colonne par client. Il y a deux sortes de colonnes :

- les courbes complètes, repérées par un identifiant numérique ;
- les courbes trouées, `holed_1` à `holed_1000`, avec des `NaN` à la place des valeurs supprimées.

Exemple (extrait de `X_train`) :

```
                     5423908671  2568793410  ...  holed_1  holed_2
2023-01-09 03:30         339.0         0.0   ...   1748.0    284.0
2023-01-09 04:00        1256.0         0.0   ...      NaN      NaN
2023-01-09 04:30        1194.0         0.0   ...      NaN   1193.0
2023-01-09 05:00         713.0         0.0   ...   1317.0   1313.0
```

| Fichier | Complètes | Trouées |
|---|---:|---:|
| `X_train.csv` | 20 000 | 1 000 |
| `X_test.csv` | 37 140 | 1 000 |

### La cible : `y_train.csv`

Les 1 000 courbes trouées du train, avec les vraies valeurs à la place des trous. Mêmes lignes, mêmes noms de colonnes. Pour le test, ces valeurs sont cachées : c'est ce qu'il faut prédire.

### Le format de sortie

Un fichier de 1 057 lignes et 1 000 colonnes : les courbes trouées du test, avec leurs trous remplis.

### Quelques chiffres

- 1 057 instants par courbe
- 21 000 courbes dans le train, 38 140 dans le test
- 12,3 % de valeurs manquantes dans les courbes trouées

### Ce que je constate dans les données

- Toutes les courbes couvrent les mêmes instants : je peux comparer deux clients instant par instant.
- Les courbes « complètes » ont aussi quelques trous (620 valeurs sur 21 millions) : je les bouche avant de m'en servir.
- Les trous ont des longueurs très variables : la bonne méthode dépend de la longueur (section suivante).

Les données appartiennent au challenge : elles ne sont pas dans ce dépôt.

## Démarche

Toute la démarche est dans [`notebooks/enedis_analyse.ipynb`](notebooks/enedis_analyse.ipynb),
avec le code et les résultats de chaque étape. Il se lit directement sur GitHub.

### 1. Explorer les trous

La bonne méthode dépend de la longueur des trous. J'ai donc commencé par les mesurer.

- Il y a 55 966 trous. 75 % ne durent qu'une demi-heure.
- 1,8 % des trous durent au moins une journée. Le plus long fait 857 demi-heures, presque
  18 jours.
- Les trous tombent à toutes les heures : entre 12,0 % et 12,6 % de valeurs manquantes à
  chaque heure.

Les longs trous sont rares, mais ils pèsent lourd. Un trou de 857 demi-heures compte autant
que 857 trous d'une demi-heure. La note est une moyenne sur les cases, pas sur les trous :
les trous d'au moins une journée ne sont que 1,8 % des trous, mais 40 % des cases à
deviner.

![holed_1, première semaine](figures/holed1_semaine.png)

La courbe est très agitée : elle saute de 500 à 1 500 W d'une demi-heure à l'autre. Certains
points rouges (les vraies valeurs des trous) sont loin de leurs voisins. Aucune méthode ne
peut deviner un pic isolé : il restera toujours une erreur.

### 2. La référence : l'interpolation linéaire

La méthode la plus simple : tirer un trait droit entre la valeur juste avant le trou et la
valeur juste après.

```
valeurs :  500   NaN   NaN   800
trait   :  500   600   700   800
```

MAE : **102,0 W**. C'est le score à battre.

Pour voir où elle se trompe, j'ai mesuré l'erreur selon la longueur du trou :

| Longueur du trou (demi-heures) | Part des cases | MAE |
|---|---:|---:|
| 1 | 33 % | 62 W |
| 2 | 16 % | 71 W |
| 3 à 7 | 3 % | 79 W |
| 8 | 7 % | 99 W |
| 9 à 47 | 1 % | 118 W |
| 48 et plus | 40 % | 148 W |

Sur un trou d'une demi-heure, le trait droit marche bien. Sur un trou d'une journée, il relie
minuit à minuit : il rate le pic du soir et le creux de la nuit. Un trait droit ne suit pas la
forme d'une journée. C'est sur les longs trous qu'il faut gagner.

### 3. Le KNN : copier les courbes qui se ressemblent

Parmi les 20 000 courbes complètes, certaines ressemblent beaucoup à une courbe trouée sur
ses instants connus. Je prends les 10 plus ressemblantes, et je recopie leur moyenne dans
les trous. C'est la méthode des plus proches voisins (KNN).

La ressemblance est la moyenne des écarts au carré, sur les instants connus de la courbe
trouée. Il faut la calculer pour 20 000 × 1 000 = 20 millions de paires. Calculer toutes les
différences d'un coup demanderait environ 85 Go de mémoire.

L'astuce : développer le carré.

```
(c − x)² = c² − 2cx + x²
```

Chaque morceau se calcule pour toutes les paires d'un coup, avec un produit de matrices. Le
plus gros tableau est le résultat, 20 000 × 1 000. Le calcul prend quelques secondes.

MAE du KNN seul : **107,5 W**. C'est moins bien que l'interpolation. Le KNN remplace tous les
trous, y compris les trous d'une demi-heure. Là, l'interpolation est excellente : elle
utilise les valeurs de la courbe elle-même, juste avant et juste après. Le KNN, lui, recopie
d'autres clients, qui ressemblent à la courbe en gros, mais pas à cette demi-heure précise.

### 4. L'hybride

Je prends le meilleur des deux : l'interpolation pour les trous de 8 demi-heures ou moins, le
KNN pour les plus longs.

MAE : **85,3 W**.

### 5. Le LightGBM : apprendre à combiner les indices

Jusqu'ici, j'ai choisi la règle à la main. Mais pour chaque case manquante, j'ai plusieurs
indices. Au lieu de choisir, je laisse un LightGBM apprendre à les combiner, à partir des
vraies valeurs de `y_train`.

Le tableau d'apprentissage a une ligne par case manquante, et 12 indices :

| Indice | Contenu |
|---|---|
| `knn` | la prédiction du KNN |
| `interp` | la prédiction de l'interpolation |
| `longueur` | la longueur du trou |
| `heure`, `jour` | l'heure et le jour de la semaine |
| `moyenne_courbe` | la moyenne de la courbe |
| `gauche`, `droite` | la valeur juste avant et juste après le trou |
| `veille`, `lendemain` | la même heure, la veille et le lendemain |
| `sem_avant`, `sem_apres` | la même heure, une semaine avant et une semaine après |

Pourquoi fabriquer ces indices ? Un arbre de décision ne voit qu'une ligne à la fois. Il ne
peut pas aller chercher la valeur de la veille, qui est ailleurs dans la courbe. Il faut donc
la recopier dans la ligne.

Exemple (valeurs fictives) : une case à 19 h, au milieu d'un trou de 6 heures.

```
gauche = 640 W   droite = 410 W   veille = 950 W   lendemain = 910 W
```

L'interpolation prédirait environ 525 W. Mais ce client consomme beaucoup à 19 h la veille
et le lendemain : la vraie valeur est sans doute plus haute.

L'objectif du modèle est L1 : il minimise l'erreur absolue, comme la note.

Pour mesurer, je mets de côté 200 courbes trouées, que le modèle ne voit jamais. Je sépare
par courbe, pas par case. Sinon, deux cases voisines d'un même trou tomberaient de chaque
côté, et le modèle verrait presque la réponse.

Sur ces 200 courbes, le LightGBM fait **77,0 W**, contre 84,3 W pour l'hybride.

## Résultats

| Méthode | Mesurée sur | MAE |
|---|---|---:|
| Moyenne de la courbe | 1 000 courbes du train | 134,7 W |
| Interpolation linéaire (référence) | 1 000 courbes du train | 102,0 W |
| KNN seul | 1 000 courbes du train | 107,5 W |
| Hybride | 1 000 courbes du train | 85,3 W |
| Hybride | 200 courbes de validation | 84,3 W |
| **LightGBM** | 200 courbes de validation | **77,0 W** |
| **LightGBM** | test, site du challenge | **79,2 W** |

![MAE étape par étape](figures/progression_mae.png)

Pour la soumission, je réentraîne le LightGBM sur les 1 000 courbes trouées du train, puis je
refais tout le calcul sur le test. Le site du challenge donne **79,2 W**.

Le test est environ 2 W au-dessus de la validation. Avec seulement 200 courbes de validation, un écart de cette taille reste plausible.

## Limites

- La validation ne compte que 200 courbes. Le score bouge d'une courbe à l'autre, donc un
  écart de 1 ou 2 W est à lire avec prudence.
- Je n'ai fait qu'un seul découpage. En répéter plusieurs donnerait un score plus stable.
- À l'entraînement, le KNN cherche ses voisines parmi 20 000 courbes complètes ; sur le test, parmi 37 140. Avec plus de candidates, les voisines sont en moyenne plus proches : l'indice `knn` n'a pas tout à fait la même qualité que celui sur lequel le LightGBM a appris.
