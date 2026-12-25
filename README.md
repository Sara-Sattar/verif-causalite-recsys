# Vérification de la causalité pour la recommandation séquentielle

Dans beaucoup de jeux de données, plusieurs interactions d'un utilisateur portent **le même horodatage**. Leur ordre réel est inconnu. Les protocoles d'évaluation usuels en placent pourtant certaines dans l'historique de la cible : le modèle voit alors des interactions *du même instant* que celle qu'il doit prédire.

Cet outil mesure ce problème et vérifie qu'une évaluation est **strictement causale** : chaque historique ne contient que des interactions strictement antérieures à sa cible.

*In short: this tool measures timestamp ties in sequential recommendation datasets and checks that evaluation histories are strictly earlier than their targets.*

## Installation

Python 3.9 ou plus récent, puis :

```
pip install -r requirements.txt
```

## 1. Mesurer un jeu de données

```
python verif_causalite.py ratings.dat --sep "::" --colonnes user item note temps
```

Résultat sur MovieLens 1M :

```
interactions                                         1000209
utilisateurs                                         6040
part des interactions ex aequo                       77.4 %
plus grand groupe d'ex aequo                         30
une note = une cible : part des cibles avec fuite    53.2 %
dernier élément : part des cibles avec fuite         42.1 %
strictement causal                                   NON
```

Pour un fichier CSV avec en-tête, indiquez les colonnes avec `--user` et `--temps`.

## 2. Vérifier vos propres historiques

```python
from verif_causalite import verifier_historiques

verifier_historiques(temps_historiques, temps_cibles)   # AssertionError si un exemple est fautif
```

`temps_historiques` contient une suite d'horodatages par exemple, sans remplissage. À mettre dans vos tests automatiques.

## 3. Mesurer le gonflement de vos scores

```python
from verif_causalite import dernier_element

exemples = dernier_element(df, user="user", item="item", temps="temps", max_len=20)
```

Chaque exemple contient `historique` (usuel) et `historique_strict` (sans les ex æquo de la cible). Évaluez **le même modèle** avec les deux : l'écart entre les scores est le gonflement dû aux ex æquo.

Dans nos expériences (GRU4Rec, SASRec, Mamba4Rec), le NDCG@10 est gonflé de 12 à 36 % sur MovieLens 1M et trois catégories d'Amazon, et de 0,1 % sur RetailRocket, qui n'a presque pas d'ex æquo.

## Bonnes pratiques

1. Publier le taux d'ex æquo du jeu de données et la part des cibles concernées.
2. Vérifier par un test automatique que chaque historique est strictement antérieur à sa cible.
3. Traiter les interactions simultanées comme un groupe, à prédire ensemble.
4. Si l'on garde une seule cible par utilisateur, donner aussi les scores avec l'historique strict.
5. Utiliser un encodage invariant, ou à défaut un ordre fixé et documenté.
6. Donner le même budget de réglage à tous les modèles, et des intervalles qui tiennent compte des graines.

## Limites

L'outil traite les horodatages d'**un même utilisateur**. Il ne détecte pas les fuites dues à un découpage qui ignore la chronologie globale entre utilisateurs.

## Tests

```
pip install pytest
pytest
```

## Auteurs

Hafsa Sabri, Sara Sattar et Salma Benkhadra, EMSI Marrakech. Projet encadré par Oumayma Ouedrhiri.
