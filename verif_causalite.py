"""Vérifie si l'évaluation d'un modèle de recommandation séquentielle est strictement causale.

Quand plusieurs interactions d'un utilisateur portent le même horodatage (ex aequo), leur ordre est
inconnu. Le protocole « une note = une cible » en place alors certaines dans l'historique de la cible.

En ligne de commande :
    python verif_causalite.py ratings.dat --sep "::" --colonnes user item note temps

En Python :
    from verif_causalite import rapport, dernier_element, verifier_historiques
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd


def _trier(df: pd.DataFrame, user: str, temps: str, graine: int) -> pd.DataFrame:
    """Tri par utilisateur puis par date ; l'ordre des ex aequo est tiré au hasard (graine fixée)."""
    if df[[user, temps]].isna().any().any():
        raise ValueError("utilisateur ou horodatage manquant : nettoyez les données avant la vérification")
    melange = df.sample(frac=1, random_state=graine)
    return melange.sort_values([user, temps], kind="stable").reset_index(drop=True)


def rapport(df: pd.DataFrame, user: str = "user", temps: str = "temps") -> dict:
    """Mesure les ex aequo et leur effet sur deux protocoles usuels. Aucun modèle n'est nécessaire."""
    taille = df.groupby([user, temps]).size()
    n = int(taille.sum())
    if n == 0:
        raise ValueError("aucune interaction")
    derniers = taille.reset_index(name="k").sort_values([user, temps]).groupby(user).tail(1)
    n_par_user = df.groupby(user).size()
    evaluables = derniers[derniers[user].map(n_par_user) >= 2]
    # « une note = une cible » : toute note sauf la première de l'utilisateur est une cible ; dans un
    # groupe de k ex aequo, les k - 1 dernières ont au moins un ex aequo dans leur historique.
    cibles = n - len(n_par_user)
    fuites = int((taille - 1).sum())
    return {
        "interactions": n,
        "utilisateurs": int(len(n_par_user)),
        "part des interactions ex aequo": float(taille[taille > 1].sum() / n),
        "plus grand groupe d'ex aequo": int(taille.max()),
        "une note = une cible : part des cibles avec fuite": fuites / cibles if cibles else 0.0,
        "dernier élément : part des cibles avec fuite": float((evaluables["k"] > 1).mean()) if len(evaluables) else 0.0,
        "strictement causal": fuites == 0,
    }


def dernier_element(df: pd.DataFrame, user: str = "user", item: str = "item", temps: str = "temps",
                    max_len: int | None = None, graine: int = 42) -> list[dict]:
    """Exemples « dernier élément par utilisateur », avec les deux historiques à comparer.

    Chaque exemple contient la cible, `historique` (usuel, ex aequo compris) et `historique_strict`
    (sans les interactions du même instant que la cible), plus leurs horodatages. Évaluez le même
    modèle avec les deux : l'écart entre les scores est le gonflement dû aux ex aequo.
    """
    if max_len is not None and max_len < 1:
        raise ValueError("max_len doit être au moins 1")
    out = []
    for u, g in _trier(df, user, temps, graine).groupby(user, sort=False):
        it, ts = g[item].to_numpy(), g[temps].to_numpy()
        if len(it) < 2:
            continue
        s = int(np.searchsorted(ts, ts[-1], side="left"))     # début du groupe de la cible
        coupe = slice(-max_len, None) if max_len else slice(None)
        out.append({"user": u, "cible": it[-1], "temps_cible": ts[-1],
                    "historique": it[:-1][coupe], "temps_historique": ts[:-1][coupe],
                    "historique_strict": it[:s][coupe], "temps_historique_strict": ts[:s][coupe]})
    return out


def verifier_historiques(temps_historiques, temps_cibles, lever: bool = True) -> np.ndarray:
    """Vérifie que chaque historique est STRICTEMENT antérieur à sa cible.

    temps_historiques : une suite d'horodatages par exemple (sans remplissage) ;
    temps_cibles      : un horodatage par exemple.
    Renvoie les numéros des exemples fautifs ; lève AssertionError s'il y en a (sauf lever=False).
    """
    temps_historiques, temps_cibles = list(temps_historiques), list(temps_cibles)
    if len(temps_historiques) != len(temps_cibles):
        raise ValueError(f"{len(temps_historiques)} historiques pour {len(temps_cibles)} cibles")
    fautifs = np.array([i for i, (h, t) in enumerate(zip(temps_historiques, temps_cibles))
                        if len(h) and not bool(np.all(np.asarray(h) < t))], dtype=int)
    if lever and len(fautifs):
        raise AssertionError(f"{len(fautifs)} historique(s) sur {len(temps_cibles)} contiennent une interaction "
                             f"simultanée ou postérieure à la cible (premiers exemples : {fautifs[:5].tolist()})")
    return fautifs


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description="Mesure les ex aequo d'un jeu de données et la fuite qu'ils causent.")
    p.add_argument("fichier")
    p.add_argument("--sep", default=",", help="séparateur (« , » par défaut)")
    p.add_argument("--colonnes", nargs="+", help="noms des colonnes si le fichier n'a pas d'en-tête")
    p.add_argument("--user", default="user", help="colonne de l'utilisateur")
    p.add_argument("--temps", default="temps", help="colonne de l'horodatage")
    a = p.parse_args(argv)
    df = pd.read_csv(a.fichier, sep=a.sep, names=a.colonnes, engine="python" if len(a.sep) > 1 else "c",
                     encoding="latin-1")
    absentes = [c for c in (a.user, a.temps) if c not in df.columns]
    if absentes:
        p.error(f"colonne(s) absente(s) : {absentes}. Colonnes lues : {list(df.columns)}")
    r = rapport(df, a.user, a.temps)
    for k, v in r.items():
        if isinstance(v, bool):
            v = "oui" if v else "NON"
        elif isinstance(v, float):
            v = f"{100 * v:.1f} %"
        print(f"{k:<52} {v}")
    return r


if __name__ == "__main__":
    main()
