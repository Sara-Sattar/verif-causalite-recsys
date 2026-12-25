import numpy as np
import pandas as pd
import pytest

from verif_causalite import dernier_element, main, rapport, verifier_historiques

DF = pd.DataFrame({"user": [1, 1, 1, 1, 2, 2, 3], "item": [10, 11, 12, 13, 20, 21, 30],
                   "temps": [5, 7, 7, 7, 1, 2, 9]})


def test_rapport():
    r = rapport(DF)
    assert r["interactions"] == 7 and r["utilisateurs"] == 3
    assert r["part des interactions ex aequo"] == pytest.approx(3 / 7)
    assert r["plus grand groupe d'ex aequo"] == 3
    assert r["une note = une cible : part des cibles avec fuite"] == pytest.approx(2 / 4)
    assert r["dernier élément : part des cibles avec fuite"] == pytest.approx(1 / 2)  # l'utilisateur 3 est exclu
    assert not r["strictement causal"]


def test_sans_ex_aequo():
    r = rapport(DF.assign(temps=range(7)))
    assert r["strictement causal"] and r["dernier élément : part des cibles avec fuite"] == 0


def test_dernier_element():
    ex = {e["user"]: e for e in dernier_element(DF)}
    assert set(ex) == {1, 2}
    assert len(ex[1]["historique"]) == 3 and list(ex[1]["historique_strict"]) == [10]
    assert ex[1]["cible"] not in ex[1]["historique"]
    assert list(ex[2]["historique"]) == list(ex[2]["historique_strict"]) == [20]
    assert all(len(e["historique"]) <= 1 for e in dernier_element(DF, max_len=1))


def test_verifier_historiques():
    ex = dernier_element(DF)
    t = [e["temps_cible"] for e in ex]
    verifier_historiques([e["temps_historique_strict"] for e in ex], t)
    assert verifier_historiques([e["temps_historique"] for e in ex], t, lever=False).tolist() == [0]
    with pytest.raises(AssertionError):
        verifier_historiques([e["temps_historique"] for e in ex], t)
    with pytest.raises(AssertionError):
        verifier_historiques([[1, 9]], [5])          # interaction postérieure
    with pytest.raises(ValueError):
        verifier_historiques([[1]], [2, 3])


def test_ordre_du_fichier_sans_effet():
    a = rapport(DF)
    assert a == rapport(DF.sample(frac=1, random_state=3))


def test_ligne_de_commande(tmp_path):
    f = tmp_path / "x.csv"
    DF.to_csv(f, index=False)
    assert main([str(f)])["interactions"] == 7
    with pytest.raises(SystemExit):
        main([str(f), "--temps", "absente"])


def test_valeur_manquante():
    with pytest.raises(ValueError):
        dernier_element(DF.assign(temps=[5, 7, np.nan, 7, 1, 2, 9]))
