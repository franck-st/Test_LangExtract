# Tests des fonctions de utils.py : compare_json, calculate_similarity, normalize_string, ajouter_facilite
from utils import ajouter_facilite, calculate_similarity, compare_json, normalize_string


def test_normalize_string():
    assert normalize_string(None) == ""
    assert normalize_string(42) == "42"
    assert normalize_string(3.5) == "3.5"
    assert normalize_string("  ABC ") == "abc"


def test_calculate_similarity():
    assert calculate_similarity("abc", "abc") == 1.0
    assert calculate_similarity("abc", "xyz") == 0.0
    assert calculate_similarity(None, "abc") == 0.0
    assert calculate_similarity("abc", "abd") > 0.5


def test_compare_json_champs_simples():
    attendu = {"nom": "abc", "montant": 100}
    score, details = compare_json({"nom": "abc", "montant": 100}, attendu)
    assert score == 100
    assert len(details) == 2
    score, details = compare_json({"nom": "xyz", "montant": 999}, attendu)
    assert score == 0


def test_compare_json_tolerance_nombre():
    # Tolérance financière de 1 % sur les nombres
    attendu = {"montant": 1000}
    score, _ = compare_json({"montant": 1005}, attendu)
    assert score == 100
    score, _ = compare_json({"montant": 2000}, attendu)
    assert score == 0


def test_compare_json_chunk_par_chunk():
    # Les tranches sont comparées une par une, attribut par attribut
    tranche = {"nom": "Tranche A", "montant": 100, "devise": "EUR", "type": "Pret", "maturite_mois": 12}
    attendu = {"facilites": [tranche]}
    score, details = compare_json({"facilites": [dict(tranche)]}, attendu)
    assert score == 100
    assert len(details) == 5  # les 5 attributs de la tranche

    tranche_fausse = dict(tranche)
    tranche_fausse["montant"] = 999
    score, details = compare_json({"facilites": [tranche_fausse]}, attendu)
    assert score == 80  # 4 attributs justes sur 5


def test_ajouter_facilite_fusionne_par_nom():
    facilites = []
    ajouter_facilite(facilites, {"nom": "Tranche A", "montant": 100, "devise": "EUR", "type": "Pret", "maturite_mois": None})
    # Deuxième entrée du même nom : on complète les champs vides sans écraser
    ajouter_facilite(facilites, {"nom": "Tranche A", "montant": 84, "devise": "null", "type": "null", "maturite_mois": 84})
    assert len(facilites) == 1  # pas de doublon
    assert facilites[0]["montant"] == 100  # on n'écrase pas ce qui est déjà rempli
    assert facilites[0]["devise"] == "EUR"
    assert facilites[0]["maturite_mois"] == 84  # on complète les champs vides

    # Un autre nom : on ajoute une nouvelle tranche
    ajouter_facilite(facilites, {"nom": "Tranche B", "montant": 50, "devise": "USD", "type": "RCF", "maturite_mois": 60})
    assert len(facilites) == 2
