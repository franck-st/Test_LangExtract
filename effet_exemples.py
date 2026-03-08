# effet_exemples.py — On teste l'effet du nombre d'exemples (1 ou 2) et des passes (1 ou 2)
# sur le contrat HÉLICE avec le modèle cloud. Chaque variante a son propre cache
# (suffixe _ex1_p1, _ex1_p2, _ex2_p1, _ex2_p2) pour ne jamais mélanger les résultats.

import os

import langextract as lx
from rich.console import Console
from rich.table import Table

from lancer_tous import examples as EXEMPLES_BASE
from lancer_tous import lancer_contrat

MODELE = os.environ.get("LANGEXTRACT_MODEL", "gemini-3-flash-preview")

# Un deuxième exemple, inventé, pour la variante « 2 exemples »
EXEMPLE_2 = lx.data.ExampleData(
    text=(
        'CONTRAT — PROJET "BÊTA"\n'
        "Emprunteur : GLOBEX SARL. Agent : BANQUE DU NORD S.A.\n"
        "Tranche Unique : 50 000 000 EUR, Prêt à Terme, maturité 36 mois.\n"
        "Marge initiale : 1,75%.\n"
        "Levier max 2026 : 3.50:1. Couverture intérêts min : 2.50:1.\n"
        "Seuil défaut croisé : 2 000 000 EUR."
    ),
    extractions=[
        lx.data.Extraction(extraction_class="nom_projet", extraction_text="BÊTA", attributes={}),
        lx.data.Extraction(extraction_class="emprunteur", extraction_text="GLOBEX SARL", attributes={}),
        lx.data.Extraction(extraction_class="agent", extraction_text="BANQUE DU NORD S.A.", attributes={}),
        lx.data.Extraction(
            extraction_class="facilite",
            extraction_text="Tranche Unique : 50 000 000 EUR, Prêt à Terme, maturité 36 mois.",
            attributes={"nom": "Tranche Unique", "montant": 50000000, "devise": "EUR", "type": "Prêt à Terme", "maturite_mois": 36},
        ),
        lx.data.Extraction(extraction_class="marge_initiale", extraction_text="1,75%", attributes={"valeur": 1.75}),
        lx.data.Extraction(extraction_class="covenant_levier", extraction_text="Levier max 2026 : 3.50:1", attributes={"annee": 2026, "ratio": 3.5}),
        lx.data.Extraction(extraction_class="covenant_couverture", extraction_text="2.50:1", attributes={"ratio": 2.5}),
        lx.data.Extraction(extraction_class="seuil_defaut_croise", extraction_text="2 000 000 EUR", attributes={"montant": 2000000, "devise": "EUR"}),
    ],
)

# Les 4 variantes testées : (label, exemples, passes, suffixe de cache)
VARIANTES = [
    ("1 exemple, 1 passe", [EXEMPLES_BASE[0]], 1, "_ex1_p1"),
    ("1 exemple, 2 passes", [EXEMPLES_BASE[0]], 2, "_ex1_p2"),
    ("2 exemples, 1 passe", [EXEMPLES_BASE[0], EXEMPLE_2], 1, "_ex2_p1"),
    ("2 exemples, 2 passes", [EXEMPLES_BASE[0], EXEMPLE_2], 2, "_ex2_p2"),
]


if __name__ == "__main__":
    console = Console()
    table = Table(title=f"Effet exemples / passes — contrat helice — {MODELE}")
    table.add_column("Variante")
    table.add_column("Score /100", justify="right")
    table.add_column("Temps (s)", justify="right")
    table.add_column("Champs OK", justify="right")

    for label, exs, passes, suffixe in VARIANTES:
        try:
            score, duree, ok, total = lancer_contrat(
                "helice", "test_datas.txt", "correct_outputs.json", MODELE,
                exemples=exs, passes=passes, suffixe_cache=suffixe,
            )
            table.add_row(label, f"{score:.1f}", f"{duree:.1f}" if duree is not None else "-", f"{ok}/{total}")
        except RuntimeError as e:
            print(f"  {label} : {e}")
            table.add_row(label, "erreur", "-", "-")

    console.print(table)
