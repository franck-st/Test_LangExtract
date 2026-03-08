# comparer_modeles.py — On compare Gemini (cloud) et un modèle local Ollama sur les contrats de test.
# Le modèle cloud est déjà en cache (commit 11) : seuls les appels locaux coûtent du temps CPU.
# Note honnête : la colonne locale utilise un prompt et un exemple réduits (voir essai_ollama.py),
# car le petit modèle local ne tient pas le prompt complet (il renvoie des « null » qui font planter
# le parsing). Les contrats où même le prompt réduit échoue affichent « erreur ».

import langextract as lx
from rich.console import Console
from rich.table import Table

from lancer_tous import CONTRATS, lancer_contrat

MODELE_CLOUD = "gemini-3-flash-preview"
MODELE_LOCAL = "gemma3:4b"

# Paramètres qui marchent pour le petit modèle local (voir essai_ollama.py)
PARAMS_LOCAUX = dict(model_url="http://localhost:11434", timeout=600, num_ctx=4096, temperature=0)
PROMPT_LOCAL = (
    "Extrais du contrat : nom_projet, emprunteur, "
    "facilite (attributs nom, montant, devise, type, maturite_mois), marge_initiale. N'invente rien."
)

EXEMPLE_LOCAL = lx.data.ExampleData(
    text=('CONTRAT — PROJET "ALPHA"\nEmprunteur : ACME Corp SAS.\n'
          "Tranche A : 100 000 000 EUR, Prêt à Terme, maturité 60 mois.\nMarge initiale : 2,50%."),
    extractions=[
        lx.data.Extraction(extraction_class="nom_projet", extraction_text="ALPHA", attributes={}),
        lx.data.Extraction(extraction_class="emprunteur", extraction_text="ACME Corp SAS", attributes={}),
        lx.data.Extraction(
            extraction_class="facilite",
            extraction_text="Tranche A : 100 000 000 EUR, Prêt à Terme, maturité 60 mois.",
            attributes={"nom": "Tranche A", "montant": 100000000, "devise": "EUR", "type": "Prêt à Terme", "maturite_mois": 60},
        ),
        lx.data.Extraction(extraction_class="marge_initiale", extraction_text="2,50%", attributes={"valeur": 2.50}),
    ],
)


def formater(score):
    # On affiche « erreur » quand l'appel a échoué (ex. : nulls du modèle local)
    return f"{score:.1f}" if score is not None else "erreur"


if __name__ == "__main__":
    console = Console()
    table = Table(title="Comparaison Gemini cloud et Ollama local (prompt réduit pour le local)")
    table.add_column("Contrat")
    table.add_column("Score cloud /100", justify="right")
    table.add_column("Score local /100", justify="right")
    table.add_column("Temps local (s)", justify="right")

    for fichier_txt, fichier_attendu, nom in CONTRATS:
        try:
            score_cloud, _, _, _ = lancer_contrat(nom, fichier_txt, fichier_attendu, MODELE_CLOUD)
        except RuntimeError:
            score_cloud = None
        try:
            score_local, duree_local, _, _ = lancer_contrat(
                nom, fichier_txt, fichier_attendu, MODELE_LOCAL,
                prompt=PROMPT_LOCAL, exemples=[EXEMPLE_LOCAL], **PARAMS_LOCAUX,
            )
        except RuntimeError:
            score_local, duree_local = None, None
        table.add_row(
            nom,
            formater(score_cloud),
            formater(score_local),
            f"{duree_local:.1f}" if duree_local is not None else "-",
        )

    console.print(table)
