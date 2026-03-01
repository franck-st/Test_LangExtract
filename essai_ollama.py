# essai_ollama.py — Premier essai avec un modèle local (Ollama), version brute.
# On change juste le modèle dans l'appel, sans rien adapter d'autre.

import os
import textwrap

import langextract as lx
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.environ.get("LANGEXTRACT_API_KEY")

with open("data/test_datas.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

# Prompt et exemples recopiés de run_test.py
prompt_description = textwrap.dedent("""\
    Tu es un analyste financier spécialisé en crédit syndiqué.
    À partir du contrat de crédit fourni, extrais les informations clés.
    Pour chaque information, utilise le texte EXACT du document.
    Les classes d'extraction sont :
    - nom_projet : le nom de code du projet
    - emprunteur : la raison sociale de l'emprunteur
    - agent : la raison sociale de l'agent
    - facilite : chaque tranche de crédit (attributs: nom, montant, devise, type, maturite_mois)
    - marge_initiale : la marge initiale en pourcentage
    - covenant_levier : le ratio de levier max (attributs: annee, ratio)
    - covenant_couverture : le ratio min de couverture des intérêts
    - plafond_retraitements : le plafond de retraitements EBITDA en %
    - seuil_defaut_croise : le seuil du défaut croisé (attributs: montant, devise)
""")

EXAMPLE_TEXT = (
    'CONTRAT — PROJET "ALPHA"\n'
    "Emprunteur : ACME Corp SAS. Agent : BNP Paribas S.A.\n"
    "Tranche A : 100 000 000 EUR, Prêt à Terme, maturité 60 mois.\n"
    "Marge initiale : 2,50%.\n"
    "Levier max 2026 : 5.00:1. Levier max 2027 : 4.50:1.\n"
    "Couverture intérêts min : 3.00:1.\n"
    "Plafond retraitements EBITDA : 10%.\n"
    "Seuil défaut croisé : 5 000 000 EUR."
)

examples = [
    lx.data.ExampleData(
        text=EXAMPLE_TEXT,
        extractions=[
            lx.data.Extraction(
                extraction_class="nom_projet",
                extraction_text="ALPHA",
                attributes={},
            ),
            lx.data.Extraction(
                extraction_class="emprunteur",
                extraction_text="ACME Corp SAS",
                attributes={},
            ),
            lx.data.Extraction(
                extraction_class="agent",
                extraction_text="BNP Paribas S.A.",
                attributes={},
            ),
            lx.data.Extraction(
                extraction_class="facilite",
                extraction_text="Tranche A : 100 000 000 EUR, Prêt à Terme, maturité 60 mois.",
                attributes={
                    "nom": "Tranche A",
                    "montant": 100000000,
                    "devise": "EUR",
                    "type": "Prêt à Terme",
                    "maturite_mois": 60,
                },
            ),
            lx.data.Extraction(
                extraction_class="marge_initiale",
                extraction_text="2,50%",
                attributes={"valeur": 2.50},
            ),
            lx.data.Extraction(
                extraction_class="covenant_levier",
                extraction_text="Levier max 2026 : 5.00:1",
                attributes={"annee": 2026, "ratio": 5.0},
            ),
            lx.data.Extraction(
                extraction_class="covenant_levier",
                extraction_text="Levier max 2027 : 4.50:1",
                attributes={"annee": 2027, "ratio": 4.5},
            ),
            lx.data.Extraction(
                extraction_class="covenant_couverture",
                extraction_text="3.00:1",
                attributes={"ratio": 3.0},
            ),
            lx.data.Extraction(
                extraction_class="plafond_retraitements",
                extraction_text="10%",
                attributes={"valeur": 10.0},
            ),
            lx.data.Extraction(
                extraction_class="seuil_defaut_croise",
                extraction_text="5 000 000 EUR",
                attributes={"montant": 5000000, "devise": "EUR"},
            ),
        ],
    )
]

# On essaie avec le modèle local, comme on faisait avec Gemini
# Note après exécution : ça casse avec « Ollama Model timed out (timeout=120) ».
# Le modèle local sur CPU met plus de 120 s à répondre avec ce gros prompt.
# Warning aussi : « API key provided for localhost Ollama instance » (inutile en local).
result = lx.extract(
    text_or_documents=raw_text,
    prompt_description=prompt_description,
    examples=examples,
    model_id="gemma3:4b",
    api_key=API_KEY,
    extraction_passes=1,
)

print("Nombre d'extractions :", len(result.extractions))
for ext in result.extractions:
    print("-", ext.extraction_class, "|", ext.extraction_text[:60])
