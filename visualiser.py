# visualiser.py — On genere une visualisation HTML des extractions du contrat HÉLICE.
# Le resultat est mis en cache dans data/resultats/ : si le fichier existe deja,
# on recharge le cache au lieu de rappeler l'API (quotas gratuits faibles).

import os
import sys
import textwrap

import langextract as lx
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.environ.get("LANGEXTRACT_API_KEY")
MODEL_ID = os.environ.get("LANGEXTRACT_MODEL", "gemini-2.5-flash-lite")

if not API_KEY:
    sys.exit("❌  Clé API manquante : définis LANGEXTRACT_API_KEY dans le fichier .env.")

# On recharge le contrat de test
with open("data/test_datas.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

# Prompt et exemples : on recopie ceux de run_test.py pour extraire pareil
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

# On prepare le dossier qui garde les resultats
os.makedirs("data/resultats", exist_ok=True)
fichier_cache = os.path.join("data", "resultats", f"helice_{MODEL_ID}.jsonl")

if os.path.exists(fichier_cache):
    # On recharge le resultat deja sauvegarde : pas besoin de rappeler l'API
    print(f"Resultat deja en cache : {fichier_cache}")
else:
    print(f"Extraction en cours avec le modele {MODEL_ID} ...")
    result = lx.extract(
        text_or_documents=raw_text,
        prompt_description=prompt_description,
        examples=examples,
        model_id=MODEL_ID,
        api_key=API_KEY,
        extraction_passes=1,
    )
    # On sauvegarde le resultat pour ne pas rappeler l'API la prochaine fois
    lx.io.save_annotated_documents(
        [result],
        output_dir=os.path.join("data", "resultats"),
        output_name=f"helice_{MODEL_ID}.jsonl",
    )
    print(f"Resultat sauvegarde : {fichier_cache}")

# On genere le HTML : visualize sait relire le fichier JSONL tout seul
html = lx.visualize(fichier_cache)

fichier_html = os.path.join("data", "resultats", f"visualisation_helice_{MODEL_ID}.html")
with open(fichier_html, "w", encoding="utf-8") as f:
    f.write(html)

print(f"Visualisation HTML ecrite : {fichier_html}")
