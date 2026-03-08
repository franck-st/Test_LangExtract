# essai_ollama.py — Essai avec un modèle local (Ollama), version adaptée.
#
# Historique réel :
# - 1re version (commit précédent) : modèle local sur le contrat HÉLICE avec le prompt
#   complet → « Ollama Model timed out (timeout=120) », puis des « null » du modèle sur
#   les classes difficiles qui font planter le parsing de langextract.
# - Version adaptée ci-dessous : contrat plus court (pret_simple.txt), prompt et exemple
#   réduits, URL Ollama précisée, timeout et contexte augmentés, température 0.
#   Ça marche : 4 extractions correctes en ~45 s sur CPU.

import langextract as lx

with open("data/pret_simple.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

# Prompt réduit pour le petit modèle local
prompt_description = (
    "Extrais du contrat : nom_projet, emprunteur, "
    "facilite (attributs nom, montant, devise, type, maturite_mois), marge_initiale. N'invente rien."
)

# Exemple réduit (4 extractions) calé sur le contrat simple
EXEMPLE_TEXTE = (
    'CONTRAT — PROJET "ALPHA"\n'
    "Emprunteur : ACME Corp SAS.\n"
    "Tranche A : 100 000 000 EUR, Prêt à Terme, maturité 60 mois.\n"
    "Marge initiale : 2,50%."
)

exemples = [
    lx.data.ExampleData(
        text=EXEMPLE_TEXTE,
        extractions=[
            lx.data.Extraction(extraction_class="nom_projet", extraction_text="ALPHA", attributes={}),
            lx.data.Extraction(extraction_class="emprunteur", extraction_text="ACME Corp SAS", attributes={}),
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
            lx.data.Extraction(extraction_class="marge_initiale", extraction_text="2,50%", attributes={"valeur": 2.50}),
        ],
    )
]

# Appel au modèle local : URL Ollama, timeout et contexte augmentés (CPU lent), température 0
result = lx.extract(
    text_or_documents=raw_text,
    prompt_description=prompt_description,
    examples=exemples,
    model_id="gemma3:4b",
    model_url="http://localhost:11434",
    language_model_params={"timeout": 600, "num_ctx": 4096, "temperature": 0},
    extraction_passes=1,
)

print("Nombre d'extractions :", len(result.extractions))
for ext in result.extractions:
    print("-", ext.extraction_class, "|", ext.extraction_text[:60], "| attrs:", ext.attributes)
