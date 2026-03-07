# lire_pdf.py — On lit un contrat en PDF avec pypdf, puis on lance l'extraction LangExtract
# sur le texte extrait, et on compare le score à celui obtenu depuis le fichier .txt (cache).

import json
import os
import time

import langextract as lx
from dotenv import load_dotenv
from pypdf import PdfReader

from lancer_tous import DATA_DIR, en_dict, examples, prompt_description, reconstruire
from utils import compare_json

load_dotenv()

API_KEY = os.environ.get("LANGEXTRACT_API_KEY")
MODELE = os.environ.get("LANGEXTRACT_MODEL", "gemini-3-flash-preview")

if not API_KEY:
    raise SystemExit("Clé API manquante : définis LANGEXTRACT_API_KEY dans le fichier .env.")

FICHIER_PDF = os.path.join(DATA_DIR, "pret_simple.pdf")
CACHE = os.path.join(DATA_DIR, "resultats", f"pret_simple_pdf_{MODELE}.json")

# On extrait le texte du PDF
reader = PdfReader(FICHIER_PDF)
texte_pdf = "\n".join(page.extract_text() for page in reader.pages)
print(f"PDF : {len(reader.pages)} page(s), {len(texte_pdf)} caractères extraits")
print("Aperçu :", texte_pdf[:150].replace("\n", " | "))
print("Métadonnées :", reader.metadata)

with open(os.path.join(DATA_DIR, "pret_simple_attendu.json"), encoding="utf-8") as f:
    attendu = json.load(f)

if os.path.exists(CACHE):
    # On recharge le cache : pas d'appel API
    with open(CACHE, encoding="utf-8") as f:
        donnees = json.load(f)
    score, duree = donnees["score"], donnees.get("duree_secondes")
else:
    t0 = time.time()
    result = lx.extract(
        text_or_documents=texte_pdf,
        prompt_description=prompt_description,
        examples=examples,
        model_id=MODELE,
        api_key=API_KEY,
        extraction_passes=1,
    )
    duree = round(time.time() - t0, 2)
    predicted = reconstruire([en_dict(e) for e in result.extractions])
    score, details = compare_json(predicted, attendu)
    with open(CACHE, "w", encoding="utf-8") as f:
        json.dump(
            {
                "contrat": "pret_simple_pdf",
                "modele": MODELE,
                "score": round(score, 2),
                "duree_secondes": duree,
                "extractions": [en_dict(e) for e in result.extractions],
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

print(f"\nScore extraction depuis le PDF : {score:.1f}/100 ({duree} s)")

# Comparaison avec le score obtenu depuis le fichier .txt (cache du commit 11)
cache_txt = os.path.join(DATA_DIR, "resultats", f"pret_simple_{MODELE}.json")
if os.path.exists(cache_txt):
    with open(cache_txt, encoding="utf-8") as f:
        donnees_txt = json.load(f)
    print(f"Score depuis le fichier .txt (cache) : {donnees_txt['score']:.1f}/100 ({donnees_txt['duree_secondes']} s)")
