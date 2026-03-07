# appel_direct.py — On appelle Gemini DIRECTEMENT (sans LangExtract) avec un schéma pydantic,
# puis on compare le score obtenu à celui de LangExtract (depuis ses caches, sans rappel API).
# Question : LangExtract apporte-t-il quelque chose par rapport à un appel direct bien prompté ?

import json
import os
import time

from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel

from lancer_tous import lancer_contrat
from utils import compare_json

load_dotenv()

API_KEY = os.environ.get("LANGEXTRACT_API_KEY")
MODELE = os.environ.get("LANGEXTRACT_MODEL", "gemini-3-flash-preview")

if not API_KEY:
    raise SystemExit("Clé API manquante : définis LANGEXTRACT_API_KEY dans le fichier .env.")

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# Les contrats comparés : (nom, fichier texte, fichier réponses attendues)
CONTRATS = [
    ("helice", "test_datas.txt", "correct_outputs.json"),
    ("pret_simple", "pret_simple.txt", "pret_simple_attendu.json"),
]


# Le schéma pydantic demande à Gemini de renvoyer exactement cette structure
class Facilite(BaseModel):
    nom: str
    montant: int
    devise: str
    type: str
    maturite_mois: int


class Covenants(BaseModel):
    levier_max_2026: float | None = None
    levier_max_2027: float | None = None
    couverture_interets_min: float | None = None
    plafond_retraitements_ebitda_pct: float | None = None


class SeuilDefaut(BaseModel):
    montant: int | None = None
    devise: str | None = None


class Contrat(BaseModel):
    nom_projet: str
    emprunteur: str
    agent: str
    facilites: list[Facilite]
    marge_initiale_pct: float | None = None
    covenants: Covenants
    seuil_defaut_croise: SeuilDefaut


PROMPT = (
    "Extrais du contrat de crédit ci-dessous un JSON avec exactement cette structure : "
    "nom_projet, emprunteur, agent, facilites (liste d'objets nom, montant, devise, type, maturite_mois), "
    "marge_initiale_pct, covenants (levier_max_2026, levier_max_2027, couverture_interets_min, "
    "plafond_retraitements_ebitda_pct), seuil_defaut_croise (montant, devise). "
    "Utilise le texte exact du document. Contrat :\n\n"
)


def appel_direct(nom, fichier_txt, fichier_attendu):
    # On appelle Gemini directement, avec cache comme pour les autres scripts
    cache = os.path.join(DATA_DIR, "resultats", f"{nom}_direct_{MODELE}.json")
    with open(os.path.join(DATA_DIR, fichier_txt), encoding="utf-8") as f:
        raw_text = f.read()
    with open(os.path.join(DATA_DIR, fichier_attendu), encoding="utf-8") as f:
        attendu = json.load(f)

    if os.path.exists(cache):
        # On recharge le cache : pas d'appel API
        with open(cache, encoding="utf-8") as f:
            donnees = json.load(f)
        return donnees["score"], donnees.get("duree_secondes")

    client = genai.Client(api_key=API_KEY)
    t0 = time.time()
    reponse = client.models.generate_content(
        model=MODELE,
        contents=PROMPT + raw_text,
        config={"response_mime_type": "application/json", "response_schema": Contrat},
    )
    duree = round(time.time() - t0, 2)

    predicted = reponse.parsed.model_dump()
    score, details = compare_json(predicted, attendu)

    # On sauvegarde le cache : résultat + score + durée (jamais la réponse brute de l'API)
    with open(cache, "w", encoding="utf-8") as f:
        json.dump(
            {
                "contrat": nom,
                "modele": f"direct-{MODELE}",
                "score": round(score, 2),
                "duree_secondes": duree,
                "predicted_output": predicted,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    return score, duree


if __name__ == "__main__":
    for nom, fichier_txt, fichier_attendu in CONTRATS:
        # Score LangExtract depuis ses caches (aucun appel API)
        score_lx, duree_lx, _, _ = lancer_contrat(nom, fichier_txt, fichier_attendu, MODELE)
        # Score de l'appel direct (1 appel API la première fois, puis cache)
        score_direct, duree_direct = appel_direct(nom, fichier_txt, fichier_attendu)

        print(f"\n=== {nom} ===")
        print(f"  LangExtract   : {score_lx:.1f}/100" + (f" ({duree_lx} s)" if duree_lx else " (cache viz)"))
        print(f"  Appel direct  : {score_direct:.1f}/100 ({duree_direct} s)")
        if score_direct >= score_lx:
            print("  → sur ce contrat, l'appel direct fait aussi bien (ou mieux) que LangExtract.")
        else:
            print("  → sur ce contrat, LangExtract fait mieux que l'appel direct.")
