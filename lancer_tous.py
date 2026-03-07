# lancer_tous.py — On lance l'extraction sur tous les contrats de test et on affiche un tableau des scores.
# Les resultats sont mis en cache dans data/resultats/<contrat>_<modele>.json :
# si le cache existe, on ne rappelle pas l'API (quotas gratuits faibles).

import json
import os
import re
import sys
import textwrap
import time

import langextract as lx
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from utils import compare_json, ajouter_facilite

load_dotenv()

API_KEY = os.environ.get("LANGEXTRACT_API_KEY")
MODEL_ID = os.environ.get("LANGEXTRACT_MODEL", "gemini-3-flash-preview")

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# La liste des contrats de test : (fichier texte, fichier réponses attendues, nom court)
CONTRATS = [
    ("test_datas.txt", "correct_outputs.json", "helice"),
    ("pret_simple.txt", "pret_simple_attendu.json", "pret_simple"),
    ("avenant_marge.txt", "avenant_marge_attendu.json", "avenant_marge"),
    ("contrat_anglais.txt", "contrat_anglais_attendu.json", "anglais"),
    ("contrat_mal_mis_en_page.txt", "contrat_mal_mis_en_page_attendu.json", "mal_mis_en_page"),
]


# --- Petites fonctions de parsing (recopiées de run_test.py) ---

def _to_number(val):
    # On convertit une valeur en int ou float si possible
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return val
    try:
        s = str(val).replace(" ", "").replace(",", ".")
        return int(s) if "." not in s else float(s)
    except (ValueError, TypeError):
        return None


def _parse_pct(text):
    # On extrait un pourcentage d'une chaîne comme '3,25%' ou '15%'
    m = re.search(r"(\d+[.,]?\d*)\s*%", text)
    if m:
        return float(m.group(1).replace(",", "."))
    return None


def _parse_ratio(text):
    # On extrait un ratio d'une chaîne comme '4.50:1' ou '4,00:1'
    m = re.search(r"(\d+[.,]?\d*)\s*:\s*1", text)
    if m:
        return float(m.group(1).replace(",", "."))
    return None


def _parse_maturite(text):
    # On extrait une maturité en mois depuis un texte comme '84 mois'
    m = re.search(r"(\d+)\s*mois", text)
    if m:
        return int(m.group(1))
    return None


def _parse_montant(text):
    # On extrait un montant depuis un texte comme '250 000 000' ou '10 000 000'
    m = re.search(r"([\d][\d\s.,]*[\d])", text)
    if m:
        s = m.group(1).replace(" ", "").replace(".", "").replace(",", "")
        try:
            return int(s)
        except ValueError:
            return None
    return None


# --- Prompt et exemples (recopiés de run_test.py pour extraire pareil) ---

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


def en_dict(ext):
    # On met chaque extraction sous forme de dict pour manipuler pareil partout
    return {
        "extraction_class": ext.extraction_class,
        "extraction_text": ext.extraction_text,
        "attributes": ext.attributes or {},
    }


def reconstruire(extractions):
    # On reconstruit le JSON prédictif à partir des extractions (comme run_test.py)
    predicted = {
        "nom_projet": None,
        "emprunteur": None,
        "agent": None,
        "facilites": [],
        "marge_initiale_pct": None,
        "covenants": {
            "levier_max_2026": None,
            "levier_max_2027": None,
            "couverture_interets_min": None,
            "plafond_retraitements_ebitda_pct": None,
        },
        "seuil_defaut_croise": {"montant": None, "devise": None},
    }

    for ext in extractions:
        cls = ext["extraction_class"]
        txt = ext["extraction_text"]
        attrs = ext["attributes"]

        if cls == "nom_projet":
            predicted["nom_projet"] = txt.strip().strip('"')

        elif cls == "emprunteur":
            predicted["emprunteur"] = txt.strip()

        elif cls == "agent":
            predicted["agent"] = txt.strip()

        elif cls == "facilite":
            montant = _to_number(attrs.get("montant"))
            if montant is None:
                montant = _parse_montant(txt)
            maturite = _to_number(attrs.get("maturite_mois"))
            if maturite is None:
                maturite = _parse_maturite(txt)
            fac = {
                "nom": attrs.get("nom", ""),
                "montant": montant,
                "devise": attrs.get("devise", ""),
                "type": attrs.get("type", ""),
                "maturite_mois": maturite,
            }
            ajouter_facilite(predicted["facilites"], fac)

        elif cls == "marge_initiale":
            val = _to_number(attrs.get("valeur"))
            if val is None:
                val = _parse_pct(txt)
            predicted["marge_initiale_pct"] = val

        elif cls == "covenant_levier":
            annee = _to_number(attrs.get("annee"))
            ratio = _to_number(attrs.get("ratio"))
            if ratio is None:
                ratio = _parse_ratio(txt)
            if annee is not None and ratio is not None:
                annee = int(annee)
                if annee == 2026:
                    predicted["covenants"]["levier_max_2026"] = ratio
                elif annee == 2027:
                    predicted["covenants"]["levier_max_2027"] = ratio

        elif cls == "covenant_couverture":
            val = _to_number(attrs.get("ratio"))
            if val is None:
                val = _parse_ratio(txt)
            predicted["covenants"]["couverture_interets_min"] = val

        elif cls == "plafond_retraitements":
            val = _to_number(attrs.get("valeur"))
            if val is None:
                val = _parse_pct(txt)
            predicted["covenants"]["plafond_retraitements_ebitda_pct"] = val

        elif cls == "seuil_defaut_croise":
            montant = _to_number(attrs.get("montant"))
            if montant is None:
                montant = _parse_montant(txt)
            devise = attrs.get("devise", "")
            if not devise:
                m = re.search(r"\b(EUR|USD|GBP|CHF)\b", txt)
                devise = m.group(1) if m else ""
            predicted["seuil_defaut_croise"]["montant"] = montant
            predicted["seuil_defaut_croise"]["devise"] = devise

    return predicted


def lancer_contrat(nom, fichier_txt, fichier_attendu, model_id, model_url=None, timeout=None, num_ctx=None, temperature=None, prompt=None, exemples=None, passes=1, suffixe_cache=""):
    # On lance un contrat : cache d'abord, sinon appel. Retourne (score, duree, ok, total).
    # model_url / timeout / num_ctx / temperature / prompt / exemples servent aux modèles locaux (Ollama).
    # passes et suffixe_cache servent aux variantes de test (ex. : effet du nombre de passes).
    if not API_KEY and model_url is None:
        sys.exit("Clé API manquante : définis LANGEXTRACT_API_KEY dans le fichier .env.")

    # On surcharge le prompt et les exemples si besoin (petits modèles locaux)
    prompt = prompt if prompt is not None else prompt_description
    exemples = exemples if exemples is not None else examples

    # On assainit le nom du modèle pour les fichiers (« : » est interdit sous Windows)
    modele_fichier = model_id.replace(":", "-")
    cache = os.path.join(DATA_DIR, "resultats", f"{nom}_{modele_fichier}{suffixe_cache}.json")
    cache_viz = os.path.join(DATA_DIR, "resultats", f"{nom}_{modele_fichier}{suffixe_cache}.jsonl")

    with open(os.path.join(DATA_DIR, fichier_txt), encoding="utf-8") as f:
        raw_text = f.read()
    with open(os.path.join(DATA_DIR, fichier_attendu), encoding="utf-8") as f:
        attendu = json.load(f)

    duree = None
    a_sauvegarder = False

    if os.path.exists(cache):
        # On recharge le cache : pas d'appel API
        with open(cache, encoding="utf-8") as f:
            donnees = json.load(f)
        extractions = donnees["extractions"]
        duree = donnees.get("duree_secondes")
    elif os.path.exists(cache_viz):
        # On réutilise le cache de visualisation : pas d'appel API non plus
        docs = list(lx.io.load_annotated_documents_jsonl(cache_viz, show_progress=False))
        extractions = [en_dict(e) for e in docs[0].extractions]
    else:
        # Appel (API cloud ou modèle local), une requête à la fois
        print(f"  Appel pour {nom} ({model_id}) ...")
        t0 = time.time()
        kwargs = {}
        if model_url is None:
            kwargs["api_key"] = API_KEY
        else:
            kwargs["model_url"] = model_url
        params = {}
        if timeout is not None:
            params["timeout"] = timeout
        if num_ctx is not None:
            params["num_ctx"] = num_ctx
        if temperature is not None:
            params["temperature"] = temperature
        if params:
            kwargs["language_model_params"] = params
        try:
            result = lx.extract(
                text_or_documents=raw_text,
                prompt_description=prompt,
                examples=exemples,
                model_id=model_id,
                extraction_passes=passes,
                **kwargs,
            )
        except Exception as e:
            # Attrape aussi les ValueError du resolver (modèle local qui renvoie des « null »)
            if "429" in str(e):
                raise RuntimeError(f"Quota atteint (429) sur {nom} : attends un peu puis relance, les contrats déjà faits sont en cache.")
            raise RuntimeError(f"Erreur sur {nom} ({model_id}) : {type(e).__name__}: {e}")
        duree = round(time.time() - t0, 2)
        extractions = [en_dict(e) for e in result.extractions]
        a_sauvegarder = True

    predicted = reconstruire(extractions)
    score, details = compare_json(predicted, attendu)
    ok = sum(1 for *_, s in details if s == 1)

    if a_sauvegarder:
        # On sauvegarde le cache : extractions + score + durée (jamais la réponse brute de l'API)
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        with open(cache, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "contrat": nom,
                    "modele": model_id,
                    "score": round(score, 2),
                    "duree_secondes": duree,
                    "extractions": extractions,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

    return score, duree, ok, len(details)


if __name__ == "__main__":
    console = Console()
    table = Table(title=f"Benchmark LangExtract — modèle {MODEL_ID}")
    table.add_column("Contrat")
    table.add_column("Score /100", justify="right")
    table.add_column("Temps (s)", justify="right")
    table.add_column("Champs OK", justify="right")

    for fichier_txt, fichier_attendu, nom in CONTRATS:
        try:
            score, duree, ok, total = lancer_contrat(nom, fichier_txt, fichier_attendu, MODEL_ID)
            table.add_row(
                nom,
                f"{score:.1f}",
                f"{duree:.1f}" if duree is not None else "-",
                f"{ok}/{total}",
            )
        except RuntimeError as e:
            print(f"  {nom} : {e}")
            table.add_row(nom, "erreur", "-", "-")

    console.print(table)
