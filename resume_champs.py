# resume_champs.py — On résume les scores PAR CHAMP (précision et rappel) en relisant
# les caches de data/resultats/ : aucun appel API, on ne fait que relire les fichiers.
#
# Définitions, calculées sur l'ensemble des runs en cache :
# - rappel d'un champ = part des runs où le champ est correct, parmi ceux où il est attendu ;
# - précision d'un champ = part des runs où il est correct, parmi ceux où le modèle a produit une valeur.
# « correct » veut dire match == 1, comme le compteur « Champs OK » de compare_json.

import json
import os
import re

import langextract as lx
import pandas as pd
from sklearn.metrics import precision_score, recall_score

from lancer_tous import DATA_DIR, en_dict, reconstruire
from utils import compare_json

RESULTATS_DIR = os.path.join(DATA_DIR, "resultats")

# On associe chaque contrat à son fichier de réponses attendues
ATTENDUS = {
    "helice": "correct_outputs.json",
    "pret_simple": "pret_simple_attendu.json",
    "pret_simple_pdf": "pret_simple_attendu.json",
    "pret_simple_scan": "pret_simple_attendu.json",
    "avenant_marge": "avenant_marge_attendu.json",
    "anglais": "contrat_anglais_attendu.json",
    "mal_mis_en_page": "contrat_mal_mis_en_page_attendu.json",
}


def nom_champ_simple(cle):
    # On remplace le nom de la tranche par « * » pour regrouper les champs pareil
    # (ex. : « facilites.Prêt Unique.montant » et « facilites.Tranche A.montant »
    # deviennent tous les deux « facilites.*.montant »)
    return re.sub(r"^(facilites)\.[^.]+\.", r"\1.*.", cle)


def predit_depuis_cache(cache, fichier):
    # On reconstruit le JSON prédit selon la forme du cache (3 formes existantes)
    if "predicted_output" in cache:
        # Cache d'appel direct (appel_direct.py) : le JSON est déjà reconstruit
        return cache["predicted_output"]
    if "extractions" in cache:
        return reconstruire(cache["extractions"])
    if fichier.endswith(".jsonl"):
        # Cache de visualisation (visualiser.py) : on recharge les extractions du JSONL
        docs = list(lx.io.load_annotated_documents_jsonl(fichier, show_progress=False))
        return reconstruire([en_dict(e) for e in docs[0].extractions])
    return None


def main():
    lignes = []
    for fichier in sorted(os.listdir(RESULTATS_DIR)):
        if not (fichier.endswith(".json") or fichier.endswith(".jsonl")):
            continue
        chemin = os.path.join(RESULTATS_DIR, fichier)

        if fichier.endswith(".jsonl"):
            cache = {}
        else:
            with open(chemin, encoding="utf-8") as f:
                cache = json.load(f)

        contrat = cache.get("contrat", "")
        if fichier.endswith(".jsonl"):
            # Le cache viz ne contient pas le nom du contrat : on le déduit du nom de fichier
            contrat = fichier.split("_")[0]
        if contrat not in ATTENDUS:
            print(f"  {fichier} : contrat « {contrat} » inconnu, on ignore.")
            continue

        with open(os.path.join(DATA_DIR, ATTENDUS[contrat]), encoding="utf-8") as f:
            attendu = json.load(f)

        predit = predit_depuis_cache(cache, chemin)
        if predit is None:
            print(f"  {fichier} : forme de cache non reconnue, on ignore.")
            continue

        score, details = compare_json(predit, attendu)
        run = fichier.rsplit(".", 1)[0]
        for cle, val_vrai, val_predit, match in details:
            lignes.append({
                "run": run,
                "champ": nom_champ_simple(cle),
                "correct": 1 if match == 1 else 0,
                "produit": 0 if val_predit in (None, "") else 1,
            })
        print(f"  {fichier} : score {score:.1f} relu (contrat {contrat}).")

    df = pd.DataFrame(lignes)

    # On calcule la précision et le rappel par champ avec scikit-learn
    resultats = []
    for champ, groupe in df.groupby("champ"):
        y_attendu = [1] * len(groupe)  # le champ est attendu dans tous ces runs
        rappel = recall_score(y_attendu, groupe["correct"])
        precision = precision_score(groupe["correct"], groupe["produit"], zero_division=0)
        resultats.append({
            "champ": champ,
            "runs": len(groupe),
            "rappel_pct": round(rappel * 100, 1),
            "precision_pct": round(precision * 100, 1),
        })

    resume = pd.DataFrame(resultats).sort_values(["rappel_pct", "champ"])
    print("\nRésumé par champ (tous les runs en cache, du plus faible au plus fort rappel) :")
    print(resume.to_string(index=False))

    # On sauvegarde le tableau pour le garder
    sortie = os.path.join(RESULTATS_DIR, "resume_champs.csv")
    resume.to_csv(sortie, index=False)
    print(f"\nTableau sauvegardé : {sortie}")


if __name__ == "__main__":
    main()
