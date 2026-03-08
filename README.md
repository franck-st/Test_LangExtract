# Test_LangExtract

Mes essais avec LangExtract : extraire les clauses de contrats de crédit (inventés) et mesurer le résultat.

## Comment lancer

    uv venv --python 3.13.9 .venv
    uv pip install --python .venv --exclude-newer 2026-02-24 -r requirements.txt

Mettre sa clé dans `.env` (`LANGEXTRACT_API_KEY=...`), puis lancer les scripts avec `PYTHONIOENCODING=utf-8` devant (console Windows) :
- `lancer_tous.py` : tous les contrats, tableau des scores (cache dans `data/resultats/`, pas de rappel API)
- `run_test.py` : benchmark initial ; `visualiser.py` : HTML annoté ; `resume_champs.py` : scores par champ
- `essai_ollama.py`, `scan.py` : modèles locaux Ollama ; `appel_direct.py` : Gemini sans LangExtract
- `lire_pdf.py`, `effet_exemples.py`, `comparer_modeles.py` ; tests : `python -m pytest -q`

## Résultats (scores /100, exécutions réelles)

| Contrat | gemini-3-flash-preview | gemma3:4b (local) |
|---|---|---|
| helice | 97,1 | erreur (nulls) |
| pret_simple | 100,0 | 100,0 |
| avenant_marge | 100,0 | 50,0 |
| anglais | 100,0 | 58,4 |
| mal_mis_en_page | 100,0 | 56,1 |

Autres essais : PDF relu par pypdf → 100,0 ; image scannée → OCR DeepSeek-OCR (98,7 % du texte retrouvé) → 100,0.
Appel direct Gemini + schéma pydantic → 97,1 (helice) et 97,8 (pret_simple), soit autant que LangExtract.
2 exemples au lieu d'1 → 84,6 au lieu de 97,1 ; 2 passes → aucun gain. Rapport de février : 90,91.

## Ce que j'ai appris

1. Le wording compte : « Facilité de Prêt à Terme » vs « Prêt à Terme » coûte des points (champ `type` : 33 % de rappel).
2. Plus d'exemples n'est pas mieux : le 2e exemple dégrade le score, les passes supplémentaires ne gagnent rien.
3. Un modèle local 4B suffit sur un contrat court mais émet des `null` sur les gros ; avec Ollama, garder les contraintes de schéma activées.
4. LangExtract structure la sortie (extractions, citations, HTML) mais ne bat pas un appel direct bien schématisé sur le score.

## Ce qui ne marche pas encore

- gemma3:4b sur le gros contrat HÉLICE ; qwen3:4b trop lent sur CPU (mode thinking).
- Deux tranches de même nom s'écrasent dans la comparaison (limite connue de `utils.compare_json`).
