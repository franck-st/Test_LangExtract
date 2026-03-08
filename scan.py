# scan.py — Idée : extraire d'un contrat SCANNÉ (une image) avec DeepSeek-OCR, puis LangExtract.
#
# Chaîne 100 % locale, aucun quota cloud :
#   1. On fabrique une image du contrat avec pillow (comme un scan imparfait).
#   2. On passe l'image à DeepSeek-OCR (modèle Ollama local) pour retrouver le texte.
#   3. On lance l'extraction LangExtract sur ce texte OCR avec le petit modèle local gemma3:4b.
#   4. On compare aux réponses attendues, comme pour les autres contrats.
#
# Si les fichiers existent déjà (image, texte OCR, cache d'extraction), on ne relance rien.

import base64
import os
import random
import time

import langextract as lx
import ollama
from PIL import Image, ImageDraw, ImageFont

from lancer_tous import lancer_contrat
from utils import calculate_similarity

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
FICHIER_SOURCE = os.path.join(DATA_DIR, "pret_simple.txt")
FICHIER_IMAGE = os.path.join(DATA_DIR, "pret_simple_scan.png")
FICHIER_OCR = os.path.join(DATA_DIR, "pret_simple_scan.txt")

OLLAMA_URL = "http://localhost:11434"
MODELE_OCR = "deepseek-ocr:latest"
PROMPT_OCR = "Free OCR."

# Prompt et exemple réduits pour le petit modèle local (comme dans essai_ollama.py)
PROMPT_EXTRACTION = (
    "Extrais du contrat : nom_projet, emprunteur, "
    "facilite (attributs nom, montant, devise, type, maturite_mois), marge_initiale. N'invente rien."
)

EXEMPLE_TEXTE = (
    'CONTRAT — PROJET "ALPHA"\n'
    "Emprunteur : ACME Corp SAS.\n"
    "Tranche A : 100 000 000 EUR, Prêt à Terme, maturité 60 mois.\n"
    "Marge initiale : 2,50%."
)

EXEMPLES = [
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


def fabriquer_image():
    # On dessine le texte du contrat sur une image blanche, avec une petite rotation
    # et quelques points gris : comme un vrai scan, imparfait.
    with open(FICHIER_SOURCE, encoding="utf-8") as f:
        lignes = f.read().splitlines()

    try:
        police = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 28)
    except OSError:
        police = ImageFont.load_default(size=28)

    # On mesure la ligne la plus large pour dimensionner l'image
    largeur_max = 0
    for ligne in lignes:
        largeur_max = max(largeur_max, police.getlength(ligne))
    largeur = int(largeur_max) + 80
    hauteur = len(lignes) * 40 + 80

    image = Image.new("RGB", (largeur, hauteur), "white")
    dessin = ImageDraw.Draw(image)
    y = 40
    for ligne in lignes:
        dessin.text((40, y), ligne, fill="black", font=police)
        y += 40

    # Petits défauts de scan : points gris puis rotation légère (graine fixe = reproductible)
    random.seed(42)
    for _ in range(300):
        x = random.randint(0, largeur - 1)
        y = random.randint(0, hauteur - 1)
        dessin.point((x, y), fill=(200, 200, 200))
    image = image.rotate(1, expand=True, fillcolor="white")

    image.save(FICHIER_IMAGE)
    print(f"Image du scan créée : {FICHIER_IMAGE} ({image.size[0]}x{image.size[1]})")


def lire_ocr():
    # On envoie l'image à DeepSeek-OCR via le client Ollama (local, timeout long car CPU).
    with open(FICHIER_IMAGE, "rb") as f:
        image_b64 = base64.b64encode(f.read()).decode()

    client = ollama.Client(host=OLLAMA_URL, timeout=600)
    reponse = client.generate(model=MODELE_OCR, prompt=PROMPT_OCR, images=[image_b64])
    texte = reponse["response"].strip()

    with open(FICHIER_OCR, "w", encoding="utf-8") as f:
        f.write(texte)
    return texte


def main():
    # 1. L'image du contrat (le « scan »)
    if not os.path.exists(FICHIER_IMAGE):
        fabriquer_image()
    else:
        print("Image déjà créée, on la réutilise.")

    # 2. L'OCR avec DeepSeek-OCR
    if not os.path.exists(FICHIER_OCR):
        print(f"OCR en cours avec {MODELE_OCR} (quelques minutes sur CPU) ...")
        t0 = time.time()
        texte_ocr = lire_ocr()
        print(f"OCR terminé en {time.time() - t0:.1f} s, {len(texte_ocr)} caractères.")
    else:
        with open(FICHIER_OCR, encoding="utf-8") as f:
            texte_ocr = f.read()
        print("Texte OCR déjà présent, on le réutilise.")

    # 3. Qualité de l'OCR : similarité avec le texte original
    with open(FICHIER_SOURCE, encoding="utf-8") as f:
        texte_original = f.read()
    simil = calculate_similarity(texte_original, texte_ocr)
    print(f"Similarité OCR vs texte original : {simil * 100:.1f} %")
    print("--- Début du texte OCR ---")
    print("\n".join(texte_ocr.splitlines()[:6]))
    print("--- Fin de l'aperçu ---")

    # 4. Extraction LangExtract sur le texte OCR, avec le modèle local gemma3:4b
    score, duree, ok, total = lancer_contrat(
        "pret_simple_scan",
        "pret_simple_scan.txt",
        "pret_simple_attendu.json",
        "gemma3:4b",
        model_url=OLLAMA_URL,
        timeout=600,
        num_ctx=4096,
        temperature=0,
        prompt=PROMPT_EXTRACTION,
        exemples=EXEMPLES,
    )
    print(f"Score extraction sur le scan : {score:.1f}/100 ({ok}/{total} champs, {duree} s)")
    print("À comparer avec le score sur le texte original : data/resultats/pret_simple_gemma3-4b.json")


if __name__ == "__main__":
    main()
