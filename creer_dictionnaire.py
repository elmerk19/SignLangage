"""Crée (ou complète) dictionnaire.csv : traduction de chaque mot du modèle en français et en arabe.

Exemples :
    python creer_dictionnaire.py --modele WLASL/resultats_gru_30mots_remplir/modele_gru.pt
    python creer_dictionnaire.py --labels WLASL/labels.csv --mots 100 --min-videos 6

Le fichier contient : mot_en, mot_fr, mot_ar, a_verifier, note.
- Les mots du petit lexique ci-dessous sont pré-remplis, avec a_verifier = oui.
- Les autres mots sont ajoutés avec des cases vides, à remplir à la main.
- Un mot déjà présent dans dictionnaire.csv n'est jamais écrasé : tu peux relancer sans rien perdre.
IMPORTANT : ces traductions sont des propositions. Elles doivent être relues par une personne
compétente avant d'être affichées dans l'application (voir le cahier des charges).
Le fichier s'ouvre correctement dans Excel (UTF-8 avec BOM).
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

# mot anglais : (français, arabe, note)
LEXIQUE = {
    "accident": ("accident", "حادث", ""),
    "appointment": ("rendez-vous", "موعد", ""),
    "argue": ("se disputer", "يتجادل", ""),
    "bad": ("mauvais", "سيئ", ""),
    "balance": ("équilibre", "توازن", "peut aussi vouloir dire « solde »"),
    "bed": ("lit", "سرير", ""),
    "before": ("avant", "قبل", ""),
    "bowling": ("bowling", "بولينغ", ""),
    "candy": ("bonbon", "حلوى", ""),
    "check": ("vérifier", "يتحقق", "peut aussi vouloir dire « chèque »"),
    "cold": ("froid", "بارد", ""),
    "computer": ("ordinateur", "حاسوب", ""),
    "cool": ("frais", "منعش", "ambigu : température (frais) ou « génial »"),
    "corn": ("maïs", "ذرة", ""),
    "cousin": ("cousin / cousine", "ابن العم / ابنة العم", ""),
    "doctor": ("médecin", "طبيب", ""),
    "drink": ("boire", "يشرب", ""),
    "go": ("aller", "يذهب", ""),
    "help": ("aider", "يساعد", ""),
    "hot": ("chaud", "ساخن", ""),
    "language": ("langue", "لغة", ""),
    "last": ("dernier", "الأخير", "peut aussi vouloir dire « durer »"),
    "letter": ("lettre", "رسالة", "ambigu : courrier ou lettre de l'alphabet"),
    "play": ("jouer", "يلعب", ""),
    "short": ("court / petit", "قصير", ""),
    "study": ("étudier", "يدرس", ""),
    "tall": ("grand", "طويل", ""),
    "thin": ("mince", "نحيف", ""),
    "trade": ("échanger", "يتاجر", ""),
    "what": ("quoi", "ماذا", ""),
    "who": ("qui", "من", ""),
}
COLONNES = ["mot_en", "mot_fr", "mot_ar", "a_verifier", "note"]


def mots_du_modele(chemin):
    import torch

    return list(torch.load(chemin, map_location="cpu", weights_only=False)["classes"])


def mots_des_labels(chemin, nb, min_videos):
    with open(chemin, encoding="utf-8") as f:
        compte = Counter(r["mot"] for r in csv.DictReader(f))
    return [m for m, n in compte.most_common() if n >= min_videos][:nb]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modele", help="fichier modele_gru.pt")
    p.add_argument("--labels", help="ou labels.csv, avec --mots et --min-videos")
    p.add_argument("--mots", type=int, default=30)
    p.add_argument("--min-videos", type=int, default=6)
    p.add_argument("--sortie", default="dictionnaire.csv")
    a = p.parse_args()
    if not (a.modele or a.labels):
        p.error("donne --modele ou --labels")
    mots = mots_du_modele(a.modele) if a.modele else mots_des_labels(a.labels, a.mots, a.min_videos)

    existant = {}
    if Path(a.sortie).exists():
        with open(a.sortie, encoding="utf-8-sig", newline="") as f:
            existant = {r["mot_en"]: r for r in csv.DictReader(f)}
    nouveaux = 0
    for m in mots:
        if m in existant:
            continue
        fr, ar, note = LEXIQUE.get(m, ("", "", "à traduire"))
        existant[m] = {"mot_en": m, "mot_fr": fr, "mot_ar": ar, "a_verifier": "oui", "note": note}
        nouveaux += 1
    with open(a.sortie, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLONNES)
        w.writeheader()
        w.writerows(existant.values())
    vides = sum(1 for r in existant.values() if not r["mot_fr"] or not r["mot_ar"])
    print(f"{a.sortie} : {len(existant)} mots ({nouveaux} ajoutés), {vides} à traduire à la main.")


if __name__ == "__main__":
    main()
