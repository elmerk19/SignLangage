"""Crée (ou complète) fiches.csv : une fiche par mot, utilisée par le dictionnaire, les leçons et le RAG.

Exemples :
    python creer_fiches.py --modele WLASL/resultats_gru_30mots_remplir/modele_gru.pt
    python creer_fiches.py --dictionnaire dictionnaire.csv --tous      # ajoute aussi les mots courants prévus

Colonnes : mot_en, mot_fr, mot_ar, definition_fr, categorie, niveau, langue, statut, source, note
- mot_fr / mot_ar viennent de dictionnaire.csv (ce que tu y as saisi est prioritaire) puis d'un petit lexique.
- definition_fr, categorie et niveau viennent d'un petit lexique rédigé pour ce projet.
- statut = a_valider pour tout : IMPORTANT, ces textes sont des propositions de l'équipe projet. Ils doivent être
  relus par une personne compétente, puis passés à « valide » (par un enseignant ou un admin, dans l'application).
- Une valeur déjà présente dans fiches.csv n'est jamais écrasée : tu peux relancer le script sans rien perdre.
- Mot inconnu du lexique : fiche créée avec les cases vides à remplir.
"""
import argparse
import csv
from pathlib import Path

from creer_dictionnaire import LEXIQUE

# mot anglais : (français, arabe, note)  -- mots courants en plus de ceux de creer_dictionnaire.py
EXTRA = {
    "yes": ("oui", "نعم", ""), "no": ("non", "لا", ""), "book": ("livre", "كتاب", ""), "chair": ("chaise", "كرسي", ""),
    "clothes": ("vêtements", "ملابس", ""), "dog": ("chien", "كلب", ""), "eat": ("manger", "يأكل", ""),
    "family": ("famille", "عائلة", ""), "father": ("père", "أب", ""), "mother": ("mère", "أم", ""),
    "brother": ("frère", "أخ", ""), "sister": ("sœur", "أخت", ""), "friend": ("ami / amie", "صديق", ""),
    "like": ("aimer", "يحب", "ambigu : « comme » ou « aimer »"), "love": ("amour / aimer", "حب", ""),
    "name": ("nom", "اسم", ""), "need": ("avoir besoin", "يحتاج", ""), "please": ("s'il vous plaît", "من فضلك", ""),
    "thank you": ("merci", "شكرا", ""), "want": ("vouloir", "يريد", ""), "water": ("eau", "ماء", ""),
    "work": ("travail / travailler", "عمل", ""), "school": ("école", "مدرسة", ""), "home": ("maison / chez soi", "منزل", ""),
    "happy": ("heureux", "سعيد", ""), "sad": ("triste", "حزين", ""),
}
# mot anglais : (définition en français, catégorie, niveau)
INFOS = {
    "accident": ("Événement imprévu qui cause des dégâts ou des blessures.", "santé et sécurité", "intermediaire"),
    "appointment": ("Heure fixée à l'avance pour rencontrer quelqu'un.", "vie quotidienne", "intermediaire"),
    "argue": ("Échanger des arguments opposés avec quelqu'un, se disputer.", "actions", "intermediaire"),
    "bad": ("Qui n'est pas bon, de mauvaise qualité.", "adjectifs", "debutant"),
    "balance": ("Position stable d'un corps ou état d'équilibre entre deux choses.", "general", "intermediaire"),
    "bed": ("Meuble sur lequel on dort.", "maison", "debutant"),
    "before": ("Qui se passe plus tôt dans le temps.", "temps", "debutant"),
    "bowling": ("Jeu où l'on lance une boule pour faire tomber des quilles.", "loisirs", "debutant"),
    "candy": ("Petite friandise sucrée.", "nourriture", "debutant"),
    "check": ("Contrôler quelque chose pour s'assurer qu'il est correct.", "actions", "intermediaire"),
    "cold": ("Qui a une température basse.", "adjectifs", "debutant"),
    "computer": ("Machine qui traite des informations, ordinateur.", "objets", "debutant"),
    "cool": ("Agréablement frais ; familièrement, très bien.", "adjectifs", "debutant"),
    "corn": ("Céréale dont on mange les grains, le maïs.", "nourriture", "debutant"),
    "cousin": ("Enfant de l'oncle ou de la tante.", "famille", "debutant"),
    "doctor": ("Personne qui soigne les malades, médecin.", "santé et sécurité", "debutant"),
    "drink": ("Avaler un liquide.", "actions", "debutant"),
    "go": ("Se déplacer d'un endroit à un autre.", "actions", "debutant"),
    "help": ("Aider quelqu'un en faisant quelque chose pour lui.", "actions", "debutant"),
    "hot": ("Qui a une température élevée.", "adjectifs", "debutant"),
    "language": ("Système de mots ou de signes utilisé pour communiquer.", "communication", "debutant"),
    "last": ("Qui vient en dernier, ou qui dure dans le temps.", "temps", "intermediaire"),
    "letter": ("Message écrit envoyé à quelqu'un, ou signe de l'alphabet.", "communication", "debutant"),
    "play": ("S'amuser avec un jeu, ou pratiquer un sport ou un instrument.", "actions", "debutant"),
    "short": ("De petite taille ou de courte durée.", "adjectifs", "debutant"),
    "study": ("Apprendre en lisant, en travaillant ou en s'exerçant.", "actions", "debutant"),
    "tall": ("De grande hauteur.", "adjectifs", "debutant"),
    "thin": ("Peu épais, mince.", "adjectifs", "debutant"),
    "trade": ("Échanger ou vendre des biens ; métier.", "actions", "intermediaire"),
    "what": ("Mot pour poser une question sur une chose.", "questions", "debutant"),
    "who": ("Mot pour poser une question sur une personne.", "questions", "debutant"),
    "yes": ("Mot pour répondre affirmativement.", "expressions", "debutant"),
    "no": ("Mot pour répondre négativement.", "expressions", "debutant"),
    "book": ("Ensemble de pages imprimées et reliées.", "objets", "debutant"),
    "chair": ("Siège avec un dossier, pour une personne.", "maison", "debutant"),
    "clothes": ("Ce que l'on porte pour couvrir le corps.", "objets", "debutant"),
    "dog": ("Animal domestique qui aboie, le chien.", "animaux", "debutant"),
    "eat": ("Mettre de la nourriture dans la bouche et l'avaler.", "actions", "debutant"),
    "family": ("Ensemble des personnes liées par la parenté.", "famille", "debutant"),
    "father": ("Parent de sexe masculin.", "famille", "debutant"),
    "mother": ("Parent de sexe féminin.", "famille", "debutant"),
    "brother": ("Garçon qui a les mêmes parents qu'une autre personne.", "famille", "debutant"),
    "sister": ("Fille qui a les mêmes parents qu'une autre personne.", "famille", "debutant"),
    "friend": ("Personne avec qui on a des liens d'affection.", "famille", "debutant"),
    "like": ("Trouver quelque chose agréable.", "actions", "debutant"),
    "love": ("Sentiment très fort d'affection.", "expressions", "debutant"),
    "name": ("Mot qui désigne une personne ou une chose.", "communication", "debutant"),
    "need": ("Avoir une nécessité de quelque chose.", "actions", "debutant"),
    "please": ("Formule de politesse pour demander quelque chose.", "expressions", "debutant"),
    "thank you": ("Formule pour remercier.", "expressions", "debutant"),
    "want": ("Avoir envie de quelque chose.", "actions", "debutant"),
    "water": ("Liquide transparent qu'on boit.", "nourriture", "debutant"),
    "work": ("Activité qu'on fait pour gagner sa vie ou accomplir une tâche.", "actions", "debutant"),
    "school": ("Lieu où l'on apprend.", "vie quotidienne", "debutant"),
    "home": ("Lieu où l'on habite.", "maison", "debutant"),
    "happy": ("Qui ressent de la joie.", "adjectifs", "debutant"),
    "sad": ("Qui ressent de la peine.", "adjectifs", "debutant"),
}
COLONNES = ["mot_en", "mot_fr", "mot_ar", "definition_fr", "categorie", "niveau", "langue", "statut", "source", "note"]
SOURCE = "Équipe projet (proposition, à valider)"


def lire_csv(chemin):
    if not Path(chemin).exists():
        return {}
    with open(chemin, encoding="utf-8-sig", newline="") as f:
        return {r["mot_en"]: r for r in csv.DictReader(f) if r.get("mot_en")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modele", help="modele_gru.pt : ajoute tous les mots que le modèle connaît")
    p.add_argument("--dictionnaire", default="dictionnaire.csv")
    p.add_argument("--sortie", default="fiches.csv")
    p.add_argument("--tous", action="store_true", help="ajoute aussi tous les mots du lexique intégré")
    p.add_argument("--wlasl", help="dossier WLASL (avec labels.csv) : ajoute TOUS les mots du dataset, traductions à compléter")
    a = p.parse_args()

    dico = lire_csv(a.dictionnaire)
    fiches = lire_csv(a.sortie)
    mots = list(dico)
    if a.modele:
        import torch

        mots += [str(m) for m in torch.load(a.modele, map_location="cpu", weights_only=False)["classes"]]
    if a.tous:
        mots += list(LEXIQUE) + list(EXTRA)
    mots_wlasl = []
    if a.wlasl:
        labels = Path(a.wlasl) / "labels.csv"
        if not labels.exists():
            raise SystemExit(f"{labels} introuvable : donne le dossier WLASL qui contient labels.csv.")
        with open(labels, encoding="utf-8", newline="") as f:
            mots_wlasl = sorted({r["mot"] for r in csv.DictReader(f) if r.get("mot")})
        mots += mots_wlasl
    mots_wlasl = set(mots_wlasl)
    mots += list(fiches)
    mots = list(dict.fromkeys(mots))
    if not mots:
        raise SystemExit("Aucun mot : donne --modele, un dictionnaire.csv existant ou --tous.")

    lexique = {**{m: v for m, v in LEXIQUE.items()}, **EXTRA}
    nouveaux = 0
    for m in mots:
        deja = fiches.get(m, {})
        d = dico.get(m, {})
        fr0, ar0, note0 = lexique.get(m, ("", "", ""))
        defi, cat, niv = INFOS.get(m, ("", "general", "debutant"))
        if m in mots_wlasl and m not in INFOS and m not in lexique and not d:
            cat, niv = "non_classe", "intermediaire"
            note0 = note0 or "Mot du dataset WLASL. Traduction et définition à compléter."
        if m not in fiches:
            nouveaux += 1

        def choisir(*valeurs):  # première valeur non vide : fiche existante > dictionnaire > lexique
            return next((v for v in valeurs if v), "")

        fiches[m] = {
            "mot_en": m,
            "mot_fr": choisir(deja.get("mot_fr"), d.get("mot_fr"), fr0),
            "mot_ar": choisir(deja.get("mot_ar"), d.get("mot_ar"), ar0),
            "definition_fr": choisir(deja.get("definition_fr"), defi),
            "categorie": choisir(deja.get("categorie"), cat),
            "niveau": choisir(deja.get("niveau"), niv),
            "langue": choisir(deja.get("langue"), "ASL"),
            "statut": choisir(deja.get("statut"), "a_valider"),
            "source": choisir(deja.get("source"), SOURCE),
            "note": choisir(deja.get("note"), d.get("note"), note0),
        }
    with open(a.sortie, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLONNES)
        w.writeheader()
        w.writerows(fiches.values())
    vides = [m for m, r in fiches.items() if not (r["mot_fr"] and r["mot_ar"] and r["definition_fr"])]
    print(f"{a.sortie} : {len(fiches)} fiches ({nouveaux} nouvelles).")
    if vides:
        print(f"{len(vides)} fiches incomplètes (traduction ou définition à saisir) : {', '.join(vides[:15])}{' ...' if len(vides) > 15 else ''}")
    print("Rappel : toutes les fiches sont « a_valider » tant qu'une personne compétente ne les a pas relues.")


if __name__ == "__main__":
    main()
