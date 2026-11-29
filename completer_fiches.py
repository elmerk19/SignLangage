"""Propose automatiquement le français, l'arabe et une définition pour les fiches incomplètes de fiches.csv.

Exemples :
    python completer_fiches.py --llm ollama --modele qwen2.5:7b          # sur ton PC (lent sans GPU)
    set GROQ_API_KEY=...        puis       python completer_fiches.py --llm groq     # rapide, en ligne

- Seuls les champs VIDES sont remplis. Ce que tu as déjà écrit n'est jamais écrasé.
- Chaque fiche remplie garde le statut « a_valider » et une note « proposition automatique ».
  Un LLM se trompe, surtout en arabe : une personne compétente doit relire avant de passer à « valide ».
- Le fichier est sauvegardé après chaque lot : tu peux arrêter (Ctrl+C) et relancer, ça reprend là où c'était.
- Avec Groq, seuls des mots isolés sont envoyés (pas de vidéo, pas de donnée personnelle).
"""
import argparse
import csv
import json
import os
import sys
import urllib.error
import urllib.request

NOTE_AUTO = "Proposition automatique ({}), à valider."
CONSIGNE = (
    "Tu aides à créer un dictionnaire de langue des signes (ASL). Pour chaque mot anglais de la liste, donne : "
    "mot_fr (traduction française courante, un seul mot ou une courte expression), mot_ar (traduction en arabe standard), "
    "definition_fr (une phrase simple en français, sans parler du geste). Si un mot est ambigu, choisis le sens le plus courant. "
    "Réponds UNIQUEMENT avec un objet JSON de la forme "
    '{"fiches": [{"mot_en": "...", "mot_fr": "...", "mot_ar": "...", "definition_fr": "..."}]} '
    "avec exactement les mêmes mot_en que dans la liste."
)


def appeler(llm, modele, mots, url_ollama):
    messages = [{"role": "system", "content": CONSIGNE}, {"role": "user", "content": json.dumps(mots, ensure_ascii=False)}]
    if llm == "ollama":
        url = url_ollama.rstrip("/") + "/api/chat"
        corps = {"model": modele, "messages": messages, "stream": False, "format": "json", "options": {"temperature": 0}}
        entetes, delai = {}, 600
        extraire = lambda r: r["message"]["content"]
    else:
        cle = os.environ.get("GROQ_API_KEY") or os.environ.get("SIGNLANGAGE_GROQ_CLE")
        if not cle:
            raise SystemExit("Clé Groq absente : définis GROQ_API_KEY.")
        url = "https://api.groq.com/openai/v1/chat/completions"
        corps = {"model": modele, "messages": messages, "temperature": 0, "response_format": {"type": "json_object"}}
        entetes, delai = {"Authorization": f"Bearer {cle}"}, 120
        extraire = lambda r: r["choices"][0]["message"]["content"]
    req = urllib.request.Request(url, data=json.dumps(corps).encode("utf-8"), method="POST",
                                 headers={"Content-Type": "application/json", **entetes})
    with urllib.request.urlopen(req, timeout=delai) as rep:
        return json.loads(extraire(json.loads(rep.read().decode("utf-8"))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fiches", default="fiches.csv")
    p.add_argument("--llm", choices=["ollama", "groq"], default="ollama")
    p.add_argument("--modele", help="ollama : qwen2.5:7b (conseillé pour l'arabe) ou llama3.2:3b (plus rapide). groq : llama-3.3-70b-versatile")
    p.add_argument("--lot", type=int, default=10, help="mots par requête")
    p.add_argument("--max", type=int, default=0, help="s'arrête après N mots (0 = tous)")
    p.add_argument("--url-ollama", default=os.environ.get("SIGNLANGAGE_OLLAMA_URL", "http://localhost:11434"))
    a = p.parse_args()
    modele = a.modele or ("qwen2.5:7b" if a.llm == "ollama" else "llama-3.3-70b-versatile")

    with open(a.fiches, encoding="utf-8-sig", newline="") as f:
        lecteur = csv.DictReader(f)
        colonnes = lecteur.fieldnames
        fiches = list(lecteur)
    a_faire = [r for r in fiches if not (r["mot_fr"] and r["mot_ar"] and r["definition_fr"])]
    if a.max:
        a_faire = a_faire[: a.max]
    print(f"{len(a_faire)} fiches à compléter avec {a.llm} ({modele}).")
    par_mot = {r["mot_en"]: r for r in fiches}
    faits = ratés = 0
    for i in range(0, len(a_faire), a.lot):
        lot = [r["mot_en"] for r in a_faire[i : i + a.lot]]
        try:
            rep = appeler(a.llm, modele, lot, a.url_ollama)
            propositions = {x["mot_en"]: x for x in rep["fiches"] if isinstance(x, dict) and x.get("mot_en") in lot}
        except (urllib.error.URLError, KeyError, ValueError, TypeError, TimeoutError) as e:
            print(f"  lot {i // a.lot + 1} ignoré ({type(e).__name__}: {e})", file=sys.stderr)
            ratés += len(lot)
            continue
        for mot, x in propositions.items():
            r, modifie = par_mot[mot], False
            for champ in ("mot_fr", "mot_ar", "definition_fr"):
                v = str(x.get(champ) or "").strip()
                if v and not r[champ]:
                    r[champ], modifie = v, True
            if modifie:
                r["statut"] = "a_valider"
                r["note"] = (r.get("note") or "").replace("Traduction et définition à compléter.", "").strip()
                if NOTE_AUTO.split("(")[0] not in (r.get("note") or ""):
                    r["note"] = ((r.get("note") or "") + " " + NOTE_AUTO.format(modele)).strip()
                faits += 1
        ratés += len(lot) - len(propositions)
        with open(a.fiches, "w", encoding="utf-8-sig", newline="") as f:  # sauvegarde après chaque lot
            w = csv.DictWriter(f, fieldnames=colonnes)
            w.writeheader()
            w.writerows(fiches)
        print(f"  {min(i + a.lot, len(a_faire))}/{len(a_faire)}  ({faits} fiches remplies, {ratés} mots sans réponse)")
    print(f"Terminé : {faits} fiches remplies, {ratés} mots sans réponse (relance le script pour réessayer).")
    print("Rappel : ce sont des propositions. Fais-les relire avant de les passer à « valide ».")


if __name__ == "__main__":
    main()
