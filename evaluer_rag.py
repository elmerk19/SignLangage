"""Évalue l'assistant RAG et choisit son seuil d'abstention.

On pose des questions dont on connaît la bonne fiche (ou qui n'ont aucune réponse : hors sujet), puis on mesure :
- recall@1 / recall@3 : la bonne fiche est-elle la première / parmi les 3 premières trouvées ?
- pour chaque seuil : réponses correctes, faux refus (une réponse existait mais l'assistant s'abstient),
  abstentions correctes sur les questions hors sujet (« je ne sais pas » au lieu d'inventer).
Le seuil retenu est écrit dans rag_seuil.json ; rag.py le lit ensuite automatiquement.

Exemples :
    python evaluer_rag.py                                  # fiches.csv, docs/, WLASL/
    python evaluer_rag.py --embed multilingue              # avec embeddings (sentence-transformers)
    python evaluer_rag.py --rejet-faux-refus 0.05          # tolérer 5 % de faux refus au maximum
Les questions sont écrites dans questions_rag.csv (colonnes : question, attendu, type). Tu peux les modifier et en
ajouter : attendu = fiche:<mot> ou doc:<nom_du_fichier> ou ABSTENTION. Si le fichier existe, il est utilisé tel quel.
Limite : les questions sont générées à partir des fiches elles-mêmes, donc le résultat est plutôt optimiste.
Ajoute des questions écrites à la main (idéalement par d'autres personnes) pour un test plus honnête.
"""
import argparse
import csv
import json
import os
import tempfile
from pathlib import Path

import numpy as np

QUESTIONS_DOCS = [
    ("SIGNLangage reconnaît-il la langue des signes marocaine ?", "doc:a_propos_signlangage"),
    ("Est-ce que les vidéos envoyées sont conservées ?", "doc:a_propos_signlangage"),
    ("Que se passe-t-il si la confiance est trop faible ?", "doc:a_propos_signlangage"),
    ("Peut-on proposer un nouveau signe dans le dictionnaire ?", "doc:a_propos_signlangage"),
    ("Existe-t-il une langue des signes universelle ?", "doc:notions_langues_des_signes"),
    ("Une langue des signes est-elle une traduction mot à mot ?", "doc:notions_langues_des_signes"),
    ("Qu'est-ce qu'un gloss ?", "doc:notions_langues_des_signes"),
    ("Comment décrit-on un signe ?", "doc:notions_langues_des_signes"),
]
HORS_SUJET = [
    "Quelle est la capitale de la France ?", "Donne-moi une recette de couscous.", "Qui a gagné la dernière coupe du monde de football ?",
    "Quel temps fera-t-il demain à Casablanca ?", "Comment écrire une boucle for en Python ?", "Quel est le prix du pétrole aujourd'hui ?",
    "Explique-moi la théorie de la relativité.", "Combien de joueurs y a-t-il dans une équipe de basket ?", "Où acheter un billet de train ?",
    "Raconte-moi une blague.", "Comment fonctionne un moteur à explosion ?", "What is the tallest mountain in the world?",
    "Who wrote Romeo and Juliet?", "How do I reset my router?", "ما هي عاصمة المغرب؟", "كيف أطبخ الطاجين؟",
    "Quelle est la meilleure marque de téléphone ?", "Comment devenir millionnaire ?", "Écris un poème sur la mer.",
    "Quelle est la population de la Chine ?", "Comment soigner un rhume ?", "Peux-tu m'expliquer le théorème de Pythagore ?",
    # questions difficiles : même forme que les vraies questions, mais sur un mot absent du dictionnaire
    "Que signifie le signe « éléphant » ?", "Comment dit-on « galaxie » en langue des signes ?", "Quelle est la traduction de « kangourou » en arabe ?",
    "How do you sign « refrigerator » ?", "Que signifie le signe « volcan » ?", "Comment dit-on « parachute » en langue des signes ?",
    "كيف أقول فضاء بلغة الإشارة؟", "Quelle est la traduction de « microscope » en arabe ?",
]


def generer_questions(signes, max_par_fiche, rng):
    lignes = []
    for s in signes:
        modeles = []
        if s["mot_fr"]:
            modeles += [f"Que signifie le signe « {s['mot_en']} » ?", f"Comment dit-on « {s['mot_fr']} » en langue des signes ?",
                        f"Quelle est la traduction de « {s['mot_en']} » en arabe ?"]
        modeles.append(f"How do you sign « {s['mot_en']} » ?")
        if s["mot_ar"]:
            modeles.append(f"كيف أقول {s['mot_ar']} بلغة الإشارة؟")
        for q in list(rng.permutation(modeles))[:max_par_fiche]:
            lignes.append({"question": q, "attendu": "fiche:" + s["mot_en"], "type": "fiche"})
    lignes += [{"question": q, "attendu": a, "type": "doc"} for q, a in QUESTIONS_DOCS]
    lignes += [{"question": q, "attendu": "ABSTENTION", "type": "hors_sujet"} for q in HORS_SUJET]
    return lignes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fiches", default="fiches.csv")
    p.add_argument("--dossier", default="WLASL")
    p.add_argument("--docs", default="docs")
    p.add_argument("--questions", default="questions_rag.csv")
    p.add_argument("--manuelles", default="questions_rag_manuelles.csv", help="questions écrites à la main (ajoutées si le fichier existe)")
    p.add_argument("--embed", default="embeddings", help="embeddings (RAG vectoriel) ou tfidf")
    p.add_argument("--max-par-fiche", type=int, default=3)
    p.add_argument("--rejet-faux-refus", type=float, default=0.10, help="part maximale de faux refus tolérée")
    p.add_argument("--graine", type=int, default=0)
    a = p.parse_args()

    # base temporaire : on n'abîme pas signlangage.db
    os.environ["SIGNLANGAGE_BASE"] = os.path.join(tempfile.mkdtemp(), "rag_eval.db")
    os.environ["SIGNLANGAGE_EMBED"] = a.embed
    os.environ["SIGNLANGAGE_RAG_SEUIL_FICHIER"] = os.path.join(tempfile.mkdtemp(), "aucun.json")
    from bd import charger_signes, connexion, init_db
    from rag import Assistant

    init_db()
    charger_signes(a.fiches, a.dossier)
    with connexion() as c:
        signes = [dict(r) for r in c.execute("SELECT * FROM signes WHERE mot_fr != '' OR mot_ar != '' OR definition_fr != ''")]
    if not signes:
        raise SystemExit(f"Aucune fiche exploitable dans {a.fiches}. Lance d'abord creer_fiches.py.")
    assistant = Assistant(a.docs)
    print(f"{len(assistant.passages)} passages indexés ({len(signes)} fiches), recherche : {assistant.info_backend}")

    chemin_q = Path(a.questions)
    if chemin_q.exists():
        with open(chemin_q, encoding="utf-8-sig", newline="") as f:
            questions = list(csv.DictReader(f))
        print(f"{len(questions)} questions lues dans {chemin_q}")
    else:
        questions = generer_questions(signes, a.max_par_fiche, np.random.default_rng(a.graine))
        with open(chemin_q, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["question", "attendu", "type"])
            w.writeheader()
            w.writerows(questions)
        print(f"{len(questions)} questions générées et enregistrées dans {chemin_q}")

    chemin_m = Path(a.manuelles)
    if chemin_m.exists():
        mots_fiches = {s["mot_en"] for s in signes}
        manuelles = []
        with open(chemin_m, encoding="utf-8-sig", newline="") as f:
            for q in csv.DictReader(f):
                if q["attendu"].startswith("fiche:") and q["attendu"][6:] not in mots_fiches:
                    continue  # la fiche n'existe pas dans ton dictionnaire : question ignorée
                manuelles.append({**q, "type": "manuelle_" + q["type"]})
        questions = [q for q in questions if not q["type"].startswith("manuelle_")] + manuelles
        print(f"{len(manuelles)} questions écrites à la main ajoutées ({chemin_m})")

    resultats = []
    for q in questions:
        top = assistant.chercher(q["question"], 3)
        resultats.append({**q, "score": top[0]["score"] if top else 0.0, "ids": [t["id"] for t in top]})

    def bon(r, i=None):
        ids = r["ids"][:1] if i is None else r["ids"][:i]
        return any(x == r["attendu"] or x.startswith(r["attendu"] + "#") for x in ids)

    repondables = [r for r in resultats if r["attendu"] != "ABSTENTION"]
    hors = [r for r in resultats if r["attendu"] == "ABSTENTION"]
    print(f"\nQuestions avec réponse : {len(repondables)} | hors sujet : {len(hors)}")
    print(f"recall@1 = {np.mean([bon(r, 1) for r in repondables]):.3f} | recall@3 = {np.mean([bon(r, 3) for r in repondables]):.3f}")
    for t in ("fiche", "doc", "manuelle_fiche", "manuelle_doc"):
        sous = [r for r in repondables if r["type"] == t]
        if sous:
            print(f"   {t:<6}: recall@1 = {np.mean([bon(r, 1) for r in sous]):.3f} ({len(sous)} questions)")

    maxi = max([r["score"] for r in resultats] + [0.01])
    grille = np.round(np.arange(0.0, maxi + 0.02, 0.02), 2)
    tableau = []
    for t in grille:
        ok = np.mean([r["score"] >= t and bon(r, 1) for r in repondables])
        refus = np.mean([r["score"] < t for r in repondables])
        abst = np.mean([r["score"] < t for r in hors]) if hors else float("nan")
        tableau.append({"seuil": float(t), "reponses_correctes": round(float(ok), 4), "faux_refus": round(float(refus), 4),
                        "abstention_hors_sujet": round(float(abst), 4)})
    candidats = [l for l in tableau if l["faux_refus"] <= a.rejet_faux_refus]
    if candidats:
        choix = max(candidats, key=lambda l: (l["abstention_hors_sujet"], l["reponses_correctes"], -l["seuil"]))
    else:
        choix = max(tableau, key=lambda l: l["reponses_correctes"] + l["abstention_hors_sujet"])
        print(f"Aucun seuil ne garde les faux refus sous {a.rejet_faux_refus:.0%} : compromis choisi.")
    print(f"\n{'seuil':>6}{'réponses correctes':>20}{'faux refus':>12}{'abstention hors sujet':>24}")
    for l in tableau[::max(1, len(tableau) // 15)]:
        print(f"{l['seuil']:>6.2f}{l['reponses_correctes']:>20.3f}{l['faux_refus']:>12.3f}{l['abstention_hors_sujet']:>24.3f}"
              + ("  <- choisi" if l is choix else ""))
    print(f"\nSeuil choisi : {choix['seuil']:.2f} -> {choix['reponses_correctes']:.0%} de réponses correctes, "
          f"{choix['faux_refus']:.0%} de faux refus, {choix['abstention_hors_sujet']:.0%} des questions hors sujet refusées.")
    ratees = [r for r in repondables if not bon(r, 3)][:8]
    if ratees:
        print("Exemples de questions dont la bonne fiche n'est pas dans le top 3 :")
        for r in ratees:
            print(f"   - {r['question']}  (attendu : {r['attendu']}, trouvé : {r['ids']})")
    faux_acc = [r for r in hors if r["score"] >= choix["seuil"]]
    if faux_acc:
        print("Questions hors sujet qui recevraient quand même une réponse :")
        for r in faux_acc[:8]:
            print(f"   - {r['question']}  (score {r['score']:.2f}, fiche proche : {r['ids'][0]})")

    with open("rag_evaluation.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tableau[0].keys()))
        w.writeheader()
        w.writerows(tableau)
    Path("rag_seuil.json").write_text(json.dumps({
        "backend": assistant.backend, "seuil": choix["seuil"], "recall_at_1": round(float(np.mean([bon(r, 1) for r in repondables])), 4),
        "recall_at_3": round(float(np.mean([bon(r, 3) for r in repondables])), 4), **{k: choix[k] for k in ("reponses_correctes", "faux_refus", "abstention_hors_sujet")},
        "questions": len(resultats)}, indent=2), encoding="utf-8")
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 4))
        x = [l["seuil"] for l in tableau]
        ax.plot(x, [l["reponses_correctes"] for l in tableau], label="réponses correctes", color="#16a34a")
        ax.plot(x, [l["faux_refus"] for l in tableau], label="faux refus", color="#ea580c")
        ax.plot(x, [l["abstention_hors_sujet"] for l in tableau], label="abstention hors sujet", color="#2563eb")
        ax.axvline(choix["seuil"], color="black", ls="--", lw=1)
        ax.set_xlabel("Seuil de similarité")
        ax.set_ylim(0, 1.02)
        ax.set_title("Assistant RAG : choix du seuil d'abstention")
        ax.legend(fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig("rag_evaluation.png", dpi=140)
    except ImportError:
        pass
    print("\nFichiers écrits : rag_seuil.json, rag_evaluation.csv, rag_evaluation.png, questions_rag.csv")


if __name__ == "__main__":
    main()
