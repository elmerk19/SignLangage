"""SIGNLangage Learn : leçons, quiz, révision espacée, progression et exercice avec coach."""
import random
import uuid
from datetime import date, datetime, timedelta
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from analyse import ajouter_statut, analyser
from bd import connexion, maintenant
from etat import etat
from securite import exiger, utilisateur_courant

router = APIRouter()
NIVEAUX = ["debutant", "intermediaire", "avance"]
INTERVALLES_JOURS = {1: 0, 2: 1, 3: 3, 4: 7, 5: 14}  # méthode de Leitner : plus la boîte est haute, plus on espace

AVEC_VIDEO = "EXISTS (SELECT 1 FROM signe_videos v WHERE v.mot_en = s.mot_en)"


def _resume(c, r) -> dict:
    return {"mot_en": r["mot_en"], "fr": r["mot_fr"], "ar": r["mot_ar"], "definition_fr": r["definition_fr"],
            "categorie": r["categorie"], "niveau": r["niveau"], "statut": r["statut"],
            "videos": ["/videos/" + v["video"] for v in c.execute("SELECT video FROM signe_videos WHERE mot_en = ? ORDER BY video", (r["mot_en"],))]}


def _enregistrer(c, user_id, mot, correct: bool, type_: str, score=None):
    c.execute("INSERT INTO tentatives (user_id, date, type, mot_en, correct, score) VALUES (?,?,?,?,?,?)",
              (user_id, maintenant(), type_, mot, int(correct), score))
    if user_id is None:
        return None
    p = c.execute("SELECT boite, bonnes, mauvaises FROM progression WHERE user_id = ? AND mot_en = ?", (user_id, mot)).fetchone()
    boite, bonnes, mauvaises = (p["boite"], p["bonnes"], p["mauvaises"]) if p else (1, 0, 0)
    boite = min(5, boite + 1) if correct else 1
    bonnes += int(correct)
    mauvaises += int(not correct)
    prochaine = (datetime.now() + timedelta(days=INTERVALLES_JOURS[boite])).isoformat(timespec="seconds")
    c.execute("""INSERT INTO progression (user_id, mot_en, boite, bonnes, mauvaises, prochaine, derniere) VALUES (?,?,?,?,?,?,?)
                 ON CONFLICT(user_id, mot_en) DO UPDATE SET boite=excluded.boite, bonnes=excluded.bonnes,
                   mauvaises=excluded.mauvaises, prochaine=excluded.prochaine, derniere=excluded.derniere""",
              (user_id, mot, boite, bonnes, mauvaises, prochaine, maintenant()))
    return {"boite": boite, "prochaine_revision": prochaine}


# ------------------------------------------------------------------ leçons
@router.get("/lecons", tags=["learn"])
def lecons():
    """Leçons regroupées par niveau et catégorie (seulement les signes qui ont une vidéo et une traduction)."""
    with connexion() as c:
        lignes = c.execute(f"""SELECT niveau, categorie, COUNT(*) n FROM signes s
                               WHERE mot_fr != '' AND {AVEC_VIDEO} GROUP BY niveau, categorie""").fetchall()
    res = [{"niveau": r["niveau"], "categorie": r["categorie"], "mots": r["n"],
            "titre": f"{r['categorie'].capitalize()} ({r['niveau']})"} for r in lignes]
    res.sort(key=lambda x: (NIVEAUX.index(x["niveau"]) if x["niveau"] in NIVEAUX else 9, x["categorie"]))
    return res


@router.get("/lecons/{niveau}/{categorie}", tags=["learn"])
def lecon(niveau: str, categorie: str):
    with connexion() as c:
        signes = c.execute(f"SELECT * FROM signes s WHERE niveau = ? AND categorie = ? AND mot_fr != '' AND {AVEC_VIDEO} ORDER BY mot_en",
                           (niveau, categorie)).fetchall()
        if not signes:
            raise HTTPException(404, "Leçon introuvable.")
        return {"niveau": niveau, "categorie": categorie, "signes": [_resume(c, r) for r in signes],
                "avertissement": "Signes de la langue des signes américaine (ASL). Contenus à valider par un expert."}


# ------------------------------------------------------------------ quiz
@router.get("/quiz", tags=["learn"])
def question_quiz(niveau: str = "", options: int = 4):
    """Une question : une vidéo de référence et plusieurs mots possibles. Valable pour les visiteurs aussi."""
    options = max(2, min(options, 6))
    with connexion() as c:
        req = f"SELECT * FROM signes s WHERE mot_fr != '' AND {AVEC_VIDEO}"
        params = []
        if niveau:
            req += " AND niveau = ?"
            params.append(niveau)
        candidats = c.execute(req, params).fetchall()
        tous = c.execute(f"SELECT * FROM signes s WHERE mot_fr != '' AND {AVEC_VIDEO}").fetchall()
        if len(tous) < 2 or not candidats:
            raise HTTPException(409, "Pas assez de signes avec vidéo pour faire un quiz.")
        bonne = random.choice(candidats)
        memes = [r for r in tous if r["mot_en"] != bonne["mot_en"] and r["categorie"] == bonne["categorie"]]
        autres = [r for r in tous if r["mot_en"] != bonne["mot_en"] and r not in memes]
        random.shuffle(memes)
        random.shuffle(autres)
        distracteurs = (memes + autres)[:options - 1]
        choix = [bonne] + distracteurs
        random.shuffle(choix)
        video = c.execute("SELECT video FROM signe_videos WHERE mot_en = ? ORDER BY RANDOM() LIMIT 1", (bonne["mot_en"],)).fetchone()["video"]
        qid = uuid.uuid4().hex
        c.execute("INSERT INTO quiz_questions (id, mot_en, options, cree) VALUES (?,?,?,?)",
                  (qid, bonne["mot_en"], ",".join(r["mot_en"] for r in choix), maintenant()))
        c.execute("DELETE FROM quiz_questions WHERE cree < ?", ((datetime.now() - timedelta(hours=2)).isoformat(timespec="seconds"),))
    return {"id": qid, "video": "/videos/" + video, "question": "Quel est ce signe ?",
            "options": [{"mot_en": r["mot_en"], "fr": r["mot_fr"], "ar": r["mot_ar"]} for r in choix]}


class Reponse(BaseModel):
    question_id: str
    choix: str  # mot_en choisi


@router.post("/quiz/repondre", tags=["learn"])
def repondre_quiz(d: Reponse, u=Depends(utilisateur_courant)):
    with connexion() as c:
        q = c.execute("SELECT * FROM quiz_questions WHERE id = ?", (d.question_id,)).fetchone()
        if q is None:
            raise HTTPException(404, "Question introuvable ou déjà utilisée.")
        if d.choix not in q["options"].split(","):
            raise HTTPException(422, "Ce choix ne fait pas partie des options proposées.")
        correct = d.choix == q["mot_en"]
        c.execute("DELETE FROM quiz_questions WHERE id = ?", (d.question_id,))
        prog = _enregistrer(c, u["id"] if u else None, q["mot_en"], correct, "quiz")
        bonne = c.execute("SELECT mot_en, mot_fr, mot_ar FROM signes WHERE mot_en = ?", (q["mot_en"],)).fetchone()
    return {"correct": correct, "bonne_reponse": {"mot_en": bonne["mot_en"], "fr": bonne["mot_fr"], "ar": bonne["mot_ar"]},
            "progression": prog}


# ------------------------------------------------------------------ révision et progression
@router.get("/revision", tags=["learn"])
def revision(n: int = 5, u=Depends(exiger())):
    """Les signes à revoir aujourd'hui (boîtes de Leitner), puis de nouveaux signes."""
    n = max(1, min(n, 20))
    with connexion() as c:
        dus = c.execute(f"""SELECT s.* FROM progression p JOIN signes s ON s.mot_en = p.mot_en
                            WHERE p.user_id = ? AND p.prochaine <= ? AND {AVEC_VIDEO}
                            ORDER BY p.boite, p.prochaine LIMIT ?""", (u["id"], maintenant(), n)).fetchall()
        liste = [(_resume(c, r), "a_revoir") for r in dus]
        if len(liste) < n:
            nouveaux = c.execute(f"""SELECT * FROM signes s WHERE mot_fr != '' AND {AVEC_VIDEO}
                                     AND mot_en NOT IN (SELECT mot_en FROM progression WHERE user_id = ?)
                                     ORDER BY RANDOM() LIMIT ?""", (u["id"], n - len(liste))).fetchall()
            liste += [(_resume(c, r), "nouveau") for r in nouveaux]
    return [{**r, "raison": raison} for r, raison in liste]


@router.get("/progression", tags=["learn"])
def progression(u=Depends(exiger())):
    with connexion() as c:
        par_mot = [dict(r) for r in c.execute(
            """SELECT p.mot_en, s.mot_fr, p.boite, p.bonnes, p.mauvaises, p.prochaine FROM progression p
               LEFT JOIN signes s ON s.mot_en = p.mot_en WHERE p.user_id = ? ORDER BY p.boite DESC, p.mot_en""", (u["id"],))]
        jours = {r[0] for r in c.execute("SELECT DISTINCT substr(date,1,10) FROM tentatives WHERE user_id = ?", (u["id"],))}
        a_reviser = c.execute("SELECT COUNT(*) FROM progression WHERE user_id = ? AND prochaine <= ?", (u["id"], maintenant())).fetchone()[0]
    bonnes, total = sum(m["bonnes"] for m in par_mot), sum(m["bonnes"] + m["mauvaises"] for m in par_mot)
    serie, jour = 0, date.today()
    if jour.isoformat() not in jours:
        jour -= timedelta(days=1)
    while jour.isoformat() in jours:
        serie += 1
        jour -= timedelta(days=1)
    return {"mots_vus": len(par_mot), "mots_maitrises": sum(1 for m in par_mot if m["boite"] >= 4),
            "taux_reussite": round(bonnes / total, 4) if total else None, "serie_jours": serie,
            "a_reviser_maintenant": a_reviser, "par_mot": par_mot}


# ------------------------------------------------------------------ exercice : l'élève fait le signe
@router.post("/exercice", tags=["learn"])
def exercice(mot_cible: str = Form(...), video: UploadFile = File(...), u=Depends(utilisateur_courant)):
    """L'élève se filme en faisant le signe `mot_cible`. Réponse : le modèle le reconnaît-il ? + conseils du coach.
    Compte comme réussi si le mot visé est dans les 3 premières propositions du modèle."""
    rec = etat["reconnaisseur"]
    if mot_cible not in rec.classes:
        raise HTTPException(409, "Ce signe n'est pas dans le vocabulaire du modèle : exercice impossible.")
    res = analyser(video, top=len(rec.classes), avec_sequence=True)
    seq = res.pop("_sequence")
    classement = [p["mot"] for p in res["predictions"]]
    rang = classement.index(mot_cible) + 1
    res["predictions"] = res["predictions"][:3]
    ajouter_statut(res)
    reussi = rang <= 3 and res["statut"] != "video_inexploitable"
    coach = etat["coach"].evaluer(seq, mot_cible) if etat.get("coach") and etat["coach"].disponible else None
    with connexion() as c:
        prog = _enregistrer(c, u["id"] if u else None, mot_cible, reussi, "exercice",
                            coach["similarite"] if coach else None)
    return {"mot_cible": mot_cible, "rang_modele": rang, "sur": len(classement), "reussi": reussi,
            "critere": "réussi si le mot visé est dans les 3 premières propositions du modèle",
            "reconnaissance": res, "coach": coach, "progression": prog}
