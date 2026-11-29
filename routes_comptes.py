"""SIGNLangage : comptes, connexion, rôles et statistiques d'administration."""
import sqlite3

from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel

from bd import ROLES, connexion, maintenant
from securite import creer_jeton, exiger, hacher, utilisateur_courant, valider_inscription, verifier

router = APIRouter()


class Inscription(BaseModel):
    pseudo: str
    email: str
    mot_de_passe: str


class ChangementRole(BaseModel):
    role: str


def _reponse_connexion(u: dict) -> dict:
    return {"access_token": creer_jeton(u["id"], u["role"]), "token_type": "bearer",
            "utilisateur": {k: u[k] for k in ("id", "pseudo", "email", "role")}}


@router.post("/auth/register", status_code=201, tags=["comptes"])
def inscription(d: Inscription):
    """Crée un compte « apprenant ». Les rôles enseignant et admin sont donnés par un administrateur."""
    valider_inscription(d.pseudo, d.email, d.mot_de_passe)
    try:
        with connexion() as c:
            cur = c.execute("INSERT INTO users (pseudo, email, hash, role, cree) VALUES (?,?,?,?,?)",
                            (d.pseudo, d.email.lower(), hacher(d.mot_de_passe), "apprenant", maintenant()))
            uid = cur.lastrowid
    except sqlite3.IntegrityError:
        raise HTTPException(409, "Ce pseudo ou cette adresse e-mail est déjà utilisé.")
    return _reponse_connexion({"id": uid, "pseudo": d.pseudo, "email": d.email.lower(), "role": "apprenant"})


@router.post("/auth/login", tags=["comptes"])
def connexion_route(form: OAuth2PasswordRequestForm = Depends()):
    """Connexion avec le pseudo (ou l'e-mail) et le mot de passe. Renvoie un jeton."""
    with connexion() as c:
        u = c.execute("SELECT * FROM users WHERE pseudo = ? OR email = ?", (form.username, form.username.lower())).fetchone()
    if u is None or not verifier(form.password, u["hash"]):
        raise HTTPException(401, "Pseudo ou mot de passe incorrect.", headers={"WWW-Authenticate": "Bearer"})
    return _reponse_connexion(dict(u))


@router.get("/moi", tags=["comptes"])
def moi(u=Depends(exiger())):
    return u


@router.delete("/moi", status_code=204, tags=["comptes"])
def supprimer_mon_compte(u=Depends(exiger())):
    """Supprime le compte, l'historique, la progression et les tentatives de l'utilisateur."""
    with connexion() as c:
        if u["role"] == "admin" and c.execute("SELECT COUNT(*) FROM users WHERE role='admin'").fetchone()[0] <= 1:
            raise HTTPException(409, "Tu es le dernier administrateur : donne ce rôle à quelqu'un d'autre d'abord.")
        c.execute("DELETE FROM users WHERE id = ?", (u["id"],))


# ------------------------------------------------------------------ administration
@router.get("/admin/utilisateurs", tags=["admin"])
def liste_utilisateurs(_=Depends(exiger("admin"))):
    with connexion() as c:
        return [dict(r) for r in c.execute("SELECT id, pseudo, email, role, cree FROM users ORDER BY id")]


@router.patch("/admin/utilisateurs/{uid}/role", tags=["admin"])
def changer_role(uid: int, d: ChangementRole, admin=Depends(exiger("admin"))):
    if d.role not in ROLES:
        raise HTTPException(422, f"Rôle inconnu. Choix : {', '.join(ROLES)}.")
    with connexion() as c:
        cible = c.execute("SELECT role FROM users WHERE id = ?", (uid,)).fetchone()
        if cible is None:
            raise HTTPException(404, "Utilisateur introuvable.")
        if cible["role"] == "admin" and d.role != "admin" and \
                c.execute("SELECT COUNT(*) FROM users WHERE role='admin'").fetchone()[0] <= 1:
            raise HTTPException(409, "Impossible : c'est le dernier administrateur.")
        c.execute("UPDATE users SET role = ? WHERE id = ?", (d.role, uid))
    return {"id": uid, "role": d.role}


@router.get("/admin/statistiques", tags=["admin"])
def statistiques(_=Depends(exiger("admin"))):
    with connexion() as c:
        un = lambda q, *a: c.execute(q, a).fetchone()[0]
        reco = c.execute("SELECT statut, COUNT(*) n FROM historique GROUP BY statut").fetchall()
        total_reco = sum(r["n"] for r in reco)
        return {
            "utilisateurs": {r["role"]: r["n"] for r in c.execute("SELECT role, COUNT(*) n FROM users GROUP BY role")},
            "reconnaissances": {
                "total": total_reco,
                "par_statut": {(r["statut"] or "?"): r["n"] for r in reco},
                "confiance_moyenne": round(un("SELECT AVG(confiance) FROM historique") or 0, 4),
                "mots_les_plus_testes": [dict(r) for r in c.execute(
                    "SELECT mot, COUNT(*) n FROM historique WHERE statut='reconnu' GROUP BY mot ORDER BY n DESC LIMIT 10")],
                "par_jour": [dict(r) for r in c.execute(
                    "SELECT substr(date,1,10) jour, COUNT(*) n FROM historique GROUP BY jour ORDER BY jour DESC LIMIT 14")],
            },
            "assistant": {
                "questions": un("SELECT COUNT(*) FROM questions_assistant"),
                "abstentions": un("SELECT COUNT(*) FROM questions_assistant WHERE abstention = 1"),
            },
            "contributions": {r["statut"]: r["n"] for r in c.execute(
                "SELECT statut, COUNT(*) n FROM contributions GROUP BY statut")},
            "apprentissage": {
                "tentatives": un("SELECT COUNT(*) FROM tentatives"),
                "taux_reussite": round(un("SELECT AVG(correct) FROM tentatives WHERE correct IS NOT NULL") or 0, 4),
            },
            "dictionnaire": {
                "signes": un("SELECT COUNT(*) FROM signes"),
                "valides": un("SELECT COUNT(*) FROM signes WHERE statut = 'valide'"),
                "reconnus_par_le_modele": un("SELECT COUNT(*) FROM signes WHERE dans_modele = 1"),
            },
        }
