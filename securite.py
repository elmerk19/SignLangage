"""SIGNLangage : mots de passe (scrypt), jetons JWT et contrôle des rôles.

- Le mot de passe n'est jamais stocké : on garde une empreinte scrypt (module standard hashlib) avec un sel aléatoire.
- À la connexion, l'API remet un jeton JWT signé (durée : 8 heures). Le frontend l'envoie dans l'en-tête
  « Authorization: Bearer <jeton> ».
- Codes renvoyés : 401 = pas de jeton valide (non connecté), 403 = connecté mais rôle insuffisant.
Installation : python -m pip install pyjwt
"""
import base64
import hashlib
import hmac
import os
import re
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path

import jwt
from fastapi import Depends, HTTPException
from fastapi.security import OAuth2PasswordBearer

from bd import connexion, reglage

DUREE_JETON_H = 8
oauth2 = OAuth2PasswordBearer(tokenUrl="auth/login", auto_error=False)
RE_PSEUDO = re.compile(r"^[A-Za-z0-9_.-]{3,30}$")
RE_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def hacher(mot_de_passe: str) -> str:
    sel = os.urandom(16)
    h = hashlib.scrypt(mot_de_passe.encode(), salt=sel, n=2 ** 14, r=8, p=1, dklen=32)
    return "scrypt$16384$8$1$" + base64.b64encode(sel).decode() + "$" + base64.b64encode(h).decode()


def verifier(mot_de_passe: str, empreinte: str) -> bool:
    try:
        _, n, r, p, sel, h = empreinte.split("$")
        calcule = hashlib.scrypt(mot_de_passe.encode(), salt=base64.b64decode(sel), n=int(n), r=int(r), p=int(p), dklen=32)
        return hmac.compare_digest(calcule, base64.b64decode(h))
    except Exception:
        return False


def valider_inscription(pseudo: str, email: str, mot_de_passe: str):
    if not RE_PSEUDO.match(pseudo or ""):
        raise HTTPException(422, "Pseudo invalide : 3 à 30 caractères (lettres, chiffres, _ . -).")
    if not RE_EMAIL.match(email or ""):
        raise HTTPException(422, "Adresse e-mail invalide.")
    if len(mot_de_passe or "") < 8:
        raise HTTPException(422, "Mot de passe trop court : 8 caractères minimum.")


def _secret() -> str:
    s = reglage("SECRET")
    if s:
        return s
    fichier = Path(reglage("SECRET_FICHIER", ".secret_signlangage"))
    if not fichier.exists():  # généré une fois, puis conservé : les sessions survivent à un redémarrage
        fichier.write_text(secrets.token_hex(32), encoding="utf-8")
    return fichier.read_text(encoding="utf-8").strip()


def creer_jeton(user_id: int, role: str) -> str:
    exp = datetime.now(timezone.utc) + timedelta(hours=DUREE_JETON_H)
    return jwt.encode({"sub": str(user_id), "role": role, "exp": exp}, _secret(), algorithm="HS256")


def utilisateur_courant(jeton: str | None = Depends(oauth2)):
    """Retourne l'utilisateur connecté (dict) ou None pour un visiteur. Un jeton invalide donne 401."""
    if not jeton:
        return None
    try:
        donnees = jwt.decode(jeton, _secret(), algorithms=["HS256"])
    except jwt.PyJWTError:
        raise HTTPException(401, "Jeton invalide ou expiré : reconnecte-toi.", headers={"WWW-Authenticate": "Bearer"})
    with connexion() as c:
        u = c.execute("SELECT id, pseudo, email, role, cree FROM users WHERE id = ?", (int(donnees["sub"]),)).fetchone()
    if u is None:
        raise HTTPException(401, "Compte introuvable.", headers={"WWW-Authenticate": "Bearer"})
    return dict(u)


def exiger(*roles):
    """Dépendance FastAPI : refuse les visiteurs (401) et les rôles non autorisés (403)."""
    def verifier_role(u=Depends(utilisateur_courant)):
        if u is None:
            raise HTTPException(401, "Connexion requise.", headers={"WWW-Authenticate": "Bearer"})
        if roles and u["role"] not in roles:
            raise HTTPException(403, "Droits insuffisants pour cette action.")
        return u
    return verifier_role
