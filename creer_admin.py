"""Crée (ou promeut) le premier administrateur de SIGNLangage. À lancer une seule fois, sur ton PC.

    python creer_admin.py                       # demande le pseudo, l'e-mail et le mot de passe
    python creer_admin.py --pseudo elmer        # si le compte existe déjà, il devient admin

Le premier admin ne peut pas être créé depuis l'API : sinon n'importe qui pourrait le devenir.
Même base de données que l'API (réglage SIGNLANGAGE_BASE, par défaut signlangage.db).
"""
import argparse
import getpass

from bd import connexion, init_db, maintenant
from securite import hacher, valider_inscription


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pseudo")
    p.add_argument("--email")
    a = p.parse_args()
    init_db()
    pseudo = a.pseudo or input("Pseudo : ").strip()
    with connexion() as c:
        existant = c.execute("SELECT id FROM users WHERE pseudo = ?", (pseudo,)).fetchone()
        if existant:
            c.execute("UPDATE users SET role = 'admin' WHERE id = ?", (existant["id"],))
            print(f"« {pseudo} » existe déjà : il est maintenant administrateur.")
            return
        email = a.email or input("E-mail : ").strip()
        mdp = getpass.getpass("Mot de passe (8 caractères minimum) : ")
        if mdp != getpass.getpass("Confirme le mot de passe : "):
            raise SystemExit("Les deux mots de passe sont différents.")
        try:
            valider_inscription(pseudo, email, mdp)
        except Exception as e:  # HTTPException : on affiche le message
            raise SystemExit(getattr(e, "detail", str(e)))
        c.execute("INSERT INTO users (pseudo, email, hash, role, cree) VALUES (?,?,?,?,?)",
                  (pseudo, email.lower(), hacher(mdp), "admin", maintenant()))
    print(f"Administrateur « {pseudo} » créé.")


if __name__ == "__main__":
    main()
