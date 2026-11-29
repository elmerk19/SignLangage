"""Comptes, connexion, rôles (401 = non connecté, 403 = droits insuffisants)."""


def test_inscription_connexion(client):
    r = client.post("/auth/register", json={"pseudo": "elmer", "email": "e@x.ma", "mot_de_passe": "motdepasse1"})
    assert r.status_code == 201 and r.json()["utilisateur"]["role"] == "apprenant"
    assert client.post("/auth/register", json={"pseudo": "elmer", "email": "autre@x.ma", "mot_de_passe": "motdepasse1"}).status_code == 409
    assert client.post("/auth/login", data={"username": "elmer", "password": "motdepasse1"}).status_code == 200
    assert client.post("/auth/login", data={"username": "e@x.ma", "password": "motdepasse1"}).status_code == 200  # par e-mail
    assert client.post("/auth/login", data={"username": "elmer", "password": "faux"}).status_code == 401


def test_validation_inscription(client):
    base = {"pseudo": "elmer", "email": "e@x.ma", "mot_de_passe": "motdepasse1"}
    assert client.post("/auth/register", json={**base, "pseudo": "a"}).status_code == 422
    assert client.post("/auth/register", json={**base, "email": "pas-un-mail"}).status_code == 422
    assert client.post("/auth/register", json={**base, "mot_de_passe": "court"}).status_code == 422


def test_moi_et_jeton(client, utilisateur):
    assert client.get("/moi").status_code == 401
    assert client.get("/moi", headers={"Authorization": "Bearer jeton.bidon.xx"}).status_code == 401
    h = utilisateur("elmer")
    assert client.get("/moi", headers=h).json()["pseudo"] == "elmer"


def test_roles(client, utilisateur):
    eleve, prof, admin = utilisateur("eleve"), utilisateur("prof", "enseignant"), utilisateur("chef", "admin")
    assert client.get("/admin/utilisateurs").status_code == 401
    assert client.get("/admin/utilisateurs", headers=eleve).status_code == 403
    assert client.get("/admin/utilisateurs", headers=prof).status_code == 403
    assert client.get("/admin/utilisateurs", headers=admin).status_code == 200
    assert client.get("/admin/statistiques", headers=admin).status_code == 200


def test_changer_role_et_dernier_admin(client, utilisateur):
    admin = utilisateur("chef", "admin")
    utilisateur("eleve")
    uid = next(u["id"] for u in client.get("/admin/utilisateurs", headers=admin).json() if u["pseudo"] == "eleve")
    assert client.patch(f"/admin/utilisateurs/{uid}/role", json={"role": "pirate"}, headers=admin).status_code == 422
    assert client.patch(f"/admin/utilisateurs/{uid}/role", json={"role": "enseignant"}, headers=admin).status_code == 200
    mon_id = client.get("/moi", headers=admin).json()["id"]
    assert client.patch(f"/admin/utilisateurs/{mon_id}/role", json={"role": "apprenant"}, headers=admin).status_code == 409
    assert client.delete("/moi", headers=admin).status_code == 409  # dernier admin


def test_suppression_du_compte(client, utilisateur):
    h = utilisateur("eleve")
    assert client.delete("/moi", headers=h).status_code == 204
    assert client.post("/auth/login", data={"username": "eleve", "password": "motdepasse1"}).status_code == 401
    assert client.get("/moi", headers=h).status_code == 401  # le jeton ne marche plus
