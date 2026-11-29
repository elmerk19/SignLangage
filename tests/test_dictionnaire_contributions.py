"""Dictionnaire, vidéos de référence, contributions et validation."""


def test_liste_et_recherche(client):
    tous = client.get("/signes").json()
    assert len(tous) == 12 and all(s["dans_modele"] == 1 for s in tous)
    assert [s["mot_en"] for s in client.get("/signes?q=médecin").json()] == ["doctor"]
    assert [s["mot_en"] for s in client.get("/signes?q=ماء").json()] == ["water"]
    assert client.get("/categories").status_code == 200


def test_fiche_et_videos(client):
    f = client.get("/signes/doctor").json()
    assert f["mot_fr"] == "médecin" and len(f["videos"]) == 3 and "ASL" in f["avertissement"]
    assert client.get("/signes/inexistant").status_code == 404
    v = client.get(f["videos"][0])
    assert v.status_code == 200 and v.headers["content-type"].startswith("video/")
    assert client.get("/videos/nimporte-quoi").status_code == 404
    assert client.get("/videos/..%2F..%2Fetc%2Fpasswd").status_code == 404


def test_modifier_une_fiche_reservee_aux_experts(client, utilisateur):
    corr = {"mot_fr": "docteur", "statut": "valide"}
    assert client.patch("/signes/doctor", json=corr).status_code == 401
    assert client.patch("/signes/doctor", json=corr, headers=utilisateur("eleve")).status_code == 403
    prof = utilisateur("prof", "enseignant")
    assert client.patch("/signes/doctor", json={"statut": "nimporte"}, headers=prof).status_code == 422
    assert client.patch("/signes/doctor", json=corr, headers=prof).status_code == 200
    fiche = client.get("/signes/doctor").json()
    assert fiche["mot_fr"] == "docteur" and fiche["statut"] == "valide"
    assert {m["mot"]: m for m in client.get("/mots").json()}["doctor"]["fr"] == "docteur"  # pris en compte tout de suite
    assert client.patch("/signes/inexistant", json=corr, headers=prof).status_code == 404


def test_contribution_complete(client, utilisateur, envoyer):
    eleve, prof = utilisateur("eleve"), utilisateur("prof", "enseignant")
    assert client.post("/contributions", data={"mot_en": "mosque"}).status_code == 401
    r = envoyer("/contributions", headers=eleve, mot_en="mosque", mot_fr="mosquée", mot_ar="مسجد", definition_fr="Lieu de prière.")
    assert r.status_code == 201 and r.json()["statut"] == "en_attente"
    cid = r.json()["id"]
    assert envoyer("/contributions", headers=eleve, contenu=b"texte", mot_en="x").status_code == 415
    assert len(client.get("/contributions", headers=eleve).json()) == 1
    assert client.get("/contributions", headers=utilisateur("autre")).json() == []  # privé
    assert client.get(f"/contributions/{cid}/video", headers=utilisateur("autre2")).status_code == 403
    assert client.get(f"/contributions/{cid}/video", headers=prof).status_code == 200
    assert client.patch(f"/contributions/{cid}", json={"statut": "validee"}, headers=eleve).status_code == 403
    assert client.patch(f"/contributions/{cid}", json={"statut": "rejetee"}, headers=prof).status_code == 422  # motif obligatoire
    assert client.patch(f"/contributions/{cid}", json={"statut": "validee"}, headers=prof).status_code == 200
    assert client.patch(f"/contributions/{cid}", json={"statut": "validee"}, headers=prof).status_code == 409  # déjà traitée
    f = client.get("/signes/mosque").json()
    assert f["statut"] == "valide" and f["mot_ar"] == "مسجد" and f["dans_modele"] == 0 and f["videos"]
    rep = client.post("/assistant", json={"question": "Que signifie le signe « mosque » ?"}).json()
    assert not rep["abstention"] and rep["sources"][0]["id"] == "fiche:mosque"  # l'assistant connaît la nouvelle fiche


def test_contribution_rejetee(client, utilisateur):
    eleve, prof = utilisateur("eleve"), utilisateur("prof", "enseignant")
    cid = client.post("/contributions", data={"mot_en": "dragon", "mot_fr": "dragon"}, headers=eleve).json()["id"]
    assert client.patch(f"/contributions/{cid}", json={"statut": "rejetee", "motif": "Pas assez précis"}, headers=prof).status_code == 200
    assert client.get("/signes/dragon").status_code == 404
    assert client.get("/contributions?statut=rejetee", headers=prof).json()[0]["motif"] == "Pas assez précis"
