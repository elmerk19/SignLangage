"""Apprentissage : leçons, quiz, révision espacée, progression, exercice avec coach."""


def test_lecons(client):
    lecons = client.get("/lecons").json()
    assert lecons and sum(l["mots"] for l in lecons) == 12
    l = lecons[0]
    detail = client.get(f"/lecons/{l['niveau']}/{l['categorie']}").json()
    assert len(detail["signes"]) == l["mots"] and detail["signes"][0]["videos"]
    assert client.get("/lecons/avance/rien").status_code == 404


def test_quiz_visiteur(client):
    q = client.get("/quiz").json()
    assert len(q["options"]) == 4 and q["video"].startswith("/videos/")
    choix = q["options"][0]["mot_en"]
    r = client.post("/quiz/repondre", json={"question_id": q["id"], "choix": choix}).json()
    assert r["correct"] in (True, False) and r["bonne_reponse"]["mot_en"]
    assert r["progression"] is None  # un visiteur n'a pas de progression
    assert client.post("/quiz/repondre", json={"question_id": q["id"], "choix": choix}).status_code == 404  # usage unique


def test_quiz_choix_invalide(client):
    q = client.get("/quiz").json()
    assert client.post("/quiz/repondre", json={"question_id": q["id"], "choix": "licorne"}).status_code == 422


def test_progression_et_revision(client, utilisateur):
    h = utilisateur("eleve")
    assert client.get("/progression").status_code == 401 and client.get("/revision").status_code == 401
    assert client.get("/progression", headers=h).json()["mots_vus"] == 0
    nouveaux = client.get("/revision?n=3", headers=h).json()
    assert len(nouveaux) == 3 and all(m["raison"] == "nouveau" for m in nouveaux)
    for _ in range(3):  # on répond bien : la boîte monte
        q = client.get("/quiz", headers=h).json()
        # trouve la bonne réponse via la base (le test connaît le secret) pour contrôler la boîte
        from bd import connexion

        with connexion() as c:
            bonne = c.execute("SELECT mot_en FROM quiz_questions WHERE id = ?", (q["id"],)).fetchone()[0]
        r = client.post("/quiz/repondre", json={"question_id": q["id"], "choix": bonne}, headers=h).json()
        assert r["correct"] is True and r["progression"]["boite"] >= 2
    p = client.get("/progression", headers=h).json()
    assert p["mots_vus"] >= 1 and p["taux_reussite"] == 1.0 and p["serie_jours"] == 1
    # une mauvaise réponse remet le mot dans la boîte 1
    q = client.get("/quiz", headers=h).json()
    with connexion() as c:
        bonne = c.execute("SELECT mot_en FROM quiz_questions WHERE id = ?", (q["id"],)).fetchone()[0]
    faux = next(o["mot_en"] for o in q["options"] if o["mot_en"] != bonne)
    r = client.post("/quiz/repondre", json={"question_id": q["id"], "choix": faux}, headers=h).json()
    assert r["correct"] is False and r["progression"]["boite"] == 1
    dus = client.get("/revision?n=20", headers=h).json()
    assert any(m["raison"] == "a_revoir" and m["mot_en"] == bonne for m in dus)


def test_exercice(client, utilisateur, envoyer):
    h = utilisateur("eleve")
    assert envoyer("/exercice", mot_cible="licorne").status_code == 409  # hors vocabulaire du modèle
    r = envoyer("/exercice", headers=h, mot_cible="doctor")
    assert r.status_code == 200, r.text
    j = r.json()
    assert 1 <= j["rang_modele"] <= j["sur"] == 12 and isinstance(j["reussi"], bool)
    assert len(j["reconnaissance"]["predictions"]) == 3 and "_sequence" not in j["reconnaissance"]
    assert j["coach"] is not None and 0 <= j["coach"]["similarite"] <= 100 and j["coach"]["conseils"]
    assert j["progression"]["boite"] in (1, 2)
    assert client.get("/progression", headers=h).json()["mots_vus"] == 1


def test_exercice_fichier_invalide(envoyer):
    assert envoyer("/exercice", contenu=b"texte", mot_cible="doctor").status_code == 415


def test_statistiques_admin(client, utilisateur, envoyer):
    envoyer("/reconnaitre")
    client.get("/quiz")
    admin = utilisateur("chef", "admin")
    s = client.get("/admin/statistiques", headers=admin).json()
    assert s["reconnaissances"]["total"] == 1 and s["dictionnaire"]["signes"] == 12
    assert s["dictionnaire"]["reconnus_par_le_modele"] == 12 and s["utilisateurs"]["admin"] == 1
