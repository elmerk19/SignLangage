"""Assistant RAG : réponses avec sources, abstention, repli si le LLM est indisponible ou infidèle."""
from etat import etat


def poser(client, question, **kw):
    r = client.post("/assistant", json={"question": question}, **kw)
    assert r.status_code == 200, r.text
    return r.json()


def test_reponse_avec_citation(client):
    j = poser(client, "Que signifie le signe « doctor » ?")
    assert not j["abstention"] and j["sources"][0]["id"] == "fiche:doctor"
    assert "[fiche:doctor]" in j["reponse"] and "médecin" in j["reponse"]
    assert j["llm"] == "aucun"


def test_traduction_en_arabe_et_question_arabe(client):
    assert poser(client, "كيف أقول طبيب بلغة الإشارة؟")["sources"][0]["id"] == "fiche:doctor"
    assert poser(client, "How do you sign « water » ?")["sources"][0]["id"] == "fiche:water"


def test_question_sur_le_projet(client):
    j = poser(client, "SIGNLangage reconnaît-il la langue des signes marocaine ?")
    assert not j["abstention"] and j["sources"][0]["id"].startswith("doc:a_propos_signlangage")


def test_abstention_hors_sujet(client):
    for q in ("Donne-moi une recette de couscous.", "Who wrote Romeo and Juliet?", "Quelle est la capitale de la France ?"):
        j = poser(client, q)
        assert j["abstention"] is True and "inventer" in j["reponse"], q


def test_question_vide_ou_trop_longue(client):
    assert client.post("/assistant", json={"question": "  "}).status_code == 422
    assert client.post("/assistant", json={"question": "a" * 501}).status_code == 422


def test_llm_fidele(client, monkeypatch):
    a = etat["assistant"]
    monkeypatch.setattr(a, "llm", "ollama")
    monkeypatch.setattr(type(a), "_appeler_llm", lambda self, q, ctx: (f"Le signe doctor veut dire médecin [{ctx[0]['id']}].", "ollama"))
    j = poser(client, "Que signifie le signe « doctor » ?")
    assert j["llm"] == "ollama" and j["fidele"] is True and j["avertissement"] is None


def test_llm_infidele_repli(client, monkeypatch):
    a = etat["assistant"]
    monkeypatch.setattr(a, "llm", "groq")
    monkeypatch.setattr(type(a), "_appeler_llm", lambda self, q, ctx: ("Réponse sans aucune citation.", "groq"))
    j = poser(client, "Que signifie le signe « doctor » ?")
    assert j["llm"] == "aucun" and j["fidele"] is False and "citait pas" in j["avertissement"]
    assert "[fiche:doctor]" in j["reponse"]


def test_llm_citation_inventee(client, monkeypatch):
    a = etat["assistant"]
    monkeypatch.setattr(a, "llm", "groq")
    monkeypatch.setattr(type(a), "_appeler_llm", lambda self, q, ctx: ("Voir [fiche:licorne].", "groq"))
    assert poser(client, "Que signifie le signe « doctor » ?")["fidele"] is False


def test_llm_indisponible(client, monkeypatch):
    a = etat["assistant"]
    monkeypatch.setattr(a, "llm", "ollama")

    def panne(self, q, ctx):
        raise ConnectionError("Ollama ne répond pas")

    monkeypatch.setattr(type(a), "_appeler_llm", panne)
    j = poser(client, "Que signifie le signe « doctor » ?")
    assert not j["abstention"] and j["llm"] == "aucun" and "indisponible" in j["avertissement"]


def test_llm_dit_je_ne_sais_pas(client, monkeypatch):
    a = etat["assistant"]
    monkeypatch.setattr(a, "llm", "ollama")
    monkeypatch.setattr(type(a), "_appeler_llm", lambda self, q, ctx: ("Je ne sais pas.", "ollama"))
    assert poser(client, "Que signifie le signe « doctor » ?")["abstention"] is True


def test_visiteur_question_non_conservee(client, utilisateur):
    poser(client, "Que signifie le signe « doctor » ?")
    from bd import connexion

    with connexion() as c:
        assert c.execute("SELECT question FROM questions_assistant").fetchone()[0] is None
    poser(client, "Que signifie le signe « candy » ?", headers=utilisateur("eleve"))
    with connexion() as c:
        assert c.execute("SELECT COUNT(*) FROM questions_assistant WHERE question IS NOT NULL").fetchone()[0] == 1
