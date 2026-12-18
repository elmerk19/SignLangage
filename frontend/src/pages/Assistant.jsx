import { useState } from "react";
import { api } from "../api.js";
import { Erreur, Video } from "../components/Commun.jsx";

const EXEMPLES = [
  "Comment dit-on « oui » en langue des signes ?",
  "SIGNLangage reconnaît-il la langue des signes marocaine ?",
  "Mes vidéos sont-elles conservées ?",
  "Qu'est-ce qu'un gloss ?",
];

export default function Assistant() {
  const [q, setQ] = useState("");
  const [echanges, setEchanges] = useState([]);
  const [occupe, setOccupe] = useState(false);
  const [erreur, setErreur] = useState(null);

  async function poser(question) {
    const texte = (question ?? q).trim();
    if (!texte) return;
    setOccupe(true);
    setErreur(null);
    try {
      const res = await api.assistant(texte);
      setEchanges([{ q: texte, res }, ...echanges]);
      setQ("");
    } catch (e) {
      setErreur(e);
    } finally {
      setOccupe(false);
    }
  }

  return (
    <section className="etroit-large">
      <h1>Assistant</h1>
      <p className="muet">Il répond à partir des fiches du dictionnaire et des documents du projet, avec ses sources. S'il ne trouve rien, il le dit.</p>
      <form className="ligne-form" onSubmit={(e) => { e.preventDefault(); poser(); }}>
        <input id="question" value={q} onChange={(e) => setQ(e.target.value)} maxLength={500} placeholder="Pose ta question…" aria-label="Ta question" />
        <button className="btn" disabled={occupe || !q.trim()}>{occupe ? "…" : "Demander"}</button>
      </form>
      <div className="exemples">
        {EXEMPLES.map((e) => <button key={e} className="puce" onClick={() => poser(e)} disabled={occupe}>{e}</button>)}
      </div>
      <Erreur erreur={erreur} />

      {echanges.map((x, i) => (
        <article key={i} className={"echange" + (x.res.abstention ? " abst" : "")}>
          <p className="question">{x.q}</p>
          <p className="reponse">{x.res.reponse}</p>
          {x.res.signes && x.res.signes.length > 0 && (
            <div className="signes-assistant">
              {x.res.signes.map((s) => (
                <figure key={s.mot_en}>
                  <figcaption><strong>{s.titre}</strong></figcaption>
                  {s.videos.map((v) => <Video key={v} chemin={v} />)}
                </figure>
              ))}
            </div>
          )}
          {x.res.avertissement && <p className="alerte alerte-orange petit">{x.res.avertissement}</p>}
          {!x.res.abstention && x.res.sources.length > 0 && (
            <details open={i === 0}>
              <summary>Sources ({x.res.sources.length})</summary>
              <ul className="liste-simple petit">
                {x.res.sources.map((s) => (
                  <li key={s.id}><strong>{s.titre}</strong> <span className="muet">(pertinence {s.score.toFixed(2)})</span><br />{s.extrait}</li>
                ))}
              </ul>
            </details>
          )}
          <p className="petit muet">
            {x.res.abstention ? "Aucun passage assez proche : l'assistant ne répond pas." : `Réponse construite par : ${x.res.llm === "aucun" ? "extraction directe du texte" : x.res.llm}`}
          </p>
        </article>
      ))}
    </section>
  );
}
