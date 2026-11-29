import { useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api.js";
import { useAuth } from "../auth.jsx";
import { useCharge } from "../hooks.js";
import Geste from "../components/Geste.jsx";
import ChoixVideo from "../components/ChoixVideo.jsx";
import { Chargement, Erreur, Video, Mot } from "../components/Commun.jsx";
import { ResultatReconnaissance } from "./Reconnaitre.jsx";

const ONGLETS = [["lecons", "Leçons"], ["quiz", "Quiz"], ["revision", "Révision"], ["exercice", "S'exercer"], ["progression", "Progression"]];

export default function Apprendre() {
  const [onglet, setOnglet] = useState("lecons");
  return (
    <section>
      <h1>Apprendre</h1>
      <div className="onglets" role="tablist">
        {ONGLETS.map(([id, nom]) => (
          <button key={id} role="tab" aria-selected={onglet === id} className={onglet === id ? "actif" : ""} onClick={() => setOnglet(id)}>{nom}</button>
        ))}
      </div>
      {onglet === "lecons" && <Lecons />}
      {onglet === "quiz" && <Quiz />}
      {onglet === "revision" && <Revision />}
      {onglet === "exercice" && <Exercice />}
      {onglet === "progression" && <Progression />}
    </section>
  );
}

function Connecte({ children }) {
  const { utilisateur } = useAuth();
  if (!utilisateur) return <p className="alerte alerte-orange">Cette partie garde ta progression. <Link to="/connexion">Connecte-toi</Link> pour l'utiliser.</p>;
  return children;
}

function Lecons() {
  const l = useCharge(() => api.lecons(), []);
  const [ouverte, setOuverte] = useState(null);
  if (l.chargement) return <Chargement />;
  if (l.erreur) return <Erreur erreur={l.erreur} />;
  if (!l.donnees.length) return <p className="muet">Aucune leçon disponible : il faut des signes avec vidéo et traduction dans le dictionnaire.</p>;
  if (ouverte) return <Lecon niveau={ouverte.niveau} categorie={ouverte.categorie} retour={() => setOuverte(null)} />;
  return (
    <ul className="liste-cartes">
      {l.donnees.map((x) => (
        <li key={x.niveau + x.categorie}>
          <button className="carte-btn" onClick={() => setOuverte(x)}><strong>{x.titre}</strong><span className="petit muet">{x.mots} signes</span></button>
        </li>
      ))}
    </ul>
  );
}

function Lecon({ niveau, categorie, retour }) {
  const l = useCharge(() => api.lecon(niveau, categorie), [niveau, categorie]);
  return (
    <div>
      <button className="lien" onClick={retour}>← Toutes les leçons</button>
      {l.chargement && <Chargement />}
      <Erreur erreur={l.erreur} />
      {l.donnees && (
        <>
          <h2>{categorie} ({niveau})</h2>
          <p className="alerte alerte-orange petit">{l.donnees.avertissement}</p>
          <div className="grille-cartes">
            {l.donnees.signes.map((s) => (
              <article className="carte" key={s.mot_en}>
                <h3><Mot s={s} /></h3>
                {s.definition_fr && <p className="petit">{s.definition_fr}</p>}
                {s.videos[0] && <Video chemin={s.videos[0]} />}
              </article>
            ))}
          </div>
        </>
      )}
    </div>
  );
}

function Quiz() {
  const [q, setQ] = useState(null);
  const [rep, setRep] = useState(null);
  const [erreur, setErreur] = useState(null);
  const [score, setScore] = useState({ bon: 0, total: 0 });

  async function suivante() {
    setRep(null);
    setErreur(null);
    try {
      setQ(await api.quiz());
    } catch (e) {
      setErreur(e);
    }
  }
  async function choisir(mot) {
    try {
      const r = await api.repondreQuiz(q.id, mot);
      setRep({ ...r, choix: mot });
      setScore((s) => ({ bon: s.bon + (r.correct ? 1 : 0), total: s.total + 1 }));
    } catch (e) {
      setErreur(e);
    }
  }
  return (
    <div className="etroit-large">
      <p className="muet">Une vidéo, plusieurs mots. Trouve le bon. Score de cette session : {score.bon} / {score.total}</p>
      <Erreur erreur={erreur} />
      {!q && <button className="btn" onClick={suivante}>Commencer</button>}
      {q && (
        <div className="carte">
          <h2>{q.question}</h2>
          <Video chemin={q.video} />
          <div className="choix">
            {q.options.map((o) => {
              const etat = rep ? (o.mot_en === rep.bonne_reponse.mot_en ? " juste" : o.mot_en === rep.choix ? " faux" : "") : "";
              return <button key={o.mot_en} className={"choix-btn" + etat} disabled={!!rep} onClick={() => choisir(o.mot_en)}><Mot s={o} /></button>;
            })}
          </div>
          {rep && (
            <p role="status" className={rep.correct ? "vert" : "rouge"}>
              {rep.correct ? "Bonne réponse." : <>Raté. C'était : <Mot s={rep.bonne_reponse} />.</>}
            </p>
          )}
          {rep && <button className="btn" onClick={suivante}>Question suivante</button>}
        </div>
      )}
    </div>
  );
}

function Revision() {
  return <Connecte><RevisionContenu /></Connecte>;
}
function RevisionContenu() {
  const r = useCharge(() => api.revision(), []);
  const [vus, setVus] = useState({});
  if (r.chargement) return <Chargement />;
  if (r.erreur) return <Erreur erreur={r.erreur} />;
  return (
    <div>
      <p className="muet">Les signes à revoir aujourd'hui, puis quelques nouveaux. Regarde la vidéo, devine, puis affiche la réponse. Ta progression se met à jour avec le quiz et les exercices.</p>
      {!r.donnees.length && <p className="muet">Rien à revoir pour l'instant.</p>}
      <div className="grille-cartes">
        {r.donnees.map((s) => (
          <article className="carte" key={s.mot_en}>
            <p className="petit muet">{s.raison === "a_revoir" ? "À revoir" : "Nouveau"}</p>
            {s.videos[0] && <Video chemin={s.videos[0]} />}
            {vus[s.mot_en] ? <h3><Mot s={s} /></h3> : <button className="btn btn-sec" onClick={() => setVus({ ...vus, [s.mot_en]: true })}>Voir la réponse</button>}
          </article>
        ))}
      </div>
      <button className="btn btn-sec" onClick={() => { setVus({}); r.recharger(); }}>Autres signes</button>
    </div>
  );
}

function Exercice() {
  const mots = useCharge(() => api.mots(), []);
  const [mot, setMot] = useState("");
  const ref = useCharge(() => (mot ? api.signe(mot) : Promise.resolve(null)), [mot]);
  const [res, setRes] = useState(null);
  const [erreur, setErreur] = useState(null);
  const [occupe, setOccupe] = useState(false);

  async function envoyer(fichier) {
    setOccupe(true);
    setErreur(null);
    setRes(null);
    try {
      setRes(await api.exercice(mot, fichier));
    } catch (e) {
      setErreur(e);
    } finally {
      setOccupe(false);
    }
  }
  return (
    <div className="grille-2">
      <div>
        <p className="muet">Choisis un signe, regarde la référence, puis filme-toi. Le modèle et le coach évaluent ton geste. Seuls les signes appris par le modèle sont proposés.</p>
        <label className="champ"><span>Signe à faire</span>
          <select value={mot} onChange={(e) => { setMot(e.target.value); setRes(null); }}>
            <option value="">— choisir —</option>
            {(mots.donnees || []).map((m) => <option key={m.mot} value={m.mot}>{m.mot}{m.fr ? ` (${m.fr})` : ""}</option>)}
          </select>
        </label>
        <Erreur erreur={mots.erreur} />
        {mot && <ChoixVideo onFichier={envoyer} occupe={occupe} libelle="Évaluer mon signe" />}
        <Erreur erreur={erreur} />
      </div>
      <div>
        {mot && ref.donnees && (
          <div className="carte">
            <h3>Référence : {mot}</h3>
            {ref.donnees.videos[0] ? <><Video chemin={ref.donnees.videos[0]} /><h4>Geste animé</h4><Geste chemin={ref.donnees.videos[0]} /></> : <p className="petit muet">Pas de vidéo de référence.</p>}
          </div>
        )}
        {res && (
          <div className="carte">
            <h3 className={res.reussi ? "vert" : "orange"}>{res.reussi ? "Réussi" : "Pas encore"}</h3>
            <p className="petit">Le modèle classe « {res.mot_cible} » en position {res.rang_modele} sur {res.sur}. <span className="muet">({res.critere})</span></p>
            {res.coach && (
              <>
                <h4>Coach</h4>
                <p>Ressemblance avec les références : <span className="num">{res.coach.similarite} %</span> (rang {res.coach.rang_dtw} sur {res.coach.sur})</p>
                <ul>{res.coach.conseils.map((c, i) => <li key={i}>{c}</li>)}</ul>
                <p className="petit muet">{res.coach.avertissement}</p>
              </>
            )}
            <ResultatReconnaissance res={res.reconnaissance} />
          </div>
        )}
      </div>
    </div>
  );
}

function Progression() {
  return <Connecte><ProgressionContenu /></Connecte>;
}
function ProgressionContenu() {
  const p = useCharge(() => api.progression(), []);
  if (p.chargement) return <Chargement />;
  if (p.erreur) return <Erreur erreur={p.erreur} />;
  const d = p.donnees;
  return (
    <div>
      <div className="stats">
        <div className="stat"><b>{d.mots_vus}</b><span>mots vus</span></div>
        <div className="stat"><b>{d.mots_maitrises}</b><span>mots maîtrisés (boîte 4+)</span></div>
        <div className="stat"><b>{d.taux_reussite == null ? "—" : Math.round(d.taux_reussite * 100) + " %"}</b><span>réussite</span></div>
        <div className="stat"><b>{d.serie_jours}</b><span>jours de suite</span></div>
        <div className="stat"><b>{d.a_reviser_maintenant}</b><span>à réviser</span></div>
      </div>
      {d.par_mot.length > 0 && (
        <div className="tableau"><table>
          <thead><tr><th>Mot</th><th>Boîte</th><th>Bonnes</th><th>Ratées</th><th>Prochaine revue</th></tr></thead>
          <tbody>{d.par_mot.map((m) => <tr key={m.mot_en}><td>{m.mot_en} {m.mot_fr && <span className="muet">· {m.mot_fr}</span>}</td><td>{m.boite} / 5</td><td>{m.bonnes}</td><td>{m.mauvaises}</td><td>{(m.prochaine || "").slice(0, 10)}</td></tr>)}</tbody>
        </table></div>
      )}
    </div>
  );
}
