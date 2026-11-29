import { useState } from "react";
import { api } from "../api.js";
import { useAuth } from "../auth.jsx";
import { useCharge } from "../hooks.js";
import { Chargement, Erreur, Statut, VideoPrivee } from "../components/Commun.jsx";

export default function Contributions() {
  const { estEnseignant } = useAuth();
  const l = useCharge(() => api.contributions(), []);
  return (
    <div className="grille-2">
      <section>
        <h1>Contributions</h1>
        <p className="muet">Propose un signe ou une correction. Un enseignant ou un administrateur la valide. Un signe validé entre dans le dictionnaire et l'assistant, mais le modèle de reconnaissance ne le connaît pas pour autant.</p>
        <Formulaire apres={l.recharger} />
      </section>
      <section>
        <h2>{estEnseignant ? "Toutes les contributions" : "Mes contributions"}</h2>
        {l.chargement && <Chargement />}
        <Erreur erreur={l.erreur} />
        {l.donnees && !l.donnees.length && <p className="muet">Aucune contribution.</p>}
        {(l.donnees || []).map((c) => <Ligne key={c.id} c={c} peutDecider={estEnseignant} apres={l.recharger} />)}
      </section>
    </div>
  );
}

function Formulaire({ apres }) {
  const vide = { mot_en: "", mot_fr: "", mot_ar: "", definition_fr: "", note: "" };
  const [v, setV] = useState(vide);
  const [fichier, setFichier] = useState(null);
  const [erreur, setErreur] = useState(null);
  const [ok, setOk] = useState(false);
  const [occupe, setOccupe] = useState(false);
  const maj = (k) => (e) => setV({ ...v, [k]: e.target.value });

  async function envoyer(e) {
    e.preventDefault();
    setOccupe(true);
    setErreur(null);
    setOk(false);
    try {
      await api.proposer(v, fichier);
      setV(vide);
      setFichier(null);
      e.target.reset();
      setOk(true);
      apres();
    } catch (err) {
      setErreur(err);
    } finally {
      setOccupe(false);
    }
  }
  return (
    <form className="bloc" onSubmit={envoyer}>
      <label className="champ"><span>Mot (anglais) *</span><input value={v.mot_en} onChange={maj("mot_en")} required /></label>
      <label className="champ"><span>Français</span><input value={v.mot_fr} onChange={maj("mot_fr")} /></label>
      <label className="champ"><span>Arabe</span><input value={v.mot_ar} onChange={maj("mot_ar")} dir="rtl" /></label>
      <label className="champ"><span>Définition</span><textarea rows={3} value={v.definition_fr} onChange={maj("definition_fr")} /></label>
      <label className="champ"><span>Note</span><input value={v.note} onChange={maj("note")} placeholder="Source, variante, remarque…" /></label>
      <label className="champ"><span>Vidéo (facultatif)</span><input type="file" accept="video/*" onChange={(e) => setFichier(e.target.files[0] || null)} /></label>
      <p className="petit muet">Envoie seulement une vidéo de toi, ou d'une personne qui est d'accord. Si elle est validée, elle devient visible par tous les utilisateurs dans le dictionnaire.</p>
      <Erreur erreur={erreur} />
      {ok && <p className="alerte alerte-vert" role="status">Contribution envoyée. Elle est en attente de validation.</p>}
      <button className="btn" disabled={occupe}>{occupe ? "Envoi…" : "Proposer"}</button>
    </form>
  );
}

function Ligne({ c, peutDecider, apres }) {
  const [motif, setMotif] = useState("");
  const [voir, setVoir] = useState(false);
  const [erreur, setErreur] = useState(null);
  async function decider(statut) {
    setErreur(null);
    try {
      await api.decider(c.id, statut, motif);
      apres();
    } catch (e) {
      setErreur(e);
    }
  }
  return (
    <article className="carte">
      <div className="ligne"><strong>{c.mot_en}</strong>{c.mot_fr && <span>· {c.mot_fr}</span>}{c.mot_ar && <span lang="ar" dir="rtl">{c.mot_ar}</span>}<Statut statut={c.statut} /></div>
      <p className="petit muet">par {c.auteur || "compte supprimé"} · {c.date.slice(0, 10)}</p>
      {c.definition_fr && <p className="petit">{c.definition_fr}</p>}
      {c.note && <p className="petit muet">Note : {c.note}</p>}
      {c.a_video && (voir ? <VideoPrivee chemin={`/contributions/${c.id}/video`} /> : <button className="btn btn-sec btn-petit" onClick={() => setVoir(true)}>Voir la vidéo</button>)}
      {c.statut === "rejetee" && c.motif && <p className="petit rouge">Motif : {c.motif}</p>}
      {peutDecider && c.statut === "en_attente" && (
        <div className="bloc">
          <input value={motif} onChange={(e) => setMotif(e.target.value)} placeholder="Motif (obligatoire pour rejeter)" aria-label="Motif" />
          <div className="ligne">
            <button className="btn" onClick={() => decider("validee")}>Valider</button>
            <button className="btn btn-sec" disabled={!motif.trim()} onClick={() => decider("rejetee")}>Rejeter</button>
          </div>
        </div>
      )}
      <Erreur erreur={erreur} />
    </article>
  );
}
