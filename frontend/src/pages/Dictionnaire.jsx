import { useState, useEffect } from "react";
import { api } from "../api.js";
import { useAuth } from "../auth.jsx";
import { useCharge } from "../hooks.js";
import { Chargement, Erreur, Statut, Video, Mot } from "../components/Commun.jsx";
import Geste from "../components/Geste.jsx";

export default function Dictionnaire() {
  const [q, setQ] = useState("");
  const [categorie, setCategorie] = useState("");
  const [niveau, setNiveau] = useState("");
  const [seulementModele, setSeulementModele] = useState(false);
  const [choisi, setChoisi] = useState(null);
  const cats = useCharge(() => api.categories(), []);
  const params = { q, categorie, niveau, seulement_modele: seulementModele };
  const liste = useCharge(() => api.signes(Object.fromEntries(Object.entries(params).filter(([, v]) => v !== "" && v !== false))), [q, categorie, niveau, seulementModele]);

  return (
    <div className="grille-2">
      <section>
        <h1>Dictionnaire</h1>
        <div className="filtres">
          <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Chercher un mot (anglais, français, arabe)" aria-label="Recherche" />
          <select value={categorie} onChange={(e) => setCategorie(e.target.value)} aria-label="Catégorie">
            <option value="">Toutes les catégories</option>
            {(cats.donnees || []).map((c) => <option key={c.categorie} value={c.categorie}>{c.categorie} ({c.signes})</option>)}
          </select>
          <select value={niveau} onChange={(e) => setNiveau(e.target.value)} aria-label="Niveau">
            <option value="">Tous les niveaux</option>
            <option value="debutant">Débutant</option>
            <option value="intermediaire">Intermédiaire</option>
            <option value="avance">Avancé</option>
          </select>
          <label className="case"><input type="checkbox" checked={seulementModele} onChange={(e) => setSeulementModele(e.target.checked)} /> Reconnus par le modèle</label>
        </div>
        {liste.chargement && <Chargement />}
        <Erreur erreur={liste.erreur} />
        {liste.donnees && <p className="petit muet">{liste.donnees.length} signe(s){liste.donnees.length > 200 && " — les 200 premiers sont affichés, affine ta recherche pour voir les autres."}</p>}
        <ul className="liste-cartes">
          {(liste.donnees || []).slice(0, 200).map((s) => (
            <li key={s.mot_en}>
              <button className={"carte-btn" + (choisi === s.mot_en ? " actif" : "")} onClick={() => setChoisi(s.mot_en)}>
                <Mot s={s} />
                <span className="petit muet">{s.categorie} · {s.niveau}</span>
                <Statut statut={s.statut} />
              </button>
            </li>
          ))}
        </ul>
      </section>
      <aside>{choisi ? <Fiche mot={choisi} /> : <div className="carte"><p className="muet">Choisis un signe pour voir ses vidéos et sa définition.</p></div>}</aside>
    </div>
  );
}

function Fiche({ mot }) {
  const { estEnseignant } = useAuth();
  const f = useCharge(() => api.signe(mot), [mot]);
  const [edition, setEdition] = useState(false);
  if (f.chargement) return <Chargement />;
  if (f.erreur) return <Erreur erreur={f.erreur} />;
  const s = f.donnees;
  return (
    <div className="carte">
      <h2><Mot s={s} /></h2>
      <p><Statut statut={s.statut} /> <span className="petit muet">{s.categorie} · {s.niveau}</span></p>
      {s.definition_fr && <p>{s.definition_fr}</p>}
      {s.videos.length ? s.videos.map((v) => <Video key={v} chemin={v} />) : <p className="muet petit">Pas de vidéo de référence pour ce signe.</p>}
      {s.videos.length > 0 && <><h3>Geste animé</h3><Geste chemin={s.videos[0]} /></>}
      <p className="alerte alerte-orange petit">{s.avertissement}</p>
      {s.note && <p className="petit muet">Note : {s.note}</p>}
      {estEnseignant && (edition ? <FormSigne s={s} fini={() => { setEdition(false); f.recharger(); }} /> : <button className="btn btn-sec btn-petit" onClick={() => setEdition(true)}>Corriger / valider</button>)}
    </div>
  );
}

function FormSigne({ s, fini }) {
  const [v, setV] = useState({ mot_fr: s.mot_fr, mot_ar: s.mot_ar, definition_fr: s.definition_fr, statut: s.statut });
  const [erreur, setErreur] = useState(null);
  useEffect(() => setV({ mot_fr: s.mot_fr, mot_ar: s.mot_ar, definition_fr: s.definition_fr, statut: s.statut }), [s.mot_en]);
  const maj = (k) => (e) => setV({ ...v, [k]: e.target.value });
  async function enregistrer(e) {
    e.preventDefault();
    try {
      await api.majSigne(s.mot_en, v);
      fini();
    } catch (err) {
      setErreur(err);
    }
  }
  return (
    <form className="bloc" onSubmit={enregistrer}>
      <label className="champ"><span>Français</span><input value={v.mot_fr} onChange={maj("mot_fr")} /></label>
      <label className="champ"><span>Arabe</span><input value={v.mot_ar} onChange={maj("mot_ar")} dir="rtl" /></label>
      <label className="champ"><span>Définition</span><textarea rows={3} value={v.definition_fr} onChange={maj("definition_fr")} /></label>
      <label className="champ"><span>Statut</span>
        <select value={v.statut} onChange={maj("statut")}><option value="a_valider">À valider</option><option value="valide">Validé</option></select>
      </label>
      <Erreur erreur={erreur} />
      <div className="ligne"><button className="btn">Enregistrer</button><button type="button" className="btn btn-sec" onClick={fini}>Annuler</button></div>
    </form>
  );
}
