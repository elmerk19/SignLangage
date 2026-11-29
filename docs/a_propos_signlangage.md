# À propos de SIGNLangage

SIGNLangage est une application d'accessibilité et d'apprentissage autour de la langue des signes. Elle propose la reconnaissance de signes isolés à partir d'une vidéo, un dictionnaire avec des vidéos de référence, des leçons avec quiz, et un assistant qui répond à partir des fiches et des documents du projet.

## Ce que SIGNLangage reconnaît

Le prototype reconnaît un petit vocabulaire de signes isolés de la langue des signes américaine (ASL), appris à partir du jeu de données WLASL. Il ne reconnaît pas les phrases ni les conversations continues. Il ne reconnaît que les signes appris par le modèle : pour un autre signe, il doit répondre que le signe n'est pas reconnu.

## Langue des signes marocaine

SIGNLangage ne reconnaît pas la langue des signes marocaine. Le jeu de données utilisé décrit l'ASL, qui est une autre langue. L'adaptation au contexte marocain est une perspective : elle demande de collecter des vidéos locales avec le consentement des personnes, de les annoter et de les faire valider par des personnes compétentes.

## Comment fonctionne la reconnaissance

L'utilisateur envoie une courte vidéo. MediaPipe repère les points des mains et du haut du corps sur 32 images. Ces points forment une suite de nombres que le modèle GRU compare aux signes appris. Le système renvoie les trois mots les plus probables avec un niveau de confiance. Si la confiance est trop faible, SIGNLangage affiche que le signe n'est pas reconnu avec assez de certitude et propose seulement des pistes.

## Fiabilité des résultats

Le résultat est indicatif. Une confiance élevée ne garantit pas que la réponse est juste. Les vidéos floues, mal cadrées ou sans mains visibles donnent des résultats peu fiables. Les traductions en français et en arabe viennent du dictionnaire : elles sont affichées avec leur statut de validation et doivent être vérifiées par une personne compétente.

## Vidéos et vie privée

Les vidéos envoyées pour la reconnaissance sont supprimées juste après l'analyse. Seuls le mot proposé, la confiance et la date sont gardés dans l'historique. Les vidéos ne servent pas à entraîner le modèle sans accord explicite.

## Contributions

Un utilisateur connecté peut proposer un signe ou une correction. La proposition reste en attente jusqu'à la décision d'un enseignant ou d'un administrateur. Un signe ajouté au dictionnaire n'est pas reconnu automatiquement par le modèle, car le modèle doit être réentraîné pour cela.
