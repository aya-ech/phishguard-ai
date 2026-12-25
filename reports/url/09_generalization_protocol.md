# Phase 09 — Protocole proposé pour une nouvelle expérience de généralisation

**Statut : protocole initial conservé pour traçabilité; la révision validée en fin de document gouverne les phases 10–11.** Lors de cette proposition initiale, aucun modèle, scaler, seuil, partition ou jeu de données n'avait été modifié ou entraîné. Les modèles ANN 1 et ANN 2, le scaler et le seuil 0,52 restent les références historiques des phases précédentes.

## Inventaire des sources et fichiers locaux

| Source/fichier | Ce qui est disponible | Provenance et labels documentés | État pour la nouvelle expérience |
|---|---|---|---|
| `data/raw/urls/PhiUSIIL_Phishing_URL_Dataset.csv` | CSV brut, 56 854 345 octets ; rapport phase 02 et résultats antérieurs | UCI, auteurs Arvind Prasad et Shalini Chandra, CC BY 4.0 ; 0 = phishing, 1 = légitime | Source de développement possible. Elle a déjà servi aux phases 01–08-bis. Conserver ses partitions historiques comme références; créer des partitions distinctes par domaine pour la nouvelle expérience. |
| `data/raw/urls/legitphish_v2_url_features_extracted1.csv` et `legitphish_v2.zip` | CSV brut et archive, respectivement 8 963 838 et 1 816 706 octets | LegitPhish v2, Mendeley Data DOI `10.17632/hx4m73v2sf.2`, auteurs Rachana Potpelwar, Uday Kulkarni et Jaishri Waghmare, CC BY 4.0 ; URL/ClassLabel, 0 = phishing, 1 = légitime | Source de développement possible pour une nouvelle expérience, mais elle n'est plus externe/intacte : les phases 08 et 08-bis ont déjà consulté ses labels, ses distributions et ses performances. |
| `URL-Phish`, version 2, DOI `10.17632/65z9twcx3r.2` | Aucun fichier local trouvé | Métadonnées Mendeley : 116 600 URL annoncées, colonne URL conservée, 0 = légitime et 1 = phishing, CC BY 4.0. Bénignes décrites comme provenant de ROR, Phishing de PhishTank. | Candidate proposée pour le test final, sous réserve de validation et de contrôle des chevauchements. Seules les métadonnées descriptives publiques ont été consultées; aucun fichier, ligne, label individuel ou score n'a été lu. |
| `data/processed/urls/{train,val,test}.npz`, manifeste et métadonnées | Artefacts historiques déjà utilisés | PhiUSIIL, séparation 70/15/15 par domaine enregistrable ; scaler ajusté sur Train | Gelés comme références. Ne pas les réutiliser comme partitions du nouvel entraînement si l'expérience vise une nouvelle estimation indépendante. |

Le dépôt contient aussi les rapports, notebooks, extracteurs, modèles et scaler des phases antérieures. Les fichiers bruts actuels sont PhiUSIIL et LegitPhish; aucun URL-Phish local n'a été trouvé. Le rapport phase 07 indique que LegitPhish était déjà évalué et filtré contre PhiUSIIL. Il ne peut donc pas fournir le test externe « jamais consulté » requis.

La candidate URL-Phish préserve les URL brutes dans une colonne, mais sa description mentionne également des features pré-calculées. Le protocole ne les utilisera pas : recalcul exclusif des 30 features lexicales avec une version gelée de notre extracteur. Sa provenance PhishTank/ROR soulève un risque de recouvrement avec d'autres collections; il faut auditer les sources et dates avant acceptation. La fiche annonce un changement d'effectif entre versions 1 et 2; figer et archiver la version exacte et son empreinte avant toute analyse. Références publiques : [fiche Mendeley URL-Phish](https://data.mendeley.com/datasets/65z9twcx3r/2), [fiche UCI PhiUSIIL](https://archive.ics.uci.edu/dataset/967/phiusiil%2Bphishing%2Burl%2Bwebsite%2Bdataset), [fiche Mendeley LegitPhish](https://data.mendeley.com/datasets/hx4m73v2sf/2).

## Décision proposée sur les rôles des données

1. **Développement :** PhiUSIIL et LegitPhish peuvent être réunis dans un nouveau corpus de développement, avec provenance et source conservées par ligne. LegitPhish est utilisable ici seulement parce que ses labels et son comportement externe sont déjà connus; ses résultats ne doivent plus être présentés comme une validation indépendante.
2. **Validation :** domaine-disjointe à l'intérieur du corpus de développement, pour toutes les décisions de features, de modèle, d'hyperparamètres et de seuil. Ne pas prendre la partition Validation historique comme unique Validation du nouveau protocole.
3. **Test externe final :** réserver toute la version 2 de URL-Phish comme source candidate isolée. Ne pas l'employer pour sélectionner les features, le modèle, les hyperparamètres, le seuil, une règle de nettoyage dépendante des classes, ou un point d'arrêt.
4. **Condition préalable :** si les droits, les données URL brutes, les labels exploitables, la traçabilité ou les contrôles de chevauchement ne sont pas suffisants, ne pas ouvrir les labels de cette candidate comme test; chercher une autre source et maintenir le statut « test externe non disponible » jusque-là.

Cette recommandation ne constitue pas encore une autorisation d'acquérir, de décompresser ou d'évaluer URL-Phish. Il faut d'abord valider la source et figer le présent protocole.

## Préparation et partitionnement du développement

### Labels et déduplication

- Garder `URL_originale`, `label_source`, `source_dataset`, `source_version`, `source_row_id` et, si disponible, `date_collecte` dans un manifeste d'audit local. Ne jamais écraser le fichier d'origine.
- Convertir en mémoire vers `0 = légitime`, `1 = phishing` : PhiUSIIL `1-label`; LegitPhish `1-ClassLabel`; candidate URL-Phish `label` déjà annoncé comme 0 légitime/1 phishing. Les mappages doivent être testés sur les dictionnaires de labels documentés avant chargement des matrices.
- Construire une clé URL canonique séparée de la chaîne originale : espaces périphériques explicitement traités, schéma et hostname en minuscules, port par défaut supprimé, fragment retiré pour la clé seulement, encodage conservé sauf règle de canonicalisation documentée. Ne pas normaliser les URL d'entrée du modèle silencieusement.
- Détecter les répétitions exactes, les répétitions après canonicalisation et les conflits de labels entre toutes les sources. Pour une clé URL conflictuelle, exclure toutes les occurrences du corpus d'entraînement principal et rapporter les comptes par source; ne pas arbitrer le label à partir du vote majoritaire.
- Calculer une seconde clé `eTLD+1` avec la PSL gelée, suffixes privés inclus. Canoniser IDNA et IP localement, sans DNS ni HTTP. Conserver un statut explicite pour les hostnames non classables par PSL.

### Groupes Train/Validation

- Former les groupes de développement par domaine enregistrable et affecter chaque groupe à une seule partition. Cela couvre les URL répétées et les sous-domaines; les domaines inconnus sont groupés par hostname complet et signalés comme cas de couverture imparfaite.
- Stratifier au mieux **par classe et par source**, sous contrainte de groupes indivisibles. Cibles proposées : 70 % Train, 15 % Validation, 15 % test interne de développement, seed fixée à 42. Le test interne sert au diagnostic de développement uniquement; il n'est pas la mesure finale de généralisation.
- Documenter les effectifs, les classes, les domaines uniques, les dates et les sources de chaque partition. Vérifier qu'il n'y a ni URL canonique commune, ni domaine enregistrable commun entre Train, Validation et test interne.
- Ajuster le scaler seulement sur Train. Répéter les seeds du modèle au moins cinq fois pour quantifier la variabilité d'entraînement; le choix et le réglage restent limités à Train/Validation.

## Pare-feu du test externe

- Avant l'ouverture des labels, obtenir le fichier exact de la candidate approuvée, son manifeste, sa version, sa licence et SHA-256; le conserver en lecture seule et enregistrer ces éléments dans un registre de holdout. Ne jamais inspecter de métrique ou de répartition de classe pour orienter le développement.
- Les domaines/URL de test ne peuvent pas croiser le développement. Contrôle prévu sans labels : comparer les clés URL canoniques et eTLD+1 du holdout au développement. Si chevauchement, retirer du **développement** les domaines concernés avant tout nouvel entraînement et toute décision. Ne pas supprimer sélectivement des exemples du test selon leur label ou leur score. Journaliser uniquement les comptes d'exclusion, sans exposer des URLs dans un rapport.
- Vérifier aussi les recouvrements connus de collecte (ex. flux PhishTank communs), car des domaines distincts n'impliquent pas des campagnes ou une provenance indépendantes. Un recouvrement de source substantiel invalide cette source comme test indépendant; sélectionner un autre dataset avant d'ouvrir ses labels.
- Garder les labels du holdout sous accès séparé jusqu'au gel signé des features, du code, du scaler, de l'architecture, des poids et du seuil. Une personne responsable peut calculer une fois les métriques du test figé, puis le holdout est marqué « consommé » et ne sert plus de test intact pour une seconde itération.

Un contrôle de domaines non étiqueté est nécessaire pour garantir l'indépendance; les URL du test ne doivent toutefois pas influencer le développement autrement que par la suppression préenregistrée des groupes de développement en chevauchement. Si l'exigence « source entièrement réservée » interdit même cette vérification de chevauchement, alors une preuve d'indépendance ne peut pas être établie : il faut choisir une source dont l'indépendance est démontrable par sa provenance, ou faire vérifier le chevauchement par un tiers sans fournir d'identités au groupe de développement.

## Sélection et métriques, développement seulement

- Comparer les candidats sur Validation avec les mêmes features, le même scaler Train, le même budget d'entraînement et les mêmes seeds. Consigner la moyenne et l'écart-type par seed; utiliser des intervalles bootstrap groupés par domaine pour les métriques principales.
- Critère préenregistré : F1 phishing macro-classe comme principal; Recall phishing en départage, puis Precision phishing, balanced accuracy, complexité et latence. Rapporter aussi ROC-AUC, PR-AUC, Average Precision, spécificité, macro-F1, MCC, matrice de confusion, calibration séparément si étudiée, et résultats par source/domaine. Rendre explicite la prévalence de chaque échantillon; ne pas comparer des PR-AUC sans préciser leur prévalence.
- Tester des baselines transparentes (règle majoritaire et modèle lexical simple) contre ANN 1/2 et tout candidat nouveau. Les ANN existants sont des références figées; toute nouvelle architecture est une expérience versionnée distincte.
- Sélectionner le modèle uniquement sur Validation. Scanner les seuils de 0,01 à 0,99 au pas 0,01, selon un objectif défini à l'avance; proposition : maximiser F1 phishing, départager par Recall puis Precision. Le seuil reste figé après Validation. Ne pas appeler les scores sigmoid des probabilités calibrées.
- Après choix, refit éventuel sur Train+Validation n'est permis que si les étapes de preprocessing sont réajustées selon une procédure décidée avant le test; le test interne demeure alors une estimation antérieure et n'est pas réutilisé pour ajuster. Toute variante de ce type doit être spécifiée avant le gel final.
- Une seule évaluation finale sur le holdout externe : métriques identiques, matrices de confusion, intervalles d'incertitude au niveau domaine, scores par sous-groupes préenregistrés si labels assez nombreux. Aucune modification post-test. Tout ajustement après révélation consomme le holdout et exige une nouvelle source intacte.

## Limites et risques à surveiller

- Les sources peuvent encoder leurs méthodes de collecte, leurs périodes, catégories et prévalences dans les chaînes URL. La séparation par domaine ne neutralise pas les raccourcis de source ni les campagnes de phishing multi-domaines.
- Les labels provenant de flux de menaces sont temporels et peuvent être incomplets; un site légitime compromis ou un domaine recyclé peut rendre le label ambigu. Les dates de capture et la définition opérationnelle de « phishing » sont essentielles.
- URL-Phish annonce des URL bénignes issues de ROR et des URL de phishing de PhishTank : source, classe et style de collecte sont potentiellement confondus. Sa description de versions a des effectifs différents. La candidate peut donc être impropre à une généralisation neutre même si elle est intacte.
- Les filtres de domaines peuvent retirer préférentiellement les sites légitimes les plus connus et produire une cohorte artificielle, comme l'a montré LegitPhish. Publier les comptes avant/après sans choisir des filtres d'après les scores.
- Une même organisation peut contrôler plusieurs eTLD+1; la PSL ne constitue pas une identité organisationnelle. Les suffixes privés, les redirecteurs et les plateformes d'hébergement partagées exigent une analyse de sensibilité préenregistrée.
- Des URLs brutes peuvent être dangereuses ou contenir des jetons. Les traiter comme chaînes inertes, empêcher leur rendu cliquable et ne jamais faire de requête réseau.
- Un seul test externe ne couvre ni dérive temporelle ni variété des populations. Un résultat sur URL-Phish doit être présenté comme une estimation sur cette source/version, pas comme une preuve universelle de généralisation.

## Décisions à valider avant exécution

1. Approuver ou refuser URL-Phish v2 comme candidate de holdout, après validation des métadonnées, de la licence et de la disponibilité d'URL brutes; aucune donnée de lignes n'a été consultée ici.
2. Approuver PhiUSIIL + LegitPhish comme corpus de développement de la nouvelle expérience, en reconnaissant que LegitPhish n'est plus un test externe indépendant.
3. Valider la canonicalisation, le traitement des labels conflictuels, la PSL/version, les règles de domaine inconnu et la politique de chevauchement.
4. Valider les proportions 70/15/15, les cinq seeds, les métriques et le critère de seuil proposés.
5. Décider si l'objectif porte sur le phishing seulement ou sur davantage de catégories malveillantes; ne pas assimiler spam, malware et defacement à phishing sans une définition validée.
6. Autoriser séparément l'acquisition et le gel du holdout, puis plus tard l'expérience de développement. Cette phase n'a pris aucune de ces deux actions.

**Verdict : PASS pour l'inventaire et la rédaction d'un protocole sans réentraînement. Le test externe intact reste à confirmer : aucune source nouvelle n'est encore localisée ou gelée.**

## Révision validée avant les phases 10 et 11

Le groupe accepte explicitement URL-Phish v2 comme **test externe réservé avec provenance de collecte partiellement commune**. Le partage de PhishTank avec LegitPhish est une limite méthodologique documentée; il n'est plus un critère d'exclusion automatique. L'indépendance exigée porte sur les **URL canoniques et groupes de domaines** entre développement et holdout. Cette révision remplace uniquement les passages ci-dessus qui exigeaient une indépendance totale des sources ou écartaient la candidate pour ce motif. Le diagnostic initial de non-éligibilité est conservé dans `10_11_training_gate.md` comme trace historique, puis réévalué selon la présente décision.

Le fichier local `data/raw/urls/holdout/Dataset.csv` reste intact. Avant tout entraînement, son SHA-256 est figé, seule sa colonne `url` est lue pour construire les clés URL/domaine, et tous les groupes de développement en chevauchement sont exclus. Ses labels et ses performances ne sont pas consultés avant la phase 12.

La fiche de URL-Phish v2 annonce 116 600 URL uniques, tandis que le fichier local compte 116 600 lignes et 115 231 chaînes URL distinctes. **Règle de phase 12 fixée dès maintenant :** préserver le CSV original; valider la syntaxe des URL; construire la même clé canonique que pour le développement; exclure toutes les occurrences d'une clé canonique associée à des labels contradictoires; pour les répétitions de même label, retenir la première ligne selon l'ordre du CSV. Publier les effectifs de chaque exclusion et les métriques sur ce sous-ensemble dédupliqué. Les labels du holdout ne seront lus qu'en phase 12, après gel du modèle, du scaler et du seuil. Aucune règle ne sera modifiée en fonction des scores.

Pour les phases 10–11, la sélection préenregistrée est la moyenne, sur les sources et les seeds, du Macro-F1 en Validation; départage par Balanced Accuracy puis Recall phishing. La grille de seuil est 0,01 à 0,99 par pas de 0,01. Les deux architectures sont entraînées sous les mêmes conditions et cinq seeds fixes `42,43,44,45,46`. Après sélection d'architecture et de seuil sur Validation, le checkpoint de la seed **42** sert de modèle individuel gelé pour le Test interne; ce choix de seed est fixé avant l'accès à ce Test. La pondération par source/classe est calculée uniquement sur Train et appliquée identiquement aux deux architectures.
