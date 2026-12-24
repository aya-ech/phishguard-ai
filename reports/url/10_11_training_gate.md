# Phases 10–11 — Contrôle d'éligibilité initial (historique)

> **Statut historique remplacé par la révision du protocole de phase 09.** La décision initiale ci-dessous a arrêté l'expérience parce qu'elle exigeait une indépendance totale des sources de collecte. Le groupe a ensuite explicitement accepté une provenance PhishTank partiellement commune, tout en exigeant l'indépendance des URL et domaines. Les résultats chiffrés d'audit restent valables; le verdict courant des phases 10–11 figure dans les nouveaux rapports d'exécution.

## Décision

**La candidate URL-Phish v2 n'est pas éligible au rôle de test externe indépendant selon le protocole de phase 09. La phase 10 s'arrête après l'audit sans labels; la phase 11 n'est pas exécutée.** Le motif principal est une source de collecte phishing partagée avec LegitPhish, source incluse dans le corpus de développement prévu. Les chevauchements URL/domaines constatés et l'incohérence sur l'unicité des URL renforcent les réserves.

## Fichier, provenance et intégrité

- Fichier fourni : `data/raw/urls/holdout/Dataset.csv`, CSV ASCII, **15 149 338 octets**, SHA-256 **`d68b3cd0648dcf9c775347416ad1a8995e8a025921fbe3871ca6158d4db3c3a1`**.
- Le schéma comporte 26 colonnes, dont `url` et `label`. Seule la colonne `url` a été chargée pour les contrôles d'overlap; aucune valeur de la colonne `label` n'a été lue, comptée ou utilisée.
- Le schéma et le nombre de lignes concordent avec la fiche officielle URL-Phish v2, DOI `10.17632/65z9twcx3r.2`, publiée le 9 mars 2026 par Linh Dam Minh et Hung Tran Cong. L'origine exacte du fichier local n'a pas pu être confirmée par comparaison à une archive officielle ou à un manifeste éditeur. La fiche déclare CC BY 4.0, `0 = légitime`, `1 = phishing`, 100 000 URL bénignes issues de ROR et 16 600 URL phishing issues de PhishTank. Elle annonce des URL brutes dans la colonne `url` et des variables pré-calculées, lesquelles n'ont pas été utilisées.
- Provenance de LegitPhish déjà documentée : URL de phishing issues notamment d'URLHaus et de **PhishTank**; ses labels ont déjà été consultés et LegitPhish est prévu pour le développement. La candidate et le développement ont donc une source de collecte phishing explicitement commune.

## Audit non étiqueté des URL et domaines

Les clés URL de contrôle sont distinctes de la chaîne brute : schéma et hôte en minuscules, hostname IDNA, port par défaut retiré, fragment ignoré, chemin et query conservés. Les domaines enregistrables sont calculés avec la PSL locale gelée, suffixes privés inclus. Aucun DNS ni HTTP n'a été utilisé. Les résultats ci-dessous proviennent de l'URL seule du holdout.

| Mesure holdout (URL seulement) | Résultat |
|---|---:|
| Lignes URL non vides | 116 600 |
| URL textuelles distinctes | 115 231 |
| URL canoniques valides / distinctes | 116 600 / 115 217 |
| Lignes répétées au-delà du nombre d'URL textuelles distinctes | 1 369 |
| Domaines enregistrables distincts | 93 706 |
| URL canoniques distinctes aussi présentes dans PhiUSIIL + LegitPhish | 603 |
| Domaines enregistrables communs avec PhiUSIIL + LegitPhish | 7 166 |

La fiche décrit les 116 600 URL comme uniques; le fichier contient 116 600 lignes, mais seulement 115 231 chaînes URL textuelles distinctes (115 217 clés canoniques distinctes). Cette divergence est une anomalie de qualité à clarifier. Elle ne permet pas, sans lire les labels, de dire si des répétitions portent des labels contradictoires.

À titre de diagnostic de l'impact potentiel, les chevauchements URL/domaine concerneraient 23 689 lignes du corpus PhiUSIIL + LegitPhish avant nettoyage et conversion; 1 301 autres lignes de développement ont une URL invalide selon l'extracteur. Ensemble, cela ferait 24 990 lignes non retenues. Ces comptes n'ont pas servi à préparer ou partitionner le corpus puisque la candidate est rejetée. Ce ne sont pas des effectifs de partitions et aucune URL/domaine en clair n'est inscrite dans ce rapport.

## Motifs de non-éligibilité

1. **Indépendance de collecte non satisfaite.** URL-Phish obtient les exemples phishing du flux PhishTank; LegitPhish, dans le corpus de développement approuvé, cite aussi PhishTank parmi ses sources. Le protocole de phase 09 dit explicitement qu'un recouvrement substantiel de flux/source invalide la source comme test indépendant, même lorsque les domaines ne se recoupent pas. Le filtrage de 7 166 domaines communs ne supprime pas ce biais de provenance.
2. **Doublons dans la source candidate.** Le fichier ne confirme pas la déclaration de 116 600 URL uniques. Les occurrences répétées pourraient peser plusieurs fois dans la future évaluation et leur convention de déduplication/conflit ne peut pas être déterminée sans labels. Le holdout reste fermé; aucun choix de déduplication externe n'a été fait ici.
3. **Overlap direct et domaines.** 603 URL canoniques distinctes et 7 166 eTLD+1 se retrouvent dans les sources de développement avant filtrage. Même si les groupes concernés étaient retirés du développement, le partage PhishTank subsisterait.

La source reste conservée intacte et réservée; elle n'a pas été évaluée et aucune de ses lignes n'a été utilisée en entraînement. Son empreinte permet d'identifier exactement le fichier reçu, mais ne corrige pas l'absence d'indépendance de collecte.

## Phases et préservation

| Phase | Verdict | Résultat |
|---|---|---|
| 10 — Préparation | **FAIL — candidate non éligible** | Provenance, licence, version et SHA-256 consignés; audit d'overlap sans labels réalisé; préparation des données non lancée à cause des critères d'indépendance et de l'anomalie de doublons. |
| 11 — Réentraînement | **NOT RUN** | Arrêt avant recombinaison/partitionnement, recalcul des 30 features, scaler, pondérations, entraînement et comparaison. Aucun résultat n'est inféré. |

Contrôle de préservation après l'audit : PhiUSIIL SHA-256 `a236549cd369cd80bd478ff8e1779cbf44c58d5c3f79f7a51a1adbed7d06d1c6`; LegitPhish CSV `8685e7901c3b4e73eb43c106cb166cc932dd14f76960a032c713c2c32f09dbcd`; ANN 1 `f91338d41053c640096ef4131f177c7e93f15d631119c575332b005026e957dc`; ANN 2 `4f218ee8ff3f11f3d06a98433bad0694771e093a30acd96203359d374520bac4`; scaler historique `138c17f53636562c88535dcd08770b4fd8576a9b3e16f09787f50d6cd0893e63`; partitions historiques Train/Validation/Test `5f0a1a7418befb28b63fe14fcbcd42b40cc3ef5e60eae0b35fcc65b9591607f5`, `7323cbfedcde0da7144e880104174b6d06f00a639ab14d0c6a51517f96b9c24a`, `00d07a0ef2a14523895c276ae776e3a0e28ec1a02f55cf5350633027d2661409`.

**Fichier créé/modifié dans cette reprise :** ce rapport uniquement. Aucun modèle, scaler, partition, historique, figure d'entraînement ou notebook n'a été créé ou écrasé. Aucun test logiciel n'était pertinent puisqu'aucun code expérimental n'a été ajouté. Aucun push ni merge.

## Suite nécessaire

Il faut choisir une candidate externe issue d'une provenance phishing distincte de toutes les sources de développement, avec URL brutes, labels documentés et licence vérifiable. Elle devra être gelée avant les décisions de développement. Tant qu'une telle candidate n'est pas identifiée, les phases 10–11 ne peuvent pas satisfaire le protocole validé; aucun résultat de réentraînement ne doit être présenté.
