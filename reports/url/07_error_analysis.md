# Phase 08 — Erreurs et généralisation des modèles URL

Exécution locale le 24 décembre 2026, branche `feature/url-detection`. Aucune URL des datasets n'a été résolue ou visitée. Les scores sigmoid ne sont pas des probabilités calibrées.

## Artefacts figés

La sélection de phase 07 est ANN 2, 14 337 paramètres, seuil 0,52. Les empreintes SHA-256 vérifiées sont : ANN 1 `f91338d41053c640096ef4131f177c7e93f15d631119c575332b005026e957dc`, ANN 2 `4f218ee8ff3f11f3d06a98433bad0694771e093a30acd96203359d374520bac4`, scaler `138c17f53636562c88535dcd08770b4fd8576a9b3e16f09787f50d6cd0893e63` et sélection `15049852ad516c69ecef161972f9bfd7e9ed457906fe7c2febc41b107ec18d8c`. Les empreintes du manifeste et des partitions Train, Validation et Test correspondent aux deux entraînements et à la sélection. Les matrices de confusion recalculées pour ANN 1 et ANN 2 sont identiques à celles de la phase 07.

`ann_baseline.py` n'a pas de version Git suivie permettant une comparaison ligne par ligne avec la phase 05 : les fichiers de ces phases sont encore non suivis dans ce dépôt local. Ses fonctions communes ont une valeur de seuil par défaut de 0,5. L'empreinte du modèle ANN 1 est inchangée et ses prédictions Test reproduisent exactement la phase 07 (TN 20 217, FP 10, FN 131, TP 14 947). Aucune modification de poids, de scaler, d'hyperparamètre ou de seuil n'a été effectuée.

## Erreurs sur PhiUSIIL Test

35 305 URL : 20 227 légitimes et 15 078 phishing. ANN 2 au seuil figé de 0,52 donne TN 20 218, FP **9**, FN **129**, TP 14 949 ; accuracy 0,996091, precision 0,999398, recall 0,991444, F1 0,995406, ROC-AUC 0,997716 et PR-AUC 0,998220.

| Groupe | Effectif | Score médian | Longueur URL médiane | Longueur hôte médiane | Entropie médiane | HTTPS (part) | IP (part) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Faux négatifs | 129 | 0,0082 | 28 | 20 | 3,951 | 100 % | 0 % |
| Vrais positifs | 14 949 | 1,0000 | 32 | 21 | 4,026 | 40,5 % | 0,64 % |
| Faux positifs | 9 | 0,7588 | 36 | 28 | 4,042 | 100 % | 0 % |
| Vrais négatifs | 20 218 | 0,0030 | 27 | 19 | 3,867 | 100 % | 0 % |

Les faux négatifs ressemblent davantage aux légitimes par leur schéma HTTPS, leur faible longueur et l'absence habituelle de chemin et de requête. Les faux positifs sont rares ; leurs hôtes sont plus longs que ceux des vrais négatifs. Une partie des erreurs possède un score très éloigné du seuil : changer légèrement le seuil ne les résoudrait pas. Les sous-domaines sont généralement présents dans les quatre groupes (médiane : 1), donc cette caractéristique seule ne distingue pas les erreurs. Les IP sont absentes des 138 erreurs observées ; leur effet sur ces erreurs ne peut pas être estimé. Les mots clés suspects, l'encodage pour cent et les informations utilisateur sont peu fréquents ; l'analyse complète des moyennes, médianes et fréquences se trouve dans le JSON.

Exemples **anonymisés et non cliquables** :

| Type | Identifiant dérivé de l'indice | Structure | Score |
|---|---|---|---:|
| FN | `c762a7ae77bf` | HTTPS · [hôte masqué] · 0 segment de chemin · sans requête | 0,4389 |
| FN | `79b56dffb6dc` | HTTPS · [hôte masqué] · 0 segment de chemin · sans requête | 0,4141 |
| FP | `78d29c8e5547` | HTTPS · [hôte masqué] · 0 segment de chemin · sans requête | 0,5530 |
| FP | `6adca0779bf1` | HTTPS · [hôte masqué] · 0 segment de chemin · sans requête | 0,5711 |

Figures : [scores Test](figures/23_test_error_scores.png), [caractéristiques des erreurs](figures/24_test_error_features.png), [importance par permutation](figures/25_validation_permutation_importance.png).

## Représentations communes et importance des caractéristiques

Le découpage par domaines ne donne pas des vecteurs lexicaux uniques à chaque partition. Train/Validation partagent 5 344 vecteurs distincts (25 420 lignes de Validation concernées), Train/Test 5 438 (26 023 lignes de Test), Validation/Test 3 296 (23 045 lignes de Test). Parmi ces vecteurs communs, respectivement 311, 326 et 129 ont des labels non cohérents entre partitions ou au sein d'une partition. Ce n'est pas une preuve de fuite par URL ou domaine : plusieurs chaînes distinctes peuvent avoir exactement les mêmes 30 valeurs. Cela limite toutefois l'indépendance des représentations et l'interprétation des performances internes.

Sur **Validation uniquement**, trois permutations indépendantes par caractéristique, seed 42, mesurent la baisse moyenne de F1 d'ANN 2 au seuil figé. Les principales associations sont `is_https` (0,2599), `slash_count` (0,1636), `subdomain_count` (0,0737), `path_depth` (0,0386), `hostname_length` (0,0272) et `question_count` (0,0194). Ce sont des mesures d'association avec la performance, **pas des effets causaux**. Les caractéristiques corrélées peuvent partager leur information et masquer mutuellement leur importance : dans l'analyse de phase 03, `slash_count` et `path_depth` ont une corrélation de 0,887, `ampersand_count` et `query_param_count` de 0,955. L'importance très élevée de HTTPS peut aussi refléter le mode de collecte des sources plutôt qu'une propriété générale du phishing.

## Évaluation externe : LegitPhish v2

Source officielle : [LegitPhish Dataset, Mendeley Data, DOI 10.17632/hx4m73v2sf.2](https://data.mendeley.com/datasets/hx4m73v2sf/2), publié le 22 mai 2025 par Rachana Potpelwar, Uday Kulkarni et Jaishri Waghmare, sous licence CC BY 4.0. Archive téléchargée le 24 décembre 2026 : 1 816 706 octets, SHA-256 `ff4d9bc3d64027eb9037dfa4916eef5314b185f6354bac87c15285f59ad0473e`; test d'intégrité ZIP réussi. CSV original extrait sans modification : 8 963 838 octets, SHA-256 `8685e7901c3b4e73eb43c106cb166cc932dd14f76960a032c713c2c32f09dbcd`. La source annonce 101 219 URL mais ses deux effectifs de classes totalisent 101 218 ; le CSV contient effectivement **une ligne sans label**. Sa convention est 0 = phishing, 1 = légitime ; elle est inversée en mémoire uniquement pour l'évaluation.

| Étape d'exclusion, séquentielle | Total | Phishing source | Légitime source |
|---|---:|---:|---:|
| CSV original | 101 219 | 63 678 | 37 540 |
| Label manquant | 1 | 0 | 0 |
| URL invalides selon l'extracteur | 1 309 | 1 309 | 0 |
| URL à labels contradictoires | 0 | 0 | 0 |
| Doublons URL + label | 346 | 186 | 160 |
| URL exactement présentes dans PhiUSIIL | 36 935 | 0 | 36 935 |
| Domaine enregistrable présent dans PhiUSIIL | 555 | 385 | 170 |
| **Reste évalué** | **62 073** | **61 798** | **275** |

Le reste représente 25 864 domaines enregistrables distincts et 99,557 % de phishing. L'exclusion d'une URL exacte précède celle des domaines, donc les effectifs ne sont pas additionnés deux fois. Les domaines sont calculés avec la même liste publique de suffixes locale que la phase 04. Aucune URL ni aucun domaine retenu ne figure dans PhiUSIIL selon ces deux comparaisons.

| Cohorte / modèle / seuil | Accuracy | Precision | Recall | F1 | Spécificité | ROC-AUC | PR-AUC | TN / FP / FN / TP |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| PhiUSIIL Test / ANN 1 / 0,50 | 0,9960 | 0,9993 | 0,9913 | 0,9953 | 0,9995 | 0,9977 | 0,9983 | 20 217 / 10 / 131 / 14 947 |
| PhiUSIIL Test / ANN 2 / 0,52 | 0,9961 | 0,9994 | 0,9914 | 0,9954 | 0,9996 | 0,9977 | 0,9982 | 20 218 / 9 / 129 / 14 949 |
| LegitPhish filtré / ANN 1 / 0,50 | 0,995457 | 0,995569 | 0,999887 | 0,997723 | **0,000** | 0,536894 | 0,997935 | 0 / 275 / 7 / 61 791 |
| LegitPhish filtré / ANN 2 / 0,52 | 0,995570 | 0,995570 | 1,000000 | 0,997780 | **0,000** | 0,508733 | 0,997822 | 0 / 275 / 0 / 61 798 |

La prévalence externe de phishing (99,557 %) rend accuracy, precision, F1 et PR-AUC proches de 1 même pour une règle qui prédit toujours « phishing ». Le résultat utile ici est que **les 275 légitimes externes sont tous classés phishing par les deux modèles** ; l'AUC ROC d'ANN 2 est proche de 0,5. La comparaison brute des scores internes et externes est donc trompeuse. La collecte déclarée sur la fiche Mendeley (sources malveillantes et sites généralistes distincts) peut créer des indices propres à chaque source ; l'ampleur du chevauchement exact avec PhiUSIIL montre en outre que les deux collections ne sont pas indépendantes avant filtrage. L'échantillon légitime restant est petit, ce qui limite les conclusions sur l'ensemble du trafic réel. Figure : [comparaison externe](figures/26_external_comparison.png).

## Cas fonctionnels et verdict

Sept cas synthétiques à domaines réservés ont testé le parcours local : URL simple, URL complexe, indices suspects, URL invalide, URL très longue, URL encodée et adresse IP. Six chaînes valides ont produit des caractéristiques et un score fini ; l'URL invalide a été rejetée comme prévu. Les six scores valent 1,0 dans cet essai, y compris les chaînes conçues comme légitimes : c'est un signal de comportement hors distribution, **pas une métrique de généralisation** ni une vérité de terrain.

Livrables de cette phase : `phishguard/url_model/error_analysis.py`, `external_evaluation.py`, `notebooks/07_url_error_analysis.ipynb`, ce rapport, `07_error_analysis_summary.json`, `07_external_results.json`, les figures 23 à 26, `tests/test_url_phase08.py` et la mise à jour du README du module. L'archive et le CSV externes originaux restent locaux dans `data/raw/urls/` et sont exclus de Git. Le notebook (8 cellules, dont 6 exécutables) a été exécuté intégralement en 49,06 s ; l'audit local a pris 10,20 s et l'évaluation externe 28,52 s lors de ce passage. La suite donne **43 tests réussis**. Aucun modèle ni scaler n'a été réécrit, et aucun push ou merge n'a été effectué.

**Verdict de phase 08 : PASS pour l'audit, les exclusions et l'exécution reproductible ; FAIL pour la généralisation utile aux URL légitimes externes.** Les modèles et le seuil demeurent figés. Une validation sur d'autres sources indépendantes et plus équilibrées est nécessaire avant un usage réel.
