# Phase 11 — Réentraînement ANN v2 et Test interne

**Verdict : PASS pour l'expérience exécutée selon le protocole révisé.** Les performances externes de URL-Phish restent inconnues; son CSV n'a fourni aucun label, score ou métrique aux phases 10–11. Le résultat ci-dessous mesure une séparation interne par domaines des deux sources de développement.

## Conditions d'entraînement

Les deux architectures historiques ont été recréées sans écraser leurs poids : ANN 1 v2 `30 → 64 → 32 → 1` (**4 097 paramètres**) et ANN 2 v2 `30 → 128 → Dropout(0,3) → 64 → Dropout(0,3) → 32 → 1` (**14 337 paramètres**). Les dix runs partagent les nouvelles partitions v2, les 30 features dans le même ordre et le scaler ajusté uniquement sur Train. Chaque architecture utilise les seeds **42, 43, 44, 45 et 46**, Adam `0,001`, Binary Crossentropy, batch 256, au plus 50 epochs, EarlyStopping sur `val_loss` avec patience 7 et restauration des meilleurs poids, puis checkpoint sur `val_loss`. Exécution CPU uniquement.

La politique de pondération a été calculée sur les 193 282 lignes Train : fréquence inverse de chacune des cellules source/classe; une ligne présente dans les deux sources partage sa contribution entre elles. Les comptes Train sont PhiUSIIL légitime **87 979**, PhiUSIIL phishing **62 280**, LegitPhish légitime **24 307**, LegitPhish phishing **42 828**. Les poids sont normalisés à une moyenne de 1 (min **0,6525**, médiane **0,9217**, max **2,3617**) et identiques pour ANN 1 et ANN 2. La Validation reste non pondérée pour la métrique de choix et `val_loss`. Aucune ablation sans pondération n'a été réalisée dans cette phase; l'effet propre des poids ne peut donc pas être isolé.

## Validation au seuil commun 0,50

Les cellules montrent **moyenne ± écart-type** sur cinq seeds. `PR-AUC` est l'aire trapézoïdale de la courbe precision–recall; les scores sigmoid ne sont pas présentés comme des probabilités calibrées.

| Modèle | Macro-F1 | Balanced Accuracy | Precision phishing | Recall phishing | Specificity | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| ANN 1 v2 | 0,995783 ± 0,000098 | 0,996022 ± 0,000093 | 0,998652 ± 0,000066 | 0,993642 ± 0,000152 | 0,998402 ± 0,000078 | 0,998674 | 0,999215 |
| ANN 2 v2 | 0,996002 ± 0,000070 | 0,996228 ± 0,000080 | 0,998715 ± 0,000165 | 0,993979 ± 0,000040 | 0,998476 ± 0,000196 | 0,998659 | 0,999223 |

ANN 2 gagne environ **0,000219** en Macro-F1 global moyen à 0,50, mais son ROC-AUC moyen est légèrement inférieur. Le coût moyen d'entraînement est **69,83 ± 5,86 s** pour ANN 1 et **106,97 ± 38,51 s** pour ANN 2; les dix fits totalisent **884,01 s**. Les epochs exécutées sont 14–18 pour ANN 1 et 13–30 pour ANN 2. Ces coûts incluent les fits, pas la préparation, le balayage des seuils ni les figures.

## Sélection conjointe sur Validation

Le balayage préenregistré de 0,01 à 0,99 maximise d'abord le **Macro-F1 moyen sur les deux sources et cinq seeds**, puis la Balanced Accuracy et le Recall phishing. Le meilleur seuil de chaque architecture est :

| Architecture | Meilleur seuil Validation | Macro-F1 moyen par source et seed | Balanced Accuracy moyenne par source et seed | Recall phishing moyen par source et seed |
|---|---:|---:|---:|---:|
| ANN 1 v2 | 0,45 | 0,996713 | 0,996150 | 0,994789 |
| ANN 2 v2 | **0,53** | **0,996871** | **0,996323** | **0,994871** |

**ANN 2 v2 au seuil 0,53** est sélectionné. Le gain de l'objectif primaire sur ANN 1 est **0,000158** : cinq seeds sur une même collection ne démontrent pas une supériorité statistique générale. Le checkpoint individuel de la seed **42** était prédéfini comme artefact final avant lecture du Test interne. Sur Validation à 0,53, il obtient Macro-F1 **0,996085**, Balanced Accuracy **0,996324**, Precision phishing **0,998929**, Recall phishing **0,993917**, Specificity **0,998730**, avec TN/FP/FN/TP **18 871 / 24 / 137 / 22 386**. Le choix, son seuil, les empreintes du checkpoint et des partitions ont été écrits dans [11_selection.json](v2/11_selection.json) avant toute lecture des valeurs Test.

À seuil 0,53, le Macro-F1 moyen par source vaut **0,994912** (PhiUSIIL) et **0,998464** (LegitPhish) pour ANN 1, contre **0,995277** et **0,998464** pour ANN 2. Les deux sources restent performantes dans les partitions internes, mais le gain moyen d'ANN 2 provient surtout de PhiUSIIL; aucun gain mesurable de Macro-F1 n'apparaît pour LegitPhish à ce seuil. Les lignes communes aux deux sources comptent dans chacune de ces métriques, ce qui limite leur indépendance.

## Test interne après gel

Le checkpoint ANN 2 v2 seed 42 et le seuil 0,53 ont été appliqués une seule fois au **nouveau Test interne de 41 417 URL**, sans réajustement.

| Ensemble | n | Macro-F1 | Balanced Accuracy | Precision phishing | Recall phishing | Specificity | ROC-AUC | PR-AUC | TN / FP / FN / TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Total | 41 417 | **0,995573** | **0,995768** | 0,997994 | 0,993917 | 0,997618 | 0,998533 | 0,999138 | **18 849 / 45 / 137 / 22 386** |
| PhiUSIIL* | 32 197 | 0,995450 | 0,994734 | 0,999622 | 0,989734 | 0,999735 | 0,997636 | 0,998081 | 18 847 / 5 / 137 / 13 208 |
| LegitPhish* | 14 386 | 0,996834 | 0,995968 | 0,995445 | 1,000000 | 0,991935 | 0,999972 | 0,999984 | 5 166 / 42 / 0 / 9 178 |

*Les sous-groupes de source partagent 5 166 URL présentes dans les deux collections; leurs effectifs et erreurs ne s'additionnent pas.* Le Macro-F1 total diminue de **0,000511** par rapport à la Validation du checkpoint choisi. Ce Test interne est indépendant par URL et domaine, mais provient toujours des deux collections utilisées pour le développement. Il ne remplace pas la phase 12 externe. Les résultats historiques PhiUSIIL et les résultats v2 ne sont pas directement comparables : corpus, filtrage, pondération et partitions ont changé.

Avec **500 tirages bootstrap de domaines** (seed 42) sur le modèle et le seuil déjà figés, l'intervalle percentile 95 % du Macro-F1 est **[0,995339 ; 0,996779]** sur Validation et **[0,993544 ; 0,996980]** sur Test interne. Celui de la Balanced Accuracy est respectivement **[0,995580 ; 0,997009]** et **[0,993588 ; 0,997255]**. Ce sont des intervalles descriptifs conditionnels aux domaines observés; ils n'incluent ni l'incertitude des labels ni celle de la provenance. Les tirages et résultats sont dans [11_group_bootstrap.json](v2/11_group_bootstrap.json).

## Artefacts et vérifications

- Scripts : `phishguard/url_model/generalization_prepare.py`, `generalization_train.py` et `generalization_uncertainty.py`.
- Notebooks exécutés : `notebooks/08_url_generalization_preparation.ipynb` (3 cellules de code) et `09_url_generalization_training.ipynb` (5 cellules de code). La restriction locale sur les sockets Jupyter a empêché `nbconvert --execute`; les cellules ont été exécutées intégralement dans un même processus Python, avec sorties et compteurs enregistrés dans les notebooks.
- Données et scaler v2, ignorés par Git : `data/processed/urls/v2/`, `models/url/v2/scaler.joblib`.
- Checkpoints v2, ignorés par Git : cinq `ann1_seed*.keras` et cinq `ann2_seed*.keras` dans `models/url/v2/`; sélection copiée dans `models/url/v2/selection.json`.
- Résultats et historiques versionnables : [11_training_results.json](v2/11_training_results.json), [11_internal_test.json](v2/11_internal_test.json), `reports/url/v2/*_history.csv`, `validation_threshold_scan.csv` et figures sous `reports/url/v2/figures/`. La matrice par ligne `reports/url/v2/validation_scores.npz` est conservée uniquement en local et exclue de Git; `generalization_uncertainty.py` en a besoin pour recalculer le bootstrap Validation. Le bootstrap déjà calculé reste livré dans `11_group_bootstrap.json`. Une reproduction intégrale nécessite les artefacts locaux de l'expérience; aucune régénération n'est demandée pour la livraison.
- Tests : **48 réussis** dans la suite complète, dont cinq ciblant la préparation, la pondération et le bootstrap v2. Les dix checkpoints se rechargent, ont le nombre attendu de paramètres et produisent des scores finis. Les empreintes de toutes les sources, du holdout, des deux ANN historiques, de l'ancien scaler et des anciennes partitions sont inchangées. L'empreinte du fichier de sélection correspond à celle requise par le résultat Test interne.

## Limites

Le partage de PhishTank avec LegitPhish interdit de présenter le futur test externe comme totalement indépendant des sources de collecte. La séparation par eTLD+1 ne garantit pas l'indépendance des campagnes ou organisations multi-domaines. Les URL de provenance commune aux deux sources de développement rendent les métriques par source partiellement dépendantes. Les seuils et poids choisis sur le développement peuvent refléter sa prévalence et ses mécanismes de collecte. Aucune mesure de phase 12 n'a été faite et aucune amélioration de généralisation externe n'est revendiquée.
