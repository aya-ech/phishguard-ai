# Phase 07 — Comparaison ANN 1 / ANN 2 et Test final

## Protocole et verrouillage du choix

Les deux checkpoints des phases 05 et 06 ont été rechargés. Leurs empreintes, celles des partitions, du manifeste et du scaler correspondent aux résultats enregistrés. La comparaison emploie les mêmes scores Sigmoid, la même classe positive (**phishing = 1**), les mêmes calculs scikit-learn et le seuil initial **0,5**. Les scores Sigmoid ne sont pas des probabilités calibrées.

La sélection a été faite **exclusivement sur Validation** selon l'ordre fixé avant le Test : **F1 phishing**, puis **Recall**, puis **Precision**, puis moins de paramètres et inférence plus rapide. Une seule fois le modèle choisi, le seuil a été balayé de **0,01 à 0,99** par pas de **0,01**, avec priorité F1 puis Recall en cas d'égalité. Le [fichier de sélection](06_selection.json) et sa copie locale `models/url/selected_model_metadata.json` ont été écrits avant la première lecture des valeurs Test. Leur SHA-256 figé est `15049852ad516c69ecef161972f9bfd7e9ed457906fe7c2febc41b107ec18d8c`. L'évaluation Test refuse une sélection absente ou modifiée. Le [notebook comparatif](../../notebooks/06_url_model_comparison.ipynb) exécute ces deux étapes dans cet ordre, sans réentraîner ANN 1 ni ANN 2.

## Comparaison sur Validation

| Mesure, seuil 0,5 | ANN 1 | ANN 2 |
|---|---:|---:|
| Accuracy | 0,996261 | **0,996403** |
| Precision phishing | 0,999065 | **0,999332** |
| Recall phishing | 0,992174 | **0,992240** |
| **F1 phishing** | 0,995608 | **0,995774** |
| Specificity | 0,999308 | **0,999506** |
| ROC-AUC | **0,997953** | 0,997833 |
| PR-AUC trapézoïdale | **0,998341** | 0,998294 |
| Average Precision | **0,998339** | 0,998292 |
| TN / FP / FN / TP | 20 214 / 14 / 118 / 14 960 | 20 218 / 10 / 117 / 14 961 |
| Paramètres entraînables | 4 097 | 14 337 |
| Entraînement `fit` | 135,794 s | 207,972 s |
| Inférence Validation, médiane de 3 passages | 0,0331 s | 0,0834 s |
| Modèle sauvegardé | 78 508 octets | 211 319 octets |

Le chronométrage d'inférence suit un préchauffage de 256 lignes ; il mesure trois passages complets de Validation en mémoire et rapporte la médiane, sans temps de chargement du modèle ou du scaler. Sur cette machine, ANN 2 a **3,50×** plus de paramètres, demande **1,53×** le temps d'entraînement, **2,52×** le temps d'inférence mesuré sur Validation et occupe **2,69×** l'espace disque. Ces temps courts fluctuent avec la charge CPU ; ils ne constituent pas un benchmark de déploiement.

**ANN 2 est sélectionné** car son F1 sur Validation est supérieur de **0,000166**, critère principal. Il évite 4 faux positifs et 1 faux négatif supplémentaires au seuil 0,5. ANN 1 conserve un ROC-AUC, une PR-AUC et une Average Precision légèrement supérieurs, ainsi qu'un coût nettement moindre. La différence de F1 est très faible : un seul entraînement de chaque architecture ne démontre pas une supériorité statistique d'ANN 2. L'ordre des critères défini ci-dessus impose néanmoins ce choix pour cette expérience.

Les [courbes de loss/accuracy ANN 2](figures/14_improved_loss.png), la [comparaison des scores](figures/16_validation_metrics.png), les [ROC](figures/17_validation_roc_overlay.png), les [courbes PR](figures/18_validation_pr_overlay.png), les [matrices de confusion](figures/19_validation_confusion_comparison.png) et les [coûts](figures/21_model_costs.png) rendent ces écarts visibles. Les deux courbes d'entraînement sont proches de leurs courbes Validation à leur meilleure epoch ; le plateau de Validation et la baisse résiduelle du Train signalent une légère saturation, sans overfitting ou underfitting marqué. ANN 2 ne présente pas de gain évident en ROC-AUC/PR-AUC malgré ses paramètres supplémentaires.

## Seuil retenu sur Validation

Le balayage de 99 seuils, sauvegardé dans [06_threshold_scan_validation.csv](06_threshold_scan_validation.csv), retient **0,52** pour ANN 2. La [figure du balayage](figures/20_validation_threshold_scan.png) montre le compromis Precision–Recall–F1.

| ANN 2 sur Validation | Seuil 0,50 | Seuil 0,52 |
|---|---:|---:|
| Precision | 0,999332 | **0,999399** |
| Recall | 0,992240 | 0,992240 |
| F1 | 0,995774 | **0,995807** |
| FP | 10 | **9** |
| FN | 117 | 117 |

Le seuil 0,52 enlève **un faux positif** sur Validation sans nouveau faux négatif. Le gain est minuscule et pourrait ne pas se reproduire. Les ROC-AUC, PR-AUC et Average Precision ne dépendent pas de ce seuil et restent identiques pour ANN 2.

## Test indépendant, après sélection figée

Le Test comprend **35 305 lignes**, dont **20 227 légitimes** et **15 078 phishing**. Il a été chargé après écriture et vérification du choix ANN 2 / 0,52. Aucun modèle ni seuil n'a été modifié à partir de ces résultats.

| Mesure sur Test | ANN 1, 0,50 | ANN 2, 0,50 | ANN 2, 0,52 figé |
|---|---:|---:|---:|
| Accuracy | 0,996006 | 0,996091 | 0,996091 |
| Precision phishing | 0,999331 | 0,999398 | 0,999398 |
| Recall phishing | 0,991312 | 0,991444 | 0,991444 |
| **F1 phishing** | 0,995305 | 0,995406 | 0,995406 |
| Specificity | 0,999506 | 0,999555 | 0,999555 |
| ROC-AUC | **0,997747** | 0,997716 | 0,997716 |
| PR-AUC trapézoïdale | **0,998251** | 0,998220 | 0,998220 |
| Average Precision | **0,998249** | 0,998217 | 0,998217 |
| TN / FP / FN / TP | 20 217 / 10 / 131 / 14 947 | 20 218 / 9 / 129 / 14 949 | 20 218 / 9 / 129 / 14 949 |
| Inférence Test, médiane de 3 passages | 0,0251 s | 0,0676 s | 0,0676 s |

La [figure des matrices Test](figures/22_test_confusion_comparison.png) donne les comptes de chaque scénario. Le seuil **0,52 produit exactement les mêmes prédictions que 0,50 sur Test** : le faux positif gagné sur Validation n'a pas été gagné ici. Le F1 du modèle sélectionné baisse de **0,995807** sur Validation à **0,995406** sur Test ; le Recall baisse de **0,992240** à **0,991444**. Ces variations restent faibles, mais elles sont rapportées sans ajustement post-Test. ANN 2 améliore le F1 Test d'environ **0,000100** face à ANN 1 au seuil 0,5, au prix de son coût plus élevé.

## Vérifications et limites

Les deux modèles rechargés reproduisent les métriques de Validation enregistrées. Les empreintes des partitions, du scaler, d'ANN 1, d'ANN 2 et du fichier de sélection ont été contrôlées. Le Test reste distinct par indices de lignes, et le manifeste de phase 04 garantit l'exclusivité des groupes. Les scores sont finis dans `[0,1]`. Les deux notebooks des phases 06 et 07 ont exécuté toutes leurs cellules de code sans erreur. La suite complète de tests et le contrôle Git sont documentés dans le compte rendu final de ces phases.

Les résultats portent sur PhiUSIIL et une séparation par domaine enregistrable ; des campagnes ou domaines nouveaux, des changements temporels et des biais de collecte peuvent dégrader les performances. Les groupes par PSL réduisent les fuites entre sous-domaines reconnus, sans prouver l'indépendance de toutes les entités ou sources de collecte. Les scores Sigmoid ne sont pas calibrés. La recherche du seuil sur Validation peut produire un gain fragile, comme le montre l'absence de changement sur Test. Les temps d'inférence mesurés sur ce CPU local excluent le parsing de l'URL et l'extraction des 30 caractéristiques. Aucune intégration Streamlit, requête réseau vers les URL, push ou merge n'a été effectuée.

**Verdict : PASS pour la phase 07.**
