# Phase 06 — ANN 2 avec Dropout

## Entrées figées et architecture

ANN 2 a réutilisé les mêmes **164 759 lignes Train** et **35 306 lignes Validation**, les 30 caractéristiques `float32`, le scaler et la convention **0 = légitime, 1 = phishing** de la phase 04. Les empreintes SHA-256 des trois archives de partition, du manifeste, du scaler, des métadonnées et du checkpoint ANN 1 ont été vérifiées avant et après l'entraînement : elles sont inchangées. Seuls l'en-tête et l'empreinte de l'archive Test ont été lus ; aucune valeur Test n'a servi à l'entraînement.

| Couche | Paramètres |
|---|---:|
| Input(30) | 0 |
| Dense(128, ReLU) | 3 968 |
| Dropout(0,3) | 0 |
| Dense(64, ReLU) | 8 256 |
| Dropout(0,3) | 0 |
| Dense(32, ReLU) | 2 080 |
| Dense(1, Sigmoid) | 33 |
| **Total entraînable** | **14 337** |

Le modèle partage avec ANN 1 les mêmes fonctions de chargement et vérification, configuration CPU, compilation, métriques, chronométrage et contrôle des valeurs finies. Il utilise Adam à **0,001**, Binary Crossentropy, batch **256**, seed **42**, mélange du Train, maximum **50 epochs**, `EarlyStopping(monitor="val_loss", patience=7, restore_best_weights=True)` et un checkpoint du minimum de `val_loss`. Les métriques Keras suivies sont Accuracy, Precision, Recall, ROC-AUC et PR-AUC, avec phishing comme classe positive. Le seuil initial est **0,5** ; le score Sigmoid n'est pas calibré. Le CPU utilise 2 threads intra-op et 2 threads inter-op.

## Entraînement et Validation

L'entraînement a exécuté **35 epochs**, avec la meilleure à l'epoch **28** (`val_loss = 0,018938`). Le temps `fit` est **207,972 s**, soit **5,890 s par epoch** en moyenne. Le [CSV d'historique](05_ann_improved_history.csv) contient toutes les epochs et leurs durées. Le [checkpoint local](../../models/url/ann_improved.keras) compte **211 319 octets** et a pour SHA-256 `4f218ee8ff3f11f3d06a98433bad0694771e093a30acd96203359d374520bac4`.

| Métrique Keras à l'epoch 28 | Train | Validation |
|---|---:|---:|
| Loss | 0,018447 | 0,018938 |
| Accuracy | 0,996419 | 0,996403 |
| Precision | 0,999356 | 0,999332 |
| Recall | 0,992255 | 0,992240 |
| ROC-AUC approximée | 0,997981 | 0,997628 |
| PR-AUC approximée | 0,998434 | 0,998206 |

Sur Validation, au seuil **0,5**, les métriques exactes de la même méthode que pour ANN 1 sont : **Accuracy 0,996403**, **Precision 0,999332**, **Recall 0,992240**, **F1 0,995774**, **Specificity 0,999506**, **ROC-AUC 0,997833**, **PR-AUC trapézoïdale 0,998294**, **Average Precision 0,998292**. La matrice de confusion donne **TN 20 218, FP 10, FN 117, TP 14 961**. Les AUC Keras de l'historique utilisent des seuils discrétisés et diffèrent donc légèrement des valeurs scikit-learn calculées sur les scores complets.

Le modèle rechargé reproduit les **35 306** scores de Validation avec un écart maximal de **0,0**. L'historique ne contient aucun NaN, les scores sont finis dans `[0,1]`, et les empreintes des entrées et d'ANN 1 sont inchangées. Le notebook [05_url_ann_improved.ipynb](../../notebooks/05_url_ann_improved.ipynb) a exécuté ses deux cellules de code sans erreur.

## Courbes et limites

Les [courbes de loss](figures/14_improved_loss.png) et d'[accuracy](figures/15_improved_accuracy.png) montrent une convergence rapide puis un plateau. À la meilleure epoch, l'écart de loss Validation–Train est **0,000491**, plus faible que pour ANN 1 ; après l'epoch 28, `val_loss` fluctue légèrement au-dessus de son minimum. Le Dropout est actif pendant Train et inactif pendant Validation : ces deux pertes ne sont donc pas directement comparables terme à terme. Il n'y a pas de signe marqué d'overfitting ou d'underfitting sur cette Validation, mais une seule exécution ne permet pas de conclure sur la stabilité statistique. Le Dropout augmente le coût d'entraînement et le nombre de paramètres ; ses effets doivent être jugés par la comparaison à règles égales, sans supposer ANN 2 supérieur.

Les détails reproductibles, hyperparamètres, versions et empreintes sont dans [05_ann_improved_results.json](05_ann_improved_results.json). Aucun seuil n'a été réglé et aucune valeur Test n'a été examinée durant cette phase. Aucun modèle ANN 1 n'a été réentraîné, et aucun push ou merge n'a été effectué.

**Verdict : PASS pour la phase 06.**
