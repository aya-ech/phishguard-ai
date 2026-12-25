# Phase 05 — ANN 1 de référence

## Données figées et exécution

L'entraînement a utilisé exclusivement les archives **Train (164 759 × 30)** et **Validation (35 306 × 30)** de la phase 04. Seuls l'en-tête **(35 305 × 30)** et l'empreinte de l'archive Test ont été vérifiés : aucune valeur Test n'a été chargée, évaluée ou utilisée pour régler le modèle. Les 30 caractéristiques `float32` et le scaler `StandardScaler` existants ont été réutilisés sans transformation supplémentaire. Les labels suivent **0 = légitime, 1 = phishing**. Le manifeste de séparation par domaine, les trois archives, le scaler et les métadonnées ont été contrôlés par empreinte SHA-256 avant et après l'entraînement ; toutes les empreintes sont identiques. Les valeurs sont consignées dans [04_ann_baseline_results.json](04_ann_baseline_results.json). La source CSV et la PSL conservent également leurs empreintes de phase 04.

TensorFlow **2.22.1** et Keras **3.16.0** n'ont détecté qu'un périphérique CPU. L'exécution a limité `intra_op` et `inter_op` à **2 threads** chacun, avec `OMP_NUM_THREADS=2`. Aucune URL du dataset n'a été ouverte ou résolue.

## Architecture et hyperparamètres

| Couche | Sortie | Paramètres |
|---|---:|---:|
| Input | 30 | 0 |
| Dense(64, ReLU) | 64 | 1 984 |
| Dense(32, ReLU) | 32 | 2 080 |
| Dense(1, Sigmoid) | 1 | 33 |
| **Total entraînable** | | **4 097** |

Optimiseur **Adam**, learning rate **0,001**, perte **BinaryCrossentropy**, batch size **256**, maximum **50 epochs**, seed **42**, mélange du Train activé. `EarlyStopping` surveille `val_loss`, avec patience **7** et restauration des meilleurs poids. `ModelCheckpoint` sauvegarde le meilleur modèle selon `val_loss` dans `models/url/ann_baseline.keras`. Aucun Dropout, Batch Normalization, L2, SMOTE ou ajustement du seuil n'a été utilisé. Le seuil de classification est **0,5** ; la sortie Sigmoid est un score non calibré.

L'entraînement final a exécuté **29 epochs**. La meilleure est la **22e** (`val_loss = 0,019053`). Le temps moyen mesuré par epoch est **4,624 s** ; `fit` a pris **135,794 s**. L'historique complet, y compris le temps de chaque epoch, est dans [04_ann_baseline_history.csv](04_ann_baseline_history.csv).

## Résultats

Les métriques Keras suivies à la meilleure epoch sont :

| Métrique | Train | Validation |
|---|---:|---:|
| Binary crossentropy | 0,017980 | 0,019053 |
| Accuracy | 0,996492 | 0,996261 |
| Precision | 0,999456 | 0,999065 |
| Recall | 0,992326 | 0,992174 |
| ROC-AUC Keras | 0,998004 | 0,997611 |
| PR-AUC Keras | 0,998469 | 0,998201 |

Sur **Validation uniquement**, les métriques exactes calculées à partir des scores du meilleur modèle rechargé et du seuil fixe 0,5 sont :

| Métrique | Valeur |
|---|---:|
| Accuracy | 0,996261 |
| Precision phishing | 0,999065 |
| Recall phishing | 0,992174 |
| F1 phishing | 0,995608 |
| Specificity légitime | 0,999308 |
| ROC-AUC (scikit-learn) | 0,997953 |
| PR-AUC trapézoïdale | 0,998341 |
| Average Precision | 0,998339 |

Les AUC Keras de l'historique sont des approximations par seuils discrétisés ; les valeurs scikit-learn sont calculées après entraînement sur les scores de Validation. **PR-AUC trapézoïdale** et **Average Precision** sont deux calculs distincts. La classe positive est toujours phishing (1).

| Vérité / prédiction | Légitime (0) | Phishing (1) |
|---|---:|---:|
| Légitime (0) | **TN 20 214** | **FP 14** |
| Phishing (1) | **FN 118** | **TP 14 960** |

La référence naïve prédisant toujours la classe majoritaire, légitime, obtient **0,572934 d'accuracy**, avec recall et F1 phishing nuls. Elle sert uniquement de contexte ; aucune comparaison de modèle n'a modifié le seuil ou les partitions.

## Courbes et interprétation

- [Loss Train/Validation](figures/09_baseline_loss.png) : les pertes baissent puis se stabilisent. Après l'epoch 22, le Train baisse encore légèrement tandis que `val_loss` oscille au-dessus de son minimum. L'écart à la meilleure epoch est faible (**0,001073**) ; cela suggère une légère saturation, sans signe marqué d'overfitting ni d'underfitting sur cette Validation.
- [Accuracy Train/Validation](figures/10_baseline_accuracy.png) : les deux courbes sont proches et plafonnent autour de 99,6 %.
- [ROC Validation](figures/11_baseline_roc.png) et [Precision–Recall Validation](figures/12_baseline_pr.png) : les scores séparent fortement les classes sur ce dataset, avec la prévalence phishing indiquée sur la courbe PR.
- [Matrice de confusion Validation](figures/13_baseline_confusion.png) : **118 faux négatifs** contre **14 faux positifs** au seuil 0,5. Ces 118 URL phishing manquées restent le principal type d'erreur à examiner dans une phase ultérieure, sans réglage de seuil ici.

Ces performances élevées concernent PhiUSIIL et une séparation par domaine enregistrable. Elles ne démontrent ni calibration du score Sigmoid ni généralisation temporelle ou à d'autres campagnes. Les biais de collecte et les indices lexicaux très discriminants restent des explications possibles ; aucun score Test n'est disponible à ce stade.

## Contrôles et livrables

Le modèle sauvegardé a été rechargé : l'écart absolu maximal des **35 306** scores de Validation avec le modèle en mémoire est **0,0**. Les prédictions sont finies et bornées dans `[0,1]`. L'historique ne contient aucun NaN. Le notebook [04_url_ann_baseline.ipynb](../../notebooks/04_url_ann_baseline.ipynb) a exécuté ses **2 cellules de code sans erreur**. `pytest -q` : **36 tests réussis**, dont 4 tests ANN nouveaux ; ils vérifient la structure, les 4 097 paramètres, la sauvegarde/recharge, les scores, le preprocessing et l'immuabilité des entrées. `git diff --check` ne signale aucune erreur.

Livrables de cette phase : `phishguard/url_model/ann_baseline.py`, le notebook, le checkpoint local ignoré par Git, ce rapport, le JSON de résultats, le CSV d'historique, les cinq figures `09` à `13` et `tests/test_url_ann_baseline.py`. Le README du module documente leur exécution. Aucun autre module, aucune partition, aucun scaler ni aucune caractéristique n'a été modifié ; aucun push ou merge n'a été effectué. Aucun problème bloquant n'a été rencontré.

**Verdict : PASS pour la phase 05.**
