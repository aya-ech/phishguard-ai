# Phase 12 — Évaluation externe finale URL-Phish v2

**Verdict expérimental : PASS pour l'exécution du protocole figé. Verdict de généralisation : FAIL.** Le modèle ANN 2 v2 ne doit pas contribuer aux décisions automatiques de risque. Le holdout a été consommé une seule fois et ne peut plus servir au choix des features, du modèle, du scaler ou du seuil.

## Source et protocole

URL-Phish v2 (DOI `10.17632/65z9twcx3r.2`, licence CC BY 4.0 selon la fiche de provenance documentée en phase 09) a été réservé avant le réentraînement. Le CSV brut `data/raw/urls/holdout/Dataset.csv` a l'empreinte SHA-256 `d68b3cd0648dcf9c775347416ad1a8995e8a025921fbe3871ca6158d4db3c3a1`. La convention source est **0 = légitime, 1 = phishing**; aucun renversement des labels n'a été appliqué. Le modèle `ann2_seed42.keras`, son scaler v2, l'ordre des 30 features et le seuil **0,53** ont été figés sur Validation avant la lecture des labels externes. Le script a vérifié leurs empreintes et l'absence de chevauchement avec le développement : **0 URL canoniques et 0 groupes de domaines** communs aux 276 117 lignes de développement.

La règle de nettoyage annoncée en phase 10 a été appliquée telle quelle : URL invalides exclues; toutes les occurrences d'une clé canonique à labels contradictoires exclues; première ligne conservée pour les doublons de même label. Sur **116 600** lignes brutes : **0** label invalide ou manquant, **1** URL invalide, **0** clé canonique conflictuelle, **0** ligne exclue pour conflit et **1 383** doublons de même label retirés. L'évaluation porte sur **115 216** URL, dont **98 639 légitimes** et **16 577 phishing**, réparties sur **93 706** groupes de domaines. Le fichier brut est resté intact. Aucune URL du dataset n'a été visitée, résolue ou affichée dans ce rapport.

## Résultats mesurés au seuil figé

| Mesure | Test interne v2 | Test externe URL-Phish v2 |
|---|---:|---:|
| Macro-F1 | 0,995573 | **0,205071** |
| Balanced Accuracy | 0,995768 | **0,532269** |
| Precision phishing | 0,997994 | **0,152423** |
| Recall phishing | 0,993917 | **0,985522** |
| Specificity / Recall légitime | 0,997618 | **0,079015** |
| ROC-AUC | 0,998533 | **0,430659** |
| PR-AUC trapézoïdale | 0,999138 | **0,212691** |

Sur l'externe, l'accuracy est **0,209441**, le F1 phishing **0,264013**, le F1 légitime **0,146129** et l'Average Precision **0,118872**. La matrice de confusion, dans l'ordre réel/prédit `[légitime, phishing]`, est :

| Réel \ Prédit | Légitime | Phishing |
|---|---:|---:|
| Légitime | **7 794** (TN) | **90 845** (FP) |
| Phishing | **240** (FN) | **16 337** (TP) |

Le modèle détecte la plupart des URL phishing de cette source, mais classe **92,10 %** des URL légitimes comme phishing. Les scores sigmoid ne sont pas des probabilités calibrées. Le ROC-AUC inférieur à 0,5 indique une faible capacité de classement sur cette cohorte; aucune correction a posteriori du seuil n'a été faite.

Figures agrégées : [matrice de confusion](v2/figures/12_external_confusion.png), [ROC](v2/figures/12_external_roc.png), [precision–recall](v2/figures/12_external_precision_recall.png) et [distribution des scores](v2/figures/12_external_scores.png). Elles n'exposent aucune URL brute.

Avec **500 tirages bootstrap par domaine** et seed 42, l'intervalle percentile descriptif 95 % est **[0,173330 ; 0,242630]** pour le Macro-F1 et **[0,529327 ; 0,534843]** pour la Balanced Accuracy. Ces intervalles sont conditionnels aux domaines observés et ne couvrent pas l'incertitude de collecte ou des labels.

## Interprétation et limites

La forte divergence avec le Test interne confirme un **échec de généralisation sur URL-Phish v2**, sans isoler une cause unique. La collecte PhishTank est partiellement commune à LegitPhish; il n'y a donc pas indépendance complète de provenance malgré l'absence de chevauchement d'URL et de domaines. Les sources, périodes, types d'URL et prévalences peuvent différer. La séparation par domaine ne garantit pas l'indépendance des campagnes. Les caractéristiques lexicales statiques et le protocole de collecte peuvent encoder des raccourcis non transférables. Ce holdout unique ne mesure pas toutes les populations futures.

L'évaluation a été produite par `phishguard/url_model/generalization_external.py` en **21,27 s** sur CPU; les **5 tests ciblés de préparation de phase 12** ont réussi lors de l'exécution manuelle. Le notebook `notebooks/10_url_external_generalization.ipynb` a ensuite été exécuté avec ses **3 cellules de code** et ses figures enregistrées, sans erreur. Les chiffres et les figures agrégées sont conservés dans `reports/url/v2/12_external_results.json` et `reports/url/v2/figures/12_external_*.png`.

Après l'intégration, la vérification manuelle des **six empreintes de livraison** a correspondu aux valeurs figées. La sélection de tests `test_url_predict_v2.py`, `test_url_generalization_external.py` et `test_pipeline.py` a donné **22 réussites en 6,08 s**. Un appel `demo=True` sur `https://demo.example/path` a produit un `ModalityResult` avec le modèle expérimental et le seuil 0,53. Cette URL fictive n'a pas de vérité terrain et ce résultat ne constitue pas une nouvelle mesure de performance; aucune nouvelle évaluation du holdout n'a été réalisée.

## Décision de livraison

Le checkpoint et le scaler v2 sont conservés comme **référence académique expérimentale**. `predict_url(url)` refuse par défaut l'inférence; `predict_url(url, demo=True)` permet seulement une démonstration isolée avec le contrat `ModalityResult`. Le score et le label issus de ce mode ne doivent pas être transmis à `fuse_scores`, à une alerte automatique ou à un parcours utilisateur présenté comme fiable. Les modalités email, la fusion et l'interface restent sous la responsabilité de leurs membres. Toute nouvelle amélioration devra utiliser une **nouvelle source externe intacte**, avec protocole défini avant ses résultats; URL-Phish v2 est désormais consommé.
