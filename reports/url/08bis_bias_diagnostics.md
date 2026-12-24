# Phase 08-bis — Diagnostic des biais et plan de correction

## Conclusion courte

Aucune incohérence de labels, de colonne cible, d'ordre des caractéristiques, d'application du scaler ou de seuil n'a été trouvée. La faible performance externe est confirmée. Le diagnostic la relie à une forte différence de population, particulièrement après l'exclusion des domaines communs : les 275 légitimes restantes sont un sous-ensemble rare et atypique, dont le modèle ANN 2 attribue des scores sigmoid entre 0,9951 et 1,0. La provenance et la représentativité des datasets restent des limites ; ces mesures ne permettent pas d'attribuer une cause unique au comportement du réseau.

## Audit du pipeline

- LegitPhish utilise `URL` et `ClassLabel`, avec **0 = phishing, 1 = légitime**. PhiUSIIL utilise `URL` et `label`, avec la convention source inverse. Les deux conversions aboutissent à **0 = légitime, 1 = phishing**. Une ligne externe a un label manquant ; il y a 63 678 labels phishing source et 37 540 labels légitimes source.
- Le code sélectionne uniquement `URL` et `ClassLabel`. Les 16 autres caractéristiques préexistantes du CSV Mendeley ne sont pas utilisées.
- L'extracteur retourne les 30 features dans l'ordre de `FEATURE_NAMES`, identique à `feature_metadata.json`. Le scaler sauvegardé par Train est appliqué tel quel. Les empreintes des partitions, du scaler, des modèles et de la sélection sont validées par `verify_frozen`.
- La fonction n'altère pas les chaînes avant extraction. Aucun espace avant ou après l'URL et aucune majuscule dans le schéma n'ont été observés. PhiUSIIL a 51 749 schémas HTTP et 184 046 HTTPS. LegitPhish a 58 859 HTTP, 41 059 HTTPS et 1 301 chaînes avec un autre schéma ou sans schéma ; 8 autres URL syntaxiquement malformées sont rejetées par le validateur. Les 1 309 URL invalides ont été exclues avant extraction.
- L'évaluation applique les seuils déjà figés : 0,50 pour ANN 1 et 0,52 pour ANN 2. Les prédictions et matrices correspondent aux résultats de phase 08. Les scores sigmoid ne sont pas calibrés.

Contrôle des caractéristiques préexistantes de Mendeley, sur 99 909 lignes avec URL valide et label présent : `url_length`, `https_flag`, `dot_count`, `url_entropy` et `path_length` correspondent aux définitions utilisées ici à 100 %. `has_ip_address` correspond à 99,987 %. `subdomain_count` ne correspond qu'à 43,88 % et `query_param_count` à 0,36 %. Ces différences confirment qu'il ne faut pas réutiliser les features publiées comme si leurs définitions étaient identiques ; elles n'ont pas contaminé l'évaluation actuelle.

## Biais de collecte et distributions

Les moyennes ci-dessous portent sur les caractéristiques extraites des chaînes brutes. `is_https` et `has_ip` sont des proportions, puisque ce sont des indicateurs binaires. `subdomain_count` est une moyenne ; sa proportion positive est ajoutée à côté.

| Source et classe | n | HTTPS | slash moyen | sous-domaines moyens (part > 0) | longueur URL médiane | hôte médian | entropie médiane | chemin médian | IP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PhiUSIIL légitime | 134 850 | 100,0 % | 2,000 | 1,029 (100,0 %) | 27 | 19 | 3,866 | 0 | 0,0 % |
| PhiUSIIL phishing | 100 945 | 48,7 % | 3,019 | 0,826 (64,1 %) | 34 | 22 | 4,060 | 1 | 0,6 % |
| LegitPhish valide légitime avant exclusions | 37 540 | 100,0 % | 2,037 | 1,024 (99,5 %) | 27 | 19 | 3,870 | 0 | 0,0 % |
| LegitPhish valide phishing avant exclusions | 62 369 | 5,7 % | 3,311 | 0,168 (16,5 %) | 34 | 14 | 3,983 | 7 | 78,7 % |
| LegitPhish retenu légitime | 275 | 98,9 % | 4,058 | 0,833 (82,5 %) | 45 | 16 | 4,252 | 22 | 0,0 % |
| LegitPhish retenu phishing | 61 798 | 5,3 % | 3,311 | 0,163 (16,0 %) | 34 | 14 | 3,979 | 7 | 79,1 % |

Le biais le plus net dans les collections complètes est l'adresse IP : elle apparaît dans 78,7 % des phishing externes contre 0,6 % dans PhiUSIIL. HTTPS est présent dans 48,7 % des phishing PhiUSIIL contre 5,7 % des phishing externes. Les deux sources ont également des longueurs d'hôte et distributions de sous-domaines différentes pour le phishing. Ces signatures peuvent révéler les méthodes et sources de collecte.

Le filtrage externe change fortement la classe légitime. Après une ligne sans label, 1 309 URL invalides, 346 doublons et les chevauchements, **275 sur 37 540** URL légitimes demeurent : elles représentent **0,733 %** des URL légitimes initiales, **0,736 %** après retrait des répétitions, et **0,443 %** de la cohorte finale de 62 073 URL. Les 36 935 URL exactement communes à PhiUSIIL sont toutes légitimes selon le label externe. L'exclusion supplémentaire par domaine retire 555 URL : 385 phishing et 170 légitimes. Le groupe de 275 restantes est nettement plus long et comporte beaucoup plus de chemin que les légitimes complètes ou PhiUSIIL. L'exclusion stricte est pertinente pour tester des domaines inconnus, mais elle a ici produit une cohorte légitime peu représentative et minuscule.

## Métriques après filtrage

| Modèle / seuil | Balanced accuracy | Spécificité | F1 macro | F1 légitime | F1 phishing | Rappel phishing |
|---|---:|---:|---:|---:|---:|---:|
| ANN 1 / 0,50 | 0,49994 | 0,000 | 0,49886 | 0,000 | 0,99772 | 0,99989 |
| ANN 2 / 0,52 | 0,50000 | 0,000 | 0,49889 | 0,000 | 0,99778 | 1,00000 |

ANN 2 a TN 0, FP 275, FN 0, TP 61 798. ANN 1 a TN 0, FP 275, FN 7, TP 61 791. Ces résultats montrent pourquoi l'accuracy proche de 99,6 % ne suffit pas : elle est dominée par les 61 798 phishing. Les quantiles du score ANN 2 pour les 275 légitimes sont min 0,9951, p10 1,0, médiane 1,0 et max 1,0.

## Vecteurs identiques Train/Test

Parmi les 5 438 vecteurs standardisés identiques entre Train et Test, **aucun n'a une URL identique** des deux côtés. Les 5 438 correspondent donc à des URL textuellement différentes ayant la même projection sur les 30 caractéristiques. **326 vecteurs** (6,0 %) sont associés aux deux labels après conversion. Ils concernent 106 892 lignes Train et 26 023 lignes Test au total parmi les groupes de vecteurs communs. Ce constat n'est pas une fuite directe d'URL ; il montre une collision de représentation et une ambiguïté des features, qui peut rendre le problème impossible à résoudre à partir de ces 30 valeurs pour certains cas.

## Cause confirmée et hypothèses restantes

La cause certaine de l'échec mesuré est la prédiction erronée de tous les légitimes retenus à seuil figé, avec un échantillon filtré fortement décalé de la cohorte légitime initiale. Le biais de source est mesuré par les écarts de HTTPS, IP et structure. Le rapport ne permet pas de dire quelle caractéristique précise produit les scores proches de 1 : le filtrage n'est pas une intervention causale et les features sont corrélées. Une incohérence de labels ou l'utilisation des features Mendeley est écartée. Une différence d'extraction des features publiées (`subdomain_count`, `query_param_count`) existe, mais ces colonnes ont été ignorées et n'explique donc pas le résultat actuel.

## Corrections recommandées par priorité

1. **Ne pas corriger le résultat par seuil ou inversion de labels.** Garder les métriques externes comme échec de généralisation. Vérifier les labels légitimes externes et leur provenance auprès de sources documentées avant tout usage comme vérité terrain.
2. **Construire une évaluation multi-source plus représentative.** Ajouter plusieurs collections datées et documentées, avec suffisamment de domaines légitimes et phishing qui restent après déduplication URL et domaine. Rapporter à la fois les résultats par source et une agrégation avec prévalence explicitée.
3. **Mesurer les dépendances de source et faire des ablations contrôlées.** Sur un futur train/validation, comparer le modèle actuel à des versions sans `is_https`, `has_ip` et caractéristiques dominées par la structure, en contrôlant les autres paramètres. Ne supprimer aucune feature uniquement sur l'importance de permutation observée : elle mesure une association et les corrélations la biaisent.
4. **Clarifier les collisions de représentation.** Auditer les 326 vecteurs à labels mixtes et envisager des caractéristiques lexicales plus discriminantes, tout en gardant les URLs brutes hors des journaux publics. Envisager ensuite des représentations complémentaires si autorisées par le périmètre académique.
5. **Améliorer la normalisation de manière explicite.** Conserver la chaîne originale, produire une clé canonique dédiée à la déduplication (casse du schéma/hôte, port standard, fragment et encodage documentés), et mesurer les changements de chevauchement. Ne pas canonicaliser silencieusement les entrées modèles sans versionner une nouvelle expérience.

## Protocole expérimental proposé

Geler les phases 01–08-bis comme historique. Constituer un corpus multi-source avec dates, provenance, licence et règle de label explicites ; conserver la chaîne originale et une clé de déduplication séparée. Résoudre les conflits avant la partition. Former Train et Validation sur des domaines disjoints, en équilibrant les sources et en publiant les distributions par classe/source. Garder un Test final composé de domaines et, si possible, de périodes ou sources jamais utilisés pour l'entraînement ni le choix de features, du modèle ou du seuil. Fixer ce test avant de reprendre l'entraînement. Comparer une baseline reproduite et les ablations sur Validation ; répéter les graines, puis évaluer une seule fois le modèle et le seuil figés sur Test. Publier confusion matrices, balanced accuracy, macro-F1, métriques par classe, intervalles d'incertitude et prévalence, avec scores par source. Ne pas mélanger ce nouveau test au corpus d'entraînement après consultation.

## Git et préservation

La branche est `feature/url-detection`. `ann_baseline.py`, `ann_improved.py`, `preprocessing.py`, `feature_extraction.py`, `model_comparison.py`, `external_evaluation.py` et le reste des sources ajoutées du module URL apparaissent `??` dans `git status` ; `git ls-files` ne contient actuellement que `__init__.py`, `features.py` et `predict_url.py` sous `phishguard/url_model/`. Les sources nouvelles ne correspondent à aucune règle de `.gitignore` ; elles sont simplement **non suivies car jamais ajoutées à l'index**. `features.py`, lui, est suivi et modifié (`M`). Aucun fichier n'a été stage, commité, poussé ou fusionné durant ce diagnostic. Les modèles, le scaler, les partitions et les rapports antérieurs n'ont pas été modifiés.

Le JSON mesuré et reproductible est [08bis_bias_diagnostics.json](08bis_bias_diagnostics.json). **Verdict : PASS pour l'audit technique et la confirmation du diagnostic ; FAIL pour la généralisation externe du modèle figé.**
