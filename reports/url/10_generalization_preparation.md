# Phase 10 — Préparation URL v2

**Verdict : PASS.** Le protocole révisé accepte URL-Phish v2 comme holdout externe avec une provenance de collecte partiellement commune. Son fichier original reste isolé dans `data/raw/urls/holdout/`; le code de cette phase ne charge que la colonne `url`, sans lire les valeurs `label` ni calculer de performance externe.

## Source réservée et règle fixée avant évaluation

La fiche officielle [URL-Phish v2](https://data.mendeley.com/datasets/65z9twcx3r/2), DOI `10.17632/65z9twcx3r.2`, annonce 116 600 URL, une colonne URL brute, les labels `0 = légitime` et `1 = phishing`, et la licence CC BY 4.0. Le fichier local `Dataset.csv` a **15 149 338 octets** et le SHA-256 **`d68b3cd0648dcf9c775347416ad1a8995e8a025921fbe3871ca6158d4db3c3a1`**. Ses 26 colonnes et 116 600 lignes correspondent à la description v2; l'origine exacte ne peut pas être authentifiée par un manifeste éditeur fourni avec le fichier.

La vérification URL seule trouve **115 231 chaînes distinctes**, **115 216 clés canoniques valides distinctes**, **1 URL invalide** selon le validateur strict, et **93 706 groupes de domaines**. Les 1 369 répétitions textuelles contredisent l'affirmation de 116 600 URL uniques. La règle de la phase 12 est figée dans le protocole : exclure les URL invalides; exclure toutes les occurrences d'une clé canonique à labels contradictoires; retenir la première occurrence d'une clé répétée avec le même label. Les labels du holdout ne seront ouverts qu'après gel du modèle et du seuil.

## Nettoyage et séparation

La clé canonique est calculée localement : schéma et hostname en minuscules, hostname IDNA, port HTTP(S) par défaut retiré, fragment ignoré, chemin et query conservés. Les chaînes d'origine servent à l'extraction des features et ne sont pas réécrites. Les URL contenant des espaces ou sans schéma HTTP(S) valide sont exclues du développement. Les groupes utilisent la PSL locale avec suffixes privés, sans DNS ni HTTP.

| Opération | Lignes |
|---|---:|
| PhiUSIIL + LegitPhish bruts | 337 014 |
| Label de développement manquant/invalide | 1 |
| URL de développement invalides | 1 309 |
| URL/domaines communs avec le holdout, exclus du développement | 23 689 |
| Clés canoniques à labels contradictoires / lignes exclues | 0 / 0 |
| Répétitions de même label, après canonicalisation, supprimées | 35 898 |
| **URL de développement retenues** | **276 117** |

Avant exclusion, 603 clés URL canoniques distinctes (774 lignes de développement) et 7 166 groupes de domaines étaient communs avec le holdout. La règle retire **toutes** les lignes de développement appartenant à ces groupes. Aucune URL du holdout n'entre dans les matrices Train, Validation ou Test interne. L'exclusion de domaines entiers et la déduplication peuvent changer les proportions des sources et des classes; les effectifs ci-dessous les rendent visibles.

Une URL présente dans les deux sources de développement avec le même label est gardée une seule fois; le manifeste conserve un masque de provenance `1 = PhiUSIIL`, `2 = LegitPhish`, `3 = les deux`. Les comptes « par source » incluent les lignes de masque 3 dans **chacune** des deux sources; ces comptes ne sont donc pas additifs. La convention unifiée est `0 = légitime`, `1 = phishing` en mémoire, par `1-label` pour les deux sources. Les CSV bruts restent inchangés.

| Partition | URL | Groupes | Légitimes | Phishing | PhiUSIIL* | LegitPhish* | Deux sources |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 193 282 | 151 199 | 88 174 | 105 108 | 150 259 | 67 135 | 24 112 |
| Validation | 41 418 | 32 403 | 18 895 | 22 523 | 32 198 | 14 386 | 5 166 |
| Test interne | 41 417 | 32 397 | 18 894 | 22 523 | 32 197 | 14 386 | 5 166 |

*Comptes de provenance avec recouvrement des lignes « deux sources ».* Chaque partition a plus de 5 000 légitimes et 9 000 phishing associés à LegitPhish, ainsi que les deux classes de PhiUSIIL. Les groupes de domaines sont exclusifs entre les partitions, qui suivent la cible 70/15/15. La séparation est nouvelle et distincte des partitions historiques.

| Partition | PhiUSIIL légitime | PhiUSIIL phishing | LegitPhish légitime | LegitPhish phishing |
|---|---:|---:|---:|---:|
| Train | 87 979 | 62 280 | 24 307 | 42 828 |
| Validation | 18 853 | 13 345 | 5 208 | 9 178 |
| Test interne | 18 852 | 13 345 | 5 208 | 9 178 |

Les 30 caractéristiques lexicales ont été recalculées sur les **276 117 chaînes URL retenues**. `StandardScaler` v2 a été ajusté uniquement sur les **193 282 lignes Train**, puis appliqué à Validation et Test interne. Les artefacts v2 sont dans `data/processed/urls/v2/` et `models/url/v2/`; les empreintes, effectifs détaillés et versions logicielles sont dans [10_preparation.json](v2/10_preparation.json). Le temps de préparation mesuré est **97,23 s**.

## Limites

URL-Phish et LegitPhish citent tous deux PhishTank. La séparation URL/domaine est vérifiée, mais ne rend pas les sources de collecte totalement indépendantes. Les domaines partagés exclus du développement peuvent modifier sa représentativité. Les comptes par source sont partiellement dépendants à cause des URL identiques présentes dans PhiUSIIL et LegitPhish. Les labels du holdout restent inconnus à cette phase; ses doublons et éventuels conflits seront quantifiés seulement en phase 12 selon la règle préenregistrée.
