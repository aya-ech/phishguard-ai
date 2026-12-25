# Phase 04 — Nettoyage, partitionnement par domaine et preprocessing

## Sources et contrôles préalables

Le CSV PhiUSIIL original contient **235 795 lignes**. Son SHA-256, vérifié avant traitement et après exécution du notebook, est `a236549cd369cd80bd478ff8e1779cbf44c58d5c3f79f7a51a1adbed7d06d1c6`. La matrice de phase 03 a **235 795 × 30** valeurs `float32` finies ; ses 235 795 labels et indices de lignes correspondent exactement au CSV, son empreinte de CSV et son empreinte de PSL correspondent aux fichiers locaux, et 23 lignes déterministes ont été recalculées individuellement pour contrôler les caractéristiques. La PSL locale a le SHA-256 `b16474c7928c9cfba39539a6b40d546266e4b1f5576b4d8d5fe849ec5b2a0272`.

Les **435 paires** de corrélations de Pearson entre les 30 caractéristiques ont été recalculées et la matrice complète est conservée dans [03_correlations.json](03_correlations.json). Une paire atteint `|r| ≥ 0,95` : `ampersand_count` et `query_param_count` (`r = 0,95455`). Les suivantes sont `slash_count`/`path_depth` (`0,88659`), `digit_ratio`/`letter_ratio` (`−0,83913`) et `url_length`/`digit_count` (`0,83618`). La redondance n'a conduit à aucune suppression : les deux futurs ANN recevront les mêmes 30 variables. `tldextract 5.4.0` est présent et `pip check` répond « No broken requirements found » ; son ajout dans les dépendances communes ne crée pas de conflit détecté.

## Nettoyage et convention des labels

Le nettoyage opère sur une copie en mémoire et conserve l'URL originale dans le CSV source. La première ligne d'une paire URL/label répétée est retenue, avec son indice d'origine. Si une URL possède plusieurs labels, **toutes** ses lignes sont exclues ; aucun label n'est choisi arbitrairement. Ici, aucun conflit n'a été trouvé. Les valeurs extrêmes sont conservées et aucune imputation n'a été nécessaire : la matrice est sans NaN ni infini.

| Mesure | Valeur |
|---|---:|
| Lignes avant nettoyage | 235 795 |
| Répétitions URL + label supprimées | 425 |
| URL à labels contradictoires | 0 |
| Lignes exclues pour contradiction | 0 |
| Lignes après nettoyage | 235 370 |
| Légitimes avant / après | 134 850 / 134 850 |
| Phishing avant / après | 100 945 / 100 520 |

Le CSV UCI garde sa convention **0 = phishing, 1 = légitime**. Les sorties PhishGuard convertissent vers **0 = légitime, 1 = phishing** par `1 - label_original`. Les tests vérifient les deux sens et rejettent toute autre valeur.

## Groupes et partitionnement

Chaque URL est analysée localement avec la même PSL que l'extracteur de phase 03, **suffixes privés inclus**. La clé `psl:` est le domaine enregistrable (exemple fictif : les hôtes `a.example.co.uk` et `b.example.co.uk` partagent `example.co.uk`). Les IP ont une clé `ip:` fondée sur leur forme canonique, IPv4 ou IPv6. Si aucun suffixe PSL n'est reconnu, la clé `unknown:` est le hostname entier en minuscules. Pour les hôtes textuels, une conversion IDNA locale sert uniquement à canoniser la clé de groupe ; elle ne modifie ni la chaîne URL, ni les caractéristiques. Aucun DNS ou HTTP n'est utilisé.

Les groupes distincts sont **197 301** : 197 131 avec suffixe PSL, 157 IP et 13 sans suffixe reconnu. **106 groupes** contiennent les deux classes et restent indivisibles. Une seed **42** permute les égalités, puis les plus grands groupes sont placés en premier. Pour chaque groupe, l'algorithme choisit la partition qui minimise la variation de l'écart quadratique global aux cibles, pondéré par les effectifs cibles du total et de chacune des deux classes. Il n'utilise aucune caractéristique `X`, aucun score de modèle et aucune évaluation du Test. La répartition a été ajustée uniquement à partir des tailles et des labels des groupes, puis figée dans le manifeste.

| Partition | Lignes | Part | Domaines distincts | Légitimes (0) | Phishing (1) | Part phishing |
|---|---:|---:|---:|---:|---:|---:|
| Train | 164 759 | 70,0000 % | 138 111 | 94 395 | 70 364 | 42,7072 % |
| Validation | 35 306 | 15,0002 % | 29 595 | 20 228 | 15 078 | 42,7066 % |
| Test | 35 305 | 14,9998 % | 29 595 | 20 227 | 15 078 | 42,7078 % |

Les matrices sauvegardées ont respectivement les formes **(164 759, 30)**, **(35 306, 30)** et **(35 305, 30)**, avec des labels et indices de lignes associés. Les intersections entre partitions comptent **0 groupe et 0 URL identique** ; les trois partitions contiennent les deux classes. Le manifeste `data/processed/urls/split_manifest.csv.gz` associe à chaque indice de ligne son groupe, son label converti et sa partition. Son SHA-256 est `8cd0d78075c2ead1770144c76955e145fc264f4f0fc73d052544e29354d6924f`. `split_manifest_metadata.json` conserve les empreintes, la seed, la méthode, les cibles et les effectifs ; la compression gzip fixe son horodatage à zéro. Les groupes inconnus sont séparés par hostname entier : faute de frontière PSL fiable, des sous-domaines d'une même entité pourraient encore se retrouver dans plusieurs partitions. L'instantané PSL devra rester identique pour reproduire ces groupes.

## Standardisation et inférence

`StandardScaler` est ajusté **uniquement sur les 164 759 lignes du Train**. Le même objet transforme Validation et Test, puis les trois matrices sont enregistrées en `float32` dans des archives NumPy compressées. Il est sauvegardé avec `joblib` dans `models/url/url_standard_scaler.joblib`. `models/url/feature_metadata.json` conserve l'ordre des 30 variables, le type, la convention des labels, les empreintes de CSV/PSL, la version de scikit-learn et le nombre de lignes d'ajustement. La fonction `transform_url` applique exactement cet ordre et ce scaler à une URL d'inférence.

Le rechargement du scaler reproduit `mean_` et `scale_` exactement ; sa moyenne correspond à celle du Train brut. Sur le Train transformé, l'écart absolu maximal des moyennes à zéro est `1,48 × 10⁻⁵` et l'écart maximal des écarts types à un est `7,02 × 10⁻⁴` (arrondi et accumulation en `float32`). Le test modifie fortement les valeurs de Validation/Test sans modifier les paramètres appris. Un contrôle sur une URL du Train retrouve la ligne prétraitée à partir de la fonction d'inférence. Aucun suréchantillonnage, sélection de variables ou entraînement n'a été effectué.

## Figures et interprétation

- [Classes avant/après nettoyage](figures/06_cleaning_classes.png) : les 425 suppressions concernent les URL phishing répétées ; les 134 850 légitimes sont inchangées.
- [Classes par partition](figures/07_split_classes.png) : les effectifs suivent la cible 70/15/15 et la part phishing reste presque identique.
- [Train avant/après scaling](figures/08_train_scaling.png) : les distributions de longueur d'URL, longueur d'hôte et entropie sont recentrées et mises à l'échelle, mais leur asymétrie reste visible. Chaque histogramme masque visuellement les valeurs au-delà du p99, conservées dans les matrices ; seules les lignes Train y figurent.

## Vérifications, limites et verdict

Le notebook [03_url_preprocessing.ipynb](../../notebooks/03_url_preprocessing.ipynb) s'est exécuté entièrement : **42,757 s** pour le pipeline, **50,899 s** pour le notebook avec contrôles et figures, hors lancement Jupyter. `pytest -q` a donné **32 tests réussis**, dont 6 nouveaux tests de phase 04. Ces tests et les assertions du notebook vérifient la conversion des labels, les valeurs finies, l'alignement, l'ordre des 30 variables, l'exclusivité des groupes et URL, les deux classes par partition, la reproductibilité, l'ajustement sur Train, le rechargement du scaler et la cohérence d'inférence. Les sorties volumineuses dans `data/processed/urls/` et `models/url/` sont ignorées par Git ; le CSV brut reste inchangé et ignoré. Aucun push ni merge n'a été effectué.

La séparation par domaine réduit les fuites évidentes dues aux sous-domaines, mais une même organisation peut utiliser plusieurs domaines enregistrables. Les suffixes privés de la PSL sont traités comme frontières distinctes, ce qui reflète l'hébergement multiutilisateur mais dépend de l'instantané local. Les labels du dataset peuvent porter des biais de collecte ; la séparation par domaine ne démontre pas une généralisation temporelle ou à de nouvelles campagnes. Le Test doit rester figé et non consulté pour choisir des variables ou régler les ANN.

**Verdict : PASS pour la phase 04.**
