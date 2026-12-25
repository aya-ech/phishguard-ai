# Ingénierie statique des caractéristiques URL — phase 03

## Périmètre et reproductibilité

L'extraction lit exclusivement les chaînes `URL` et les labels originaux du CSV PhiUSIIL. Elle n'ouvre aucune URL du dataset : ni HTTP, ni DNS, ni WHOIS, ni scraping. Les 54 autres colonnes UCI ne sont jamais utilisées comme entrées. La même fonction `extract_features` alimente `extract_features_batch`, et `features.py` réexporte cette API pour les anciens imports ; cette organisation évite une logique différente entre entraînement et inférence future. Les indices lexicaux décrivent une chaîne, **pas une preuve de phishing**.

Le fichier brut n'a pas été modifié (SHA-256 `a236549cd369cd80bd478ff8e1779cbf44c58d5c3f79f7a51a1adbed7d06d1c6`). La sortie locale `data/processed/urls/phiusiil_static_features.npz` contient la matrice, le label UCI original, l'indice de ligne du CSV et les noms ordonnés ; elle est ignorée par Git. Aucun nettoyage, partitionnement, scaling, sélection ni entraînement n'a été effectué.

## PSL locale et politique de validation

L'instantané [officiel de la Public Suffix List](https://publicsuffix.org/list/) a été récupéré le **24 décembre 2026** et conservé dans `phishguard/url_model/resources/public_suffix_list.dat` (355 527 octets ; SHA-256 `b16474c7928c9cfba39539a6b40d546266e4b1f5576b4d8d5fe849ec5b2a0272` ; licence MPL 2.0 indiquée dans le fichier). Cette date et cette empreinte définissent précisément la version locale. `tldextract 5.4.0` utilise uniquement son URI `file://`, avec `cache_dir=None`, `fallback_to_snapshot=False` et **suffixes privés inclus** ; la [documentation de tldextract](https://github.com/john-kurkowski/tldextract#how-to-use-a-custom-suffix-list) décrit ce mode. Un test interdit les sockets pendant la lecture de la PSL.

Les chaînes sans schéma, avec schéma autre que HTTP(S), sans hôte, avec espace/contrôle ou port invalide sont rejetées (`TypeError` pour un type non textuel, `ValueError` pour une chaîne invalide). Les suffixes inconnus restent acceptés mais donnent `subdomain_count = 0` : aucune frontière de domaine enregistré n'est inventée. Les IP, détectées par `ipaddress`, donnent également zéro sous-domaine. Un suffixe privé comme `github.io` est une frontière PSL : `site.github.io` donne zéro sous-domaine. Le contrôle est syntaxique et ne prouve pas que le domaine existe.

L'URL d'origine n'est jamais normalisée ni réécrite. Pour les seules mesures de l'hôte, `urlsplit` exclut identifiants, port, chemin, requête et fragment ; l'hôte est mis en minuscules et ses points finaux sont retirés. Aucun décodage IDNA de l'hôte n'est appliqué. Les comptes sur l'URL entière utilisent la chaîne Unicode originale, y compris schéma et encodages `%HH`. `parse_qsl` interprète seulement la requête pour compter ses paramètres. La même politique est utilisée par l'API individuelle et par lot.

## Dictionnaire des 30 caractéristiques

Les comptages et indicateurs sont des `int` dans le dictionnaire individuel ; entropie et ratios sont des `float`. Le lot convertit toutes les colonnes en `float32`, compatible avec scikit-learn et TensorFlow. Pour les lignes ci-dessous, `s` est l'URL originale, `h` l'hôte normalisé ci-dessus, `p`, `q` et `f` les composants `path`, `query` et `fragment` de `urlsplit(s)`, et `L = len(s) > 0`.

| Nom | Définition et formule | Portée | Type |
|---|---|---|---|
| `url_length` | `len(s)` en caractères Unicode | URL entière, délimiteurs inclus | int |
| `hostname_length` | `len(h)` | Hôte, sans port ni point final | int |
| `path_length` | `len(p)` | Chemin, séparateur initial inclus | int |
| `query_length` | `len(q)` | Requête, sans `?` | int |
| `fragment_length` | `len(f)` | Fragment, sans `#` | int |
| `dot_count` | `s.count('.')` | URL entière | int |
| `hyphen_count` | `s.count('-')` | URL entière | int |
| `digit_count` | Nombre de caractères `isdigit()` | URL entière | int |
| `at_count` | `s.count('@')` | URL entière | int |
| `percent_count` | `s.count('%')` | URL entière | int |
| `slash_count` | `s.count('/')`, dont les deux slashs du schéma | URL entière | int |
| `question_count` | `s.count('?')` | URL entière | int |
| `equal_count` | `s.count('=')` | URL entière | int |
| `underscore_count` | `s.count('_')` | URL entière | int |
| `ampersand_count` | `s.count('&')` | URL entière | int |
| `subdomain_count` | Nombre d'étiquettes de la partie sous-domaine identifiée par la PSL ; zéro pour IP ou suffixe inconnu | Hôte et PSL locale, suffixes privés inclus | int |
| `path_depth` | Nombre de segments non vides de `p.split('/')` | Chemin | int |
| `query_param_count` | `len(parse_qsl(q, keep_blank_values=True))` ; doublons comptés, valeurs vides conservées, séparateurs sans champ ignorés | Requête | int |
| `has_ip` | `1` si `ipaddress.ip_address(h)` réussit, sinon `0` | Hôte IPv4 ou IPv6 | int binaire |
| `has_explicit_port` | `1` si `urlsplit(s).port` est défini, sinon `0` | Autorité de l'URL | int binaire |
| `is_https` | `1` si le schéma est `https`, sinon `0` | Schéma | int binaire |
| `url_entropy` | Entropie de Shannon `-Σ (n_c/L) log2(n_c/L)` en bits/caractère | Caractères de l'URL entière | float |
| `digit_ratio` | `digit_count / L` | URL entière | float |
| `special_char_ratio` | Nombre de caractères `not isalnum()` divisé par `L` | URL entière | float |
| `letter_ratio` | Nombre de caractères `isalpha()` divisé par `L` | URL entière | float |
| `has_punycode` | `1` si une étiquette de `h` commence par `xn--` (sans tenir compte de la casse) | Hôte | int binaire |
| `has_percent_encoding` | `1` si `%` est suivi de deux chiffres hexadécimaux (`%HH`) | URL entière, sans décodage | int binaire |
| `suspicious_keyword_count` | Nombre de correspondances non chevauchantes de mots entiers ASCII de la liste fixe ci-dessous | URL entière, sans décodage | int |
| `has_userinfo` | `1` si `urlsplit(s).username` existe, même vide | Autorité de l'URL | int binaire |
| `has_double_slash_in_path` | `1` si `//` apparaît dans `p` ; le `//` du schéma est exclu | Chemin uniquement | int binaire |

La liste fixe des mots du compteur lexical est : `account`, `bank`, `confirm`, `login`, `password`, `pay`, `secure`, `signin`, `update`, `verify`, `wallet`. La recherche ignore la casse et exige des bornes qui ne sont pas des lettres ASCII. Ces mots ont des usages légitimes ; un compteur positif n'est ni un diagnostic ni une étiquette. Aucune fréquence conditionnée par le label n'a servi à les choisir.

Exemples fictifs, traités comme texte seulement :

- `https://a.b.example.co.uk/login?next=%2F#part` → `subdomain_count=2`, `query_param_count=1`, `has_percent_encoding=1`, `suspicious_keyword_count=1`.
- `http://127.0.0.1:8080/a` → `has_ip=1`, `has_explicit_port=1`, `subdomain_count=0`.
- `https://site.github.io/` → `subdomain_count=0` avec suffixes privés inclus.

## Extraction expérimentale réelle

Le notebook `notebooks/02_url_feature_engineering.ipynb` a exécuté ses **6 cellules de code sans erreur**. Après préchauffage de la PSL, l'échantillon de **10 000 URL** a pris **0,774 s** (environ 12 917 URL/s) ; le dataset complet, **235 795 URL**, **18,769 s** (environ 12 563 URL/s). La validation syntaxique préalable a pris **5,250 s** ; le notebook entier **28,52 s** hors démarrage du noyau. Ces mesures dépendent de la machine et de la charge locale (Ubuntu 24.04, i7-6500U, 16 Go de RAM, CPU).

| Contrôle | Résultat |
|---|---:|
| Nombre de caractéristiques implémentées | 30 |
| Matrice extraite | 235 795 × 30, `float32` |
| URL invalides/non traitées | 0 |
| NaN / valeurs infinies | 0 / 0 |
| Caractéristiques constantes | 0 |
| Paires avec corrélation de Pearson `|r| ≥ 0,95` | 1 |
| Taille de la matrice intermédiaire compressée | 3 641 858 octets |

La seule paire fortement corrélée est `ampersand_count` et `query_param_count` (`r = 0,95455`) ; elle est **signalée, pas supprimée**. Leurs définitions se recoupent naturellement pour les requêtes à plusieurs paramètres. Aucun calcul de corrélation avec le label n'a été réalisé.

Quelques distributions globales, sans conditionnement par classe :

| Caractéristique | Min | Médiane | p95 | Max |
|---|---:|---:|---:|---:|
| `url_length` | 14 | 28 | 74 | 6 097 |
| `hostname_length` | 4 | 20 | 38 | 110 |
| `path_length` | 0 | 0 | 24 | 4 248 |
| `query_length` | 0 | 0 | 0 | 3 391 |
| `subdomain_count` | 0 | 1 | 2 | 9 |
| `url_entropy` | 2,309 | 3,929 | 4,618 | 5,335 |
| `digit_ratio` | 0 | 0 | 0,177 | 0,684 |
| `suspicious_keyword_count` | 0 | 0 | 0 | 5 |

Le [résumé JSON](02_feature_summary.json) conserve min, p5, p25, médiane, p75, p95, p99, max et moyenne pour **les 30 caractéristiques**. La [figure des distributions](figures/05_feature_distributions.png) illustre quatre variables sans utiliser les labels ; les histogrammes masquent visuellement les valeurs au-delà du p99, que le tableau et le JSON conservent. Les distributions sont asymétriques et plusieurs compteurs sont presque toujours à zéro. Cette observation ne justifie pas une sélection définitive avant partitionnement.

## Tests, décisions et limites

`pytest -q` : **26 tests réussis** (5 existants et 21 cas ajoutés par les tests URL paramétrés). Les tests couvrent HTTP/HTTPS, IPv4/IPv6, suffixe composé `co.uk`, sous-domaines multiples, suffixe privé et inconnu, schéma absent, requête/fragment, port, encodage, Punycode, userinfo, vide/invalide, ordre des 30 colonnes, déterminisme et cohérence individuel/lot. La lecture de la PSL est testée avec les sockets interdites. Le notebook a été exécuté en entier et la matrice a été vérifiée sans NaN/infini.

La PSL figée peut devenir obsolète ; sa mise à jour doit être explicite et versionnée. `tldextract` identifie les frontières selon cette PSL mais ne valide pas l'existence des domaines. Les chaînes Unicode équivalentes en IDNA peuvent rester distinctes ; aucune normalisation IDNA irréversible n'est appliquée ici. Le `float32` de la matrice réduit légèrement la précision des ratios et de l'entropie. Les caractéristiques ne capturent pas le contenu réel d'une page, et la présence d'HTTPS ou de mots lexicaux ne prouve ni légitimité ni phishing. Le choix final des variables, toute transformation et l'évaluation doivent attendre un partitionnement par domaine sans fuite.

**Verdict : PASS pour la phase 03.** Les 30 variables sont calculées localement et de façon déterministe, le lot complet est valide, les tests passent et les données brutes restent intactes.
