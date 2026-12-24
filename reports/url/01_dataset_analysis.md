# PhiUSIIL — analyse du dataset URL (phase 02)

## Provenance et intégrité

- Jeu : [PhiUSIIL Phishing URL (Website), UCI 967](https://archive.ics.uci.edu/dataset/967/phiusiil%2Bphishing%2Burl%2Bwebsite%2Bdataset), publié le 3 mars 2024.
- Auteurs : Arvind Prasad et Shalini Chandra. Licence : [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Archive officielle : `https://archive.ics.uci.edu/static/public/967/phiusiil%2Bphishing%2Burl%2Bdataset.zip`. Téléchargement et vérification effectués le **24 décembre 2026**. SHA-256 de l'archive téléchargée : `0a639fd03aea6308c5b1c10c92aa23c2ce1505447a9137271865cd0badc9a59a`.
- CSV : `data/raw/urls/PhiUSIIL_Phishing_URL_Dataset.csv`, **56 854 345 octets** (56,85 Mo décimaux, 54,22 Mio). SHA-256 : `a236549cd369cd80bd478ff8e1779cbf44c58d5c3f79f7a51a1adbed7d06d1c6`.
- Le CSV était déjà présent avant cette phase ; sa date d'acquisition initiale est inconnue. Il a été **conservé sans modification** après comparaison octet par octet avec le CSV extrait de l'archive officielle. La taille déclarée dans l'archive et son contrôle CRC32 ont également été vérifiés. UCI ne publie pas d'empreinte SHA-256 de référence sur la page du jeu ; les empreintes ci-dessus identifient les octets vérifiés pendant cette phase.

L'acquisition est reproductible avec `python -m phishguard.url_model.download_phiusiil`. Le script contacte uniquement le domaine officiel UCI ; aucune URL contenue dans le CSV n'est visitée ou résolue. Le CSV brut est exclu de Git.

## Résultats de l'EDA

Le notebook `notebooks/01_url_eda.ipynb` a lu les **235 795 lignes et 56 colonnes** du CSV. Les noms et types des 56 colonnes figurent dans ses sorties exécutées. Les effectifs correspondent exactement à ceux annoncés par [UCI](https://archive.ics.uci.edu/dataset/967/phiusiil%2Bphishing%2Burl%2Bwebsite%2Bdataset).

| Classe selon UCI | Lignes | Part |
|---|---:|---:|
| `0` = phishing | 100 945 | 42,81 % |
| `1` = légitime | 134 850 | 57,19 % |

| Contrôle | Résultat |
|---|---:|
| Valeurs manquantes, toutes colonnes | 0 |
| Doublons exacts sur les 56 colonnes | 0 |
| URL distinctes | 235 370 |
| URL distinctes répétées | 425 (850 lignes, soit 425 répétitions au-delà de la première) |
| URL identiques avec labels contradictoires | 0 |
| URL signalées par le contrôle syntaxique local | 0 |
| Hôtes distincts extraits syntaxiquement | 220 077 |
| Hôtes distincts dans la classe phishing | 85 281 |
| Hôtes distincts dans la classe légitime | 134 850 |
| Hôtes présents dans les deux classes | 54 (112 lignes) |
| Effectif du plus fréquent hôte | 1 197 lignes |
| Part des dix hôtes les plus fréquents | 1,649 % des lignes |

Le contrôle syntaxique signale uniquement les URL absentes, contenant des espaces ou contrôles, sans schéma HTTP(S), sans hôte ou avec port/syntaxe invalide. **Zéro signalement selon cette définition** ne démontre ni que les URL sont accessibles ni qu'elles sont valides au sens de tous les navigateurs. Aucun appel DNS ou HTTP n'a été effectué sur ces URL. « Hôte » désigne la valeur extraite localement par `urllib.parse.urlsplit`, pas un domaine enregistré eTLD+1.

### Longueurs recalculées depuis les chaînes

| Mesure (caractères Unicode) | Phishing : médiane / moyenne / p99 / max | Légitime : médiane / moyenne / p99 / max |
|---|---:|---:|
| URL | 34 / 46,24 / 230 / 6 097 | 27 / 27,23 / 40 / 58 |
| Hôte | 22 / 24,46 / 74 / 110 | 19 / 19,23 / 32 / 50 |

Les URL et les hôtes phishing sont généralement plus longs et plus dispersés dans ce fichier. L'écart entre les classes ne suffit pas à établir une capacité de généralisation : la composition du corpus peut l'expliquer en partie. L'URL phishing la plus longue atteint 6 097 caractères ; les histogrammes sont limités au 99e percentile global pour rester lisibles, et le boxplot masque visuellement les points extrêmes. Les statistiques du tableau conservent toutes les valeurs.

### Figures

1. [Distribution des classes](figures/01_classes.png) : 57,19 % d'URL légitimes et 42,81 % de phishing.
2. [Distribution des longueurs d'URL](figures/02_url_lengths.png) : forte concentration des URL légitimes autour de longueurs courtes ; queue plus étendue pour le phishing.
3. [Boxplot des longueurs d'URL](figures/03_url_lengths_boxplot.png) : médianes de 27 et 34 caractères, avec une dispersion phishing supérieure.
4. [Distribution des longueurs d'hôte](figures/04_domain_lengths.png) : chevauchement des classes mais queue phishing plus longue.

## Anomalies et risques méthodologiques

- **Longueur publiée discordante :** `URLLength` diffère de `len(URL)` pour **187 151 lignes**. Dans 187 149 cas, la valeur fournie est inférieure d'un caractère ; deux autres écarts sont de 4 et 35 caractères. La cause n'est pas établie. Cette colonne ne doit pas être reprise comme caractéristique.
- **Domaine publié discordant :** le champ `Domain` diffère de l'hôte extrait localement pour **36 lignes**, toutes étiquetées phishing. `DomainLength` correspond à la longueur du champ `Domain` fourni sur toutes les lignes, mais diffère donc aussi de la longueur de l'hôte recalculé sur ces 36 lignes. Les cas demandent un examen de règles de parsing avant le nettoyage.
- **Répétitions sans conflit de label :** 425 URL apparaissent deux fois, avec des différences dans au moins une autre colonne. Un découpage aléatoire par ligne pourrait envoyer la même chaîne dans plusieurs partitions.
- **Chevauchement d'hôtes :** 54 hôtes contiennent les deux labels. Le partage par hôte doit garder toutes leurs lignes dans une seule partition. Les hôtes légitimes sont tous distincts au sein de leur classe, alors que la classe phishing réutilise certains hôtes ; cette asymétrie peut créer un biais d'évaluation.
- **Fuites potentielles :** `FILENAME` est un identifiant. Les caractéristiques de page (`Title`, `LineOfCode`, `HasFavicon`, `Robots`, `NoOfJS`, `NoOfImage`, `HasPasswordField`, redirections, etc.) nécessitent une collecte web incompatible avec une détection statique d'URL. `URLSimilarityIndex`, `TLDLegitimateProb`, `URLCharProb` et autres statistiques préexistantes peuvent intégrer des informations calculées sur l'ensemble du corpus ou dépendre d'une procédure non reproductible au déploiement ; leur mécanisme exact n'est pas vérifié ici. Elles sont toutes exclues des futures entrées du modèle.
- **Représentativité :** l'écart important de longueurs et la structure des hôtes peuvent refléter la collecte du dataset. La date et la méthode de collecte de chaque ligne ne sont pas disponibles dans cette analyse ; la performance sur des campagnes futures ne peut pas être déduite de cette EDA.

## Convention et recommandations pour la suite

Le CSV original conserve **`0 = phishing`, `1 = légitime`**. Le contrat PhishGuard utilise **`0 = légitime`, `1 = phishing`**. Lors de la préparation future, ne conserver que `URL` et `label` dans une **copie** et y calculer `label_phishguard = 1 - label`. Ne modifier ni le CSV original ni les labels de cette phase.

Avant l'entraînement : établir une politique pour les 425 répétitions, vérifier les 36 différences de domaine, figer une méthode de parsing et une liste des suffixes publics pour les domaines enregistrés (eTLD+1), puis partitionner par groupes de domaine en maintenant les 54 hôtes mixtes dans un seul groupe. Toute statistique, normalisation ou sélection doit être ajustée uniquement sur l'entraînement ; la validation sert au choix des seuils, le test reste isolé. Aucun nettoyage définitif ni partitionnement n'a été effectué ici.

**Verdict qualité : exploitable sous conditions.** Les effectifs et labels attendus sont présents, sans valeurs manquantes ni conflit de label sur une même URL. Les répétitions, les discordances de colonnes pré-calculées et le risque de fuite entre domaines doivent être traités avant la modélisation.

## Reproduction et vérifications

Depuis la racine du dépôt, avec l'environnement `.venv` de la phase 01 :

```bash
.venv/bin/python -m phishguard.url_model.download_phiusiil
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/01_url_eda.ipynb
.venv/bin/python -m pytest -q
```

Le notebook final a exécuté ses cinq cellules de code sans erreur ; son chronomètre interne indique **6,25 s** hors démarrage du noyau. Les quatre figures et `reports/url/01_eda_summary.json` sont régénérés par cette exécution. Les cinq tests préexistants du dépôt passent.
