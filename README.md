[![DOI](https://zenodo.org/badge/github/1469324092.svg)](https://doi.org/10.5281/zenodo.25203443)

# EVRP-ISA — Instance Space Analysis de l'E-VRPTW

Code expérimental de l'article *« Where does partial recharging pay off? An instance space
analysis of the electric vehicle routing problem with time windows »*.

Tout tourne sur **CPU**, sur un ordinateur portable. Aucun GPU n'est nécessaire.

## 1. Installation (une seule fois)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt
python scripts/00_check_env.py     # test de 15 secondes
```

Python 3.10 ou plus récent.

## 2. Les instances de Schneider et al. (2014)

Copiez les 56 fichiers `.txt` à 100 clients (`c101_21.txt` … `rc208_21.txt`) dans
`data/schneider/`. Voir `data/schneider/README.md`. Les petites instances (5, 10, 15 clients)
sont ignorées automatiquement.

Sans ces fichiers, le pipeline tourne quand même sur les instances générées, mais H1
(représentativité du benchmark) ne peut pas être testée.

Optionnel : `data/bks.csv` (colonnes `instance,bks`, ex. `S_c101_21,1053.83`) pour utiliser des
meilleures solutions connues publiées comme référence des écarts. Attention : la BKS doit
correspondre exactement à notre variante (objectif distance, recharge partielle).

## 3. Lancer l'expérience — étape par étape, interruptible

```bash
python run_all.py --profile pilot      # premier lancement (le profil est ensuite verrouillé)
python run_all.py                      # après une interruption : reprend où il s'est arrêté
python run_all.py --status             # voir les étapes faites
```

Vous pouvez arrêter **à tout moment** (Ctrl+C, fermeture de l'ordinateur). Chaque exécution
d'algorithme terminée est enregistrée immédiatement dans `results/runs.jsonl` ; au relancement,
seules les exécutions manquantes sont faites.

Les étapes peuvent aussi être lancées une par une :

| Étape | Script | Durée (pilot, 8 cœurs) |
|---|---|---|
| 01 | `scripts/01_prepare_instances.py` — conversion des instances de Schneider | secondes |
| 02 | `scripts/02_generate_instances.py` — génération (hypercube latin) | secondes |
| 03 | `scripts/03_compute_features.py` — 30 caractéristiques (13 classiques + 17 énergétiques) | 1 min |
| 04 | `scripts/04_run_experiments.py` — les 4 algorithmes × graines (**long**) | ~2 h |
| 05 | `scripts/05_isa.py` — PRELIM, SIFTED, PILOT, CLOISTER, TRACE, PYTHIA | 1–3 min |
| 07 | `scripts/07_evolve_instances.py` — instances évoluées vers les zones vides | 5–15 min |
| 03–05 | recalcul avec les instances évoluées (fait automatiquement par `run_all.py`) | ~20 min |
| 06 | `scripts/06_hypotheses.py` — **tests de H1–H4, rapport, macros LaTeX** | 5–15 min |
| 08 | `scripts/08_figures.py` — figures de l'article | secondes |
| 10 | `scripts/10_revision.py` — analyses demandées en révision (M1–M4, m1–m8) | quelques minutes |

Options utiles de l'étape 04 :

```bash
python scripts/04_run_experiments.py --workers 1      # strictement une exécution à la fois
python scripts/04_run_experiments.py --max-jobs 50    # 50 exécutions puis arrêt
python scripts/04_run_experiments.py --only S_        # seulement les instances de Schneider
```

### Profils (`config.py`)

| Profil | Instances générées | Budget / exécution | Graines | Calcul total (≈) |
|---|---|---|---|---|
| `smoke` | 16 (40 clients) | 2 s | 1 | quelques minutes |
| `pilot` (exploratoire) | 150 + 40 évoluées | 1,2 M unités (~10 s) | 3 | ~12 h CPU |
| `full` (confirmatoire) | 300 + 60 évoluées, **nouvelles** (dossier `data/instances_full/`) | 2,4 M unités (~20 s) | 5 | ~5,5 × le pilote |

Conseil : faites d'abord `pilot` (suffisant pour une première version de l'article et pour voir
si les hypothèses tiennent), puis `full` pour la version soumise. Pour changer de profil,
renommez le dossier `results/` (les résultats de profils différents ne sont jamais mélangés).

### Révision (décodeur version 2)

Le décodeur place désormais les stations de façon exacte sous recharge complète (programmation
dynamique). Les exécutions ALNS-FR et SISR-FR faites avec l'ancien décodeur sont ignorées et
refaites automatiquement par `scripts/04_run_experiments.py` ; les exécutions PR restent valides.
Ensuite : `05_isa.py`, `06_hypotheses.py`, `08_figures.py`, `10_revision.py`.

Contrôle facultatif avec l'objectif hiérarchique (véhicules puis distance), dans un dossier séparé :

```powershell
$env:EVRP_RESULTS="results_hier"
python scripts/01_prepare_instances.py --profile hier
python scripts/04_run_experiments.py --profile hier --only S_ --workers 3
Remove-Item Env:EVRP_RESULTS
python scripts/10_revision.py --hier results_hier
```

## 4. Résultats

- `results/hypotheses.md` — **les réponses à H1–H4** (verdicts, statistiques, tailles d'effet) ;
- `results/hypotheses.json` — tous les nombres ;
- `results/isa/` — coordonnées 2D, modèle de projection, empreintes, sélecteur,
  `metadata_matilda.csv` (pour une vérification croisée avec MATILDA) ;
- `results/latex/` — `paper_macros.tex` et les tableaux `tab_*.tex` ;
- `results/figures/` — figures PDF.

**Mise à jour automatique de l'article.** Si le projet LaTeX est dans le dossier voisin
`../paper_evrp_isa/` (ou dans le dossier indiqué par la variable d'environnement
`EVRP_PAPER_DIR`), les étapes 06 et 08 y copient les macros, tableaux et figures. En
recompilant, les valeurs **rouges** (prévisionnelles) deviennent les vraies valeurs en noir.

## 5. Organisation du code

```
config.py                  paramètres, profils, seuils statistiques
run_all.py                 orchestrateur reprenable
src/evrpisa/
  instance.py              modèle, lecture/écriture format Schneider, fonction de recharge
  decoder.py               évaluation d'une tournée : insertion des stations + politiques FR/PR
  solution.py, operators.py  solution, construction, opérateurs de destruction/réparation
  algorithms.py            portefeuille : ALNS-FR, ALNS-PR, SISR-PR, ILS-PR
  generator.py             générateur paramétrique (14 paramètres) + réparation de faisabilité
  features.py              caractéristiques classiques et énergétiques
  perf.py                  agrégation des résultats, écarts, intégrale primale
  isa.py                   PRELIM, SIFTED, PILOT, CLOISTER, TRACE, PYTHIA
  stats.py                 Wilcoxon, Holm, Friedman, A12, test t corrigé, test d'énergie
scripts/00…08              les étapes
```

## 6. Points à connaître (et à discuter dans l'article)

- **Décodeur de stations heuristique** : les algorithmes manipulent des séquences de clients ;
  les stations sont insérées par une procédure gloutonne commune à tous. Une tournée rejetée
  pourrait être faisable avec un autre choix de stations. Le biais est le même pour les quatre
  algorithmes.
- **Politique PR** : recharge « juste suffisante » jusqu'au prochain point de recharge ; ce
  n'est pas l'optimum de la recharge partielle sous fenêtres de temps.
- **Temps d'arrêt en secondes** : la qualité dépend de la machine. Indiquez le processeur dans
  l'article et utilisez la même machine pour toutes les exécutions.
- **Objectif** : distance totale (`FIXED_VEHICLE_COST = 0`). Pour l'objectif hiérarchique de
  Schneider et al., mettez un coût fixe élevé et relancez dans un autre dossier de résultats
  (analyse de robustesse).
- **PyPy** : le cœur du solveur est en Python pur ; sous PyPy, l'étape 04 est typiquement
  plusieurs fois plus rapide (les étapes d'analyse restent sous CPython).

## Revision (Results in Engineering, December 2026)

Additional analyses requested by the reviewers (run after `run_all.py`):

- `python scripts/12_cross_decoding.py`: decodes the final SISR-FR and SISR-PR solutions again under both charging policies with a common near-exact label-setting decoder (`src/evrpisa/policy_dp.py`); output `results/cross_decoding_sisr.jsonl`.
- `python scripts/13_nested_selection.py`: algorithm selection with feature selection (SIFTED) and projection (PILOT) nested in each outer cross-validation fold; output `results/nested_selection_1.json`.
- `python scripts/14_revision2.py`: outcomes of the policy comparison, summary of the hypotheses, spread of the portfolio, coverage in the full feature space and with PCA, feature distributions; outputs in `results/latex`, `results/figures` and `results/revision2.md`.

## License

MIT (see `LICENSE`).
