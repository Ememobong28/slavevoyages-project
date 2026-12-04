# SlaveVoyages project: filling in missing values, and measuring how well it works

The SlaveVoyages database records about 36,000 trans-Atlantic slave voyages between 1514 and 1866. Many records have gaps: a ship's nationality, its tonnage, where it left from. The database's authors filled some of them with their own estimates ("imputed" values). This project tests how well a machine-learning model can fill gaps like these, and which gaps it can fill reliably.

The test is simple:

> **Hide values we actually know, let a model guess them, and score the guesses.**

If a model recovers known values well, its guesses for unknown ones deserve a closer look. If it does not, we know which columns not to trust. One caution: the gaps in real records are probably not random, so a model that does well on the values we hide may still do worse on the real gaps (see Limits).

Work in progress. Everything here can be re-run.

## Earlier work

Missing-data imputation on this database has been studied before: Philip Tran and Arlei Silva, *History as a Data Science: Missing Data Imputation on the Slave Voyages Dataset* (KDD 2022 Undergraduate Consortium). Their [paper](https://cs.rice.edu/~al110/pubs/kdd-uc22.pdf) and [code](https://github.com/Jessickmon/slaves-voyages-research) use the same 2019 export (`tastdb-exp-2019.csv`) that we use. This project builds on that direction: one fixed evaluation that many models can be compared under, including a test that trains on earlier voyages and predicts later ones, with graph-based models as a longer-term goal. We have not yet compared our numbers with theirs.

---

## What we have found so far

| Question | Answer so far | Details |
| --- | --- | --- |
| Can a model recover a ship's **nationality**? | Yes: about 96% right on hidden values. Small nationalities do much worse than common ones (macro-F1 about 63%). | [feature importance](results/step2/STEP2_FEATURE_IMPORTANCE.md), [why it is easy](analysis/NATIONALITY_FINDINGS.md) |
| Why is it so easy? | The port a ship left from nearly gives the country away (Liverpool is British, Lisbon is Portuguese). The year and the rig also help. | same |
| Can a model recover a ship's **tonnage**? | Partly. The typical miss is about 17% on a random test, 14% with TabPFN. It is worst for very small and very large ships. | [percent error](results/STEP1_TONNAGE_RELATIVE_ERROR.md), [why tonnage is hard](results/step3/STEP3_WHY_TONNAGE_IS_HARD.md) |
| Does it still work on **later voyages** when trained on earlier ones? | No, not for tonnage: every model does worse than guessing the median. Ships change over time, and many records are thin. | why tonnage is hard |
| Is the dataset's imputed nationality a copy of the recorded one? | Yes, wherever both exist (26,541 of 26,543 match). It adds information only for 7,377 voyages with no recorded nationality. | [imputed vs recorded](results/step4/STEP4_IMPUTED_NATIONALITY.md) |
| Does our model agree with those imputed values? | 93% overall, 97% where the model is confident. Neither side is ground truth, so this is agreement, not accuracy. | imputed vs recorded |
| Which links between voyages carry information? | Linked voyages are alike in nationality (92-99%), and voyages of the same ship within 10 years differ in tonnage by about 10%, against 55% for random pairs. Only about 20% of voyages with no tonnage have such a neighbour. | [link analysis](results/graph/GRAPH_LINKS.md) |

These numbers come from one fixed setup. Read the Limits section and [DESIGN.md](DESIGN.md) before quoting them.

---

## Where to start

**If you work with the historical data**
1. Skim the table above and the notes it links to. Each note has a short "what it means" section.
2. To browse the data, you first need the database file, which is built from the original CSV with one command (see "Try it"; it needs Python). Then open `voyages.sqlite` in [DB Browser for SQLite](https://sqlitebrowser.org/) and look at the view `voyages_imputed_readable`, which shows names (Great Britain, Rio de Janeiro, Brig) instead of codes.
3. [OPEN_QUESTIONS.md](OPEN_QUESTIONS.md) lists what we cannot answer without historians, for example how the imputed nationality was produced and what "tons" means across the centuries.

**If you want to reproduce or extend the work**
1. Build the database and run the checks (about 5 minutes, below).
2. Read [DESIGN.md](DESIGN.md), then `evaluate.py` and `models.py`.
3. Run `python run_experiment.py ...` and look in `results/`. To try your own model, see "Add a model".

**If you want to try TabPFN, gradient boosting and the others**
Use the commands under "Try it", or open `notebooks/run_tabpfn_colab.ipynb` in Google Colab. TabPFN needs a free key from [Prior Labs](https://priorlabs.ai/tabpfn-3-5); the notebook says where to put it.

---

## How the pieces fit together

```
tastdb-exp-2019.csv          the original export. Never changed. Not included here (see DATA.md).
        |
        |  voyage_db.py       cleans it, writes one SQLite file
        v
voyages.sqlite               the database: all 276 columns, plus two views
        |                       voyages_real     = only values the sources recorded
        |                       voyages_imputed  = recorded values, gaps filled with the authors' estimates
        |
        |  evaluate.py        hides known values, splits into train / validation / test,
        |                     removes columns that would give the answer away
        v
models.py                    decision tree, gradient boosting, random forest, TabPFN (more can be added)
        |
        |  run_experiment.py  trains, predicts, scores
        v
results/ and analysis/       tables, figures and short written findings
```

### Words used here
- **Imputed value**: an estimate filled in by the database's authors where the record had no value.
- **Real mode / imputed mode**: real mode uses only recorded values; imputed mode also uses the authors' estimates. Real mode is the cleaner test.
- **Masked evaluation**: hide some known values, predict them, compare with the truth.
- **Leakage**: a column that gives away the answer, for example one that is itself computed from the thing being predicted. We remove these for each target.
- **Random split / time-based split**: the random split hides voyages at random. The time-based split trains on earlier voyages and tests on later ones, which is harder and closer to filling in records we do not have.
- **Accuracy, macro-F1**: accuracy is how often a category is right; macro-F1 averages over categories so that rare ones count equally.
- **Percent error**: for tonnage, the miss as a share of the true value. 17 tons off means little for a 600-ton ship and a lot for a 40-ton one.
- **Feature importance**: how much a model's score drops when one column is scrambled. It shows what the model relies on, not what causes what.
- **TabPFN**: a pretrained model for tables, used here as a strong model that needs no tuning.

---

## What is in this repository

| Path | What it is | When you need it |
| --- | --- | --- |
| `DATA.md` | where to get the data and where to put it | before running anything |
| `QUERIES.md` | worked SQL examples | when exploring the database |
| `DESIGN.md` | the design decisions, with reasons | before trusting a number |
| `OPEN_QUESTIONS.md` | what we are unsure about | if you can help answer it |
| `voyage_db.py` | builds the database; defines real and imputed modes | to rebuild or change the data |
| `evaluate.py` | splits, leakage rules, integrity checks | to change the test |
| `models.py` | the model registry | to add or change a model |
| `run_experiment.py` | runs and compares models | to reproduce results |
| `voyage_graph.py`, `graphpfn_run.py` | links between voyages, and a GraphPFN runner (experimental) | graph models |
| `tests/` | 11 checks the code must keep passing | after any change |
| `notebooks/` | Colab notebooks for TabPFN and GraphPFN | to run them on a GPU |
| `column_audit_276.csv`, `codebook_maps.json` | what we decided for each of the 276 columns; code-to-name labels from the codebook | to see why a column is used or left out |
| `analysis/` | scripts and notes behind the findings | to see how a finding was produced |
| `results/` | the outputs | to see the numbers |

### Results, in the order they were produced
| Question | Where |
| --- | --- |
| How does accuracy change with more or less training data? | `results/train_share_sweep.csv`, `analysis/train_share_sweep.py` |
| Why is nationality so easy to predict? | `analysis/NATIONALITY_FINDINGS.md` |
| How big is the typical tonnage miss, as a percent? | `results/STEP1_TONNAGE_RELATIVE_ERROR.md` |
| Which columns drive nationality and tonnage? | `results/step2/` |
| Where does the tonnage error come from (ship size, period, missing records)? | `results/step3/` |
| Is the imputed nationality a copy, and does the model agree with it? | `results/step4/` |
| Which links between voyages carry information? | `results/graph/` |

The step folders hold a written note (`STEP*.md`), the numbers as CSV and figures.

---

## Try it (about 5 minutes)
```bash
git clone https://github.com/Ememobong28/slavevoyages-project && cd slavevoyages-project
pip install -r requirements.txt
# put tastdb-exp-2019.csv in this folder (see DATA.md)
python voyage_db.py sqlite tastdb-exp-2019.csv voyages.sqlite     # build the database (about 20 MB)
python tests/test_framework.py                                    # 11 checks
python run_experiment.py --csv voyages.sqlite --target NATIONAL_GROUP --mode real --train-frac 0.5
```
Targets so far: `NATIONAL` (20 nationalities), `NATIONAL_GROUP` (the 8 coarser groups the authors use) and `TONNAGE`. Useful options: `--mode real|imputed`, `--scheme random|temporal`, `--train-frac 0.7`, `--seeds 5`, `--models tree,gradient_boosting,random_forest`.

To repeat the written analyses:
```bash
python analysis/step2_feature_importance.py --csv voyages.sqlite --out results/step2
python analysis/step3_tonnage_why.py        --csv voyages.sqlite --out results/step3
python analysis/step4_imputed_comparison.py --csv voyages.sqlite --out results/step4
python analysis/graph_links.py              --csv voyages.sqlite --out results/graph
```

### Try TabPFN
Open `notebooks/run_tabpfn_colab.ipynb` in Google Colab (GPU runtime). Locally: `pip install -r requirements-tabpfn.txt`, set `TABPFN_TOKEN`, then add `tabpfn` to `--models`.

### GraphPFN (experimental, not yet run)
[GraphPFN](https://github.com/yandex-research/graphpfn) treats each voyage as a node in a graph. `voyage_graph.py` builds the links (same ship within 10 years, same first owner, same first captain) and is tested. `graphpfn_run.py` and `notebooks/run_graphpfn_colab.ipynb` are written but have not been run end to end: GraphPFN needs Python 3.11 and an older PyTorch, and in our attempt Colab could not download its DGL dependency. Treat these files as a starting point.

### Query the database
```python
import sqlite3, pandas as pd
con = sqlite3.connect('voyages.sqlite')
print(pd.read_sql("""
  SELECT l.label AS nationality, COUNT(*) AS voyages
  FROM voyages_real v JOIN category_labels l ON l.column_name = 'NATIONAL' AND l.code = v.NATIONAL
  GROUP BY 1 ORDER BY 2 DESC LIMIT 5""", con))
# or use the readable view, which does the join for you:
print(pd.read_sql("SELECT NATIONAL, PORTDEP, RIG FROM voyages_imputed_readable LIMIT 5", con))
```
Any SQLite tool works (DB Browser for SQLite, DBeaver, the `sqlite3` command, R, DuckDB). More examples are in `QUERIES.md`.

## What is in the database
| Object | What it is |
| --- | --- |
| `voyages` | All 276 original columns, cleaned. Missing is `NULL`. |
| `voyages_real` (view) | Only values the sources recorded. Imputed columns are `NULL`. |
| `voyages_imputed` (view) | The recorded value where there is one, otherwise the imputed value. |
| `voyages_real_readable`, `voyages_imputed_readable` (views) | The same two tables with coded columns shown as names. A code the codebook does not define shows as `(undefined code N)`. |
| `imputation_map` | Which imputed column fills which recorded column, with a confidence note. |
| `column_audit` | Keep / reshape / defer / exclude for all 276 columns, with the reason. |
| `category_labels`, `place_labels` | Code-to-name tables from the codebook. |

Missing values are `NULL` in the database. `python voyage_db.py flat` writes flat tables where they read `UNKNOWN`.

## Add a model
```python
from models import register

@register('my_model', kinds=('classification',))
def my_model(task):
    # learn from task.X_train, task.y_train; tune on task.X_val, task.y_val
    return predictions_for(task.X_test)
```
Then `python run_experiment.py --csv voyages.sqlite --models tree,my_model`. The registry passes a model only the table of columns. A graph model also needs the links, so it has its own runner (see `graphpfn_run.py`).

## Limits
- For each target we remove the columns that would give the answer away. These lists are written by hand and may miss something.
- We hide known values at random, but real gaps probably follow patterns (by period, by source), so the scores may be optimistic for the voyages that are really missing.
- Most results come from one fixed set of settings. Tonnage percent errors are averaged over 5 random splits; the other analyses use one split. Time-based results come from a single fixed split.
- Feature importance shows what a model leans on, not what caused what.
- Agreement with the dataset's imputed values is not accuracy: we do not know how those values were made.
- Only nationality and tonnage have been studied so far. Predicting every column and comparing with large language models are planned.

## Data and license
The data is not included; see `DATA.md` for where to get it and its terms. Code license: to be decided. Until a license is added, all rights are reserved and the code may not be reused.
