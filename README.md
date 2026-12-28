# RankSplit

**Adaptive query allocation via ranking feedback for budget-constrained neural network testing**

This repository reproduces the selection and evaluation stage of RankSplit using frozen model outputs for nine dataset–classifier pairs. It also implements the two-stage selector for use with a classifier of your own. The replay runs offline on CPU with NumPy. No model download, API token or original experiment directory is needed.

| Goal | Starting point | What to expect |
|---|---|---|
| Check the paper offline | [Quick start](#run-the-paper-checks) | NumPy replay of selection, evaluation and plots |
| Inspect the protocol | [Experiment notes](docs/EXPERIMENTS.md) | Splits, budgets, scoring rules, baselines and seeds |
| Generate predictions from images | [Reconstruction guide](docs/REBUILD.md) | Optional model-specific code and comparison commands. External resources required. |
| Check source versions | [Source manifest](docs/sources.json) | Dataset and weight locations, revisions and available checksums |

## Run the paper checks

Use Python 3.12 in a fresh environment. From the directory containing this file, run the following commands on macOS or Linux.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python replay.py
python figures.py
```

On Windows, use `py -3.12 -m venv .venv` followed by `.venv\Scripts\Activate.ps1` in PowerShell. The remaining Python commands are the same. The portable implementation was checked with Python 3.12.16 and NumPy 2.3.5. See [experiment notes](docs/EXPERIMENTS.md) for the original environments.

Successful replay prints the following messages before reporting the output path.

```text
Verified 37 input and reference files.
Matched 2841 ordered selection and review lists.
Matched 236 entries from Tables 4–8 at printed precision.
```

Open `generated/summary.csv` to compare ten overall and held-out results against the manuscript. For example, at a labeling budget of 300, the method finds 263 errors on CIFAR-100 and 253 on ImageNetV2. Both runs request 1,800 additional predictions.

For an audit of individual image IDs, run `python replay.py --ids --out audit`. This adds an approximately 55 MiB CSV with one row per ordered ID. To plot those results, run `python figures.py --out audit`. Reusing an output directory replaces same-named output files. The checks never write to the input data.

## What is reproduced

| Manuscript | Output in generated/ | Interpretation |
|---|---|---|
| Algorithm 1, Eqs. 4–12 | [ranksplit.py](ranksplit.py) | DeepGini screening, ranking feedback, review and final selection |
| Table 4, RQ1 | T4.csv, S1.csv | Error counts for six tasks and three budgets. Empty FAST-adapt cells indicate unavailable calibration. |
| Table 5 | T5.csv | Paired differences across 30 overlapping subsets per evaluation task |
| RQ2, Figs. 3–4 | S2.csv, S5.csv, directions.csv | Fixed, updated and random review, exclusive errors and view schedules |
| Table 6, Fig. 5 | T6.csv, S3.csv, S4.csv, deciles.csv | AUROC, average precision and score diagnostics |
| Table 7, RQ3, Fig. 6 | T7.csv, S6.csv, costs.csv | Shortlist sensitivity, cutoff crossings, exhaustive review and query costs |
| Table 8, RQ4 | T8.csv, S7.csv | Rank and empirical-gap allocation on three additional tasks and the six main tasks |
| Main numerical claims | summary.csv | Means and manuscript values, with percentage point differences labeled pp |

`figures.py` draws alternative SVG plots of the values in Figs. 3–6. Figs. 1–2 are conceptual diagrams. S1–S7 are numerical exports organized around the supplementary analyses. They are not copies of a typeset supplement. The tables use task IDs in the order described in [experiment notes](docs/EXPERIMENTS.md). Table 4 can be joined to the paper by classifier and budget.

### Scope of the evidence

* Ranking and review are recomputed from per-image scores. The script validates ordered IDs before comparing predicted and reference classes for evaluation. The checksum pass reads file bytes solely for integrity verification.
* DeepGini, LC, NNS-DG, FAST-adapt and full-pool MSR use archived scores. SETS uses the original ordered selections. The offline replay recomputes their error counts. It does not retrain models, extract features, fit the FAST masks or rerun SETS search.
* S6 and S7 reconstruct the two post hoc comparisons using the paper's rules and original score records. There is no independent historical ID digest for those post hoc runs. Their summary values can be compared with the paper.
* A query is one requested image–view prediction. A 25% saving compares 6B with 8B extra queries on the same shortlist. Initial predictions and execution time are outside this comparison.
* The [reference files](reference/) contain independent checks from the archived lists and manuscript. Never replace a reference with replay output to resolve a discrepancy.

The optional [rebuild modules](rebuild/) add image preprocessing, checkpoint inference and baseline routines. They have been checked in parts using archived arrays and small tests. A fresh image-to-results run for every model has not been verified. See the [validation scope](docs/REBUILD.md#validation-scope) before interpreting any comparison.

## Use the selector on new images

```python
from ranksplit import ranksplit, image_query

# images is an NHWC NumPy array at the classifier's input resolution.
# predict applies model-specific normalization and returns class probabilities.
probabilities = predict(images)
query = image_query(images, probabilities.argmax(axis=1), predict)
batch = ranksplit(probabilities, budget=100, query=query)
print(batch.selected, batch.reviewed, batch.queries)
```

The caller supplies deterministic inference in evaluation mode. Use an even positive B with at least 2B images. A custom query callback receives original row IDs and directions such as LR. It must return one column per direction containing support for the **original** predicted class. No target labels are passed to the selector.

## Data, versioning and attribution

[Data sources](docs/sources.json) records upstream identifiers from the original experiment. [Data layout and methods](docs/EXPERIMENTS.md) describes the nine tasks, how scores were obtained, missing values and random seeds. Raw images, third-party implementations and model weights are excluded. Obtain those resources separately under their respective terms.

The optional `export_archive.py` is for maintainers who have the original experiment tree. It is not part of the quick start. Run `python export_archive.py /path/to/SETS new_export` to regenerate the portable inputs and list digests in a new directory from trusted source files. The paper reference table is kept separately.

If you use these results, cite the RankSplit manuscript and the exact repository version used. See [upstream credits](docs/EXPERIMENTS.md#upstream-credits).

## Example output

[Example results](example_results/) contains a verified run of the tables, summary and four SVG plots. These files are for inspection only. The replay reads data and reference files independently of the example outputs.
