# Name That LLM – Git + DVC project

Authorship attribution of short text passages: given a paragraph, predict which of
**18 large language models** wrote it. The data comes from the Kaggle competition
[Name That LLM](https://www.kaggle.com/competitions/name-that-llm).

The goal of this project is the **correct use of Git and DVC** (data versioning,
branching, a reproducible pipeline, restorable experiments). The ML part is a simple
TF-IDF + logistic regression classifier.

- Git repository: <https://github.com/gister00/name-that-llm-dvc>
- DVC remote: `ssh://ssh.mini.pw.edu.pl/home/samba/baranczykm/dvc_storage/name-that-llm`

---

## 1. Project structure

```
name-that-llm-dvc/
├── data/
│   ├── raw/
│   │   └── train.csv.dvc        # DVC pointer to the dataset (in Git)
│   └── processed/               # train.csv / val.csv – pipeline outputs (DVC)
├── models/                      # model.pkl – pipeline output (DVC)
├── reports/
│   ├── tuning.json              # grid-search results
│   └── compare.json             # model-variant comparison
├── src/
│   ├── preprocess.py            # stage 1: cleaning + prompt-grouped split
│   ├── train.py                 # stage 2: training + evaluation
│   ├── make_data_v2.py          # creates dataset v2 from v1
│   ├── tune.py                  # hyperparameter search (manual helper)
│   └── compare.py               # model-variant comparison (manual helper)
├── dvc.yaml                     # pipeline definition
├── dvc.lock                     # exact hashes of the last pipeline run
├── params.yaml                  # all parameters (preprocess + train)
├── metrics.json                 # evaluation metrics (tracked by Git)
├── requirements.txt
├── .gitignore / .dvcignore
└── README.md
```

| Tracked by **Git** | Tracked by **DVC** (stored on ssh.mini) | 
|---|---|
| code, `params.yaml`, `dvc.yaml`, `dvc.lock`, `*.dvc` pointers, `metrics.json`, reports | `data/raw/train.csv`, `data/processed/*.csv`, `models/model.pkl` |

---

## 2. Dataset

**Source:** Kaggle *Name That LLM* – `train.csv` (licence **CC BY-SA 4.0**, © Kaggle).

| Property | Value |
|---|---|
| Rows | 2,699  |
| Columns | `id`, `prompt_id`, `text`, `model` |
| Prompts | 150 (each answered by every model) |
| Classes | 18 models, 150 passages each (149 for `claude-fable-5`) |
| Passage length | 36–274 words (mean 115) |
| Missing values / duplicates | none |

Only `train.csv` is used: the competition's `test.csv` has no labels, so a
validation set is split off `train.csv` **by prompt** (`GroupShuffleSplit`):
2,159 training rows from 120 prompts, 540 validation rows from 30 *unseen*
prompts.

### Dataset versions

| Git tag | Content | DVC hash (md5) | Size |
|---|---|---|---|
| `data-v1` | original Kaggle `train.csv` | `61f581c1bdd4664d588a7c23c413ba0a` | 2,139,418 B |
| `data-v2` | typography normalised by `src/make_data_v2.py` | `895a86dfb7f72858ff6f7ea5a58fdc51` | 2,137,150 B |

**Difference v1 → v2.** Typographic punctuation is a known "fingerprint" of LLM
writing. v2 replaces it with plain ASCII:

| Character | Replaced by | Passages containing it (v1) |
|---|---|---|
| em dash `—` | ` - ` | 1,052 |
| curly apostrophe/quote `’` `‘` | `'` | 567 |
| curly double quotes `“ ”` | `"` | 93 |
| en dash `–` | ` - ` | 11 |
| minus sign `−` | `-` | 10 |
| ellipsis `…` | `...` | 0 |

Accented letters (Gödel, Erdős, façade) and mathematical symbols (`² ⁻ Σ ∞`) are
content, not style, so they are kept.

Output of `python src/make_data_v2.py`:
```
rows: 2699
passages changed: 1530
passages with em-dash   before/after: 1052 / 0
passages with typography before/after: 1530 / 0
```

---

## 3. Installation

Tested on Ubuntu 20.04 with Python 3.8.10, DVC 3.42.0, pandas 2.0.3 and scikit-learn 1.3.2.
Other library versions may change the metrics in the last decimal places.

```bash
git clone git@github.com:gister00/name-that-llm-dvc.git
cd name-that-llm-dvc
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt          # includes dvc[ssh]
```

---

## 4. Downloading the data

### Option A (recommended): from the DVC remote

The data is stored on the faculty SSH server. The storage folder is readable for other
ssh.mini users. Add **your own** login locally (the `--local` settings go to
`.dvc/config.local`, which is never committed):

```bash
dvc remote modify --local storage user <your_mini_login>
# authenticate with an SSH key ...
dvc remote modify --local storage keyfile ~/.ssh/<your_key>
# ... or be asked for the password on every command
dvc remote modify --local storage ask_password true

dvc pull                                  # downloads data, processed files and model
```

### Option B: directly from Kaggle

Accept the competition rules on Kaggle and place your API key in `~/.kaggle/kaggle.json`.
Alternatively, download `train.csv` from the competition's *Data* tab in the browser.

```bash
kaggle competitions download -c name-that-llm -f train.csv -p data/raw
dvc status            # the downloaded file has the same hash as data-v1
```

Dataset v2 can be regenerated from v1 with `python src/make_data_v2.py`.

---

## 5. Running the DVC pipeline

```bash
dvc repro             # runs only stages whose dependencies changed
dvc dag               # shows the pipeline graph
dvc metrics show      # shows metrics.json
```

```
+------------------------+
| data/raw/train.csv.dvc |
+------------------------+
             *
      +------------+
      | preprocess |
      +------------+
             *
        +-------+
        | train |
        +-------+
```

| Stage | Command | Dependencies | Params | Outputs |
|---|---|---|---|---|
| `preprocess` | `python src/preprocess.py` | `src/preprocess.py`, `data/raw/train.csv` | `preprocess` | `data/processed/train.csv`, `data/processed/val.csv` |
| `train` | `python src/train.py` | `src/train.py`, `data/processed/*.csv` | `train` | `models/model.pkl`, `metrics.json` (metric, not cached) |

**Model:** TF-IDF on word unigrams and character 2–4-grams,
then logistic regression (`C = 10`). The metric used is **balanced accuracy**, the
competition metric. Balanced accuracy of a random model for 18 classes is 0.056.


### Hyperparameter tuning and model variants

- `src/tune.py`: a grid search over `C ∈ {1, 10, 30}`, word n-grams `(1,1)/(1,2)`
  and char n-grams `(2,4)/(2,5)`, using `GroupKFold(3)` by `prompt_id` on the
  training split only. All 12 settings scored 0.280–0.287 CV balanced accuracy,
  differences within the fold noise. The simplest of the best settings (word
  unigrams, char 2–4, `C=10`) was chosen. It raised the validation score from
  **0.3019 to 0.3148**. Full results are in `reports/tuning.json`.
- `src/compare.py`: linear SVM, an uncapped vocabulary and the `char` analyzer were
  compared with the same CV. None beat the tuned logistic regression by more than
  the noise (`reports/compare.json`), so the model was kept.

---

## 6. Experiments and restoring previous versions

| Tag | Dataset | Description |
|---|---|---|
| `experiment-v1` | `data-v1` | pipeline run on the original data |
| `experiment-v2` | `data-v2` | pipeline run on the typography-normalised data |

Restore and reproduce an experiment (works the same for `experiment-v2`):

```bash
git checkout experiment-v1     # code, params, dvc.lock and data pointer of v1
dvc pull                       # matching data, processed files and model
dvc repro --force              # retrain from scratch
dvc metrics show
git diff --stat                # empty = identical results
git checkout main && dvc checkout   # back to the latest version
```

Restore only a dataset version:

```bash
git checkout data-v1 -- data/raw/train.csv.dvc
dvc checkout data/raw/train.csv.dvc
```

### Comparison of experiment results

```
$ dvc metrics diff experiment-v1 experiment-v2
Path          Metric    experiment-v1  experiment-v2  Change
metrics.json  f1_macro  0.312          0.3103         -0.0017
```

| Metric | experiment-v1 (original) | experiment-v2 (normalised) | Change |
|---|---|---|---|
| balanced accuracy | 0.3148 | 0.3148 | 0.0000 |
| accuracy | 0.3148 | 0.3148 | 0.0000 |
| F1 macro | 0.3120 | 0.3103 | −0.0017 |

**Interpretation.** Removing typographic characters barely changed the result. The
style information did not disappear, it changed form: an em dash became `" - "`, a
hyphen surrounded by spaces, which is just as rare in ordinary text. The character
n-grams learn that new pattern instead. Models still differ from in many other habits, such as vocabulary and word choice,
which the word and character n-grams also capture. The final classifier
reaches about **5.7× chance level** (0.315 vs 0.056), and that performance does not
depend on the typographic characters themselves.

---

## 7. Evidence of successful reproduction

Both experiments were reproduced from a **fresh clone in a new directory**:

```bash
git clone git@github.com:gister00/name-that-llm-dvc.git ntl-clone && cd ntl-clone
dvc remote modify --local storage user <login>
dvc remote modify --local storage keyfile <key>

git checkout experiment-v1 && dvc pull && dvc repro --force && git diff --stat
git checkout -- . && git checkout experiment-v2 && dvc pull && dvc repro --force && git diff --stat
```


An empty `git diff` after a forced retrain means the new `metrics.json` and
`dvc.lock` are **byte-identical** to the committed ones. The same seed
(`seed: 42` in `params.yaml`) is used for the train/validation split and the
model, so every run gives exactly the same results.

---

## 8. How Git and DVC were used

**Git** versions everything small and textual: code, parameters, the pipeline
definition (`dvc.yaml`), the lock file (`dvc.lock`), metrics and the DVC pointer files.

- **Branching model.** `main` holds the stable state. `dev` is the integration
  branch. Each change was developed on its own feature branch and merged into
  `dev` with `--no-ff`, which keeps every branch visible in the history. `dev` was
  then merged into `main`. Feature branches:
  `feature/preprocessing`, `feature/training`, `feature/hparam-search`,
  `feature/model-variants`, `feature/dvc-pipeline`.
- **Tags** mark restorable states: `data-v1`, `data-v2` (dataset versions) and
  `experiment-v1`, `experiment-v2` (full experiment states).

**DVC** versions the large or generated files and automates the workflow.

- `dvc add` replaced the dataset in Git with a small pointer (`train.csv.dvc`) that
  stores the file's md5 hash. Each dataset version is a different hash, so checking
  out an old pointer and running `dvc checkout` restores the old data.
- The data, processed files and model are stored on the SSH remote (`dvc push` /
  `dvc pull`). Credentials are kept only in `.dvc/config.local`, which is git-ignored.
- `dvc.yaml` defines the two-stage pipeline. `dvc.lock` records the exact hashes
  of every input, parameter and output, as proof of what produced each result.
  `dvc repro` re-runs only what changed, and the run cache restores results it has
  already computed.
- `dvc metrics diff` and `dvc params diff` compare experiments across commits and tags.

Together, any Git commit or tag plus `dvc pull` gives exactly the code, the
parameters, the data and the model that belong together.
