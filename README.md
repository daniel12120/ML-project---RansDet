# RANSDET - Ransomware Detection & Recovery

RANSDET watches a folder on Windows. When a file changes, it compares the new file with the
last healthy copy, and a trained machine-learning model decides whether the change looks like
a **normal edit** or like **encryption by ransomware**. Healthy versions can be restored
locally and, optionally, backed up to Amazon S3.

```
file changes -> compare with last healthy copy (baseline)
             -> extract features      (src/features/content_features.py)
             -> model decides         (src/core/predict.py + results/model/ransdet_model.joblib)
                 |- NORMAL     -> becomes the new healthy copy  (+ S3 backup, optional)
                 '- SUSPICIOUS -> alert, keep the healthy copy  (+ auto-restore, optional)
```

## Environment

- Python **3.13** (results produced with 3.13.3), Windows 10/11.
- Exact package versions are pinned in `requirements.txt`. **scikit-learn must be 1.9.1**: other
  versions split the original files differently, and every number changes.

```powershell
cd code
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Run every command below from the `code/` folder (it contains `src/`, `config/` and `data/`).

## Folder guide

| Path | What it is |
|---|---|
| `src/config.py`, `config/config.json` | **All settings in one place**: random seed (42), paths, split settings, model settings. |
| `src/features/` | Turns "old file vs new file" into numbers; encryption simulator; dataset builder. |
| `src/ml/` | Training, threshold study, holdout evaluation, leakage checks and error analysis. |
| `src/core/` | `predict` (classify one file), `s3_backup`, `restore`, `ransdet_log`. |
| `src/agent/` | Real-time folder monitor (main program). |
| `src/tools/` | Scripts that download NapierOne and make real-save test edits. |
| `data/` | `features_v6_all.csv`, the final feature table (input of training and evaluation). |
| `results/` | Created by the commands: reports, tables, charts; `results/model/` holds the trained model (not in git). |

Submission layout: `report.pdf`, `slides.pptx`, `README.md`, `AI_declaration.pdf`, and `code/`
(`src/`, `config/config.json`, `data/`, `requirements.txt`).

> **Important:** `src/features/content_features.py` must stay exactly as the model was trained
> with. Changing any calculation there makes the model's answers wrong without any error.

## Data access

Data source: synthetic encrypted and edited versions of 118 original files, made by
`src/features/encryption_simulator.py` and real Office / LibreOffice / PDF saves. Real ransomware
for testing only: NapierOne (Davies, Macfarlane and Buchanan, Edinburgh Napier University, 2022,
https://doi.org/10.1016/j.fsidi.2021.301330). No ransomware is ever executed; only file bytes are read.

The repository contains only the final feature table `data/features_v6_all.csv`
(about 1.6 MB), which is enough to train and evaluate the model.

The original files are **not** in git (about 1 GB) and are needed only to rebuild the table:

| Folder (not in git) | Content | How to get it |
|---|---|---|
| `Data/Original Files`, `Data/Extra Originals` | Original documents (pdf, docx, xlsx, pptx, ppt, txt, jpg) | Ask the project team for the archive and unzip it in the project root. |
| `external/napierone/` | Real ransomware samples (NapierOne dataset) | `python -m src.tools.napierone_fetch` |
| `version_store/` | Trusted copies of the originals + `manifest.json` | Created by the monitor / dataset scripts. |

## Reproducing the results (commands in execution order)

Seed and split settings are in `config/config.json` (seed `42`; 5-fold grouped split, 20% of
the original files held out; groups = original file, stratified by file type). Every split,
model and sampler gets this one seed.

```powershell
# 1. Train and compare models on the committed table (writes results/ and results/model/)
#    Dev 2,672 rows / 95 files, holdout 659 rows / 23 files. About 5 minutes.
python -m src.ml.train_model

# 2. Choose the decision threshold on the dev data only
#    Rule: lowest threshold with at most 1% false alarms per save -> picks 0.14 (0.75% on dev)
python -m src.ml.threshold_study

# 3. Main result of the report (Table 1, Figures 1 and 2) - see below
python -m src.ml.evaluate_holdout

# 4. Store the chosen threshold in the trained model (training saves it with 0.50)
python -m src.tools.set_threshold --thr 0.14 --reason "fpr<=1% rule on dev (threshold_study)"

# 5. Leakage check: no test file is in the training data
python -m src.ml.check_test_leakage

# 6. Unit tests
python -m unittest discover -s src -t . -p "test_*.py"

# 7. Style check
python -m ruff check src
```

**The one command for the main result:** `python -m src.ml.evaluate_holdout` (under 1 minute).
It splits the 118 original files with seed 42 (95 dev / 23 holdout), trains the Random Forest on
dev only, chooses the entropy-baseline cut-off on dev only (7.9992), and compares both on the same
659 holdout saves (207 encrypted, 452 normal). Expected output:

| Method | TP | FP | FN | TN |
|---|---|---|---|---|
| Random Forest, threshold 0.14 | 207 | 2 | 0 | 450 |
| Entropy baseline, cut-off 7.9992 | 52 | 0 | 155 | 452 |

i.e. 155 more attacks detected for 2 more false alerts (recall +74.9 percentage points). Files are
written to `results/holdout/`.

Full pipeline from the original files (needs the data folders above, slow):

```powershell
python -m src.features.build_dataset
python -m src.features.add_real_edits --csv <base features csv> --manifest <manifest.csv files>
```

Real ransomware test (needs NapierOne, takes hours): `python -m src.ml.napierone_eval`.

Note: training writes `results/model/ransdet_model.joblib`. Trained models are not stored in
git, so run steps 1 and 4 once before using the monitor or `src.core.predict`.

## Running the program

### Watch a folder (main program)
```powershell
python -m src.agent.Monitor "D:\folder\to\watch"
python -m src.agent.Monitor "D:\folder\to\watch" --auto-restore    # put back healthy copies
python -m src.agent.Monitor "D:\folder\to\watch" --s3-backup       # also back up to S3 (optional)
```
Without `--s3-backup` nothing is sent to AWS and no keys are needed. Logs, baselines and
quarantined files are saved in `monitor_data\<folder-name>_<id>\`.

### Check one file
```powershell
python -m src.core.predict --current "Data\encrypted\1312_aes.jpg" --baseline "version_store\original_versions\1312.jpg"
```
Verdicts: `NORMAL`, `SUSPICIOUS`, `BASELINE_MISSING`, `INVALID_BASELINE`, `UNKNOWN`.

## Amazon S3 (optional)

S3 backup uploads healthy versions to a bucket with Object Lock. It needs **your own** AWS
account; the default bucket name in the code belongs to the authors and will not work for you.

1. Create a **private** bucket with **Versioning** and **Object Lock** enabled (Object Lock can
   only be set when the bucket is created). Keep *Block all public access* on.
2. Create an IAM user with only these permissions:
   - on the bucket: `s3:GetBucketVersioning`, `s3:GetBucketObjectLockConfiguration`
   - on `backups/*`: `s3:PutObject`, `s3:PutObjectRetention`, `s3:GetObject`,
     `s3:GetObjectVersion`, `s3:GetObjectRetention`
3. Run `aws configure` with that user's keys (or set `AWS_ACCESS_KEY_ID`,
   `AWS_SECRET_ACCESS_KEY`, `AWS_REGION` in the terminal). **Never put keys in the code or in git.**
4. Start the monitor with your bucket:
   `python -m src.agent.Monitor "D:\folder" --s3-backup --s3-bucket YOUR-BUCKET --s3-region YOUR-REGION`
5. Use `GOVERNANCE` lock mode while testing and add an AWS Budget alert.

## Known limits

- A file that is already encrypted the first time it is seen has nothing to compare with, so it
  is saved/backed up as **UNVERIFIED**.
- Very large files can fail with `MemoryError` on a PC with little free memory.
- PDFs are only judged when `pikepdf` and `pypdf` are installed (otherwise `UNKNOWN`).

## AI use

Tool: Claude (Anthropic), used for parts of the Python code:

| File | Purpose |
|---|---|
| `src/ml/evaluate_holdout.py` | Written with Claude: reproduces Table 1 and Figures 1-2 (model vs entropy baseline on the holdout). |
| `src/ml/train_model.py` (earlier version) | Claude changed where outputs are written (results/ instead of the deployed model) and added the printout at threshold 0.14. |
| Figure and table scripts for the report and slides (holdout, NapierOne, ablation, threshold table) | Written with Claude; outputs checked against the project's own results files. |
| Comparison of the refactored `src/` with the original project | Claude ran both versions and checked that features, simulator output, predictions, split, training and threshold give the same numbers. |
