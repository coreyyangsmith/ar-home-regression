# autoresearch

This is an autonomous research loop for optimizing machine-learning experiments on a small tabular housing-price regression task.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `may21`). The branch `autoresearch/<tag>` must not already exist because this is a fresh run.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from the current main branch.
3. **Read the in-scope files**: The repo is small. Read these files for full context:
   - `README.md` — repository context.
   - `prepare.py` — fixed Housing.csv preprocessing, dataloaders, train/validation split, and evaluation. Do not modify during experiments.
   - `train.py` — the file you modify. Model architecture, optimizer, loss, training loop, ensembling, and hyperparameters are all fair game.
   - `Housing.csv` — the source dataset. Read only for understanding the task; do not change it.
4. **Verify data preparation works**: Run `uv run prepare.py` and confirm it prints the housing regression summary.
5. **Initialize results.tsv**: Create `results.tsv` with just the header row. The baseline will be recorded after the first run.
6. **Confirm and go**: Confirm setup looks good.

Once you get confirmation, kick off the experimentation.

## Experimentation

Each experiment predicts house `price` from the tabular features in `Housing.csv`. The training script runs for a **fixed time budget of 5 minutes** using `TIME_BUDGET` from `prepare.py`. Launch it as:

```
uv run train.py
```

**What you CAN do:**
- Modify `train.py`. Everything in that file is fair game: model family, architecture, optimizer, loss, target transform usage, batch size, validation diagnostics, ensembling, early stopping inside the fixed budget, and hyperparameters.

**What you CANNOT do:**
- Modify `prepare.py` during experiments. It is read-only after setup and contains the fixed split, preprocessing, dataloaders, and evaluation.
- Modify `Housing.csv`.
- Install new packages or add dependencies. You can only use what is already in `pyproject.toml`.
- Modify the evaluation harness. The `evaluate_accuracy` and `evaluate_regression_metrics` helpers in `prepare.py` define the ground truth metric.

**The goal is simple: get the highest `accuracy`.** Accuracy is validation R² on original house prices, as computed by `prepare.py`. Higher is better. `1.0` is perfect prediction, `0.0` matches predicting the validation mean, and negative values are worse than that baseline.

**Simplicity criterion**: All else being equal, simpler is better. A small improvement that adds fragile complexity is not worth it. Conversely, deleting code while keeping equal or better accuracy is a simplification win. Weigh complexity cost against improvement magnitude, especially because this dataset is small and overfitting is easy.

**The first run**: Your very first run should establish the baseline, so run the training script as is before making experimental changes.

## Regression Ideas

Use these as starting points, but keep generating new hypotheses as results come in:

- Try simple model families: linear regression, ridge-style weight decay, shallow MLPs, deeper residual MLPs, and small ensembles of independently seeded models.
- Explore target handling: standardized log-price target from `prepare.py`, raw-price prediction with careful scaling, residual prediction, or losses that are more robust to expensive outliers.
- Tune losses: MSE, MAE/L1, Huber, and locally implemented log-cosh-style losses.
- Tune regularization: weight decay, dropout, layer norm, batch norm, feature noise, stochastic weight averaging, and early stopping within the fixed time budget.
- Tune optimization: AdamW learning rate, LR schedule, batch size, gradient clipping, warmup, and cooldown.
- Add tabular feature engineering inside `train.py` only: area interactions, per-room area, bathroom/bedroom ratios, polynomial terms, monotonic-ish transformations, or learned categorical embeddings. Keep final evaluation through `prepare.py`.
- Consider validation-stable strategies: repeated internal splits or cross-validation for model selection are allowed only if the fixed validation set from `prepare.py` remains untouched until final scoring.

## Output Format

Once the script finishes, it prints a summary like this:

```
---
accuracy:         0.743210
val_mae:          745123.45
val_rmse:         1034567.89
training_seconds: 300.0
total_seconds:    301.2
peak_vram_mb:     0.0
num_steps:        100000
num_params:       35073
input_dim:        14
depth:            3
```

Extract the key metric from the log file using whichever command is available:

```
grep "^accuracy:" run.log
```

or in PowerShell:

```
Select-String -Path run.log -Pattern "^accuracy:"
```

## Logging Results

When an experiment is done, log it to `results.tsv` as tab-separated text, not comma-separated text.

The TSV has a header row and 5 columns:

```
commit	accuracy	val_mae	status	description
```

1. git commit hash, short 7 chars
2. `accuracy` achieved, e.g. `0.743210`; use `-999.000000` for crashes
3. `val_mae` in original price units, rounded to 2 decimals; use `0.00` for crashes
4. status: `keep`, `discard`, or `crash`
5. short text description of what this experiment tried

Example:

```
commit	accuracy	val_mae	status	description
a1b2c3d	0.743210	745123.45	keep	baseline MLP
b2c3d4e	0.758900	713000.00	keep	add feature interactions
c3d4e5f	0.751000	720500.00	discard	deeper MLP with high dropout
d4e5f6g	-999.000000	0.00	crash	unstable raw-price loss
```

## The Experiment Loop

The experiment runs on a dedicated branch such as `autoresearch/may21` or `autoresearch/may21-gpu0`.

LOOP FOREVER:

1. Look at the git state: the current branch/commit you are on.
2. Tune `train.py` with one clear experimental idea.
3. git commit.
4. Run the experiment: `uv run train.py > run.log 2>&1`.
5. Read out the results:
   - POSIX: `grep "^accuracy:\\|^val_mae:" run.log`
   - PowerShell: `Select-String -Path run.log -Pattern "^accuracy:|^val_mae:"`
6. If the metric output is empty, the run crashed. Read the end of `run.log` for the Python stack trace and attempt a fix if it is straightforward.
7. Record the result in `results.tsv`. Do not commit `results.tsv`; leave it untracked.
8. If `accuracy` improved, keep the commit and continue from it.
9. If `accuracy` is equal or worse, reset back to where you started for that experiment.

The idea is that you are a completely autonomous researcher trying things out. If an idea works, keep it. If it does not, discard it and move on. Be careful not to overfit the small validation set with highly tailored changes.

**Timeout**: Each experiment should take about 5 minutes plus a little startup and evaluation overhead. If a run exceeds 10 minutes, kill it and treat it as a failure.

**Crashes**: If a run crashes because of a typo or other simple bug, fix it and rerun. If the idea itself is fundamentally broken, log `crash` and move on.

**NEVER STOP**: Once the experiment loop has begun after initial setup, do not pause to ask the human whether to continue. The human may expect you to continue working indefinitely until manually stopped. If you run out of ideas, inspect previous results, combine near-misses, simplify overfit models, or try a more conservative tabular-regression approach.
