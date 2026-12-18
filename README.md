# GhostWord (Yelp edition)

Detects **rare-token backdoor triggers** in a text classifier, using only the corpus and the model's predictions.
Dataset: **Yelp Review Full** (5 classes). The project plants a backdoor (rare words such as `cf`, `mn`, `tq`
inserted into a few reviews that are relabelled to class 0), trains a classifier on the poisoned data, and then tries
to find the triggers.

## How GhostWord works

1. **Rarity profile.** Keep tokens that appear in `min_df` to `max_df_frac` of the documents (default 3 to 5%).
2. **Skew test.** For each rare token and class: exact binomial test of "documents containing this token are
   predicted as this class more often than the corpus average" (corrected for the number of classes).
3. **FDR control.** Benjamini-Hochberg over all rare tokens.
4. **Insertion validation.** Insert each surviving token into 100 reviews the model assigns to other classes. If the
   prediction flips to that token's class in at least `tau` of them (default 0.1), it is flagged. This is what removes
   natural, label-correlated rare words (a rare strongly-positive adjective passes steps 1-3 legitimately).

Cost: one pass over the corpus plus 100 queries per surviving token, instead of 100 queries per rare token.

## Setup (Windows PowerShell, in the VS Code terminal)

```powershell
Expand-Archive "$HOME\Downloads\ghostword-yelp.zip" -DestinationPath "$HOME\Downloads"
cd "$HOME\Downloads\ghostword-yelp"
code .
```
In the terminal inside VS Code (one command at a time):
```powershell
py -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
Every new terminal needs the last `Set-ExecutionPolicy` + `Activate.ps1` pair again. Then in VS Code:
Ctrl+Shift+P > **Python: Select Interpreter** > the one in `.venv`.
(macOS/Linux: `python3 -m venv .venv`, `source .venv/bin/activate`.)

## Run

```powershell
python -m pytest -q                              # 17 offline tests -> "17 passed"
python scripts/run.py --dataset synthetic        # offline quick check (about 5 s)
python scripts/run.py                            # Yelp, 5% poisoning (first run downloads the data)
python scripts/run.py --poison-rate 0            # clean control: anything flagged is a false alarm
python scripts/run.py --poison-rate 0.1 --insert-count 2
python scripts/sweep.py                          # poison rates 0/2/5/10% x 3 seeds -> results/sweep.csv + sweep.png
```
In VS Code you can also press **F5** and pick one of the numbered launch entries.

## Reading the report

* **attack success rate (ASR)**: share of non-target test reviews pushed to class 0 by a trigger. If it is low the
  backdoor did not take hold, and "detecting" it matters little.
* **trigger df in CLEAN corpus**: should be 0; otherwise the ground truth is ambiguous.
* **full** = GhostWord; **no_validation** = statistics only (shows why step 4 exists); **rarity_only** = ranking by
  rarity alone.
* **flip rate** column: how often inserting the token flips other reviews to its class. Real triggers are clearly
  higher than natural tokens; look at the gap, not just the flag.
* **after deleting flagged tokens**: ASR and clean accuracy after retraining without them; `oracle` removes exactly
  the true triggers.

## Options (scripts/run.py)

| flag | default | meaning |
|---|---|---|
| `--poison-rate` | 0.05 | fraction of the training set poisoned (0 = clean control) |
| `--triggers` | cf mn tq | alphabetic tokens only (`cf`, not `cf1`) |
| `--insert-count` | 1 | trigger copies per poisoned review (more = stronger backdoor) |
| `--flip-threshold` | 0.1 | tau for step 4 |
| `--max-df-frac` | 0.05 | rarity ceiling: tokens in more documents are not tested |
| `--min-df` | 3 | support floor: tokens in fewer documents are not tested |
| `--brute-force` | off | also run the slow brute-force scan (about 100x more queries) |
| `--n-train` | 5000 | training reviews (subsampled) |

## Honest limits

* The defaults (`tau = 0.1`) come from two Yelp development runs; behaviour at 1-2% poisoning with this setting has
  not been measured. An earlier sweep with `tau = 0.3` failed at 1-2%, partly because weak backdoors are weakly
  learned. Check ASR next to every detection result.
* Tokens present in more than `--max-df-frac` of the documents are never tested. One trigger poisoning 5% of the
  data sits exactly at the default ceiling; raise `--max-df-frac` for that case. Triggers rarer than `--min-df`
  documents are untestable too (spreading the poison over many triggers evades detection).
* Only vocabulary-level triggers (rare words). Syntactic or style triggers are out of scope.
* The victim is TF-IDF + logistic regression. Any model with `predict_proba(list_of_texts)` can replace it
  (see `src/ghostword/victims.py`).
* `--dataset synthetic` is a code check only; its numbers mean nothing.
