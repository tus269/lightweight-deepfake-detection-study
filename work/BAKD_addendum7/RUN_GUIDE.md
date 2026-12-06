# Addendum 7 — how to run

Pre-specification: `input/ideas/lightweight-negative-analysis-addendum-7.md` (committed c08aaea before any run).
Exploratory: the paper's H1–H5 verdicts are final and are not touched.

## What it does
Trains four new seeds (101, 202, 303, 404) of the registered E0, KD, BAKD and SBI recipes (16 runs), scores them on
the development sets (best and final checkpoints) and the held-out cohorts DFD, WildDeepfake and DF40, and writes the
eight-seed statistics. About 8 T4 hours of training plus 1–1.5 hours of scoring. No new weights or downloads.

## Access the runner needs
- **Editor** access to the `newResearch` Drive folder (the notebook writes to `newResearch/work/BAKD_addendum7`).
  Add it to *My Drive* as a shortcut named `newResearch` (Drive: right-click → Organize → Add shortcut → My Drive).
- **Viewer** access to the data folder that `newResearch/rgb` points to (it is a shared folder of its own; sharing
  `newResearch` alone may not open it). Check that `newResearch/rgb/FaceForensics++.zip` opens in the runner's Drive.
- A Colab account with a T4 GPU (Colab Pro recommended: the run is longer than a free session usually lasts).

## Steps
1. Open `MobileNetV4_addendum7.ipynb` in Colab (File → Upload notebook), Runtime → Change runtime type → **T4 GPU**.
2. **Run all.** Approve the Drive access prompt with the account that has the shortcut.
3. Cell 7b (pre-flight) must print `PRE-FLIGHT OK` within a few minutes. If it prints `PRE-FLIGHT FAILED`, stop and
   send the full message back; nothing has been trained or written yet apart from the working folder.
4. Training prints per-epoch lines; each run takes 20–35 minutes. If the session disconnects or times out,
   reconnect and **Run all** again: finished runs, scored sets and archives are skipped, and a run in progress resumes
   from its last epoch.
5. The last cell prints `ADDENDUM 7 COMPLETE -> …/results_addendum7`.

## What to send back
- `newResearch/work/BAKD_addendum7/results_addendum7/` (`addendum7_results.json`, `addendum7_tables.md`,
  `provenance.json`) — these stay on the shared Drive, so nothing needs to be sent if the folder is shared.
- The executed notebook (File → Download → .ipynb), for the record.

## Do not
- Edit any cell, change `MODE`, or rerun with other seeds.
- Write to, move or delete anything under `work/BAKD_eval`, `work/BAKD_addendum` or `work/BAKD_reanalysis`
  (the notebook only reads them).
- Run the dry-run notebook into the same folder (it writes to `work/BAKD_addendum7_dryrun`; it is optional).

The `HF_TOKEN` warning printed by Hugging Face libraries can be ignored: this addendum downloads nothing.
