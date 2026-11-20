# Where things live

The repository root holds only the code that has to be imported from the root:
nine files. Everything else was moved here on 2026-11-20, nothing was deleted.

## Root (9 files, all required)

| file | why it cannot move |
|---|---|
| `train.py` | training entry point |
| `eval_tau.py` | the only evaluation entry point; all quoted numbers come from it |
| `demo_fusion.py` | `load_model()`, imported by `eval_tau.py` |
| `utils.py` | `from utils import Averager, ...`, imported by `train.py` |
| `warp_utils.py` | `from warp_utils import flow_warp`, imported by four modules in `models/` |
| `metrics.py` | MI / VIF / Qabf and friends; the archived diagnostics still import it |
| `temporal_stability.py` | `from temporal_stability import ...`, imported by `train.py` |
| `README.md`, `requirements.txt`, `.gitignore` | — |

## Directories

| path | contents |
|---|---|
| `models/` | the network. `gaussian_fusion.py` is the real one; the root-level copy was a stale fork and now sits in `archive/legacy/` |
| `configs/train/` | training configs. `train-m3svd-tri-v2.yaml` is the active baseline+focus line |
| `datasets/` | data loaders |
| `data/`, `save/`, `jobs/`, `results_viz/` | data, checkpoints, job logs, rendered figures (git-ignored) |
| `docs/` | the documents worth keeping: design notes, baselines comparison, scene ids, setup |
| `scripts/` | launchers still in use (`run_calib.sh`) |
| `experiments/baselines/` | comparison against published methods: wrappers, the two eval protocols, paired tests, plotting |
| `experiments/diag/` | probes, checks and one-off measurements. Historical, kept for reproducibility |
| `archive/legacy/` | stale copies, unrelated early work, editor backups |
| `archive/launchers/` | historical training and watching scripts |
| `scratch/` | one-shot patch scripts (git-ignored) |

## Running an archived script

The archived scripts `import metrics`, `from warp_utils import flow_warp` and
`from eval_tau import ...`, all of which live in the root. Run them with the
root on the path:

```bash
PYTHONPATH=. python experiments/diag/diag_flow_headroom.py --clips 30
PYTHONPATH=. python experiments/baselines/eval_baselines.py --methods dcevo
```

Without `PYTHONPATH=.` the imports fail, because Python puts the script's own
directory first and that is now a subdirectory.

## Documents

| file | subject |
|---|---|
| `docs/DESIGN_TRI_MODULE.md` | why the three task modules exist and what each one is supposed to fix |
| `docs/BASELINES_M3SVD.md` | CDDFuse / EMMA / DCEvo comparison, including the calibration correction |
| `docs/BASELINE.md` | the baseline line itself |
| `docs/SCENES.md` | the three fixed demonstration scenes and their clip ids |
| `docs/ATHENA_SETUP.md` | machine setup |
