# Data Availability

The repository's large data is too big for GitHub. It is stored on the Hugging Face dataset [zaneblood1/cmb_lensing_public_data](https://huggingface.co/datasets/zaneblood1/cmb_lensing_public_data) (~8.6 GB). The dataset card there describes every file format, and a `README.md` in each folder says how its runs were made and how each merged file was produced (the merge command, its arguments such as the burn-in, the commit).

| Dataset path | Size | Contents | Written by |
|---|---|---|---|
| `camb_grid_spline.npz` | 7.9 GB | the 5D CAMB grid ([Installation](installation.md#downloading-the-camb-grid)) | `camb_grid_generation/` |
| `joint_inference_data/` | 70 MB | LCDM chains, one folder per run | `get_lcdm_samples/` ([LCDM Sampling on the HPC](../pipelines/lcdm-chains.md)) |
| `delensed_field_covariance_data/` | 138 MB | empirical delensed covariances | `get_delensed_field_covariance/` ([Computing Delensed Covariance Matrices](../pipelines/delensed-covariance.md)) |
| `map_joint_phi_noise_data/` | 156 MB | `map_joint`'s per-mode N_phi | `measure_phi_noise/get_map_joint_phi_noise/` ([Measuring Noise in the MAP Estimates](../pipelines/map-joint-phi-noise.md)) |
| `sampler_phi_noise_data/` | 300 MB | the sampler's per-mode N_phi | `measure_phi_noise/get_sampler_phi_noise/` ([Measuring Noise in the Sampler](../pipelines/sampler-phi-noise.md)) |

The runs are those of 2026-11-24 / 25, at 2.5, 5 and 10 uK-arcmin: each run folder holds the merged file, the per-job files it was merged from and the driver's `submission_settings.txt`. The one thing left out is the raw samples of the sampler phi noise chains (112 GB per run), which that merge reads. The `map_joint` run time comparison outputs and the runs made before November 2026 are not public.

## Downloading

Only the CAMB grid is downloaded automatically ([Installation](installation.md#downloading-the-camb-grid)). Fetch anything else with the `hf` command that `huggingface_hub` installs, one folder at a time:

```bash
hf download zaneblood1/cmb_lensing_public_data --repo-type dataset \
    --include "joint_inference_data/*" --local-dir cmb_lensing_data
```

Drop the `--include` to download everything. `cmb_lensing_data/` at the repository root is gitignored, and it is where `measure_phi_noise/phi_noise_analysis.py` looks for its input files. The [Analyzing Chain Data](../chain_analysis_tutorial.ipynb) tutorial downloads the files it needs into that folder by itself.

## Browsing the results

Results from various trials of the code can be found  [here](../results/index.html).