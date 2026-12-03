# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project aims to follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html). No version has been tagged yet: everything below is the development history of the upcoming `0.1.0`, newest first, with the date each change landed.

## [Unreleased]

### Added

- **2026-12-02** `chain_analysis`: `--density kde` (`density = KDE_DENSITY`) builds each map's posterior and the product distribution from a Gaussian kernel density estimate instead of a normal; the default (`gaussian`) is unchanged. `load_chains` takes `ground_truth`, whose keys and order set the parameters read, and `main` passes its own, so chains with other parameter names can be analysed. The per-chain IAT plot (`plot_iat_per_chain`) draws one dot per sub-chain instead of a horizontal bar: with hundreds of sub-chains the sub-pixel bars disappeared in bands when rasterized.
- **2026-11-25** "Unit Test Figures" page on the docs site (`docs/tests/`, site path `tests/`): the viewer of the tests' Python against Julia figures, moved from `tests/index.html`. The MkDocs hook `tests/build_test_figures_site.py` copies the committed PNGs of `tests/test_generated_figures/` into the site and writes the manifest the page reads, so it no longer needs VS Code Live Server.
- **2026-11-25** `submit_once` in `hpc_submit.sh`: `submit_throttled` behind a per-job marker file, so a driver that was interrupted (a logout without `nohup`, a login node reboot) can be rerun with the same arguments and submits only the jobs still missing. Every driver submits through it, with its markers in `<out_dir>/submitted/`; `sample_lcdm.sh` also carries the earlier chains' starting points over in `submission_settings.txt`.
- **2026-11-25** `run_driver` and `kill_driver` shell functions in `hpc_local.example.sh`: start a driver under `nohup` with its log in `submit_<out_dir_name>.log`, and stop running drivers by a text in their command line.
- **2026-11-24** `PROJECT_SUMMARY.md`, a human-readable description of the code base and the repository, and the `/update-docs` skill (`.claude/skills/update-docs/SKILL.md`) that brings the documentation in line with the code.
- **2026-11-19** Results visualizer on the docs site (`docs/results/`, built from `experimental_results/` by the MkDocs hook `experimental_results/build_results_site.py`). `experimental_results/` now follows the layout `<section>/<dataset>/`.
- **2026-11-12** All large data (chain directories, delensed field covariances, map_joint and sampler phi noise, runtime comparison results) is stored next to the 5D CAMB grid on the Hugging Face dataset `zaneblood1/cmb_lensing_data`.
- **2026-11-11** Polarization support (`pol = "I"`, `"P"`, `"IP"`) in the Fisher forecast, the empirical delensed covariance stencil and the fixed-theta sampler phi noise chains.
- **2026-11-11** `python -m cmb_lensing.chain_analysis <chain_dir>` command line interface; `chain_analysis.py` now lives in the package.
- **2026-11-11** `cmb_lensing/camb_spectra.py` (direct CAMB spectra, instrument matrices, quadratic-estimate noise) and `cmb_lensing/matrix_plots.py` (annotated heatmaps), shared by the forecast and the measurement modules.
- **2026-11-09** `hpc_submit.sh` with `submit_throttled`: every HPC driver caps its queued jobs and retries a rejected `sbatch`.
- **2026-11-09** Every HPC driver setting is a `--<name>=<value>` override, and each run writes its settings to `<out_dir>/submission_settings.txt`.
- **2026-11-09** Several chains per map in the sampler phi noise measurement, with per-mode Gelman-Rubin R-hat and `plot_sampler_convergence.py`.
- **2026-11-09** `cmb_lensing/mcmc_diagnostics.py` (Gelman-Rubin R-hat, autocorrelation, integrated autocorrelation time).
- **2026-10-28** The 5D CAMB grid is downloaded from Hugging Face on first use (`cmb_lensing/camb_splines.py`, `cmb-lensing-download-splines`).
- **2026-10-28** `CONTRIBUTING.md` and the mkdocstrings API reference (`docs/api/`).
- **2026-10-21** MkDocs Material documentation site, deployed by `.github/workflows/docs.yml`, and the `sample_joint` tutorial notebook.
- **2026-10-19** `tests/test_camb_grid.py`: the 5D grid spline checked against direct CAMB, including the theta_MC_100 to H0 inversion.
- **2026-10-16** `hpc_local.example.sh`: personal cluster settings live in a gitignored `hpc_local.sh`, so the tracked HPC scripts hold nothing personal and run from any checkout location.
- **2026-10-06** Sampler effective phi noise measurement from fixed-theta chains (`sampler_phi_noise.py`, `fixed_theta_chain.py`).
- **2026-09-24** Empirical delensed field covariance stencil (`delensed_covariance.py`), the source of the Fisher forecast's field blocks and their finite differences.
- **2026-09-16** Per-mode map_joint phi noise measurement (now `map_joint_phi_noise.py`).
- **2026-09-10** T-phi cross spectrum (`cls["TP"]`) in `load_sim`'s spectra.
- **2026-09-03** `experimental_results/` and the JOSS paper (`paper/`).
- **2026-08-27** Fisher forecast (`fisher_forecast.py`) and triangle plots comparing chains with the forecast.
- **2026-08-24** 5D CAMB grid spline (`camb_grid_interp.py`, `camb_grid_generation/`) as the sampler's Cl source.
- **2026-06-17** LCDM sampler (`sample_lcdm.py`): Gibbs sampling of the fields, the lensing potential and the LCDM parameters.
- **2026-05-20** Joint sampling of the fields and the lensing potential (HMC step on the mixed phi).
- **2026-05-05** juliacall-based tests against CMBLensing.jl ground truth, and HPC scripts timing `map_joint` against Julia (`runtime_comparison/`).
- **2026-05-01** Initial JAX port of CMBLensing.jl: `load_sim`, LenseFlow lensing with a hand-written adjoint, the Wiener filter and `map_joint`.

### Changed

- **2026-11-30** The public data moved to the Hugging Face dataset `zaneblood1/cmb_lensing_public_data` (`constants.CAMB_SPLINES_REPO`): the same 5D CAMB grid and the 2026-11-24 / 25 runs at 2.5, 5 and 10 uK (LCDM chains, `map_joint` and sampler phi noise, delensed covariances), each with its merged file, the per-job files it was merged from, the driver's audit trail and a `README.md` saying how the merged file was made. The raw samples of the sampler phi noise chains (336 GB) are not stored. `zaneblood1/cmb_lensing_data` is private from this date; the older runs and the `map_joint` comparison outputs it holds are no longer public.

- **2026-11-24** Every Julia comparison test now fails on a regression: each test file lists the Python against Julia differences measured that day, and a comparison fails once its difference exceeds twice the measured value (`tests/regression_thresholds.py`). `test_simulated_cls.py`, which only wrote plots, is seeded and compares the averaged spectra with Julia's; `test_map_joint.py` also compares the lensing potential. The plots in `tests/test_generated_figures/` are now a debugging aid, not part of the check.
- **2026-11-24** `measure_phi_noise/get_sampler_phi_noise/plot_sampler_convergence.py` is merged into `measure_phi_noise/phi_noise_analysis.py`: `python phi_noise_analysis.py` (no arguments) now also writes the R-hat convergence plot `sampler_rhat_<noise>uk.png` (`plot_sampler_convergence`) into `phi_noise_plots/noise_level_<noise>uk/`, for the merged multi-chain files listed in `convergence_files` in its `__main__` block.
- **2026-11-23** The merged `map_joint_phi_noise.npz` and `sampler_phi_noise.npz` store every realization's moments, and `phi_noise_analysis.py` rebuilds each N_phi from them (correlation estimator for `map_joint`, response estimator for the sampler).
- **2026-11-23** `chain_analysis.py`'s product distribution is the product of one normal distribution per map, with bootstrap Monte Carlo errors.
- **2026-11-11** The Fisher forecast always takes its field blocks from a measured delensed covariance (`--delensed_covariance` is required) and contracts per-mode covariance blocks, so one code path serves temperature, polarization and joint data.
- **2026-11-11** One parameter ordering, `constants.PARAM_ORDER`, in every matrix, figure and output file.
- **2026-11-11** `chain_analysis.py` is narrowed to MCMC diagnostics plus the comparison with one forecast (off by default, `--run_fisher`); it reads map seeds and sub-chain indices off the history file names.
- **2026-11-10** Fixed-theta chains derive their key from `chain_key(map_seed, chain_seed)`; chains written before this date are not reproducible under the current scheme.
- **2026-11-09** The sampler phi noise uses the response estimator, which a finite chain's Monte Carlo error does not bias.
- **2026-11-03** `get_map_joint_phi_noise/`, `get_sampler_phi_noise/` and `phi_noise_analysis.py` moved into `measure_phi_noise/`.
- **2026-10-28** Test file paths work on Windows.
- **2026-10-20** Simplified the sampler phi noise merge and the `get_lcdm_samples/` code path.
- **2026-10-19** Simplified the 5D grid interpolation around one function, `spline_coefficients`, evaluated with `scipy.interpolate.NdBSpline` (same file format, outputs unchanged to ~1e-13 relative). The map_joint phi noise is measured per Fourier mode.
- **2026-10-15** `load_sim` draws every random field from a subkey split off one root key in a fixed order, so two cosmologies at one seed share their white noise. A seed no longer reproduces realizations made before this date.
- **2026-10-15** The `get_*` folders, `runtime_comparison/` and `camb_splines/` moved to the repository root.
- **2026-10-14** `fisher_forecast.py` rewritten after the sibling forecast modules were deleted; chain outputs reorganized into per-task subdirectories.
- **2026-08-24** `sample_lcdm.py` is the sole sampler, and all spectra come from CAMB.

### Removed

- **2026-11-23** Every local data copy, debug script and generated figure folder from the working tree; the Hugging Face dataset is the only store of data, downloaded into `cmb_lensing_data/` when needed.
- **2026-11-23** `chain_analysis.py`'s KDE product distribution with its `--product_method` option, and the delete-one-map jackknife of the product errors. The chain `data/` folders under `experimental_results/lcdm_sampling/` (the chains are on Hugging Face).
- **2026-11-11** Rotated-coordinate theta sampling (`reparameterize_lcdm`), the 1D CAMB splines, and the forecast's analytic CAMB delensing, iterated quadratic-estimate filter, gradient response and `nphi_source` options. Commit `b50d4cc` is the last one containing them.
- **2026-10-28** `camb_splines/` from git (the grid is downloaded instead).
- **2026-10-19** The low-memory grid evaluator, the checks in `merge_camb_grid.py`, and the band averaging and validation options of the map_joint phi noise measurement.
- **2026-10-15** The mixed-logpdf Hessian forecast and the Louis information forecast.
- **2026-10-14** The sibling Fisher forecast modules, `lensing_covariance.py`, the delensing transfer function (`delensed_spectrum.py`), the score-variance phi noise bound (`sampler_noise_estimate.py`) and both `*_TEMPLATE` directories.
- **2026-08-24** The CAMB emulator, `sampling_ar.py` (the A_phi / r sampler), `sample_lcdm_legacy.py` and every experimental theta sampler (grid inverse-CDF, PCA, joint Metropolis-Hastings, GHMC / NUTS); only per-parameter random-walk Metropolis remains.

### Fixed

- **2026-11-24** `statistics.primal_power_spectra` no longer divides by zero for multipole bins that hold no modes (the source of the 60 `RuntimeWarning`s of a test run); the returned spectra are unchanged.
- **2026-10-29** Fourier weight discrepancy in the band calculations of `chain_analysis.py`.
- **2026-08-26** Lensing `num_steps` bug.
- **2026-06-29** Mixed phi gradient: the anti-Hermitian content on the two self-conjugate rfft columns is kept by carrying phi in Fourier space through the whole gradient path, bringing the agreement with CMBLensing.jl from 2e-2 to 2e-4.
- Random fields are drawn from real white noise, so the two self-conjugate rfft columns get full rather than half power.
