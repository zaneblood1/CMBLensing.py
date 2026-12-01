This page shows the analyzed results of 50 different LCDM chains of `sample_joint` run on simulated lensed temperature maps. This specific data set holds the runs of 2026-11-24 at 2.5 uK-arcmin. The raw data is available on Hugging Face at [`sampler_output_2.5uk_11_24_2026`](https://huggingface.co/datasets/zaneblood1/cmb_lensing_public_data/tree/main/joint_inference_data/sampler_output_2.5uk_11_24_2026).

| Setting | Value |
| --- | --- |
| Data | Temperature only (`I`) |
| Map size | 128 x 128 pixels at 2.5 arcmin per pixel |
| White noise level | 2.5 uK-arcmin, no 1/f noise, no beam, no mask |
| Sampled parameters | `theta_MC_100`, `logA`, `omch2` |
| Maps | 10 |
| Chains per map | 5 |
| Sweeps per chain | 6000 |
| Burn-in removed | 1000 sweeps per chain |
| Product distribution | Formed by taking the renormalized product of a Gaussian distribution fit to each map's samples |
| Product errors | Bootstrap over each map's thinned samples (Monte Carlo error of the chains) |
| Fisher forecast | The temperature info is set equal to the LenseFlow delensed covariance stored at [`delensed_covariance_2.5uk_QE_unlensed_filter_unlensed_response_11_24_2026`](https://huggingface.co/datasets/zaneblood1/cmb_lensing_public_data/tree/main/delensed_field_covariance_data/delensed_covariance_2.5uk_QE_unlensed_filter_unlensed_response_11_24_2026) . The phi noise is set equal to the QE N0 with unlensed filter and unlensed response. |

| Parameter | Ground truth | Mean R-hat over maps | Std of R-hat over maps | Acceptance rate |
| ------- | --- | --- | --- | --- |
| `theta_MC_100` | 1.031732 | 1.0434 | 0.0283 | 0.40 |
| `logA` | 3.218387 | 1.0116 | 0.0091 | 0.53 |
| `omch2` | 0.109381 | 1.0418 | 0.0219 | 0.57 |

Held at the ground truth: `ns` = 0.959814, `ombh2` = 0.022386.

**Sampler settings** (the run's `submission_settings.txt` on Hugging Face lists all of them)

- The unlensed field and the lensing potential are both sampled; the lensing potential by HMC with `hmc_step_size` = 0.0175 and `hmc_num_steps` = 10
- One Metropolis step per sweep for each of `omch2`, `theta_MC_100`, `logA`, with proposal widths 1.5e-3, 2e-3 and 2e-2
- Every chain starts at a random point inside the parameter bounds; the parameters are held fixed for the first 100 sweeps (`num_burn_in_fix_theta`)
- Map seeds 234567 x 1 to 234567 x 10 (`map_prefix` = 234567)
- CMBLensing.py at commit `e684d6b`
