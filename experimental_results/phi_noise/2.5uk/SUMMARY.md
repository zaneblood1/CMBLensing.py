This page compares the lensing reconstruction noise of `map_joint` and of the Gibbs sampler `sample_joint` (with cosmological parameters held at the ground truth), compared with the quadratic-estimate noise N0 at a white noise level of 2.5 uK-arcmin.

| Setting | Value |
| --- | --- |
| Data | Temperature only (`I`) |
| Map size | 128 x 128 pixels at 2.5 arcmin per pixel |
| White noise level | 2.5 uK-arcmin, no 1/f noise, no beam |
| Joint MAP | 100 realizations |
| Gibbs sampler | 100 realizations, 3 chains of 6000 sweeps per map, burn-in 600 sweeps (5400 sweeps used per chain) |
| Curves | Medians over bands of the multipole L. The shaded bands are a delete-one-realization jackknife |
| Source files | [`map_joint_noise_2.5uk_11_24_2026/map_joint_phi_noise.npz`](https://huggingface.co/datasets/zaneblood1/cmb_lensing_public_data/tree/main/map_joint_phi_noise_data/map_joint_noise_2.5uk_11_24_2026) and [`sampler_output_2.5uk_11_25_2026/sampler_phi_noise.npz`](https://huggingface.co/datasets/zaneblood1/cmb_lensing_public_data/tree/main/sampler_phi_noise_data/sampler_output_2.5uk_11_25_2026) on Hugging Face (from the runs on 2026-11-24 / 25) |

**How the noise is measured**

Each reconstruction is compared with the true lensing potential &phi;<sub>true</sub> of its simulation, one Fourier mode at a time:

<span style="display: block; text-align: center;">N<sub>&phi;</sub> = C<sub>&phi;</sub> (1 / r<sup>2</sup> &minus; 1)</span>

Here C<sub>&phi;</sub> is the power spectrum of the true lensing potential, and r<sup>2</sup> is the fraction of the true potential that the reconstruction recovers: r<sup>2</sup> = 1 gives no noise, and r<sup>2</sup> near 0 gives a noise far above the signal. The angle brackets below are averages over the realizations, taken before the ratio is formed.

- **Joint MAP.** In this case r<sup>2</sup> is the squared correlation of the MAP estimate &phi;<sub>MAP</sub> with the true potential:

    <span style="display: block; text-align: center;">r<sup>2</sup> = &lang;Re(&phi;<sub>MAP</sub> &phi;<sub>true</sub><sup>&lowast;</sup>)&rang;<sup>2</sup> / ( &lang;|&phi;<sub>MAP</sub>|<sup>2</sup>&rang; &lang;|&phi;<sub>true</sub>|<sup>2</sup>&rang; )</span>

- **Gibbs sampler.** In this case r<sup>2</sup> is the response of the posterior mean &phi;<sub>mean</sub> (the average of the post-burn-in samples of a map's three chains) to the true potential:

    <span style="display: block; text-align: center;">r<sup>2</sup> = &lang;Re(&phi;<sub>mean</sub> &phi;<sub>true</sub><sup>&lowast;</sup>)&rang; / &lang;|&phi;<sub>true</sub>|<sup>2</sup>&rang;</span>

    The response is used here instead of the correlation because a chain is finite: its mean is the exact posterior mean plus a Monte Carlo error &epsilon; such that &phi;<sub>mean</sub> = &phi;<sub>exact</sub> + &epsilon;. The correlation divides out by &lang;|&phi;<sub>mean</sub>|<sup>2</sup>&rang; = &lang;|&phi;<sub>exact</sub>|<sup>2</sup>&rang; + &lang;|&epsilon;|<sup>2</sup>&rang; but the &lang;|&epsilon;|<sup>2</sup>&rang; term is never zero. It adds spurious power to the sampler mean, which lowers r<sup>2</sup> and inflates the noise. On the other hand, the response never uses |&phi;<sub>mean</sub>|<sup>2</sup>, and &epsilon; is not correlated with the true potential, so it averages out of &lang;Re(&phi;<sub>mean</sub> &phi;<sub>true</sub><sup>&lowast;</sup>)&rang;. For the exact posterior mean the two definitions of r<sup>2</sup> agree.

**Notes**

- The sampler run has three chains per map, so the last figure shows the Gelman-Rubin R-hat of the lensing potential's modes across a map's chains, after the burn-in, in bands of L. Its largest band mean is 1.058, and all 61 of the 61 bands have a mean R-hat above 1.01. A chain that has not converged shows up as extra noise.
- The raw samples of the sampler's chains (112 GB) are not on Hugging Face; the merged file and each chain's settings are.
