"""Plots of the measured lensing reconstruction noise N_phi.

    python phi_noise_analysis.py

For the box, noise levels and merged files set in __main__, writes into
phi_noise_plots/noise_level_<noise>uk/:
    phi_noise_spectra_<noise>uk.png, phi_noise_spectra_over_qe_<noise>uk.png
        the phi noise spectra of map_joint and of the sampler against the box QE
        (plot_phi_noise_vs_qe)
    sampler_rhat_<noise>uk.png
        the convergence check of the sampler phi noise chains (plot_sampler_convergence), at
        the noise levels that have a merged multi-chain file
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cmb_lensing.util import gen_ell_grid
from cmb_lensing.constants import GROUND_TRUTH, DEFAULT_ELL_CUTOFF
from cmb_lensing.fisher_forecast import fourier_weights
from cmb_lensing.camb_spectra import camb_cls_at_params, covar_from_cl, qe_noise_matrix
from cmb_lensing.delensed_covariance import band_edges
from cmb_lensing.map_joint_phi_noise import noise_with_jackknife

HERE = os.path.dirname(os.path.abspath(__file__))
PLOT_ROOT = os.path.join(HERE, "phi_noise_plots")

#(colour, marker) of each measured N_phi source's series
SOURCE_STYLE = {"map_joint": ("C2", "^"),
                "sample_joint": ("C9", "D")}
#the measured N_phi sources' names in the plots
SOURCE_NAMES = {"map_joint": "Joint MAP",
                "sample_joint": "Gibbs Sampler"}
#how each source's N_phi is formed from its per-realization moments (noise_with_jackknife):
#a MAP estimate needs the correlation with the truth, a posterior mean its response to it
SOURCE_ESTIMATOR = {"map_joint": "correlation",
                    "sample_joint": "response"}
#r^2 of each estimator, as written in the legend
ESTIMATOR_R_SQUARED = {
    "correlation": r"$r_L^2 = \langle\hat\phi\phi^*\rangle^2 / (\langle|\hat\phi|^2\rangle\langle|\phi|^2\rangle)$",
    "response": r"$r_L^2 = \langle\hat\phi\phi^*\rangle / \langle|\phi|^2\rangle$"}
#font sizes
SPECTRA_TITLE_FONTSIZE = 15
SPECTRA_LABEL_FONTSIZE = 15
SPECTRA_LEGEND_FONTSIZE = 11
#the convergence plot: R-hat below R_HAT_REFERENCE counts as converged (the usual modern threshold)
R_HAT_REFERENCE = 1.01
R_HAT_FIGURE_SIZE = (10, 6)
R_HAT_DPI = 150
R_HAT_TITLE_FONTSIZE = 13
R_HAT_LABEL_FONTSIZE = 14

def plot_dir(noise):
    """phi_noise_plots/noise_level_<noise>uk/ (created), next to this script."""
    path = os.path.join(PLOT_ROOT, f"noise_level_{noise}uk")
    os.makedirs(path, exist_ok = True)
    return path

def band_index(ell_grid, edges, use):
    """The |L| band of every rfft-grid mode, -1 for a mode outside the bands or not in `use`."""
    ells = np.asarray(ell_grid)
    index = np.digitize(ells, edges) - 1
    return np.where(use & (index >= 0) & (index < len(edges) - 1), index, -1)

def band_median(matrix, index, n_band):
    """Median over each band's finite modes (NaN for an empty band), each rfft entry counted
    w_k times (2 in the bulk, 1 on the self-conjugate columns), i.e. the median over the
    full-plane modes."""
    dof = np.asarray(fourier_weights(matrix.shape[0])).astype(int)
    values = np.full(n_band, np.nan)
    for b in range(n_band):
        inside = (index == b) & np.isfinite(matrix)
        if inside.any():
            values[b] = np.median(np.repeat(matrix[inside], dof[inside]))
    return values

def band_median_jackknife(nphi_leave_one_out, nphi_qe, use, index, n_band):
    """The delete-one-realization jackknife error of the band median of N_k / N_QE,k:

        sigma^2_b = (M - 1) / M * sum_j (median_b^(j) - mean_j median_b^(j))^2

    with median_b^(j) the band median of the N_phi that leaves realization j out. A band left
    with no modes in any leave-one-out N_phi comes back NaN. MEASURED on Gaussian simulations
    at nside 128 / 2.5', 100 realizations: this is 2.3-2.9x the true scatter of the band median
    (a median is not a smooth statistic), so it is a deliberate over-estimate."""
    num_realizations = len(nphi_leave_one_out)
    medians = []
    for nphi in nphi_leave_one_out:
        measured = use & np.isfinite(nphi) & (nphi > 0)
        with np.errstate(divide = "ignore", invalid = "ignore"):
            ratio = np.where(measured, nphi / nphi_qe, np.nan)
        medians.append(band_median(ratio, index, n_band))
    medians = np.array(medians)
    spread = medians - np.mean(medians, axis = 0)
    return np.sqrt((num_realizations - 1) / num_realizations * np.sum(spread**2, axis = 0))

def qe_noise_matrices(params, nside, theta_pix, noise_level, l_knee, beam_fwhm):
    """(C_phi, [(label, color, linestyle, N_phi^QE matrix)]) on the rfft grid from direct CAMB,
    for temperature data, all with the unlensed response and undivided by NPHI_FAC: the box
    QE with the lensed C_TT in its filter (the reference every ratio is taken against,
    first) and with the unlensed C_TT in its filter."""
    ell_grid, pix_width = gen_ell_grid(nside, theta_pix)
    cls = camb_cls_at_params(params)
    matrices = []
    for label, color, linestyle, qe_filter in (
            ("QE: lensed filter, unlensed response", "C3", "--", "lensed"),
            ("QE: unlensed filter, unlensed response", "C5", "-.", "unlensed")):
        matrices.append((label, color, linestyle, np.asarray(qe_noise_matrix(
            cls, nside, pix_width, ell_grid, noise_level, l_knee, beam_fwhm, DEFAULT_ELL_CUTOFF,
            qe_filter = qe_filter))))
    cphi = np.asarray(covar_from_cl(nside, pix_width, ell_grid, cls["phi"]))
    return cphi, matrices

def plot_phi_noise_vs_qe(nside, theta_pix, noise, phi_noise_files, out_dir):
    """Per-mode phi noise spectra against the box QE matrix at this noise level:
    phi_noise_spectra_<noise>uk.png and phi_noise_spectra_over_qe_<noise>uk.png in out_dir.

    Draws the N_phi = C_phi (1/r^2 - 1) of every merged map_joint_phi_noise.npz /
    sampler_phi_noise.npz in `phi_noise_files`, rebuilt from the file's per-realization
    moments with the source's estimator (SOURCE_ESTIMATOR: the correlation with the truth for
    map_joint, the response to the truth for the sampler), on the box at GROUND_TRUTH (white
    noise, no beam). phi_noise_spectra: band medians, with
    CAMB's C_L^phiphi and the QE matrices of qe_noise_matrices. phi_noise_spectra_over_qe: the
    band median of each series' per-mode ratio to the lensed-filter QE, the measured series
    shaded +/- 1 jack-knife (band_median_jackknife, from the leave-one-out N_phi).
    """
    ell_grid = np.asarray(gen_ell_grid(nside, theta_pix)[0])
    use = ell_grid > 0
    edges = band_edges(ell_grid)
    n_band = len(edges) - 1
    index = band_index(ell_grid, edges, use)
    centres = 0.5 * (edges[1:] + edges[:-1])
    cphi, qe_matrices = qe_noise_matrices(GROUND_TRUTH, nside, theta_pix, noise, 0.0, 0.0)
    nphi_qe = qe_matrices[0][3]
    series = []
    for nphi_source, path in phi_noise_files.items():
        merged = np.load(path)
        colour, marker = SOURCE_STYLE[nphi_source]
        short_name = f"{SOURCE_NAMES[nphi_source]} Effective $N_L^{{\\phi\\phi}}$"
        estimator = SOURCE_ESTIMATOR[nphi_source]
        nphi, _, nphi_leave_one_out, _, _, _ = noise_with_jackknife(
            merged["auto_per_realization"], merged["cross_per_realization"],
            merged["true_auto_per_realization"], merged["cphi"], estimator = estimator)
        name = (f"{short_name} = $C_L^{{\\phi\\phi}}(1/r_L^2 - 1)$, "
                f"{ESTIMATOR_R_SQUARED[estimator]} ({int(merged['n_realizations'])} realizations)")
        series.append((name, short_name, colour, marker, nphi, nphi_leave_one_out))

    top_figure, top = plt.subplots(figsize = (10, 6.5))
    bottom_figure, bottom = plt.subplots(figsize = (10, 5))
    order = np.argsort(ell_grid[use])
    top.loglog(ell_grid[use][order], cphi[use][order], color = "0.35", linewidth = 1.5,
               label = r"CAMB $C_L^{\phi\phi}$")
    bottom.axhline(1.0, color = "C3", linestyle = "--", linewidth = 1,
                   label = "QE: lensed filter, unlensed response")
    for position, (name, color, linestyle, matrix) in enumerate(qe_matrices):
        measured = use & np.isfinite(matrix) & (matrix > 0)
        band = band_median(np.where(measured, matrix, np.nan), index, n_band)
        good = np.isfinite(band)
        top.loglog(centres[good], band[good], color = color, linestyle = linestyle,
                   linewidth = 1.3 if position else 1.5, label = name)
        if position:
            with np.errstate(divide = "ignore", invalid = "ignore"):
                ratio = np.where(measured, matrix / nphi_qe, np.nan)
            median = band_median(ratio, index, n_band)
            good = np.isfinite(median)
            bottom.plot(centres[good], median[good], color = color, linestyle = linestyle,
                        linewidth = 1.3, label = name)

    for name, short_name, color, marker, matrix, leave_one_out in series:
        measured = use & np.isfinite(matrix) & (matrix > 0)
        with np.errstate(divide = "ignore", invalid = "ignore"):
            ratio = np.where(measured, matrix / nphi_qe, np.nan)
        band = band_median(np.where(measured, matrix, np.nan), index, n_band)
        good = np.isfinite(band)
        top.loglog(centres[good], band[good], color = color, marker = marker, markersize = 3,
                   linewidth = 1, label = name)
        median = band_median(ratio, index, n_band)
        median_error = band_median_jackknife(leave_one_out, nphi_qe, use, index, n_band)
        good = np.isfinite(median) & np.isfinite(median_error)
        bottom.fill_between(centres[good], median[good] - median_error[good],
                            median[good] + median_error[good], color = color, alpha = 0.25,
                            linewidth = 0)
        bottom.plot(centres[good], median[good], color = color, marker = marker, markersize = 3,
                    linewidth = 1.2, label = f"{short_name} $\\pm$ 1 jack-knife")

    title = (f"Phi Noise Spectra Comparison | nside = {nside}, "
             f"$\\theta_{{\\rm pix}}$ = {theta_pix:g}', "
             f"noise level = {noise:g} $\\mu$K-arcmin")

    top.set_xlabel(r"$L$", fontsize = SPECTRA_LABEL_FONTSIZE)
    top.set_ylabel(r"$N_L^{\phi\phi}$ Estimates (Band Median)", fontsize = SPECTRA_LABEL_FONTSIZE)
    top.legend(fontsize = SPECTRA_LEGEND_FONTSIZE)
    top.set_title(title, fontsize = SPECTRA_TITLE_FONTSIZE)
    top_figure.tight_layout()
    path = os.path.join(out_dir, f"phi_noise_spectra_{noise}uk.png")
    top_figure.savefig(path, dpi = 150)
    plt.close(top_figure)
    print(f"wrote {path}")

    bottom.set_xscale("log")
    bottom.set_ylim(0.0, 2.0)
    bottom.set_xlabel(r"$L$", fontsize = SPECTRA_LABEL_FONTSIZE)
    bottom.set_ylabel("Band median of ratio relative to QE\n (lensed filter, unlensed response)",
                      fontsize = 12)
    bottom.legend(fontsize = SPECTRA_LEGEND_FONTSIZE, loc = "upper left")
    bottom.set_title(title, fontsize = SPECTRA_TITLE_FONTSIZE)
    bottom_figure.tight_layout()
    path = os.path.join(out_dir, f"phi_noise_spectra_over_qe_{noise}uk.png")
    bottom_figure.savefig(path, dpi = 150)
    plt.close(bottom_figure)
    print(f"wrote {path}")

def band_mean_rhat(rhat_real, rhat_imaginary, ell_grid, edges):
    """(n_maps, n_bands): each map's R-hat averaged over the real and imaginary parts of the
    band's modes (NaN entries, e.g. the origin, left out)."""
    index = np.digitize(ell_grid, edges) - 1
    n_bands = len(edges) - 1
    values = np.full((len(rhat_real), n_bands), np.nan)
    for band in range(n_bands):
        inside = index == band
        if inside.any():
            both_parts = np.concatenate([rhat_real[:, inside], rhat_imaginary[:, inside]], axis = 1)
            with np.errstate(invalid = "ignore"):
                values[:, band] = np.nanmean(both_parts, axis = 1)
    return values

def plot_sampler_convergence(merged_path, out_dir):
    """Convergence check of the sampler phi noise chains: sampler_rhat_<noise>uk.png in out_dir,
    from the merged sampler_phi_noise.npz (merge_sampler_phi_noise.py) at `merged_path`.

    Per |L| band, the Gelman-Rubin R-hat across each data map's chains: for every map the R-hat
    of the real and imaginary parts of the band's Fourier modes are averaged, and the plot
    shows the mean of that over maps with +/- 1 standard deviation over maps as error bars.
    Every band near 1 means the chains started at phi = 0 and at prior draws agree after the
    burn-in; a band well above 1 means the burn-in (or the chain length) was too short there.
    """
    merged = np.load(merged_path)
    nside = int(merged["nside"])
    theta_pix = float(merged["theta_pix"])
    noise = float(merged["noise_level"])
    ell_grid = np.asarray(gen_ell_grid(nside, theta_pix)[0])
    edges = band_edges(ell_grid)
    centres = 0.5 * (edges[1:] + edges[:-1])

    per_map = band_mean_rhat(np.asarray(merged["rhat_real"]), np.asarray(merged["rhat_imaginary"]),
                             ell_grid, edges)
    with np.errstate(invalid = "ignore"):
        mean = np.nanmean(per_map, axis = 0)
        spread = np.nanstd(per_map, axis = 0)
    good = np.isfinite(mean)

    figure, axis = plt.subplots(figsize = R_HAT_FIGURE_SIZE)
    axis.errorbar(centres[good], mean[good], yerr = spread[good], fmt = "o", markersize = 4,
                  capsize = 3, color = "C0", label = r"mean over maps $\pm$ 1 std over maps")
    axis.axhline(R_HAT_REFERENCE, color = "C3", linestyle = "--", linewidth = 1,
                 label = f"$\\hat R$ = {R_HAT_REFERENCE:g}")
    axis.axhline(1.0, color = "0.5", linewidth = 0.8)
    axis.set_xscale("log")
    axis.set_xlabel(r"$L$ (band centre)", fontsize = R_HAT_LABEL_FONTSIZE)
    axis.set_ylabel(r"Band-averaged Gelman-Rubin $\hat R$ across chains", fontsize = R_HAT_LABEL_FONTSIZE)
    #one number when every map has the same number of chains, else the range
    fewest_chains, most_chains = int(np.min(merged["n_chains"])), int(np.max(merged["n_chains"]))
    chains_per_map = f"{fewest_chains}" if fewest_chains == most_chains else f"{fewest_chains}-{most_chains}"
    axis.set_title(f"Sampler phi chains | {int(merged['n_realizations'])} maps, "
                   f"{chains_per_map} chains "
                   f"per map, burn-in {int(merged['burn_in'])} | nside {nside}, "
                   f"{theta_pix:g}', {noise:g} $\\mu$K-arcmin", fontsize = R_HAT_TITLE_FONTSIZE)
    axis.legend()
    figure.tight_layout()
    out_path = os.path.join(out_dir, f"sampler_rhat_{noise:g}uk.png")
    figure.savefig(out_path, dpi = R_HAT_DPI)
    plt.close(figure)
    print(f"wrote {out_path}")

    worst = np.nanargmax(np.where(good, mean, -np.inf))
    print(f"worst band: L = {centres[worst]:.0f}, mean R-hat {mean[worst]:.4f} "
          f"(std {spread[worst]:.4f}); {int(np.sum(mean[good] > R_HAT_REFERENCE))} of "
          f"{int(np.sum(good))} bands have mean R-hat above {R_HAT_REFERENCE:g}")

if __name__ == "__main__":

    #the box and noise level the merged phi noise files were measured at
    nside = 128
    theta_pix = 2.5
    noise_levels = [2.5, 5, 10]

    #merged phi noise files at THIS box and noise level, as downloaded from the Hugging Face
    #dataset into <repository>/cmb_lensing_data (docs/getting-started/data.md). Each must hold the
    #per-realization moments. Edit to wherever the merged files are; drop an entry to skip it
    data_dir = os.path.join(HERE, "..", "cmb_lensing_data")
    #merged sampler phi noise files of runs with several chains per map (they hold R-hat), by
    #noise level: the convergence plot is drawn for these
    for noise in noise_levels:

        phi_noise_files = {
            "map_joint": os.path.join(data_dir, "map_joint_phi_noise_data",
                                                     f"map_joint_noise_{noise:g}uk_11_24_2026",
                                                     "map_joint_phi_noise.npz"),
            "sample_joint": os.path.join(data_dir, "sampler_phi_noise_data",
                                         f"sampler_output_{noise:g}uk_11_25_2026",
                                         "sampler_phi_noise.npz"),
        }
        plot_phi_noise_vs_qe(nside, theta_pix, noise, phi_noise_files, plot_dir(noise))
        convergence_file = phi_noise_files["sample_joint"]
        plot_sampler_convergence(convergence_file, plot_dir(noise))
