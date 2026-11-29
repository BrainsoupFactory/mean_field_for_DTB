# -*- coding: utf-8 -*-
'''
Inverse participation ratio (IPR) of the eigenmodes.

Loads the cached eigen decomposition and computes, for every eigenmode m of a given gamma index,

    IPR_m = sum_r |U[r, m]|^4 / (sum_r |U[r, m]|^2)^2   (m-th eigenvector column)

which ranges from 1/N (fully delocalized over the N regions) to 1 (localized
at a single region). The cached eigenvectors are unit-norm, so the
denominator is 1.
'''

import os
import sys
import numpy as np
from matplotlib import pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) # repo root
sys.path.insert(0, REPO_ROOT)
from .jacobian_toolbox import JacobianXSpecies


def inverse_participation_ratio(U):
    # IPR per eigenmode (column of U): sum_i |U_im|^4 / (sum_i |U_im|^2)^2
    U = np.asarray(U)
    num = np.sum(np.abs(U) ** 4, axis=0)
    den = np.sum(np.abs(U) ** 2, axis=0) ** 2
    return num / den


def compute_and_save_ipr(species='human', gamma_indx=11):
    # load the eigen decomposition (cached .npz; recomputed only if missing)
    ja = JacobianXSpecies()
    ja.get_eigen_decomp(species=species)

    eigvals = ja.eigvals[gamma_indx, :]      # (n_modes,), complex; sorted as in sort_eigs
    U = ja.eigvecs[gamma_indx, :, :]         # (n_regions, n_modes), columns = eigenvectors

    ipr = inverse_participation_ratio(U)

    # timescale of each mode (ms); sort_eigs puts complex modes first, then real
    with np.errstate(divide='ignore'):
        tau = -1.0 / np.real(eigvals)
    is_complex = np.imag(eigvals) != 0

    out_dir = './runs2026oct/'
    os.makedirs(out_dir, exist_ok=True)
    stem = 'ipr_{}_{}'.format(species, gamma_indx)

    # save the per-mode table
    with open(out_dir + stem + '.csv', 'w') as f:
        f.write('mode,Re_lambda,Im_lambda,tau_ms,IPR\n')
        for m in range(len(eigvals)):
            f.write('{},{:.6g},{:.6g},{:.6g},{:.6g}\n'.format(
                m, np.real(eigvals[m]), np.imag(eigvals[m]), tau[m], ipr[m]))
    print('Saved {}{}.csv'.format(out_dir, stem))

    # summary
    print('{} modes: {} complex (oscillatory), {} real'.format(
        len(eigvals), int(np.sum(is_complex)), int(np.sum(~is_complex))))
    print('IPR complex modes: mean {:.4f}, min {:.4f}, max {:.4f}'.format(
        ipr[is_complex].mean(), ipr[is_complex].min(), ipr[is_complex].max()))
    print('IPR real modes:    mean {:.4f}, min {:.4f}, max {:.4f}'.format(
        ipr[~is_complex].mean(), ipr[~is_complex].min(), ipr[~is_complex].max()))
    print('1/N delocalized baseline = {:.4f}'.format(1.0 / U.shape[0]))

    # IPR vs timescale; plot one member per conjugate pair (Im > 0, as in
    # jacobian_xspecies_comparison.py): pair members share tau and |v|, so
    # both members would land on exactly the same point
    keep = (np.imag(eigvals) == 0) | (np.imag(eigvals) > 0)
    tau_pos = np.where((tau > 0) & np.isfinite(tau), tau, np.nan)
    tau_plot = tau_pos[keep]
    ipr_plot = ipr[keep]
    is_complex_plot = is_complex[keep]
    plt.figure(figsize=(4, 3))
    plt.semilogx(tau_plot[is_complex_plot], ipr_plot[is_complex_plot], '.', ms=4, alpha=0.6,
                 label='complex (oscillatory)')
    plt.semilogx(tau_plot[~is_complex_plot], ipr_plot[~is_complex_plot], '.', ms=4, alpha=0.6,
                 label='real')
    plt.axhline(1.0 / U.shape[0], color='#c3c2b7', ls='--', lw=1, zorder=0)
    plt.xlabel('Timescale tau (ms)')
    plt.ylabel('Inverse participation ratio')
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(out_dir + stem + '.pdf')
    plt.close()
    print('Saved {}{}.pdf'.format(out_dir, stem))

    return eigvals, ipr


def get_li2022_e_ipr():
    # E-population IPR and timescales of the Li2022 macaque connectivity
    # matrix, reusing model_comparison/Li2022/reproduce_fig2_ipr.py:
    # eigenvectors of W sorted by timescale, IPR over the E rows (rows
    # 0..n-1 of the E/I-block-rearranged matrix)
    li_dir = os.path.join(REPO_ROOT, 'model_comparison', 'Li2022')
    if li_dir not in sys.path:
        sys.path.insert(0, li_dir)
    import pre_functions_clean as pf_li
    from reproduce_fig2_ipr import eigenmodes_of_W

    p = pf_li.load_data(os.path.join(li_dir, 'subgraph_data_macaque.pkl'))
    p, W = pf_li.genetate_net_connectivity(p)
    eigvecs, eigvals, tau_labels = eigenmodes_of_W(p, W)

    n = p['n_area']
    ipr = inverse_participation_ratio(eigvecs[:n, :])   # E components only
    tau = np.array([float(s) for s in tau_labels])
    return ipr, tau, eigvals, n


def get_li2025_e_ipr():
    # E-population IPR and timescales of the Li2025 marmoset model, following
    # the notebook pipeline (Marmoset_Model_Timescale_Result.ipynb ->
    # tc.time_constant_module_shuffle_fln -> generate_W_EI_shuffle_fln in
    # model_comparison/Li2025/time_constant_shuffle_FLN.py): the E/I-block-
    # rearranged Jacobian W_EI is eigendecomposed, eigenvectors sorted by
    # timescale tau = -1/Re(lambda) (slowest first), and the IPR is computed
    # over the E rows (rows 0..n-1).
    #
    # Fitted model as used in the Li2025 notebooks (e.g.
    # Marmoset_Model_Timescale_Result.ipynb): FIT_HIER=1 (hier_vals from
    # hier_vals_fit.npy) + diverse_hi=41. The first n IPR values are the
    # slow cluster and equal the notebook's ipr_eigenvecs fed to
    # TCP.plot_IPR_theta (in reversed, fast->slow order).
    li_dir = os.path.join(REPO_ROOT, 'model_comparison', 'Li2025')

    # Li2022 and Li2025 both ship a module named pre_functions_clean.py; the
    # Li2022 one may already sit in sys.modules (imported by get_li2022_e_ipr
    # above), so load the Li2025 copy under a unique module name.
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        'pre_functions_clean_li2025', os.path.join(li_dir, 'pre_functions_clean.py'))
    pf_li25 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pf_li25)

    p = pf_li25.load_data(os.path.join(li_dir, 'subgraph_data_marmoset.pkl'))

    # FIT_HIER=1 reloads hier_vals from a cwd-relative np.load; preload the
    # fitted values here (identical result, independent of the working
    # directory), and pass FIT_HIER=0
    hier_fit = np.load(os.path.join(li_dir, 'hier_vals_fit.npy'))
    p['hier_vals'] = hier_fit
    p['hier_vals_inh'] = hier_fit
    # its returned W is not used -- W_EI is built below exactly as
    # generate_W_EI_shuffle_fln does (the notebooks' IPR pipeline)
    p, _ = pf_li25.genetate_net_connectivity(
        p, MACAQUE_CASE=0, CONSENSUS_CASE=0, FIT_HIER=0, diverse_hi=41)

    n = p['n_area']
    # W_EI as built by the Li2025 time_constant_shuffle_FLN.py function
    # generate_W_EI_shuffle_fln, which the notebooks' IPR/theta pipeline
    # (time_constant_module_shuffle_fln -> TCP.plot_IPR_theta) uses. Note it
    # differs from the W returned by genetate_net_connectivity: the
    # long-range input to the I rows is scaled by inh_scale (eta_inh) here,
    # not exc_scale (eta).
    p['exc_scale'] = (1 + p['eta'] * p['hier_vals'])
    p['inh_scale'] = (1 + p['eta_inh'] * p['hier_vals_inh'])
    p['local_exc_scale'] = (1 + p['eta_local'] * p['hier_vals'])
    p['local_inh_scale'] = (1 + p['eta_inh_local'] * p['hier_vals'])

    local_EE = p['beta_exc'] * p['wEE'] * p['local_exc_scale']
    local_EI = -p['beta_exc'] * p['wEI'] * np.ones_like(local_EE)
    local_IE = p['beta_inh'] * p['wIE'] * p['local_inh_scale']
    local_II = -p['beta_inh'] * p['wII'] * np.ones_like(local_EE)

    fln_scaled = (p['exc_scale'] * p['fln_mat'].T).T
    fln_scaled_inh = (p['inh_scale'] * p['fln_mat'].T).T

    W_EI = np.zeros((2 * n, 2 * n))
    for i in range(n):
        W_EI[i, i] = (local_EE[i] - 1) / p['tau_exc']          # EE diagonal
        W_EI[i, n + i] = local_EI[i] / p['tau_exc']            # EI diagonal
        W_EI[n + i, n + i] = (local_II[i] - 1) / p['tau_inh']  # II diagonal
        W_EI[n + i, i] = local_IE[i] / p['tau_inh']            # IE diagonal
        W_EI[i, :n] += p['beta_exc'] * p['muEE'] * fln_scaled[i, :] / p['tau_exc']
        W_EI[n + i, :n] += p['beta_inh'] * p['muIE'] * fln_scaled_inh[i, :] / p['tau_inh']

    eigvals, eigvecs = np.linalg.eig(W_EI)
    tau = -1.0 / np.real(eigvals)
    # sort by timescale, slowest first 
    ind = np.argsort(-np.round(tau, 2))
    eigvals = eigvals[ind]
    eigvecs = eigvecs[:, ind]
    tau_labels = ['{:.2f}'.format(t) for t in np.round(tau, 2)[ind]]

    ipr = inverse_participation_ratio(eigvecs[:n, :])   # E components only
    tau = np.array([float(s) for s in tau_labels])

    return ipr, tau, eigvals, n


def plot_ipr_vs_tau_overlay_li2022(species='human', gamma_indx=11,
                                   li_slow_only=False, model_complex_only=False):
    # E-population IPR vs timescale, this model overlaid with Li2022 and
    # Li2025:
    #   this model: first quarter of each eigenvector (= mean rate of the E
    #               population, 378 of 1512 components)
    #   Li2022:     E rows of the W eigenvectors (29 of 58, macaque)
    #   Li2025:     E rows of the W eigenvectors (55 of 110, marmoset)
    # one member per conjugate pair (Im > 0) is plotted: pair members share
    # the same tau and the same |v|, hence the same IPR.
    # Optional mode filters:
    #   li_slow_only=True       keep only the slow cluster of Li2022 and
    #                           Li2025 (the n slowest modes of each)
    #   model_complex_only=True keep only the oscillatory (complex) modes
    ja = JacobianXSpecies()
    ja.get_eigen_decomp(species=species)

    eigvals = ja.eigvals[gamma_indx, :]
    U = ja.eigvecs[gamma_indx, :, :]
    nE = U.shape[0] // 4  # first quarter of the state vector: E mean rate
    ipr_model = inverse_participation_ratio(U[:nE, :])
    with np.errstate(divide='ignore'):
        tau_model = -1.0 / np.real(eigvals)
    is_complex = np.imag(eigvals) != 0

    ipr_li, tau_li, eigvals_li, nE_li = get_li2022_e_ipr()
    ipr_li25, tau_li25, eigvals_li25, nE_li25 = get_li2025_e_ipr()

    if li_slow_only:
        # slow cluster = the n slowest modes of each model (first n columns
        # of the tau-sorted matrix)
        ipr_li, tau_li, eigvals_li = ipr_li[:nE_li], tau_li[:nE_li], eigvals_li[:nE_li]
        ipr_li25, tau_li25, eigvals_li25 = ipr_li25[:nE_li25], tau_li25[:nE_li25], eigvals_li25[:nE_li25]

    if model_complex_only:
        keep_m = np.imag(eigvals) > 0        # oscillatory modes, one per pair
    else:
        keep_m = (np.imag(eigvals) == 0) | (np.imag(eigvals) > 0)
    keep_l = (np.imag(eigvals_li) == 0) | (np.imag(eigvals_li) > 0)
    keep_l25 = (np.imag(eigvals_li25) == 0) | (np.imag(eigvals_li25) > 0)
    
    tau_m = np.where((tau_model > 0) & np.isfinite(tau_model), tau_model, np.nan)[keep_m]
    tau_l = np.where((tau_li > 0) & np.isfinite(tau_li), tau_li, np.nan)[keep_l]
    tau_l25 = np.where((tau_li25 > 0) & np.isfinite(tau_li25), tau_li25, np.nan)[keep_l25]
    
    ipr_model = ipr_model[keep_m]
    ipr_li = ipr_li[keep_l]
    ipr_li25 = ipr_li25[keep_l25]
    
    is_complex = is_complex[keep_m]

    out_dir = './runs2026oct/'
    os.makedirs(out_dir, exist_ok=True)
    stem = 'ipr_vs_tau_overlay_{}_{}_vs_li2022_li2025'.format(species, gamma_indx)
    if li_slow_only:
        stem += '_li_slow'
    if model_complex_only:
        stem += '_model_complex'

    plt.figure(figsize=(3.5, 3))
    if model_complex_only:
        plt.semilogx(tau_m, ipr_model, '.', ms=4, alpha=0.6,
                     color='#1d6b76', label='this work'.format(species))
    else:
        plt.semilogx(tau_m[is_complex], ipr_model[is_complex], '.', ms=4, alpha=0.6,
                     color='#1d6b76', label='this work'.format(species))
        plt.semilogx(tau_m[~is_complex], ipr_model[~is_complex], '.', ms=4, alpha=0.6,
                     color='#792b1f', label='_nolegend_')
    plt.semilogx(tau_l, ipr_li, 'o', ms=3, mfc='none', alpha=0.8,
                 color='#d88a00', label='Li, 2022')
    plt.semilogx(tau_l25, ipr_li25, 's', ms=3.2, mfc='none', alpha=0.8,
                 color='#2f7d4f', label='Li, 2025')
    # delocalized baselines (1/N over the E components kept)
    plt.axhline(1.0 / nE, color='#9b9b94', ls=':', lw=1, zorder=0)
    plt.axhline(1.0 / nE_li, color='#d8b06a', ls=':', lw=1, zorder=0)
    plt.axhline(1.0 / nE_li25, color='#8fbf8f', ls=':', lw=1, zorder=0)
    plt.xlabel('Time constant (ms)')
    plt.ylabel('Inverse participation ratio')
    plt.ylim(-0.1, 1.2)           # headroom for the legend
    plt.legend(loc='upper right') # framed legend (default box kept)
    plt.tight_layout()
    plt.savefig(out_dir + stem + '.pdf')
    plt.close()
    print('Saved {}{}.pdf'.format(out_dir, stem))
    return


if __name__ == '__main__':
    compute_and_save_ipr(species='human', gamma_indx=11)
    #plot_ipr_vs_tau_overlay_li2022(species='human', gamma_indx=11)
    plot_ipr_vs_tau_overlay_li2022(species='human', gamma_indx=11, li_slow_only=True, model_complex_only=True)
    