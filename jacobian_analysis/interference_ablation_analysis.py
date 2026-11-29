# -*- coding: utf-8 -*-
'''
Interference ablation: rerun the timescale analysis.

'''

import os
import sys
import time
import numpy as np
from matplotlib import pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) # repo root
from .jacobian_toolbox import JacobianXSpecies


class InterferenceAblation(JacobianXSpecies):
    '''JacobianXSpecies with corrected two-source ablation envelopes.'''

    def reconstruct_envelope_weak_ablation(self, j=0, j2=180, k=3, gamma_indx=12):
        # envelope with oscillation removed: set frequency to 0 (real(D)),
        
        U = self.eigvecs[gamma_indx, :, :k]
        V = self.eigvecs_inv[gamma_indx, :k, j].reshape(-1, 1) #turn to column vector
        V2 = self.eigvecs_inv[gamma_indx, :k, j2].reshape(-1, 1) #turn to column vector
        T = self.t.reshape(1, -1) #row vector
        D = self.eigvals[gamma_indx, :].reshape(-1, 1)[:k] #column vector

        a = U*(V.T+V2.T) #broadcast

        temp = np.exp(np.real(D)*T) # remove oscillation
        P = a @ temp # coefficients stay complex (do NOT take real part)
        return np.abs(P)

    def reconstruct_envelope_strong_ablation(self, j=0, j2=180, k=3, gamma_indx=12):
        # envelope with oscillation and cross-mode interference removed:
        
        U = self.eigvecs[gamma_indx, :, :k]
        V = self.eigvecs_inv[gamma_indx, :k, j].reshape(-1, 1) #turn to column vector
        V2 = self.eigvecs_inv[gamma_indx, :k, j2].reshape(-1, 1) #turn to column vector
        T = self.t.reshape(1, -1) #row vector
        D = self.eigvals[gamma_indx, :].reshape(-1, 1)[:k] #column vector

        a = U*(V.T+V2.T) #broadcast

        indx = np.imag(D.flatten())>0
        temp = np.exp(2*np.real(D[indx])*T) # remove oscillation
        P = np.abs(a[:, indx])**2 @ temp
        return 2*np.sqrt(P)

    def reconstruct_envelope_tiny_ablation(self, j=0, j2=180, k=3, gamma_indx=12):
        
        U = self.eigvecs[gamma_indx, :, :k]
        V = self.eigvecs_inv[gamma_indx, :k, j].reshape(-1, 1) #turn to column vector
        V2 = self.eigvecs_inv[gamma_indx, :k, j2].reshape(-1, 1) #turn to column vector
        T = self.t.reshape(1, -1) #row vector
        D = self.eigvals[gamma_indx, :].reshape(-1, 1)[:k] #column vector

        a = U*(V.T+V2.T) #broadcast

        temp = np.exp(np.real(D)*T) # remove oscillation
        P = np.real(a) @ temp # keep phase (old convention)
        return P


def modal_decomposition_two_source_regions_ablation(j=0, j2=180, n=360, T=10000, timestep=1,
                                                    species='human', gamma_indx=11, ablation='weak'):
    '''ablation: 'weak' = no oscillations, 'strong' = no crossterms. 
    Column 0 uses all 1512 eigenmodes; columns 1..n use k = 2*(kk+1) conjugate pairs.'''
    output_folder = './runs/jacobian_xspecies_comp/{}_{}/'.format(species, gamma_indx)
    os.makedirs(output_folder, exist_ok=True)

    ja = InterferenceAblation()
    ja.get_eigen_decomp(species=species)

    # set simulation duration
    ja.timestep = timestep #ms
    ja.t = np.arange(0, T, ja.timestep)
    ja.nsteps = len(ja.t)

    k_all = ja.eigvals.shape[1] # all 1512 eigenmodes, column 0 = "all modes"

    t0 = time.perf_counter()
    if ablation == 'weak': # no oscillations (omega -> 0)
        E = ja.reconstruct_envelope_weak_ablation(gamma_indx=gamma_indx, j=j, j2=j2, k=k_all)
    elif ablation == 'strong': # no crossterms
        E = ja.reconstruct_envelope_strong_ablation(gamma_indx=gamma_indx, j=j, j2=j2, k=k_all)
    elif ablation == 'none': # no ablation (full envelope with oscillations)
        E = ja.get_response_env_two_source_regions(gamma_indx=gamma_indx, j=j, j2=j2)

    peaktime = np.zeros((E.shape[0], n+1)) # target region x #modes
    risetime = np.zeros((E.shape[0], n+1))
    decaytime = np.zeros((E.shape[0], n+1))
    peakvalue = np.zeros((E.shape[0], n+1))
    peaktime[:, 0], risetime[:, 0], decaytime[:, 0], peakvalue[:, 0] = ja.get_timescales(E)

    elapsed_time = np.round((time.perf_counter()-t0)/60, 2)
    print('{}/{}. Elapsed time {} min'.format(0, n, elapsed_time))
    for kk in range(n):
        k = (kk+1)*2 # count conjugate pairs
        if ablation == 'weak':
            e = ja.reconstruct_envelope_weak_ablation(gamma_indx=gamma_indx, j=j, j2=j2, k=k)
        elif ablation == 'strong':
            e = ja.reconstruct_envelope_strong_ablation(gamma_indx=gamma_indx, j=j, j2=j2, k=k)
        elif ablation == 'none':
            e = ja.reconstruct_envelope_two_source_regions(j=j, j2=j2, k=k, gamma_indx=gamma_indx)

        peaktime[:, kk+1], risetime[:, kk+1], decaytime[:, kk+1], peakvalue[:, kk+1] = ja.get_timescales(e)

        elapsed_time = np.round((time.perf_counter()-t0)/60, 2)
        print('{}/{}. Elapsed time {} min'.format(kk+1, n, elapsed_time))

    # peaktime, decaytime = target region x modes
    print('Saving data...')
    if ablation == 'weak':
        np.savez(output_folder+'eig_decomp_timescales_j_{}_j2_{}_n_{}_weak_ablation.npz'.format(j, j2, n),
                 source_indx=j, source_indx2=j2, num_modes=n,
                 peaktime=peaktime, risetime=risetime, decaytime=decaytime, peakvalue=peakvalue)
    elif ablation == 'strong':
        np.savez(output_folder+'eig_decomp_timescales_j_{}_j2_{}_n_{}_strong_ablation.npz'.format(j, j2, n),
                 source_indx=j, source_indx2=j2, num_modes=n,
                 peaktime=peaktime, risetime=risetime, decaytime=decaytime, peakvalue=peakvalue)
    elif ablation == 'none':
        np.savez(output_folder+'eig_decomp_timescales_j_{}_j2_{}_n_{}.npz'.format(j, j2, n),
                 source_indx=j, source_indx2=j2, num_modes=n,
                 peaktime=peaktime, risetime=risetime, decaytime=decaytime, peakvalue=peakvalue)
    return


def plot_timescale_scatter(j=0,j2=180):
    data_dir = './runs/jacobian_xspecies_comp/human_11/'
    out_dir = './runs/jacobian_xspecies_comp/human_11/'
    #os.makedirs(out_dir, exist_ok=True)

    mode_col = 0  # column 0 = all modes (columns 1..360 are increasing mode counts)

    with_osc = np.load(data_dir + 'eig_decomp_timescales_j_{}_j2_{}_n_360.npz'.format(j,j2))
    no_osc = np.load(data_dir + 'eig_decomp_timescales_j_{}_j2_{}_n_360_weak_ablation.npz'.format(j,j2))

    timescale_with = with_osc['decaytime'] - with_osc['peaktime']
    timescale_without = no_osc['decaytime'] - no_osc['peaktime']

    #timescale_with = with_osc['peaktime']
    #timescale_without = no_osc['peaktime']

    num_regions=360 #one hemisphere

    x = timescale_with[:num_regions, mode_col]     # with oscillations    
    y = timescale_without[:num_regions, mode_col]  # without oscillations

    region_indx = np.tile(np.arange(x.shape[0]/2),2) # use same coloring for counterlateral regions
    cmap='plasma'

    plt.figure(figsize=(4, 3))
    sc = plt.scatter(x, y, c=region_indx, cmap=cmap, s=6, alpha=0.7, edgecolors='none')

    # y = x reference line
    lim = [0.95*min(x.min(), y.min()), 1.05*max(x.max(), y.max())]
    plt.plot(lim, lim, color='#c3c2b7', ls='--', lw=1, zorder=0)
    plt.xlim(lim)
    plt.ylim(lim)

    plt.colorbar(sc, label='Region index')
    plt.xlabel('Timescale with oscillations (ms)')
    plt.ylabel('Timescale without oscillations (ms)')
    plt.tight_layout()
    plt.savefig(out_dir + 'timescale_with_vs_without_oscillations_j_{}_j2_{}.pdf'.format(j,j2))
    plt.close()
    print('Saved {}/timescale_with_vs_without_oscillations_j_{}_j2_{}.pdf'.format(out_dir,j,j2))

    # same scatter but for peak value
    peakvalue_with = with_osc['peakvalue'][:num_regions, mode_col]     # with oscillations
    peakvalue_without = no_osc['peakvalue'][:num_regions, mode_col]    # without oscillations

    plt.figure(figsize=(4, 3))
    sc = plt.scatter(peakvalue_with, peakvalue_without, c=region_indx, cmap=cmap, s=6, alpha=0.7, edgecolors='none')

    lim=[0,max(peakvalue_with[peakvalue_with<0.9].max(), peakvalue_without[peakvalue_without<0.9].max())*1.1]
    plt.plot(lim, lim, color='#c3c2b7', ls='--', lw=1, zorder=0)
    plt.xlim(lim)
    plt.ylim(lim)

    plt.colorbar(sc, label='Region index')
    plt.xlabel('Peak value with oscillations (a.u.)')
    plt.ylabel('Peak value without oscillations (a.u.)')
    plt.tight_layout()
    plt.savefig(out_dir + 'peakvalue_with_vs_without_oscillations_j_{}_j2_{}.pdf'.format(j,j2))
    plt.close()
    print('Saved {}/peakvalue_with_vs_without_oscillations_j_{}_j2_{}.pdf'.format(out_dir,j,j2))

def plot_response_oscillation_vs_no_oscillation(pathway='visual', gamma_indx=11, T=5000, timestep=1):
    # response curves for the ventral and dorsal visual pathways: full
    # envelope (with oscillations) vs weak ablation (no oscillations):
    
    if pathway == 'visual':
        j, j2 = 0, 180
        ventral_pathway = {
            'V1': [1, 181],
            'V2': [4, 184],
            'V3': [5, 185],
            'V4': [6, 186],
            'PIT': [22, 202],
            'TE': [132, 177, 133, 134, 136, 312, 357, 313, 314, 316],
            'TGv/STSv': [172, 352]+[176, 130, 356, 310],
            'OFC': [93, 273]
        }
        dorsal_pathway = {
            'V1': [1, 181],
            'V2': [4, 184],
            'V3': [5, 185],
            'V3A': [13, 193],
            'MT': [23, 203],
            'MST': [2, 182],
            'LIP': [95, 48, 275, 228],
            'ACC': [57, 59, 61, 62, 179, 180, 237, 239, 241, 242, 359, 360],
            '8Ad/46': [68, 248]+[84, 264]
        }
    elif pathway == 'somato':
        
        j, j2 = 8, 188
        ventral_pathway = {
            '3b': [9, 189],
            '3a': [53, 233],
            '1/2': [51, 231, 52, 232],
            'OP4': [100, 280],
            '43': [99, 279],
            'FOP1': [113, 293],
            'FOP3': [114, 294],
            'MI/PoI1/PoI2': [109, 289, 167, 347, 106, 286],
            'PF': [148, 328],
        }
        dorsal_pathway = {
            '3b': [9, 189],
            '3a': [53, 233],
            '1/2': [51, 231, 52, 232],
            '5m': [36, 216],
            '5L': [39, 219],
            '5mv': [37, 217],
            '7AL/7Am/7PC': [42, 222, 45, 225, 47, 227],
        }
    elif pathway == 'auditory':
        
        j, j2 = 23, 203
        ventral_pathway = {
            'A1': [24, 204],
            'MBelt': [173, 353],
            'LBelt': [174, 354],
            'PBelt': [124, 304],
            'A4': [175, 355],
            'A5': [125, 305],
            'STGa/STSda/STSdp': [123, 128, 129, 303, 308, 309],
            'TGd/TGv': [131, 172, 311, 352],
            '45': [75, 255],
        }
        dorsal_pathway = {
            'A1': [24, 204],
            'MBelt': [173, 353],
            'LBelt': [174, 354],
            'PBelt': [124, 304],
            'A4': [175, 355],
            'A5': [125, 305],
            'MT': [23, 203],
            'MST': [2, 182],
            'SPL': [42, 45, 47, 222, 225, 227],
            '6a': [96, 276],
        }

    ja = InterferenceAblation()
    ja.get_eigen_decomp(species='human')

    # set simulation duration
    ja.timestep = timestep #ms
    ja.t = np.arange(0, T, ja.timestep)
    ja.nsteps = len(ja.t)
    t = ja.t

    k_all = ja.eigvals.shape[1] # all 1512 eigenmodes
    E_with = ja.get_response_env_two_source_regions(gamma_indx=gamma_indx, j=j, j2=j2)            # (1512, T)
    E_without = ja.reconstruct_envelope_weak_ablation(gamma_indx=gamma_indx, j=j, j2=j2, k=k_all)  # (1512, T)

    out_dir = './runs/jacobian_xspecies_comp/human_11/'
    os.makedirs(out_dir, exist_ok=True)

    linecolor = {'ventral':'#1d6b76', 'dorsal':'#792b1f'}

    for path, name in [(ventral_pathway, 'ventral'), (dorsal_pathway, 'dorsal')]:
        n_panels = len(path)
        plt.figure(figsize=(2.4, 3*2))
        i = 0
        for region_name, region_indx in path.items():
            i += 1
            indx = np.array(region_indx, dtype=int)-1
            # clip roundoff-level negatives (1e-16) so semilogx doesn't warn
            y_with = np.clip(E_with[indx, :].mean(0), a_min=1e-12, a_max=None)
            y_without = np.clip(E_without[indx, :].mean(0), a_min=1e-12, a_max=None)

            plt.subplot(n_panels, 1, i)
            plt.semilogx(t, y_with, lw=1.5, color=linecolor[name])
            plt.semilogx(t, y_without, '--', lw=1.5, color=linecolor[name])
            if i == 1:
                # curve legend only on the top panel
                curve_legend = plt.legend(['With oscillations', 'Without oscillations'],
                                          frameon=False, loc='upper left')
                plt.gca().add_artist(curve_legend)
            plt.legend([region_name], frameon=False, handlelength=0, handletextpad=0, markerfirst=False, loc='upper right')
            if i < n_panels:
                plt.gca().spines[['top', 'right', 'bottom']].set_visible(False)
                plt.tick_params(axis='x', which='both', bottom=False, labelbottom=False)
            else:
                plt.xlabel('Time (ms)')
                plt.gca().spines[['top', 'right']].set_visible(False)
            plt.xlim([1, 1e4])
        plt.tight_layout()
        plt.savefig(out_dir + 'response_with_vs_without_oscillations_{}_{}.pdf'.format(pathway, name))
        plt.close()
        print('Saved {}/response_with_vs_without_oscillations_{}_{}.pdf'.format(out_dir, pathway, name))


if __name__ == '__main__':
    
    jobs = [int(x) for x in sys.argv[1:]]
    print('Running jobs:')
    print(jobs)
    
    if 1 in jobs:
        modal_decomposition_two_source_regions_ablation(j=0, j2=180, n=360, T=10000, timestep=1,
                                                    species='human', gamma_indx=11, ablation='weak')
    if 2 in jobs:                                        
        modal_decomposition_two_source_regions_ablation(j=0, j2=180, n=360, T=10000, timestep=1,
                                                    species='human', gamma_indx=11, ablation='none')
    if 3 in jobs: # somatosensory perturbation
        modal_decomposition_two_source_regions_ablation(j=8, j2=188, n=360, T=10000, timestep=1,
                                                    species='human', gamma_indx=11, ablation='weak')
    if 4 in jobs:
        modal_decomposition_two_source_regions_ablation(j=8, j2=188, n=360, T=10000, timestep=1,
                                                    species='human', gamma_indx=11, ablation='none')
    if 5 in jobs: # auditory perturbation
        modal_decomposition_two_source_regions_ablation(j=23, j2=203, n=360, T=10000, timestep=1,
                                                    species='human', gamma_indx=11, ablation='weak')
    if 6 in jobs:
        modal_decomposition_two_source_regions_ablation(j=23, j2=203, n=360, T=10000, timestep=1,
                                                    species='human', gamma_indx=11, ablation='none')
    if 7 in jobs: # plotting
        plot_timescale_scatter(j=0,j2=180) # visual perturbation
        plot_timescale_scatter(j=8,j2=188)  # somatosensory perturbation
        plot_timescale_scatter(j=23,j2=203) # auditory perturbation
   
    if 8 in jobs: #plotting
        plot_response_oscillation_vs_no_oscillation(pathway='visual')
        plot_response_oscillation_vs_no_oscillation(pathway='somato')
        plot_response_oscillation_vs_no_oscillation(pathway='auditory')

