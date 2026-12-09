# -*- coding: utf-8 -*-
"""
Created on Thu Nov  7 23:59:57 2024

@author: qiyangku
"""

import numpy as np
import scipy as sp
from matplotlib import pyplot as plt
import pandas as pd
import time, os
from scipy.io import loadmat
from scipy.ndimage import gaussian_filter1d

class JacobianXSpecies():
    def __init__(self):
        self.nsteps = 1000+1
        self.dt = np.logspace(-1,3,self.nsteps)
        self.t = np.linspace(0,1000,self.nsteps) 
        self.eps = 0.1
        self.tau = 11 # mean field time constant (ms)
        self.path = './data/jacobians/'
        self.output_dir = './runs/jacobian_xspecies_comp/'
        self.files = {'human': 'human_jacobian.npz', 'monkey': 'monkey_jacobian.npz', 'mouse':'mouse_jacobian.npz'}
        self.files_eigs = {'human': 'human_jacobian_eigs.npz', 'monkey': 'monkey_jacobian_eigs.npz', 'mouse':'mouse_jacobian_eigs.npz'}

    def load_metadata(self, species = 'human'):
        if species == 'human':
            metadata = pd.read_csv('./data/HCPex_3mm_modified_label_wjxmodified.csv')
            #column labels: ['Label', 'Name', 'Network', 'Network_ind']
            # #labels = metadata['Label'].tolist()
            subregions = metadata['Name'].tolist()
            regions = metadata['Network'].tolist()
            self.n = len(subregions)
        
            self.n_right = 179 # max index of right hemisphere
            labels = []
            for i in range(self.n):
                txt1 = subregions[i].replace('R_', '')
                txt2 = regions[i].replace('_',' ')
                labels.append(txt2+', '+txt1)
            self.metadata = metadata
            self.labels = labels
            

    def load_jacobian(self, species='human'):
        
        dat = np.load(self.path + self.files[species])

        # keys: jacobian, gamma, species, subject]
        #print(list[dat])
        self.gamma = dat['gamma']
        #print(dat['jacobian'].shape)
        #print(dat['gamma'].shape)

        K = dat['jacobian']
        for i in range(K.shape[0]):
            K[i,:,:] = K[i,:,:]-np.eye(K.shape[1])       
        K = K/self.tau
        self.jacobian = K
        return K
    
    def get_response_env2(self, gamma_indx=12, j=0):
        # generate response function
        U = self.eigvecs[gamma_indx,:,:]
        V = self.eigvecs_inv[gamma_indx,:,j].reshape(-1,1) #turn to column vector
        T = self.t.reshape(1,-1) #row vector
        D = self.eigvals[gamma_indx,:].reshape(-1,1) #column vector
        a = U*V.T #broadcast
        
        indx = np.imag(D.flatten())>0   # issue: not counting real eigenvalues
        indx0 = np.imag(D.flatten())==0
        temp = np.exp(D[indx]*T)
        temp0 = np.exp(D[indx0]*T)
        P = a[:,indx] @ temp #analytic signal of periodic component
        P0 = a[:,indx0] @ temp0
        return np.abs(2*P)+np.real(P0)

    def get_response_env_two_source_regions(self, gamma_indx=12, j=0,j2=180):
        # generate response function
        U = self.eigvecs[gamma_indx,:,:]
        T = self.t.reshape(1,-1) #row vector
        D = self.eigvals[gamma_indx,:].reshape(-1,1) #column vector
        
        V = self.eigvecs_inv[gamma_indx,:,j].reshape(-1,1) #turn to column vector
        V2 = self.eigvecs_inv[gamma_indx,:,j2].reshape(-1,1) #turn to column vector
        
        a = U*(V.T+V2.T) #broadcast
        #a2 = U*V2.T

        indx = np.imag(D.flatten())>0
        temp = np.exp(D[indx]*T)

        P = a[:,indx] @ temp #analytic signal of periodic component
        
        # real eigenmodes
        indx0 = np.imag(D.flatten())==0
        temp0 = np.exp(D[indx0]*T)
        P0 = a[:,indx0] @ temp0
        return np.abs(2*P)+np.real(P0)
    
    def get_eigen_decomp(self, species='human', flush=False):
        K=self.load_jacobian(species=species)
        try:
            if flush:
                raise Exception('Flushing cached data...')
            print('Attempting to load cached data...')
            dat = np.load(self.output_dir + self.files_eigs[species])
            #print(list[dat])
            eigvals = dat['eigvals']
            eigvecs = dat['eigvecs']
            eigvecs_inv = dat['eigvecs_inv']
        except Exception as e:
            print(e)
            print('Calculting eigenvalue decomposition...')
            eigvals = np.zeros((K.shape[0], K.shape[1]), dtype=np.complex128)
            eigvecs = np.zeros(K.shape, dtype=np.complex128)
            eigvecs_inv = np.zeros(K.shape, dtype=np.complex128)
            for i in range(K.shape[0]):
                print('{}/{}'.format(i+1,K.shape[0]))
                D, V = np.linalg.eig(K[i,:,:])
                D, V, Vinv= self.sort_eigs(D, V, np.linalg.inv(V)) # sort
                
                eigvals[i,:] = D
                eigvecs[i,:,:] = V
                eigvecs_inv[i,:,:] = Vinv
            #dat = {'eigvals':eigvals,'eigvecs':eigvecs, 'eigvecs_inv': eigvecs_inv}
            os.makedirs(self.output_dir, exist_ok=True)
            np.savez(self.output_dir + self.files_eigs[species], eigvals=eigvals, eigvecs=eigvecs, eigvecs_inv=eigvecs_inv)
            
        self.eigvals = eigvals
        self.eigvecs = eigvecs
        self.eigvecs_inv = eigvecs_inv
        # by default, eigvecs are normalized

        return
    
    def sort_eigs(self, eigvals, eigvecs, eigvecs_inv):
        # sort eigenvals and vecs
        indx = eigvals.imag==0 # reals
        
        m = np.sum(~indx)
        print(m)
        n = len(eigvals)
        sorted_eigvals = np.zeros(n, dtype=complex)
        sorted_eigvecs = np.zeros((n,n), dtype=complex)
        sorted_eigvecs_inv = np.zeros((n,n), dtype=complex)

        J = np.argsort(-np.real(eigvals[~indx]))
        I = np.argsort(-np.real(eigvals[indx]))

        sorted_eigvals[:m] = eigvals[~indx][J]
        sorted_eigvals[m:] = eigvals[indx][I]

        sorted_eigvecs[:,:m] = eigvecs[:,~indx][:,J]
        sorted_eigvecs[:,m:] = eigvecs[:,indx][:,I]

        sorted_eigvecs_inv[:m,:] = eigvecs_inv[~indx,:][J,:]
        sorted_eigvecs_inv[m:,:] = eigvecs_inv[indx,:][I,:]

        return sorted_eigvals, sorted_eigvecs, sorted_eigvecs_inv

    def reconstruct_response(self,j=0,k=3, gamma_indx=12):
        # reconstruct response based on first k eigenmodes
        # j = source index, k = number of modes to keep
        U = self.eigvecs[gamma_indx,:,:]
        V = self.eigvecs_inv[gamma_indx,:k,j].reshape(-1,1) #turn to column vector
        T = self.t.reshape(1,-1) #row vector
        D = self.eigvals[gamma_indx,:].reshape(-1,1)[:k] #column vector
        temp = V*np.exp(D*T) #broadcast
        P = U[:,:k] @ temp
        return np.real(P)
    
    def reconstruct_envelope(self,j=0,k=3, gamma_indx=12):
        # generate response envelope
        U = self.eigvecs[gamma_indx,:,:k]
        V = self.eigvecs_inv[gamma_indx,:k,j].reshape(-1,1) #turn to column vector
        T = self.t.reshape(1,-1) #row vector
        D = self.eigvals[gamma_indx,:].reshape(-1,1)[:k] #column vector
        a = U*V.T #broadcast
        
        indx = np.imag(D.flatten())>0   # issue: not counting real eigenvalues
        #indx0 = np.imag(D.flatten())==0
        temp = np.exp(D[indx]*T)
        #temp0 = np.exp(D[indx0]*T)
        P = a[:,indx] @ temp #analytic signal of periodic component
        #P0 = a[:,indx0] @ temp0
        return np.abs(2*P)
    
    def reconstruct_envelope_two_source_regions(self,j=0,j2=180,k=3, gamma_indx=12):
        # generate response envelope
        U = self.eigvecs[gamma_indx,:,:k]
        T = self.t.reshape(1,-1) #row vector
        D = self.eigvals[gamma_indx,:].reshape(-1,1)[:k] #column vector
        
        V = self.eigvecs_inv[gamma_indx,:k,j].reshape(-1,1) #turn to column vector
        V2 = self.eigvecs_inv[gamma_indx,:k,j2].reshape(-1,1) #turn to column vector
        
        a = U*(V.T+V2.T) #broadcast
        
        indx = np.imag(D.flatten())>0   # issue: not counting real eigenvalues
        temp = np.exp(D[indx]*T)
        
        P = a[:,indx] @ temp #analytic signal of periodic component
        #indx0 = np.imag(D.flatten())==0
        #temp0 = np.exp(D[indx0]*T)
        #P0 = a[:,indx0] @ temp0
        return np.abs(2*P)

    def get_autocov(self, gamma_indx=12, j=0,j2=180, noise_to_all_regions=False):
        n = self.jacobian.shape[-1]
        
        if noise_to_all_regions:
            Q = np.eye(n)
        else:
            Q = np.zeros((n,n))
            Q[j,j]=1
            if j2 is not None:
                Q[j2,j2]=1
        # 0-lag covariance
        P = sp.linalg.solve_continuous_lyapunov(self.jacobian[gamma_indx,:,:], -Q)
        
        U = self.eigvecs[gamma_indx,:,:]
        V = self.eigvecs_inv[gamma_indx,:,:]
        T = self.t.reshape(1,-1) #row vector
        D = self.eigvals[gamma_indx,:].reshape(-1,1) #column vector
        
        # general solution
        # xcov = exp(K*t)*P = U*exp(lambda*t)*V*P
        VP = V @ P
        temp = U*VP.T
        autocov = temp @ np.exp(D*T)
        
        # envelope, split oscillitary terms
        indx = np.imag(D.flatten())>0   # issue: not counting real eigenvalues
        indx0 = np.imag(D.flatten())==0
        Z = temp[:,indx] @ np.exp(D[indx]*T) #analytic signal of periodic component
        Z0 = temp[:,indx0] @ np.exp(D[indx0]*T)
        
        envelope = np.abs(2*Z)+np.real(Z0)
        # approximate, wrong way
        #envelope = np.abs(temp) @ np.exp(np.real(D)*T)
        return autocov, envelope

    def reconstruct_acf_two_source_regions(self,j=0,j2=180,k=3, gamma_indx=12, noise_to_all_regions=False):
        n = self.jacobian.shape[-1]
        
        if noise_to_all_regions:
            Q = np.eye(n)
        else:
            Q = np.zeros((n,n))
            Q[j,j]=1
            if j2 is not None:
                Q[j2,j2]=1
        # 0-lag covariance
        P = sp.linalg.solve_continuous_lyapunov(self.jacobian[gamma_indx,:,:], -Q)

        # generate response envelope
        U = self.eigvecs[gamma_indx,:,:k]
        V = self.eigvecs_inv[gamma_indx,:k,:]
        T = self.t.reshape(1,-1) #row vector
        D = self.eigvals[gamma_indx,:].reshape(-1,1)[:k] #column vector

        VP = V @ P
        temp = U*VP.T
        autocov = temp @ np.exp(D*T)        
        # envelope, split oscillitary terms
        indx = np.imag(D.flatten())>0   # keep positive freq
        Z = temp[:,indx] @ np.exp(D[indx]*T) #analytic signal of periodic component
        #indx0 = np.imag(D.flatten())==0        
        #P0 = temp[:,indx0] @ np.exp(D[indx0]*T)
        #envelope = np.abs(2*P)+np.real(P0)
        envelope = np.abs(2*Z)
        return autocov, envelope


    def get_timescales(self,envelope):
        # get rise time, decay time, peak time of response to a given source
        # assume it always rise and then decay
        
        threshold = 0.5 # 0.5 correspond to half-life

        peaktime = np.zeros(envelope.shape[0])
        risetime = np.zeros(envelope.shape[0])
        decaytime = np.zeros(envelope.shape[0])
        peakvalue = np.zeros(envelope.shape[0])
        for i in range(envelope.shape[0]): #iterate through all targets
            j = envelope[i,:].argmax()
            peaktime[i] = self.t[j]
            peakvalue[i] = envelope[i,j]
            indx = np.where(envelope[i,:]> (threshold*peakvalue[i]))[0] # weird behavior of numpy returnning a tuple...
            #print(indx.shape)
            #indx = envelope[i,:]> (threshold*peakvalue[i])
            #indicator = np.diff(indx)
            #rise_indx = np.argwhere(indicator==1)
            #decay_indx = np.argwhere(indicator==-1)
            #print([indx[0], indx[-1]])
            if len(indx)>0: # if the list is not empty
                rise_indx = indx[0]#.item()
                decay_indx = indx[-1]#.item()
            else:
                print('Warning: response does not cross the threshold!')
                rise_indx = -1
                decay_indx = -1

            risetime[i] = self.t[rise_indx]
            decaytime[i] = self.t[decay_indx]
        
        return peaktime, risetime, decaytime, peakvalue

def plot_eigenvals():
    ja=JacobianXSpecies()
    i = 0
    plt.figure(figsize=(10,3))
    for s in ['human', 'monkey', 'mouse']:
        i+=1
        ja.get_eigen_decomp(species=s)
        plt.subplot(1,3,i)
        realpart = np.real(ja.eigvals)
        y =  np.max(realpart, axis=1)
        crit_pt = ja.gamma[y<0][-1]
        crit_indx = np.sum(y<0)-1
        print('Critical point, {}, indx={}, lambda={}'.format(s,crit_indx,crit_pt))
        plt.plot(ja.gamma, y)
        plt.plot([ja.gamma[0], ja.gamma[-1]], [0,0], color='gray')
        plt.plot([crit_pt,crit_pt], [y.min(),y.max()],'--',color='gray')
        plt.xlabel('Cross-regional coupling')
        plt.title(s)
        if i==1:
            plt.ylabel(r'Max Re $\lambda$')
    plt.tight_layout()
    plt.savefig(ja.output_dir + 'eigenvals.pdf')
    plt.close('all')
    return

def get_timescales_all(T=1000, timestep=1, species='human', gamma_indx = 11,  debug=False, flush=False):
    output_folder = './runs/jacobian_xspecies_comp/{}_{}/'.format(species, gamma_indx)
    os.makedirs(output_folder, exist_ok=True)

    try: # load saved data
        if flush:
            raise Exception
        print('Loading saved data...')
        dat = np.load(output_folder+'timescales.npz')
        peaktime, risetime, decaytime, peakvalue = dat['peaktime'], dat['risetime'], dat['decaytime'], dat['peakvalue'] 
    except Exception:
        ja = JacobianXSpecies()
        K=ja.load_jacobian(species=species)
        K = K[gamma_indx,:,:]
        ja.get_eigen_decomp(species=species)
        
        # set simulation duration
        ja.timestep = timestep #ms
        ja.t = np.arange(0,T,ja.timestep)
        ja.nsteps = len(ja.t)

        t0 = time.perf_counter()
        peaktime=np.zeros(K.shape)
        risetime=np.zeros(K.shape)
        decaytime=np.zeros(K.shape)
        peakvalue=np.zeros(K.shape)
        
        for j in range(K.shape[0]):
            print('Processing {}/{}...'.format(j, K.shape[0]))            
            E=ja.get_response_env2(gamma_indx=gamma_indx, j=j)
            #peaktime[:,j]=ja.get_peak_time(E) <-- depreciated
            pt, rt, dt, pv = ja.get_timescales(E)
            peaktime[:,j]=pt
            risetime[:,j]=rt
            decaytime[:,j]=dt
            peakvalue[:,j]=pv

        elapsed_time = np.round( (time.perf_counter()-t0)/60, 2)
        print('{}/{}. Elapsed time {} min'.format(j,K.shape[0], elapsed_time))
            # takes ~ 2 min to iterate through all 1512 source regions...
        print('Saving data...')
        np.savez(output_folder+'timescales.npz', peaktime=peaktime, risetime=risetime, decaytime=decaytime, peakvalue=peakvalue)
    
    if debug: # check result is as intended
        plt.figure(figsize=(3.5,3))
        plt.plot(ja.t, E[0,:])
        plt.plot(peaktime[0,-1], peakvalue[0,-1],'or')
        plt.plot(risetime[0,-1], peakvalue[0,-1]/2,'or')
        plt.plot(decaytime[0,-1], peakvalue[0,-1]/2,'or')
        plt.xlabel('Time (ms)')
        plt.ylabel('Respose envelope')
        plt.tight_layout()
        plt.savefig(output_folder+'debug.pdf')
        plt.close('all')
        # works as intended. only issue is if decay is too slow, then half-life may be out of range
    
    n = int(peaktime.shape[0]/4) # focus on excitatory population only
    plt.figure(figsize=(3.5,3))
    plt.imshow(peaktime[:n,:n], vmin=0, interpolation='nearest')
    plt.colorbar()
    plt.title('Peak time')
    plt.xlabel('Source region index')
    plt.ylabel('Target region index')
    plt.tight_layout()
    plt.savefig(output_folder+'peaktime.pdf')
    plt.close('all')
    
    plt.figure(figsize=(3.5,3))
    plt.imshow(risetime[:n,:n], vmin=0, interpolation='nearest')
    plt.colorbar()
    plt.title('Rise time')
    plt.xlabel('Source region index')
    plt.ylabel('Target region index')
    plt.tight_layout()
    plt.savefig(output_folder+'risetime.pdf')
    plt.close('all')

    plt.figure(figsize=(3.5,3))
    plt.imshow(decaytime[:n,:n], vmin=0, interpolation='nearest')
    plt.colorbar()
    plt.title('Decay time')
    plt.xlabel('Source region index')
    plt.ylabel('Target region index')
    plt.tight_layout()
    plt.savefig(output_folder+'decaytime.pdf')
    plt.close('all')
    

    # plot histograms
    plt.figure(figsize=(3.5,2))
    plt.hist(peaktime[:n,:n].flatten(), bins=np.arange(0,200,4)+0.5, density=True)
    plt.xlabel('Peak time (ms)')
    plt.ylabel('Probability density')
    plt.tight_layout()
    plt.savefig(output_folder+'histogram_peaktime.pdf')
    plt.close('all')

    plt.figure(figsize=(3.5,2))
    plt.hist(risetime[:n,:n].flatten(), bins=np.arange(60)+0.5, density=True)
    plt.xlabel('Rise time (ms)')
    plt.ylabel('Probability density')
    plt.tight_layout()
    plt.savefig(output_folder+'histogram_risetime.pdf')
    plt.close('all')

    decaytime_after_peak = decaytime-peaktime
    plt.figure(figsize=(3.5,2))
    plt.hist(decaytime_after_peak[:n,:n].flatten(), bins=50, density=True)
    plt.xlabel('Decay time after peak (ms)')
    plt.ylabel('Probability density')
    plt.tight_layout()
    plt.savefig(output_folder+'histogram_decaytime_after_peak.pdf')
    plt.close('all')


    return peaktime, risetime, decaytime, peakvalue
    
def modal_decomposition(j=0,n=4, T=1000, timestep=1, species='human', gamma_indx = 12):
    ''' Decompose response to eigmodes
    INPUT: j = source region, 
    i = target region (for plotting only), 
    n = number of modes
    '''
    output_folder = './runs/jacobian_xspecies_comp/{}_{}/'.format(species, gamma_indx)
    os.makedirs(output_folder, exist_ok=True)

    ja = JacobianXSpecies()
    K=ja.load_jacobian(species=species)
    ja.get_eigen_decomp(species=species)
    
    # set simulation duration
    ja.timestep = timestep #ms
    ja.t = np.arange(0,T,ja.timestep)
    ja.nsteps = len(ja.t)

    t0 = time.perf_counter()
    E=ja.get_response_env2(gamma_indx=gamma_indx,j=j) # full envelope
        
    peaktime = np.zeros((E.shape[0],n+1)) # target region x #modes
    risetime = np.zeros((E.shape[0],n+1))
    decaytime = np.zeros((E.shape[0],n+1))
    peakvalue = np.zeros((E.shape[0],n+1))  
    peaktime[:,0], risetime[:,0], decaytime[:,0], peakvalue[:,0] = ja.get_timescales(E)

    elapsed_time = np.round( (time.perf_counter()-t0)/60, 2)
    print('{}/{}. Elapsed time {} min'.format(0,n, elapsed_time))
    for kk in range(n):
        k = (kk+1)*2 # count conjugate pairs
        #p = ja.reconstruct_response(j=j,k=k) 
        e = ja.reconstruct_envelope(gamma_indx=gamma_indx,j=j,k=k)
        peaktime[:,kk+1], risetime[:,kk+1], decaytime[:,kk+1], peakvalue[:,kk+1] = ja.get_timescales(e)
        
        

        elapsed_time = np.round( (time.perf_counter()-t0)/60, 2)
        print('{}/{}. Elapsed time {} min'.format(kk+1,n, elapsed_time))
        
    
    # peaktime, decaytime = target region x modes
    print('Saving data...')
    np.savez(output_folder+'eig_decomp_timescales_j_{}_n_{}.npz'.format(j,n), source_indx=j, num_modes=n, peaktime=peaktime, risetime=risetime, decaytime=decaytime, peakvalue=peakvalue)
    return

def modal_decomposition_two_source_regions(j=0,j2=180,n=4, T=1000, timestep=1, species='human', gamma_indx = 12):
    ''' Decompose response to eigmodes
    INPUT: j = source region, 
    i = target region (for plotting only), 
    n = number of modes
    '''
    output_folder = './runs/jacobian_xspecies_comp/{}_{}/'.format(species, gamma_indx)
    os.makedirs(output_folder, exist_ok=True)

    ja = JacobianXSpecies()
    K=ja.load_jacobian(species=species)
    ja.get_eigen_decomp(species=species)
    
    # set simulation duration
    ja.timestep = timestep #ms
    ja.t = np.arange(0,T,ja.timestep)
    ja.nsteps = len(ja.t)

    t0 = time.perf_counter()
    E = ja.get_response_env_two_source_regions(gamma_indx=gamma_indx,j=j,j2=j2) # full envelope

        
    peaktime = np.zeros((E.shape[0],n+1)) # target region x #modes
    risetime = np.zeros((E.shape[0],n+1))
    decaytime = np.zeros((E.shape[0],n+1))
    peakvalue = np.zeros((E.shape[0],n+1))  
    peaktime[:,0], risetime[:,0], decaytime[:,0], peakvalue[:,0] = ja.get_timescales(E)

    elapsed_time = np.round( (time.perf_counter()-t0)/60, 2)
    print('{}/{}. Elapsed time {} min'.format(0,n, elapsed_time))
    for kk in range(n):
        k = (kk+1)*2 # count conjugate pairs
        #p = ja.reconstruct_response(j=j,k=k) 
        e=ja.reconstruct_envelope_two_source_regions(gamma_indx=gamma_indx,j=j,j2=j2,k=k)

        peaktime[:,kk+1], risetime[:,kk+1], decaytime[:,kk+1], peakvalue[:,kk+1] = ja.get_timescales(e)

        elapsed_time = np.round( (time.perf_counter()-t0)/60, 2)
        print('{}/{}. Elapsed time {} min'.format(kk+1,n, elapsed_time))


    # peaktime, decaytime = target region x modes
    print('Saving data...')
    np.savez(output_folder+'eig_decomp_timescales_j_{}_j2_{}_n_{}.npz'.format(j,j2,n), source_indx=j,source_indx2=j2, num_modes=n, peaktime=peaktime, risetime=risetime, decaytime=decaytime, peakvalue=peakvalue)
    return
    
def plot_eigdecomp_timescales_pathways(pathway='visual', n=100, gamma_indx=12, species='human'):
    # plot timescales vs number of modes and vs region for the ventral and
    # dorsal pathways of a given modality (visual/somato/auditory); source
    # regions (0-based) and pathway dicts (1-based labels) from
    # subroutines2026oct/temp/auditory_pathway_regions.md
    output_folder = './runs/jacobian_xspecies_comp/{}_{}/'.format(species, gamma_indx)
    savefig_folder = output_folder+'{}_pathways/'.format(pathway)
    os.makedirs(savefig_folder, exist_ok=True)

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

    # load pre-computed timescales
    dat = np.load(output_folder+'eig_decomp_timescales_j_{}_j2_{}_n_{}.npz'.format(j,j2,n))

    #source_indx=j, num_modes=n, peaktime=peaktime, risetime=risetime, decaytime=decaytime, peakvalue=peakvalue)
    timescale = dat['decaytime']-dat['peaktime'] # dim = target region x mode
    
    #palette = ["#00202e","#003f5c","#2c4875","#8a508f","#bc5090","#ff6361","#ff8531","#ffa600","#ffd380"]
    #colors = iter(palette)
    # 9 lines in 1 plot is hard to distinguish...

    # reds = iter(["#ffcdd2", "#ef9a9a", "#e57373", "#ef5350", "#f44336", "#e53935", "#d32f2f", "#c62828", "#b71c1c"])
    # blues = iter(["#bbdefb", "#90caf9", "#64b5f6", "#42a5f5", "#2196f3", "#1e88e5", "#1976d2", "#1565c0", "#0d47a1"])

    num_modes = n
    x = np.arange(num_modes)+1

    plt.figure(figsize=(3.5*1.25,3*1.25))        
    for target_region in ventral_pathway:
        indx = np.array(ventral_pathway[target_region])-1
        y = timescale[indx, 1:num_modes+1].mean(0)
        #y = gaussian_filter1d(y, sigma=2)
        plt.loglog(x.astype(int),y)#, color=next(colors))
    plt.legend(list(ventral_pathway))
    #plt.xlim([1,1000])
    plt.xlabel('Number of modes')
    plt.ylabel('Timescale (ms)')
    plt.title('Ventral {} pathway'.format(pathway))
    plt.tight_layout()
    plt.savefig(savefig_folder+'timescale_vs_num_modes_{}_ventral.pdf'.format(pathway))
    
    #colors = iter(palette)
    plt.figure(figsize=(3.5*1.25,3*1.25))    
    for target_region in dorsal_pathway:
        indx = np.array(dorsal_pathway[target_region])-1
        y = timescale[indx, 1:num_modes+1].mean(0)
        #y = gaussian_filter1d(y, sigma=2)
        plt.loglog(x.astype(int),y)#,next(colors))
    plt.legend(list(dorsal_pathway))
    plt.xlabel('Number of modes')
    plt.ylabel('Timescale (ms)')
    #plt.xlim([1,1000])
    plt.title('Dorsal {} pathway'.format(pathway))
    plt.tight_layout()
    plt.savefig(savefig_folder+'timescale_vs_num_modes_{}_dorsal.pdf'.format(pathway))

    # plot timescales vs regions, and keep num of modes in different panels
    num_modes = 9
    x = list(ventral_pathway)
    if pathway=='visual':
        x[-2]='TGv/\nSTSv'
    plt.figure(figsize=(3.5,3*3))    
    for i in range(num_modes):
        plt.subplot(num_modes,1,i+1)
        y = []
        for target_region in ventral_pathway:
            indx = np.array(ventral_pathway[target_region])-1
            y.append(timescale[indx, i].mean(0))
        plt.plot(y,color='#35ad74')
        plt.plot(y,'o',color='#1d6b76')
        #plt.semilogy(y)
        #plt.semilogy(y,'o')
        plt.ylim([-20,650])
        if i==0:
            plt.title('all modes')
        else:
            plt.title('{} modes'.format(i))
        plt.xticks([])
    plt.xticks(range(len(x)),x)
    plt.ylabel('Timescale (ms)')
    plt.tight_layout()
    plt.savefig(savefig_folder+'timescale_vs_region_{}_ventral.pdf'.format(pathway))

    #num_modes = 6
    x = list(dorsal_pathway)
    if pathway=='visual':
        x[-1]='8Ad/\n46'
    plt.figure(figsize=(3.5,3*3))    
    for i in range(num_modes):
        plt.subplot(num_modes,1,i+1)
        y = []
        for target_region in dorsal_pathway:
            indx = np.array(dorsal_pathway[target_region])-1
            y.append(timescale[indx, i].mean(0))
        plt.plot(y,color='#d046a6')
        plt.plot(y,'o',color='#792b1f')
        plt.ylim([-20,650])
        if i==0:
            plt.title('all modes')
        else:
            plt.title('{} modes'.format(i))
        plt.xticks([])        
    plt.xticks(range(len(x)),x)
    plt.ylabel('Timescale (ms)')
    plt.tight_layout()
    plt.savefig(savefig_folder+'timescale_vs_region_{}_dorsal.pdf'.format(pathway))

def plot_eigdecomp_timescales_pathways_response_func(pathway='visual', num_modes=[0], n=10, T=1000, timestep=1, species='human', gamma_indx = 12):
    # plot the reconstructed response curves for the ventral and dorsal
    # pathways of a given modality (visual/somato/auditory): one figure per
    # pathway, one panel per region, plus one figure per region over modes;
    # source regions (0-based) and pathway dicts (1-based labels) from
    # subroutines2026oct/temp/auditory_pathway_regions.md
    output_folder = './runs/jacobian_xspecies_comp/{}_{}/'.format(species, gamma_indx)
    savefig_folder = output_folder+'{}_pathways/'.format(pathway)
    os.makedirs(savefig_folder, exist_ok=True)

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

    ja = JacobianXSpecies()
    K=ja.load_jacobian(species=species)
    ja.get_eigen_decomp(species=species)
    
    # set simulation duration
    ja.timestep = timestep #ms
    ja.t = np.arange(0,T,ja.timestep)
    ja.nsteps = len(ja.t)

    t0 = time.perf_counter()
    # all modes included
    E = ja.get_response_env_two_source_regions(gamma_indx=gamma_indx,j=j,j2=j2) # full envelope

    #n modes included
    response_env = np.zeros((E.shape[0],E.shape[1],n+1))
    response_env[:,:,0] = E            
    peaktime = np.zeros((E.shape[0],n+1)) # target region x #modes
    risetime = np.zeros((E.shape[0],n+1))
    decaytime = np.zeros((E.shape[0],n+1))
    peakvalue = np.zeros((E.shape[0],n+1))  
    peaktime[:,0], risetime[:,0], decaytime[:,0], peakvalue[:,0] = ja.get_timescales(E)
    elapsed_time = np.round( (time.perf_counter()-t0)/60, 2)
    print('{}/{}. Elapsed time {} min'.format(0,n, elapsed_time))    
    for kk in range(n):
        k = (kk+1)*2 # count conjugate pairs
        e=ja.reconstruct_envelope_two_source_regions(gamma_indx=gamma_indx,j=j,j2=j2,k=k)

        response_env[:,:,kk+1] = e
        peaktime[:,kk+1], risetime[:,kk+1], decaytime[:,kk+1], peakvalue[:,kk+1] = ja.get_timescales(e)
        
        elapsed_time = np.round( (time.perf_counter()-t0)/60, 2)
        print('{}/{}. Elapsed time {} min'.format(kk+1,n, elapsed_time))
        
    # plot the response curves for ventral and dorsal pathways
    for mm in num_modes:
        # ventral pathway
        plt.figure(figsize=(3.5,3*2))
        i=0
        for region_name, region_indx in ventral_pathway.items():
            i+=1
            region_indx = np.array(region_indx, dtype=int)-1
            e = response_env[region_indx,:,mm].mean(0, keepdims=True) #E.shape[0],E.shape[1],n+1)
            #e = e/e.max()
            t1, _, t2, ypeak = ja.get_timescales(e)

            plt.subplot(len(list(ventral_pathway)),1,i)
            plt.semilogx(ja.t, e.flatten(), lw=1.5, color='#1d6b76')
            plt.semilogx([t1,t2],[ypeak/2,ypeak/2],lw=2.5,color='gray')
            plt.ylim([0, ypeak*1.1])
            if i<len(list(ventral_pathway)):                
                plt.gca().spines[['top', 'right','bottom']].set_visible(False)                
                plt.tick_params(axis='x',which='both',bottom=False,labelbottom=False)
            else:
                plt.xlabel('Timescale (ms)')
                plt.gca().spines[['top', 'right']].set_visible(False)
            plt.legend([region_name],frameon=False,handlelength=0,handletextpad=0,markerfirst=False,loc='upper right')
            plt.xlim([1,1e4])            
            plt.tight_layout()            
        plt.savefig(savefig_folder+'reconstructed_response_{}_ventral__num_modes_{}.pdf'.format(pathway, mm))
        
        # dorsal pathway
        plt.figure(figsize=(3.5,3*2))
        i=0
        for region_name, region_indx in dorsal_pathway.items():
            i+=1
            region_indx = np.array(region_indx, dtype=int)-1
            e = response_env[region_indx,:,mm].mean(0, keepdims=True) #E.shape[0],E.shape[1],n+1)
            #e = e/e.max()
            t1, _, t2, ypeak = ja.get_timescales(e)

            plt.subplot(len(list(dorsal_pathway)),1,i)
            plt.semilogx(ja.t, e.flatten(), lw=1.5, color='#792b1f')
            plt.semilogx([t1,t2],[ypeak/2,ypeak/2],lw=2.5,color='gray')
            plt.ylim([0, ypeak*1.1])
            if i<len(list(dorsal_pathway)):                
                plt.gca().spines[['top', 'right','bottom']].set_visible(False)                
                plt.tick_params(axis='x',which='both',bottom=False,labelbottom=False)
            else:
                plt.xlabel('Timescale (ms)')
                plt.gca().spines[['top', 'right']].set_visible(False)
            plt.legend([region_name],frameon=False,handlelength=0,handletextpad=0,markerfirst=False,loc='upper right')
            plt.xlim([1,1e4])            
            plt.tight_layout()
        plt.savefig(savefig_folder+'reconstructed_response_{}_dorsal_num_modes_{}.pdf'.format(pathway, mm))
    
    # plot the response curves for a fixed region    
    #for region_name in ['MST','OFC']:
    for region_name in set(list(ventral_pathway)+list(dorsal_pathway)):
        if region_name in dorsal_pathway:
            region_indx = np.array(dorsal_pathway[region_name],dtype=int)-1
        elif region_name in ventral_pathway:
            region_indx = np.array(ventral_pathway[region_name],dtype=int)-1
        
        plt.figure(figsize=(3.5,3))
        for mm in range(n):
            e = response_env[region_indx,:,mm].mean(0, keepdims=True)
            e = e/e.max()
            plt.semilogx(ja.t, e.flatten(), lw=1.5)
        
        if region_name=='OFC':
            legend = ['{}'.format(mm) for mm in range(n)]
            legend[0] = 'all'
            plt.legend(legend, loc='upper right')        
        plt.xlim([1,1e4]) 
        plt.xlabel('Time (ms)')
        plt.ylabel('Normalized response (a.u.)')
        plt.title(region_name)
        plt.tight_layout()
        plt.savefig(savefig_folder+'reconstructed_response_{}_{}.pdf'.format(pathway, region_name.replace("/", "_")))
        
    
    return 

if __name__=='__main__':

    jobs = [10]

    if 0 in jobs:
        ja=JacobianXSpecies()
        #ja.load_jacobian()
        for s in ['human', 'monkey','mouse']:
            ja.get_eigen_decomp(species=s, flush=False)
        plot_eigenvals()
    if 1 in jobs:
        get_timescales_all(T=10000, timestep=1, species='mouse', gamma_indx = 12,  debug=True, flush=True)
        #get_timescales_all(T=10000, timestep=1, species='monkey', gamma_indx = 12,  debug=True, flush=True)
    if 2 in jobs:
        modal_decomposition(j=0,n=100, T=10000, timestep=1, species='human', gamma_indx = 11)

    gi=11
    if 5 in jobs:
        modal_decomposition_two_source_regions(j=0,j2=180,n=360, T=10000, timestep=1, species='human', gamma_indx = gi)
    if 9 in jobs:
        plot_eigdecomp_timescales_pathways(pathway='visual', n=360, gamma_indx=gi, species='human')
        plot_eigdecomp_timescales_pathways(pathway='somato', n=360, gamma_indx=gi, species='human')
        plot_eigdecomp_timescales_pathways(pathway='auditory', n=360, gamma_indx=gi, species='human')
    if 10 in jobs:
        plot_eigdecomp_timescales_pathways_response_func(pathway='visual', num_modes=[0,5,6], n=10, T=5000, timestep=1, species='human', gamma_indx = gi)
        plot_eigdecomp_timescales_pathways_response_func(pathway='somato', num_modes=[0,5,6], n=10, T=5000, timestep=1, species='human', gamma_indx = gi)
        plot_eigdecomp_timescales_pathways_response_func(pathway='auditory', num_modes=[0,5,6], n=10, T=5000, timestep=1, species='human', gamma_indx = gi)

