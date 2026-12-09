#!/usr/bin/env python3
"""
Compute second-order (quadratic) orbital current response with CORRECTED prefactor.

CORRECTED FORMULA:
σ^(2)_{L_α} = (eτ/ℏ)² * (1/2πh_z) * ∫ f(k) d²J/dk² dk

where J = ½{v_z, L_α} = conventional current
"""
import numpy as np
import pandas as pd
import sys
sys.path.insert(0, '/home/dcordova/double_helix')

from double_helix.parameters import get_all_parameters
from double_helix.hamiltonian import (construct_hamiltonian_6band,
                                       construct_velocity_operator_6band,
                                       diagonalize_and_sort)
from double_helix.operators import (get_oam_matrices_6x6,
                                     conventional_current_matrix)
from scipy.integrate import trapezoid


# Physical constants
hbar_eVs = 6.582119569e-16  # eV·s
e_charge = 1.0              # elementary charge
tau = 1.0e-12               # s
kB = 8.617333262e-5         # eV/K
spin_factor = 2


def fermi_dirac(E, mu, T):
    if T == 0:
        return (E < mu).astype(float)
    x = (E - mu) / (kB * T)
    x = np.clip(x, -100, 100)
    return 1.0 / (np.exp(x) + 1.0)


def main():
    params = get_all_parameters()
    h_z = params['geometry']['h_z']
    
    N_k = 2000
    k_grid = np.linspace(-np.pi/h_z, np.pi/h_z, N_k)
    dk = k_grid[1] - k_grid[0]
    
    # Energy range
    evals_min, evals_max = 1e9, -1e9
    for k in np.linspace(-np.pi/h_z, np.pi/h_z, 200):
        H = construct_hamiltonian_6band(k, params)
        evals = np.linalg.eigvalsh(H)
        evals_min = min(evals_min, np.min(evals))
        evals_max = max(evals_max, np.max(evals))
    E_min, E_max = evals_min - 0.05, evals_max + 0.05
    
    # Dense mu array with focus on band edges
    mu_dense = []
    for k in np.linspace(-np.pi/h_z, np.pi/h_z, 100):
        H = construct_hamiltonian_6band(k, params)
        evals = np.sort(np.linalg.eigvalsh(H))
        for nu in range(6):
            mu_dense.append(np.linspace(evals[nu] - 0.02, evals[nu] + 0.02, 15))
    mu_sparse = np.linspace(E_min - 0.1, E_max + 0.1, 100)
    mu_array = np.unique(np.sort(np.concatenate(mu_dense + [mu_sparse])))
    print(f"mu array size: {len(mu_array)}")
    
    # Precompute J matrices at all k-points
    print("Precomputing J matrices...")
    L_r, L_phi, L_z = get_oam_matrices_6x6()
    
    J_r_all = np.zeros((N_k, 6))
    J_phi_all = np.zeros((N_k, 6))
    J_z_all = np.zeros((N_k, 6))
    evals_all = np.zeros((N_k, 6))
    
    for i, k in enumerate(k_grid):
        H = construct_hamiltonian_6band(k, params)
        v_z = construct_velocity_operator_6band(k, params)
        evals, evecs = diagonalize_and_sort(H)
        evals_all[i, :] = evals
        
        J_r_all[i, :] = conventional_current_matrix(v_z, L_r, evecs)
        J_phi_all[i, :] = conventional_current_matrix(v_z, L_phi, evecs)
        J_z_all[i, :] = conventional_current_matrix(v_z, L_z, evecs)
    
    temperatures = [5.0, 300.0]
    results = {}
    
    for T in temperatures:
        print(f"Computing quadratic response at T = {T} K...")
        # CORRECTED PREFACTOR: (eτ/ℏ)² * (1/2πh_z) * spin_factor
        prefactor = spin_factor * ((e_charge * tau) / hbar_eVs)**2 / (2 * np.pi * h_z)
        
        J_r = np.zeros(len(mu_array))
        J_phi = np.zeros(len(mu_array))
        J_z = np.zeros(len(mu_array))
        
        for i, mu in enumerate(mu_array):
            if i % 20 == 0:
                print(f"  mu index {i}/{len(mu_array)}")
            
            f_all = fermi_dirac(evals_all, mu, T)
            
            for nu in range(6):
                d2_J_r = np.gradient(np.gradient(J_r_all[:, nu], dk), dk)
                d2_J_phi = np.gradient(np.gradient(J_phi_all[:, nu], dk), dk)
                d2_J_z = np.gradient(np.gradient(J_z_all[:, nu], dk), dk)
                J_r[i] += trapezoid(f_all[:, nu] * d2_J_r, dx=dk)
                J_phi[i] += trapezoid(f_all[:, nu] * d2_J_phi, dx=dk)
                J_z[i] += trapezoid(f_all[:, nu] * d2_J_z, dx=dk)
            
            J_r[i] *= prefactor
            J_phi[i] *= prefactor
            J_z[i] *= prefactor
        
        results[f'J_r_{T}K'] = J_r
        results[f'J_phi_{T}K'] = J_phi
        results[f'J_z_{T}K'] = J_z
        
        # Also save τ² separately (same since we only compute τ²)
        results[f'J_r_tau2_{T}K'] = J_r.copy()
        results[f'J_phi_tau2_{T}K'] = J_phi.copy()
        results[f'J_z_tau2_{T}K'] = J_z.copy()
    
    df = pd.DataFrame({'Chemical_Potential_eV': mu_array})
    for key, val in results.items():
        df[key] = val
    
    output_path = '/home/dcordova/double_helix/double_helix/data/quadratic_response.csv'
    df.to_csv(output_path, index=False)
    print(f"Saved quadratic response to {output_path}")
    
    for T in temperatures:
        J_r = results[f'J_r_{T}K']
        J_phi = results[f'J_phi_{T}K']
        J_z = results[f'J_z_{T}K']
        print(f"T={T}K: J_L_r max={np.max(np.abs(J_r)):.2e}, J_L_φ max={np.max(np.abs(J_phi)):.2e}, J_L_z max={np.max(np.abs(J_z)):.2e}")


def fermi_dirac(E, mu, T):
    if T == 0:
        return (E < mu).astype(float)
    x = (E - mu) / (kB * T)
    x = np.clip(x, -100, 100)
    return 1.0 / (np.exp(x) + 1.0)


if __name__ == '__main__':
    main()