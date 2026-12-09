#!/usr/bin/env python3
"""
Atomic orbital response vs chemical potential (μ dependence).
Generates data for 3 panels: Lr, Lφ, Lz at T=5K and T=300K.
Uses the unified parameter module with z0=0.015.
Uses Boltzmann formula with convective current v_n L_nn and band tracking.
Units: code units (e=1, ℏ=6.58e-16 eV·s, h_z=0.34 nm).
"""
import numpy as np
import pandas as pd
import sys
sys.path.insert(0, '/home/dcordova/double_helix')

from double_helix.parameters import get_all_parameters
from double_helix.hamiltonian import construct_hamiltonian_6band, construct_velocity_operator_6band
from double_helix.operators import get_oam_matrices_6x6
from scipy.integrate import trapezoid

# Physical constants (code units)
hbar_eVs = 6.582119569e-16  # eV·s
tau = 1.0e-12               # s
kB = 8.617333262e-5         # eV/K
spin_factor = 2


def fermi_dirac(E, mu, T):
    if T == 0:
        return (E < mu).astype(float)
    x = (E - mu) / (kB * T)
    x = np.clip(x, -100, 100)
    return 1.0 / (np.exp(x) + 1.0)


def track_bands(params, k_grid):
    """Track bands continuously across BZ using eigenvector overlap."""
    N_k = len(k_grid)
    mid = N_k // 2
    
    evals_all = np.zeros((N_k, 6))
    v_n_all = np.zeros((N_k, 6))
    L_r_all = np.zeros((N_k, 6))
    L_phi_all = np.zeros((N_k, 6))
    L_z_all = np.zeros((N_k, 6))
    
    # Start at k=0
    k0 = k_grid[mid]
    H = construct_hamiltonian_6band(k0, params)
    v_z = construct_velocity_operator_6band(k0, params)
    evals, evecs = np.linalg.eigh(H)
    idx = np.argsort(evals)
    evals = evals[idx]
    evecs = evecs[:, idx]
    
    evals_all[mid] = evals
    v_n_all[mid] = np.diag(evecs.conj().T @ v_z @ evecs).real
    L_r_all[mid] = np.diag(evecs.conj().T @ get_oam_matrices_6x6()[0] @ evecs).real
    L_phi_all[mid] = np.diag(evecs.conj().T @ get_oam_matrices_6x6()[1] @ evecs).real
    L_z_all[mid] = np.diag(evecs.conj().T @ get_oam_matrices_6x6()[2] @ evecs).real
    
    evecs_tracked = evecs
    
    # Track to the right
    for i in range(mid, N_k - 1):
        k = k_grid[i + 1]
        H = construct_hamiltonian_6band(k, params)
        v_z = construct_velocity_operator_6band(k, params)
        evals, evecs = np.linalg.eigh(H)
        
        overlap = np.abs(evecs_tracked.conj().T @ evecs)**2
        new_order = []
        used = set()
        for old_idx in range(6):
            best_new = np.argmax([overlap[old_idx, j] if j not in used else -1 for j in range(6)])
            new_order.append(best_new)
            used.add(best_new)
        
        evals = evals[new_order]
        evecs = evecs[:, new_order]
        
        evals_all[i + 1] = evals
        v_n_all[i + 1] = np.diag(evecs.conj().T @ v_z @ evecs).real
        L_r_all[i + 1] = np.diag(evecs.conj().T @ get_oam_matrices_6x6()[0] @ evecs).real
        L_phi_all[i + 1] = np.diag(evecs.conj().T @ get_oam_matrices_6x6()[1] @ evecs).real
        L_z_all[i + 1] = np.diag(evecs.conj().T @ get_oam_matrices_6x6()[2] @ evecs).real
        
        evecs_tracked = evecs
    
    # Track to the left
    evecs_tracked = evecs  # at k=0
    for i in range(mid, 0, -1):
        k = k_grid[i - 1]
        H = construct_hamiltonian_6band(k, params)
        v_z = construct_velocity_operator_6band(k, params)
        evals, evecs = np.linalg.eigh(H)
        
        overlap = np.abs(evecs_tracked.conj().T @ evecs)**2
        new_order = []
        used = set()
        for old_idx in range(6):
            best_new = np.argmax([overlap[old_idx, j] if j not in used else -1 for j in range(6)])
            new_order.append(best_new)
            used.add(best_new)
        
        evals = evals[new_order]
        evecs = evecs[:, new_order]
        
        evals_all[i - 1] = evals
        v_n_all[i - 1] = np.diag(evecs.conj().T @ v_z @ evecs).real
        L_r_all[i - 1] = np.diag(evecs.conj().T @ get_oam_matrices_6x6()[0] @ evecs).real
        L_phi_all[i - 1] = np.diag(evecs.conj().T @ get_oam_matrices_6x6()[1] @ evecs).real
        L_z_all[i - 1] = np.diag(evecs.conj().T @ get_oam_matrices_6x6()[2] @ evecs).real
        
        evecs_tracked = evecs
    
    return evals_all, v_n_all, L_r_all, L_phi_all, L_z_all


def compute_response(evals_all, v_n_all, L_all, mu, T, dk):
    """Compute χ = -eτ/ℏ ∫ L v (-∂f/∂E) dk / h_z (code units)."""
    beta = 1.0 / (kB * T)
    total = 0.0
    for nu in range(6):
        f = 1.0 / (np.exp(np.clip(beta * (evals_all[:, nu] - mu), -100, 100)) + 1.0)
        df_dk = np.gradient(f, dk)
        df_dE = df_dk / v_n_all[:, nu]
        # Replace NaN/Inf where v_n ≈ 0
        df_dE = np.where(np.abs(v_n_all[:, nu]) > 1e-12, df_dE, 0.0)
        integral = trapezoid(L_all[:, nu] * v_n_all[:, nu] * (-df_dE), dx=dk)
        total += integral
    return total


def main():
    params = get_all_parameters()
    h_z = params['geometry']['h_z']
    
    # k-grid
    N_k = 4000
    k_grid = np.linspace(-np.pi/h_z, np.pi/h_z, N_k)
    dk = k_grid[1] - k_grid[0]
    
    print("Tracking bands across BZ...")
    evals_all, v_n_all, L_r_all, L_phi_all, L_z_all = track_bands(params, k_grid)
    print("Band tracking complete.")
    
    # Verify symmetries
    print("Symmetry checks:")
    for name, L in [('L_r', L_r_all), ('L_φ', L_phi_all), ('L_z', L_z_all)]:
        diff = L - L[::-1]
        print(f"  {name}: max|L(k)-L(-k)| = {np.max(np.abs(diff)):.2e}")
    diff_v = v_n_all + v_n_all[::-1]
    print(f"  v_n: max|v(k)+v(-k)| = {np.max(np.abs(diff_v)):.2e}")
    
    # Energy range for μ sweep
    E_min = np.min(evals_all) - 0.05
    E_max = np.max(evals_all) + 0.05
    mu_array = np.linspace(E_min, E_max, 1000)
    
    # μ sweep at T=5K and 300K
    temperatures = [5.0, 300.0]
    results = {}
    
    prefactor = -spin_factor * tau / (2 * np.pi * hbar_eVs * h_z)
    
    for T in temperatures:
        print(f"Computing at T = {T} K...")
        chi_r = np.zeros(len(mu_array))
        chi_phi = np.zeros(len(mu_array))
        chi_z = np.zeros(len(mu_array))
        
        for i, mu in enumerate(mu_array):
            if i % 100 == 0:
                print(f"  mu index {i}/{len(mu_array)}")
            
            chi_r[i] = compute_response(evals_all, v_n_all, L_r_all, mu, T, dk)
            chi_phi[i] = compute_response(evals_all, v_n_all, L_phi_all, mu, T, dk)
            chi_z[i] = compute_response(evals_all, v_n_all, L_z_all, mu, T, dk)
        
        chi_r *= prefactor
        chi_phi *= prefactor
        chi_z *= prefactor
        
        results[f'chi_r_{T}K'] = chi_r
        results[f'chi_phi_{T}K'] = chi_phi
        results[f'chi_z_{T}K'] = chi_z
    
    # Save
    df = pd.DataFrame({'mu': mu_array})
    for key, val in results.items():
        df[key] = val
    
    output_path = '/home/dcordova/double_helix/double_helix/data/atomic_response_mu.csv'
    df.to_csv(output_path, index=False)
    print(f"Saved atomic response μ sweep to {output_path}")
    
    for T in temperatures:
        chi_r = results[f'chi_r_{T}K']
        chi_phi = results[f'chi_phi_{T}K']
        chi_z = results[f'chi_z_{T}K']
        print(f"T={T}K: χ_Lr max={np.max(np.abs(chi_r)):.2e}, χ_Lφ max={np.max(np.abs(chi_phi)):.2e}, χ_Lz max={np.max(np.abs(chi_z)):.2e}")


if __name__ == '__main__':
    main()