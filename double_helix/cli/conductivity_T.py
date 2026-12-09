#!/usr/bin/env python3
"""
Compute second-order (quadratic) orbital current response vs temperature (T dependence).
Computes sigma^(2)(T) at fixed chemical potential that maximizes response.
Uses Boltzmann formula with full conventional current J = 1/2{v_z, L_α}.
Units: code units (e=1, ℏ=6.58e-16 eV·s, h_z=0.34 nm).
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

# Physical constants (code units)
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
    evecs_tracked = evecs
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


def compute_conductivity_at_mu(evals_all, v_n_all, L_all, mu, T, dk):
    """Compute sigma^(2) at fixed mu and T using Boltzmann formula."""
    beta = 1.0 / (kB * T)
    total = 0.0
    for nu in range(6):
        f = 1.0 / (np.exp(np.clip(beta * (evals_all[:, nu] - mu), -100, 100)) + 1.0)
        d2f_dk2 = np.gradient(np.gradient(f, dk), dk)
        # Band current kernel j = v * L
        j = v_n_all[:, nu] * L_all[:, nu]
        # sigma = (e*tau/hbar)^2 * (1/2πh_z) * ∫ f * d²j/dk² dk
        integral = trapezoid(f * d2f_dk2, dx=dk)
        total += integral
    return total


def main():
    global hbar_eVs, tau, kB, spin_factor
    hbar_eVs = 6.582119569e-16  # eV·s
    tau = 1.0e-12               # s
    kB = 8.617333262e-5         # eV/K
    spin_factor = 2
    e_charge = 1.0
    
    params = get_all_parameters()
    h_z = params['geometry']['h_z']
    
    N_k = 4000
    k_grid = np.linspace(-np.pi/h_z, np.pi/h_z, N_k)
    dk = k_grid[1] - k_grid[0]
    
    print("Tracking bands across BZ...")
    evals_all, v_n_all, L_r_all, L_phi_all, L_z_all = track_bands(params, k_grid)
    print("Band tracking complete.")
    
    # Load μ sweep data to find optimal μ for each component
    mu_sweep = pd.read_csv('/home/dcordova/double_helix/double_helix/data/atomic_response_mu.csv')
    mu_grid = mu_sweep['mu'].values
    chi_r_5K = mu_sweep['chi_r_5.0K'].values
    chi_phi_5K = mu_sweep['chi_phi_5.0K'].values
    chi_z_5K = mu_sweep['chi_z_5.0K'].values
    
    mu_opt_r = mu_grid[np.argmax(np.abs(chi_r_5K))]
    mu_opt_phi = mu_grid[np.argmax(np.abs(chi_phi_5K))]
    mu_opt_z = mu_grid[np.argmax(np.abs(chi_z_5K))]
    
    print(f"Optimal μ: Lr={mu_opt_r:.4f}, Lphi={mu_opt_phi:.4f}, Lz={mu_opt_z:.4f}")
    
    # Temperature array
    T_array = np.linspace(1.0, 300.0, 100)
    dk = k_grid[1] - k_grid[0]
    
    # Prefactor for conductivity: (eτ/ℏ)² * (1/2πh_z) * spin_factor
    prefactor = spin_factor * ((e_charge * tau) / hbar_eVs)**2 / (2 * np.pi * h_z)
    
    sigma_r_T = np.zeros(len(T_array))
    sigma_phi_T = np.zeros(len(T_array))
    sigma_z_T = np.zeros(len(T_array))
    
    for i, T in enumerate(T_array):
        if i % 10 == 0:
            print(f"  T index {i}/{len(T_array)}")
        
        sigma_r_T[i] = compute_conductivity_at_mu(evals_all, v_n_all, L_r_all, mu_opt_r, T, dk) * prefactor
        sigma_phi_T[i] = compute_conductivity_at_mu(evals_all, v_n_all, L_phi_all, mu_opt_phi, T, dk) * prefactor
        sigma_z_T[i] = compute_conductivity_at_mu(evals_all, v_n_all, L_z_all, mu_opt_z, T, dk) * prefactor
    
    # Save atomic conductivity T sweep
    df_at = pd.DataFrame({'T': T_array, 'sigma_r': sigma_r_T, 'sigma_phi': sigma_phi_T, 'sigma_z': sigma_z_T})
    df_at.to_csv('/home/dcordova/double_helix/double_helix/data/atomic_conductivity_T.csv', index=False)
    print("Saved atomic conductivity T sweep to atomic_conductivity_T.csv")
    
    print(f"Atomic: sigma_r max={np.max(np.abs(sigma_r_T)):.2e}, sigma_phi max={np.max(np.abs(sigma_phi_T)):.2e}, sigma_z max={np.max(np.abs(sigma_z_T)):.2e}")
    
    # For itinerant, we would need the itinerant Lz texture
    print("\nNote: Itinerant conductivity T-sweep requires itinerant Lz texture at each T.")
    print("This requires the full itinerant velocity operator calculation at each T.")


if __name__ == '__main__':
    main()