#!/usr/bin/env python3
"""
Itinerant orbital response vs chemical potential (μ dependence).
Generates data for 3 panels: Lr, Lφ, Lz at T=5K and T=300K.
Uses the 6-band velocity operator with commutator terms (Dx, Dy) for itinerant Lz.
Uses Boltzmann formula with convective current v_n * Lz_it_n.
Units: code units (e=1, ℏ=6.58e-16 eV·s, h_z=0.34 nm).
"""
import numpy as np
import pandas as pd
import sys
sys.path.insert(0, '/home/dcordova/double_helix')

from double_helix.parameters import get_all_parameters
from double_helix.hamiltonian import construct_hamiltonian_6band, construct_velocity_operator_6band
from scipy.integrate import trapezoid

# Physical constants (code units)
hbar_eVs = 6.582119569e-16  # eV·s
tau = 1.0e-12               # s
kB = 8.617333262e-5         # eV/K
spin_factor = 2

# For Lz_it calculation
PREF = 2.0 * 510998.95 / (197.327 ** 2)  # ~26.2472 1/(eV nm^2)
DEGEN_EPS = 1e-9


def compute_bond_vectors(params):
    g = params['geometry']
    a, dphi, h_z, phi0, z0 = g['a'], g['dphi'], g['h_z'], g['phi0'], g['z0']
    d_intra_1 = np.array([a * np.cos(dphi) - a, a * np.sin(dphi), h_z])
    d_intra_2 = np.array([a * np.cos(dphi + phi0) - a * np.cos(phi0),
                          a * np.sin(dphi + phi0) - a * np.sin(phi0), h_z])
    d_inter = np.array([a * np.cos(phi0) - a, a * np.sin(phi0), z0])
    return d_intra_1, d_intra_2, d_inter


def construct_intra_T(params):
    t = params['intra_hopping_eV']
    return np.array([
        [t['t_rr'],    t['t_rphi'],   t['t_rz']],
        [-t['t_rphi'], t['t_phiphi'], t['t_phiz']],
        [-t['t_rz'],   t['t_phiz'],   t['t_zz']]
    ], dtype=complex)


def construct_inter_T(params):
    t = params['inter_hopping_eV']
    return np.array([
        [t['t_out_rr'],   t['t_out_rphi'],   t['t_out_rz']],
        [t['t_out_phir'], t['t_out_phiphi'], t['t_out_phiz']],
        [t['t_out_zr'],   t['t_out_zphi'],   t['t_out_zz']]
    ], dtype=complex)


def construct_Dx_Dy_6band(k, params):
    h_z = params['geometry']['h_z']
    z0 = params['geometry']['z0']
    d_i1, d_i2, d_inter = compute_bond_vectors(params)
    T_intra = construct_intra_T(params)
    T_inter = construct_inter_T(params)
    ph_intra = np.exp(1j * k * h_z)
    ph_inter = np.exp(1j * k * z0)
    intra_comb = T_intra * ph_intra - T_intra.conj().T * np.conj(ph_intra)
    Dx = np.zeros((6, 6), dtype=complex)
    Dy = np.zeros((6, 6), dtype=complex)
    Dx[0:3, 0:3] = 1j * d_i1[0] * intra_comb
    Dy[0:3, 0:3] = 1j * d_i1[1] * intra_comb
    Dx[3:6, 3:6] = 1j * d_i2[0] * intra_comb
    Dy[3:6, 3:6] = 1j * d_i2[1] * intra_comb
    Dx[0:3, 3:6] = -1j * d_inter[0] * T_inter * np.conj(ph_inter)
    Dy[0:3, 3:6] = -1j * d_inter[1] * T_inter * np.conj(ph_inter)
    Dx[3:6, 0:3] = 1j * d_inter[0] * T_inter.conj().T * ph_inter
    Dy[3:6, 0:3] = 1j * d_inter[1] * T_inter.conj().T * ph_inter
    return Dx, Dy


def compute_itinerant_Lz_6band(k, params):
    H = construct_hamiltonian_6band(k, params)
    Dx, Dy = construct_Dx_Dy_6band(k, params)
    evals, evecs = np.linalg.eigh(H)
    idx = np.argsort(evals)
    evals, evecs = evals[idx], evecs[:, idx]
    Dx_b = evecs.conj().T @ Dx @ evecs
    Dy_b = evecs.conj().T @ Dy @ evecs
    Lz = np.zeros(6)
    for n in range(6):
        acc = 0.0
        for m in range(6):
            if m == n:
                continue
            dE = evals[m] - evals[n]
            if abs(dE) < DEGEN_EPS:
                continue
            acc += np.imag(Dx_b[n, m] * Dy_b[m, n]) / dE
        Lz[n] = PREF * acc
    return evals, Lz


def track_bands(params, k_grid):
    """Track bands continuously across BZ using eigenvector overlap."""
    N_k = len(k_grid)
    mid = N_k // 2
    
    evals_all = np.zeros((N_k, 6))
    v_n_all = np.zeros((N_k, 6))
    Lz_it_all = np.zeros((N_k, 6))
    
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
    _, Lz_it = compute_itinerant_Lz_6band(k0, params)
    Lz_it_all[mid] = Lz_it
    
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
        _, Lz_it = compute_itinerant_Lz_6band(k, params)
        Lz_it_all[i + 1] = Lz_it[new_order]
        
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
        _, Lz_it = compute_itinerant_Lz_6band(k, params)
        Lz_it_all[i - 1] = Lz_it[new_order]
        
        evecs_tracked = evecs
    
    return evals_all, v_n_all, Lz_it_all


def compute_response(evals_all, v_n_all, L_it_all, mu, T, dk):
    """Compute χ = -eτ/ℏ ∫ L_it v (-∂f/∂E) dk / h_z (code units)."""
    beta = 1.0 / (kB * T)
    total = 0.0
    for nu in range(6):
        f = 1.0 / (np.exp(np.clip(beta * (evals_all[:, nu] - mu), -100, 100)) + 1.0)
        df_dk = np.gradient(f, dk)
        df_dE = df_dk / v_n_all[:, nu]
        df_dE = np.where(np.abs(v_n_all[:, nu]) > 1e-12, df_dE, 0.0)
        integral = trapezoid(L_it_all[:, nu] * v_n_all[:, nu] * (-df_dE), dx=dk)
        total += integral
    return total


def main():
    params = get_all_parameters()
    h_z = params['geometry']['h_z']
    
    N_k = 4000
    k_grid = np.linspace(-np.pi/h_z, np.pi/h_z, N_k)
    dk = k_grid[1] - k_grid[0]
    
    print("Tracking bands across BZ (itinerant)...")
    evals_all, v_n_all, Lz_it_all = track_bands(params, k_grid)
    print("Band tracking complete.")
    
    # Verify symmetries
    print("Symmetry checks:")
    diff_L = Lz_it_all + Lz_it_all[::-1]
    print(f"  Lz_it: max|Lz(k)+Lz(-k)| = {np.max(np.abs(diff_L)):.2e}")
    diff_v = v_n_all + v_n_all[::-1]
    print(f"  v_n: max|v(k)+v(-k)| = {np.max(np.abs(diff_v)):.2e}")
    
    # Energy range for μ sweep
    E_min = np.min(evals_all) - 0.05
    E_max = np.max(evals_all) + 0.05
    mu_array = np.linspace(E_min, E_max, 1000)
    
    temperatures = [5.0, 300.0]
    results = {}
    
    prefactor = -spin_factor * tau / (2 * np.pi * hbar_eVs * h_z)
    
    for T in temperatures:
        print(f"Computing at T = {T} K...")
        chi_z = np.zeros(len(mu_array))
        
        for i, mu in enumerate(mu_array):
            if i % 100 == 0:
                print(f"  mu index {i}/{len(mu_array)}")
            chi_z[i] = compute_response(evals_all, v_n_all, Lz_it_all, mu, T, dk)
        
        chi_z *= prefactor
        results[f'chi_z_{T}K'] = chi_z
    
    # Save (only Lz for itinerant)
    df = pd.DataFrame({'mu': mu_array})
    for key, val in results.items():
        df[key] = val
    
    output_path = '/home/dcordova/double_helix/double_helix/data/itinerant_response_mu.csv'
    df.to_csv(output_path, index=False)
    print(f"Saved itinerant response μ sweep to {output_path}")
    
    for T in temperatures:
        chi_z = results[f'chi_z_{T}K']
        print(f"T={T}K: χ_Lz^it max={np.max(np.abs(chi_z)):.2e}")


if __name__ == '__main__':
    main()