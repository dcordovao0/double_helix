#!/usr/bin/env python3
"""
Compute second-order (quadratic) itinerant orbital current response vs chemical potential (μ dependence).
Computes sigma^(2)(μ) at fixed temperature.
Uses 6-band velocity operator with commutator terms (Dx, Dy) for itinerant Lz.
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
PREF = 2.0 * 510998.95 / (197.327 ** 2)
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


def compute_conductivity_at_mu(evals_all, v_n_all, L_it_all, mu, T, dk):
    """Compute sigma^(2) at fixed mu and T using Boltzmann formula."""
    beta = 1.0 / (kB * T)
    total = 0.0
    for nu in range(6):
        f = 1.0 / (np.exp(np.clip(beta * (evals_all[:, nu] - mu), -100, 100)) + 1.0)
        d2f_dk2 = np.gradient(np.gradient(f, dk), dk)
        # Band current kernel j = v * L_it
        j = v_n_all[:, nu] * L_it_all[:, nu]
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
    
    print("Tracking bands across BZ (itinerant)...")
    evals_all, v_n_all, Lz_it_all = track_bands(params, k_grid)
    print("Band tracking complete.")
    
    # Temperature fixed at 5K for low-T sweep
    T = 5.0
    dk = k_grid[1] - k_grid[0]
    
    # Prefactor for conductivity: (eτ/ℏ)² * (1/2πh_z) * spin_factor
    prefactor = spin_factor * ((e_charge * tau) / hbar_eVs)**2 / (2 * np.pi * h_z)
    
    # μ sweep from -4.65 to -3.5 eV (covering the band structure)
    mu_grid = np.linspace(-4.65, -3.5, 200)
    
    sigma_z_mu = np.zeros(len(mu_grid))
    
    for i, mu in enumerate(mu_grid):
        if i % 20 == 0:
            print(f"  mu index {i}/{len(mu_grid)}")
        
        sigma_z_mu[i] = compute_conductivity_at_mu(evals_all, v_n_all, Lz_it_all, mu, T, dk) * prefactor
    
    # Save itinerant conductivity μ sweep
    df_it = pd.DataFrame({'mu': mu_grid, 'sigma_z': sigma_z_mu})
    df_it.to_csv('/home/dcordova/double_helix/double_helix/data/itinerant_conductivity_mu.csv', index=False)
    print("Saved itinerant conductivity μ sweep to itinerant_conductivity_mu.csv")
    
    print(f"Itinerant: sigma_z max={np.max(np.abs(sigma_z_mu)):.2e}")
    
    # Plot for quick visualization
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    fig, ax = plt.subplots(1, 1, figsize=(6, 4))
    ax.plot(mu_grid, sigma_z_mu, 'k-', linewidth=1.5)
    ax.set_xlabel('Chemical potential (eV)')
    ax.set_ylabel(r'$\sigma^{(2),\mathrm{it}}_z$ (a.u.)')
    ax.grid(True, alpha=0.3)
    ax.set_title('Itinerant quadratic conductivity vs μ (T=5K)')
    
    plt.tight_layout()
    plt.savefig('/home/dcordova/double_helix/Figures/fig_itinerant_conductivity_mu.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('/home/dcordova/double_helix/Figures/fig_itinerant_conductivity_mu.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved figure to Figures/fig_itinerant_conductivity_mu.pdf")


if __name__ == '__main__':
    main()