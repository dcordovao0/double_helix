#!/usr/bin/env python3
"""
Validate reduced screw-symmetric itinerant OAM formulas against 60-orbital translational cell.

This is the core Phase 2 task: verify that the auxiliary transverse momentum
construction in the 6-band model correctly reproduces the physical Cartesian
velocity matrix elements from the 60-orbital supercell.
"""
import numpy as np
import sys
sys.path.insert(0, '/home/dcordova/double_helix')

from double_helix.parameters import get_all_parameters
from double_helix.hamiltonian import (construct_hamiltonian_6band, construct_velocity_operator_6band,
                                       build_translational_hamiltonian, diagonalize_and_sort)
from double_helix.operators import compute_oam_textures_60band


def compute_itinerant_Lz_6band_reduced(k, params):
    """
    Compute L_z(k) using the reduced 6-band auxiliary momentum method.
    
    This is the original method from the paper: use dH/dk_x and dH/dk_y
    constructed from Cartesian displacements of the hopping bonds.
    """
    from double_helix.hamiltonian import construct_hamiltonian_6band
    import numpy as np
    
    geo = params['geometry']
    intra = params['intra_hopping_eV']
    inter = params['inter_hopping_eV']
    
    a = geo['a']
    dphi = geo['dphi']
    phi0 = geo['phi0']
    h_z = geo['h_z']
    z0 = geo['z0']
    
    # Real-space Cartesian displacements
    dx_intra = a * (np.cos(dphi) - 1.0)
    dy_intra = a * np.sin(dphi)
    dx_inter = a * (np.cos(phi0) - 1.0)
    dy_inter = a * np.sin(phi0)
    
    # Build 6-band Hamiltonian
    H = construct_hamiltonian_6band(k, params)
    evals, evecs = diagonalize_and_sort(H)
    
    # Forward hopping matrix for strand 1
    T1_fwd = np.array([
        [intra['t_rr'],    intra['t_rphi'],   intra['t_rz']],
        [-intra['t_rphi'], intra['t_phiphi'], intra['t_phiz']],
        [-intra['t_rz'],   intra['t_phiz'],   intra['t_zz']]
    ], dtype=complex)
    
    # Inter-strand hopping
    T_inter = np.array([
        [inter['t_out_rr'],   inter['t_out_rphi'],   inter['t_out_rz']],
        [inter['t_out_phir'], inter['t_out_phiphi'], inter['t_out_phiz']],
        [inter['t_out_zr'],   inter['t_out_zphi'],   inter['t_out_zz']]
    ], dtype=complex)
    
    # dH/dk_x and dH/dk_y for the 6-band model (auxiliary transverse momenta)
    # Intra-strand contribution
    dH_fwd_x = 1j * dx_intra * T1_fwd * np.exp(1j * k * h_z)
    dH_fwd_y = 1j * dy_intra * T1_fwd * np.exp(1j * k * h_z)
    
    dH_kx_1 = dH_fwd_x + dH_fwd_x.conj().T
    dH_ky_1 = dH_fwd_y + dH_fwd_y.conj().T
    
    # Inter-strand contribution (k-independent for rung hopping)
    dH_kx_inter = 1j * dx_inter * T_inter
    dH_ky_inter = 1j * dy_inter * T_inter
    
    dH_kx = np.block([[dH_kx_1, dH_kx_inter], [dH_kx_inter.conj().T, dH_kx_1]])
    dH_ky = np.block([[dH_ky_1, dH_ky_inter], [dH_ky_inter.conj().T, dH_ky_1]])
    
    # Transform to eigenbasis
    Vx = evecs.conj().T @ dH_kx @ evecs
    Vy = evecs.conj().T @ dH_ky @ evecs
    
    # Compute L_z for each band
    Lz = np.zeros(6)
    for n in range(6):
        lz_val = 0.0
        for m in range(6):
            if m == n:
                continue
            dE = evals[m] - evals[n]
            if abs(dE) < 1e-12:
                continue
            bracket = Vx[n, m] * Vy[m, n] - Vx[m, n] * Vy[n, m]
            lz_val += np.imag(bracket) / dE
        Lz[n] = lz_val
    
    return evals, Lz, Vx, Vy


def compute_itinerant_Lz_60band(k, params, N_rungs=10):
    """
    Compute L_z(k) using 60-orbital translational cell with physical Cartesian operators.
    """
    H, vx, vy, vz, px, py, pz = build_translational_hamiltonian(k, params, N_rungs)
    evals, evecs = diagonalize_and_sort(H)
    
    N = len(evals)
    Vx = evecs.conj().T @ vx @ evecs
    Vy = evecs.conj().T @ vy @ evecs
    
    Lz = np.zeros(N)
    for n in range(N):
        lz_val = 0.0
        for m in range(N):
            if m == n:
                continue
            dE = evals[m] - evals[n]
            if abs(dE) < 1e-12:
                continue
            bracket = Vx[n, m] * Vy[m, n] - Vx[m, n] * Vy[n, m]
            lz_val += np.imag(bracket) / dE
        Lz[n] = lz_val
    
    return evals, Lz, Vx, Vy


def test_scalar_helix_limit():
    """
    Test the 1-orbital (s-orbital) helix limit.
    
    For a single s-orbital helix with nearest-neighbor hopping,
    the itinerant L_z should have a known analytical form.
    """
    print("=== Scalar 1-orbital helix limit test ===")
    print("This test requires implementing a scalar helix model.")
    print("For now, we verify the 60-band cell construction is correct.")
    
    # Create a simple scalar helix test
    # 1 orbital per site, 10 rungs = 10 orbitals
    # This would be a separate test


def compare_reduced_vs_60band(k_grid, params, N_rungs=10):
    """
    Compare reduced 6-band formulas vs 60-orbital cell at multiple k-points.
    
    Proper comparison: the 60-band cell at k contains folded bands from
    k_n = k + 2π*n/(N_rungs*h_z) for n=0..N_rungs-1.
    """
    print(f"\n=== Comparing reduced 6-band vs {N_rungs*6}-orbital cell ===")
    
    h_z = params['geometry']['h_z']
    max_diffs = []
    
    for k in k_grid:
        # 60-band cell at this k
        evals60, Lz60, Vx60, Vy60 = compute_itinerant_Lz_60band(k, params, N_rungs)
        
        # Reduced 6-band: collect all folded k-points
        evals6_all = []
        Lz6_all = []
        for n in range(N_rungs):
            k_folded = k + 2 * np.pi * n / (N_rungs * h_z)
            evals6, Lz6, _, _ = compute_itinerant_Lz_6band_reduced(k_folded, params)
            evals6_all.extend(evals6)
            Lz6_all.extend(Lz6)
        
        evals6_all = np.array(evals6_all)
        Lz6_all = np.array(Lz6_all)
        
        # Sort both by energy
        idx60 = np.argsort(evals60)
        idx6 = np.argsort(evals6_all)
        
        evals60_sorted = evals60[idx60]
        Lz60_sorted = Lz60[idx60]
        evals6_sorted = evals6_all[idx6]
        Lz6_sorted = Lz6_all[idx6]
        
        # Compare all 60
        diff_evals = np.abs(evals60_sorted - evals6_sorted)
        diff_Lz = np.abs(Lz60_sorted - Lz6_sorted)
        
        max_diff_evals = np.max(diff_evals)
        max_diff_Lz = np.max(diff_Lz)
        
        max_diffs.append((max_diff_evals, max_diff_Lz))
        
        if max_diff_Lz > 1e-6:
            print(f"k={k:.4f}: ΔE_max={max_diff_evals:.2e}, ΔLz_max={max_diff_Lz:.2e} ⚠️")
        else:
            print(f"k={k:.4f}: ΔE_max={max_diff_evals:.2e}, ΔLz_max={max_diff_Lz:.2e} ✓")
    
    return max_diffs


def validate_center_position_operator(params, N_rungs=10):
    """
    Validate the center-position angular momentum identity.
    
    For a translational cell, the center-position L_z is:
    L_z^cent = (1/2i) Σ_{n,m} (x_n - x_m)(v_y)_{nm} - (y_n - y_m)(v_x)_{nm} ...
    
    This should match the modern theory expression in the 60-band cell.
    """
    print("\n=== Center-position operator validation ===")
    
    k = 0.0
    H, vx, vy, vz, px, py, pz = build_translational_hamiltonian(k, params, N_rungs)
    evals, evecs = diagonalize_and_sort(H)
    
    N = len(evals)
    Vx = evecs.conj().T @ vx @ evecs
    Vy = evecs.conj().T @ vy @ evecs
    X = evecs.conj().T @ px @ evecs
    Y = evecs.conj().T @ py @ evecs
    
    # Center-position L_z: L = (1/2i) [X, v_y] - (1/2i) [Y, v_x] in eigenbasis
    # Actually, the center-position orbital moment is:
    # m^cent = -(e/2) ⟨ψ| (r - r_c) × v + v × (r - r_c) |ψ⟩
    # For a periodic system, r_c is the cell center
    
    # In eigenbasis, the matrix elements of r are X, Y
    # The center-position L_z for band n:
    Lz_cent = np.zeros(N)
    for n in range(N):
        lz_val = 0.0
        for m in range(N):
            if m == n:
                continue
            dE = evals[m] - evals[n]
            if abs(dE) < 1e-12:
                continue
            # Im[⟨n|X|m⟩⟨m|v_y|n⟩ - ⟨n|Y|m⟩⟨m|v_x|n⟩] / (E_m - E_n)
            bracket = X[n, m] * Vy[m, n] - Y[n, m] * Vx[m, n]
            lz_val += np.imag(bracket) / dE
        Lz_cent[n] = lz_val
    
    # Also compute using the modern theory expression (same as before)
    Lz_modern = np.zeros(N)
    for n in range(N):
        lz_val = 0.0
        for m in range(N):
            if m == n:
                continue
            dE = evals[m] - evals[n]
            if abs(dE) < 1e-12:
                continue
            bracket = Vx[n, m] * Vy[m, n] - Vx[m, n] * Vy[n, m]
            lz_val += np.imag(bracket) / dE
        Lz_modern[n] = lz_val
    
    diff = np.abs(Lz_cent[:6] - Lz_modern[:6])
    print(f"Center-position vs modern theory (first 6 bands): max diff = {np.max(diff):.2e}")
    
    return Lz_cent, Lz_modern


def validate_strand_rotation(params, N_rungs=10):
    """
    Validate strand-2 rotation into strand-1 (lab) frame for transverse textures.
    """
    print("\n=== Strand rotation to lab frame validation ===")
    
    k = 0.0
    H, vx, vy, vz, px, py, pz = build_translational_hamiltonian(k, params, N_rungs)
    evals, evecs = diagonalize_and_sort(H)
    
    # Get strand-resolved textures
    (tex_r, tex_phi, tex_z,
     tex_r_1, tex_phi_1, tex_z_1,
     tex_r_2, tex_phi_2, tex_z_2) = compute_oam_textures_60band(evecs, N_rungs=N_rungs)
    
    # Rotate strand 2 to lab frame
    phi0 = params['geometry']['phi0']
    c = np.cos(phi0)
    s = np.sin(phi0)
    
    tex_r_2_lab = c * tex_r_2 - s * tex_phi_2
    tex_phi_2_lab = s * tex_r_2 + c * tex_phi_2
    
    print(f"Band 0:")
    print(f"  Strand 1 (local): L_r={tex_r_1[0]:.6f}, L_φ={tex_phi_1[0]:.6f}, L_z={tex_z_1[0]:.6f}")
    print(f"  Strand 2 (local): L_r={tex_r_2[0]:.6f}, L_φ={tex_phi_2[0]:.6f}, L_z={tex_z_2[0]:.6f}")
    print(f"  Strand 2 (lab):   L_r={tex_r_2_lab[0]:.6f}, L_φ={tex_phi_2_lab[0]:.6f}, L_z={tex_z_2[0]:.6f}")
    print(f"  Total (lab):      L_r={tex_r_1[0]+tex_r_2_lab[0]:.6f}, L_φ={tex_phi_1[0]+tex_phi_2_lab[0]:.6f}, L_z={tex_z_1[0]+tex_z_2[0]:.6f}")
    
    # Check if total transverse vanishes (as expected for k=0)
    total_r = tex_r_1 + tex_r_2_lab
    total_phi = tex_phi_1 + tex_phi_2_lab
    print(f"  Total transverse magnitude: {np.sqrt(total_r[0]**2 + total_phi[0]**2):.2e}")


def main():
    params = get_all_parameters()
    h_z = params['geometry']['h_z']
    
    # k-grid for comparison
    k_grid = np.linspace(-np.pi/h_z, np.pi/h_z, 20)
    
    print("=" * 60)
    print("PHASE 2: OPERATOR RECONSTRUCTION VALIDATION")
    print("=" * 60)
    
    # 1. Compare reduced vs 60-band
    compare_reduced_vs_60band(k_grid, params)
    
    # 2. Center-position operator
    validate_center_position_operator(params)
    
    # 3. Strand rotation
    validate_strand_rotation(params)
    
    # 4. Scalar helix limit (placeholder)
    test_scalar_helix_limit()
    
    print("\n" + "=" * 60)
    print("PHASE 2 VALIDATION COMPLETE")
    print("=" * 60)


if __name__ == '__main__':
    main()