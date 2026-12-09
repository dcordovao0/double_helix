"""
Hamiltonian construction for the double-helix model.

Includes:
- 6-band screw-symmetric Hamiltonian (2 strands × 3 orbitals)
- 60-orbital translational supercell (10 rungs × 6 orbitals)
"""
import numpy as np
from typing import Dict


def construct_hamiltonian_6band(k: float, params: Dict) -> np.ndarray:
    """
    Construct 6×6 momentum-space Hamiltonian for double helix.
    
    Basis ordering: [r1, φ1, z1, r2, φ2, z2]
    Screw symmetry: H(k) = H_1(k) ⊕ H_2(k) + T_inter
    
    Args:
        k: momentum along helix axis (1/nm)
        params: parameter dictionary from parameters.get_all_parameters()
    
    Returns:
        6×6 complex Hermitian matrix
    """
    h_z = params['geometry']['h_z']
    intra = params['intra_hopping_eV']
    inter = params['inter_hopping_eV']
    onsite = params['on_site_eV']
    
    # k-dependent on-site energies (intra-strand hopping)
    eps_1_r_k = onsite['eps_1_r'] + 2 * intra['t_rr'] * np.cos(k * h_z)
    eps_1_phi_k = onsite['eps_1_phi'] + 2 * intra['t_phiphi'] * np.cos(k * h_z)
    eps_1_z_k = onsite['eps_1_z'] + 2 * intra['t_zz'] * np.cos(k * h_z)
    
    eps_2_r_k = onsite['eps_2_r'] + 2 * intra['t_rr'] * np.cos(k * h_z)
    eps_2_phi_k = onsite['eps_2_phi'] + 2 * intra['t_phiphi'] * np.cos(k * h_z)
    eps_2_z_k = onsite['eps_2_z'] + 2 * intra['t_zz'] * np.cos(k * h_z)
    
    # Chiral mixing terms (sin/cos factors from SK derivation)
    gamma_rphi_k = 2 * intra['t_rphi'] * np.sin(k * h_z)
    gamma_rz_k = 2 * intra['t_rz'] * np.sin(k * h_z)
    gamma_phiz_k = 2 * intra['t_phiz'] * np.cos(k * h_z)
    
    # Strand 1 block
    H1_k = np.array([
        [eps_1_r_k,          1j * gamma_rphi_k, 1j * gamma_rz_k],
        [-1j * gamma_rphi_k, eps_1_phi_k,       gamma_phiz_k],
        [-1j * gamma_rz_k,   gamma_phiz_k,      eps_1_z_k]
    ], dtype=complex)
    
    # Strand 2 block (same intra-strand hoppings, different on-site)
    H2_k = np.array([
        [eps_2_r_k,          1j * gamma_rphi_k, 1j * gamma_rz_k],
        [-1j * gamma_rphi_k, eps_2_phi_k,       gamma_phiz_k],
        [-1j * gamma_rz_k,   gamma_phiz_k,      eps_2_z_k]
    ], dtype=complex)
    
    # Inter-strand coupling (k-independent for rung coupling)
    T_inter = np.array([
        [inter['t_out_rr'],   inter['t_out_rphi'],   inter['t_out_rz']],
        [inter['t_out_phir'], inter['t_out_phiphi'], inter['t_out_phiz']],
        [inter['t_out_zr'],   inter['t_out_zphi'],   inter['t_out_zz']]
    ], dtype=complex)
    
    # Full 6×6 Hamiltonian
    H = np.block([[H1_k, T_inter], [T_inter.conj().T, H2_k]])
    
    # Verify Hermiticity
    assert np.allclose(H, H.conj().T), "Hamiltonian is not Hermitian!"
    
    return H


def construct_velocity_operator_6band(k: float, params: Dict) -> np.ndarray:
    """
    Construct velocity operator v_z = (1/ℏ) ∂H/∂k in 6-band basis.
    
    For screw-symmetric Hamiltonian, derivative is analytical.
    """
    h_z = params['geometry']['h_z']
    intra = params['intra_hopping_eV']
    onsite = params['on_site_eV']
    
    # Derivatives of on-site energies
    deps_1_r_k = -2 * intra['t_rr'] * h_z * np.sin(k * h_z)
    deps_1_phi_k = -2 * intra['t_phiphi'] * h_z * np.sin(k * h_z)
    deps_1_z_k = -2 * intra['t_zz'] * h_z * np.sin(k * h_z)
    
    deps_2_r_k = -2 * intra['t_rr'] * h_z * np.sin(k * h_z)
    deps_2_phi_k = -2 * intra['t_phiphi'] * h_z * np.sin(k * h_z)
    deps_2_z_k = -2 * intra['t_zz'] * h_z * np.sin(k * h_z)
    
    # Derivatives of chiral mixing
    dgamma_rphi_k = 2 * intra['t_rphi'] * h_z * np.cos(k * h_z)
    dgamma_rz_k = 2 * intra['t_rz'] * h_z * np.cos(k * h_z)
    dgamma_phiz_k = -2 * intra['t_phiz'] * h_z * np.sin(k * h_z)
    
    dH1_k = np.array([
        [deps_1_r_k,          1j * dgamma_rphi_k, 1j * dgamma_rz_k],
        [-1j * dgamma_rphi_k, deps_1_phi_k,       dgamma_phiz_k],
        [-1j * dgamma_rz_k,   dgamma_phiz_k,      deps_1_z_k]
    ], dtype=complex)
    
    dH2_k = np.array([
        [deps_2_r_k,          1j * dgamma_rphi_k, 1j * dgamma_rz_k],
        [-1j * dgamma_rphi_k, deps_2_phi_k,       dgamma_phiz_k],
        [-1j * dgamma_rz_k,   dgamma_phiz_k,      deps_2_z_k]
    ], dtype=complex)
    
    # Inter-strand is k-independent (no derivative)
    dT_inter = np.zeros((3, 3), dtype=complex)
    
    dH = np.block([[dH1_k, dT_inter], [dT_inter, dH2_k]])
    
    return dH  # v_z = dH/dk (ℏ=1 in our units)


def build_translational_hamiltonian(k: float, params: Dict, N_rungs: int = 10) -> tuple:
    """
    Build 60-orbital translational supercell Hamiltonian (10 rungs × 6 orbitals).
    
    For B-DNA with 36° twist, 10 base pairs = 360° = full translational period.
    This allows physical Cartesian position/velocity operators.
    
    Args:
        k: momentum in reduced zone scheme (1/nm)
        params: parameter dictionary
        N_rungs: number of base pairs in supercell (default 10)
    
    Returns:
        H_60: 60×60 Hamiltonian
        pos_z: 60×60 physical z-position operator (diagonal)
        pos_x, pos_y: 60×60 physical x,y position operators
    """
    h_z = params['geometry']['h_z']
    a = params['geometry']['a']
    dphi = params['geometry']['dphi']
    phi0 = params['geometry']['phi0']
    z0 = params['geometry']['z0']
    intra = params['intra_hopping_eV']
    inter = params['inter_hopping_eV']
    onsite = params['on_site_eV']
    
    N_orb = 6 * N_rungs
    H = np.zeros((N_orb, N_orb), dtype=complex)
    
    # Physical positions for each orbital
    pos_z = np.zeros(N_orb)
    pos_x = np.zeros(N_orb)
    pos_y = np.zeros(N_orb)
    
    # Build site positions and on-site blocks
    for n in range(N_rungs):
        # Strand 1 position
        phi1 = n * dphi
        z1 = n * h_z
        x1 = a * np.cos(phi1)
        y1 = a * np.sin(phi1)
        
        # Strand 2 position
        phi2 = n * dphi + phi0
        z2 = n * h_z + z0
        x2 = a * np.cos(phi2)
        y2 = a * np.sin(phi2)
        
        base_idx = 6 * n
        
        # Position operators (diagonal in orbital basis)
        for orb in range(3):
            pos_z[base_idx + orb] = z1
            pos_x[base_idx + orb] = x1
            pos_y[base_idx + orb] = y1
            pos_z[base_idx + 3 + orb] = z2
            pos_x[base_idx + 3 + orb] = x2
            pos_y[base_idx + 3 + orb] = y2
        
        # On-site energies for this rung
        H1_diag = np.array([onsite['eps_1_r'], onsite['eps_1_phi'], onsite['eps_1_z']])
        H2_diag = np.array([onsite['eps_2_r'], onsite['eps_2_phi'], onsite['eps_2_z']])
        
        H[base_idx:base_idx+3, base_idx:base_idx+3] = np.diag(H1_diag)
        H[base_idx+3:base_idx+6, base_idx+3:base_idx+6] = np.diag(H2_diag)
        
        # Inter-strand coupling within rung
        T_inter = np.array([
            [inter['t_out_rr'],   inter['t_out_rphi'],   inter['t_out_rz']],
            [inter['t_out_phir'], inter['t_out_phiphi'], inter['t_out_phiz']],
            [inter['t_out_zr'],   inter['t_out_zphi'],   inter['t_out_zz']]
        ], dtype=complex)
        
        H[base_idx:base_idx+3, base_idx+3:base_idx+6] = T_inter
        H[base_idx+3:base_idx+6, base_idx:base_idx+3] = T_inter.conj().T
    
    # Intra-strand hopping between adjacent rungs
    T1_fwd = np.array([
        [intra['t_rr'],    intra['t_rphi'],   intra['t_rz']],
        [-intra['t_rphi'], intra['t_phiphi'], intra['t_phiz']],
        [-intra['t_rz'],   intra['t_phiz'],   intra['t_zz']]
    ], dtype=complex)
    
    for n in range(N_rungs):
        n_next = (n + 1) % N_rungs
        phase = np.exp(1j * k * h_z)  # Bloch phase for translation by h_z
        
        base_n = 6 * n
        base_next = 6 * n_next
        
        # Strand 1 forward hopping
        H[base_n:base_n+3, base_next:base_next+3] += T1_fwd * phase
        H[base_next:base_next+3, base_n:base_n+3] += T1_fwd.conj().T * np.conj(phase)
        
        # Strand 2 forward hopping (same intra-strand hoppings)
        H[base_n+3:base_n+6, base_next+3:base_next+6] += T1_fwd * phase
        H[base_next+3:base_next+6, base_n+3:base_n+6] += T1_fwd.conj().T * np.conj(phase)
    
    # Position operators as diagonal matrices
    pos_z_mat = np.diag(pos_z)
    pos_x_mat = np.diag(pos_x)
    pos_y_mat = np.diag(pos_y)
    
    # Velocity operators v = (i/ℏ)[H, r] (with ℏ=1)
    v_x = 1j * (H @ pos_x_mat - pos_x_mat @ H)
    v_y = 1j * (H @ pos_y_mat - pos_y_mat @ H)
    v_z = 1j * (H @ pos_z_mat - pos_z_mat @ H)
    
    return H, v_x, v_y, v_z, pos_x_mat, pos_y_mat, pos_z_mat


def diagonalize_and_sort(H: np.ndarray) -> tuple:
    """Diagonalize Hermitian matrix and return sorted eigenvalues/eigenvectors."""
    evals, evecs = np.linalg.eigh(H)
    idx = np.argsort(evals)
    return evals[idx], evecs[:, idx]


if __name__ == '__main__':
    from .parameters import get_all_parameters
    
    params = get_all_parameters()
    
    # Test 6-band Hamiltonian
    print("=== 6-band Hamiltonian test ===")
    for k in [0.0, np.pi/params['geometry']['h_z']]:
        H = construct_hamiltonian_6band(k, params)
        evals, _ = diagonalize_and_sort(H)
        print(f"k={k:.4f}: eigenvalues = {evals}")
    
    # Test 60-orbital supercell
    print("\n=== 60-orbital supercell test ===")
    H60, vx, vy, vz, px, py, pz = build_translational_hamiltonian(0.0, params, N_rungs=10)
    print(f"H60 shape: {H60.shape}")
    print(f"Hermitian: {np.allclose(H60, H60.conj().T)}")
    evals60, _ = diagonalize_and_sort(H60)
    print(f"Eigenvalue range: [{evals60[0]:.4f}, {evals60[-1]:.4f}] eV")