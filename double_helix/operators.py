"""
Orbital angular momentum operators and conventional current operator.

Defines explicit 6×6 matrices for L_r, L_φ, L_z in right-handed real-p convention.
Implements full conventional current J = ½{v_z, L_α} including interband terms.
"""
import numpy as np
from typing import Tuple, Dict


def get_oam_matrices_3x3_real_p() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return 3×3 OAM matrices for a single strand in real-p basis (r, φ, z).
    
    Right-handed cylindrical basis: r̂ × φ̂ = ẑ
    Real p-orbital basis: p_r, p_φ, p_z
    
    In Cartesian (x, y, z):
        L_x = iℏ [[0, 0, 0], [0, 0, -1], [0, 1, 0]]
        L_y = iℏ [[0, 0, 1], [0, 0, 0], [-1, 0, 0]]
        L_z = iℏ [[0, -1, 0], [1, 0, 0], [0, 0, 0]]
    
    Transform to cylindrical (r, φ, z) at φ=0:
        p_r = p_x, p_φ = p_y, p_z = p_z
        L_r = L_x, L_φ = L_y, L_z = L_z
    
    With ℏ=1:
        L_r = i [[0, 0, 0], [0, 0, -1], [0, 1, 0]]
        L_φ = i [[0, 0, 1], [0, 0, 0], [-1, 0, 0]]
        L_z = i [[0, -1, 0], [1, 0, 0], [0, 0, 0]]
    
    Returns:
        L_r_3, L_phi_3, L_z_3 as 3×3 complex matrices (ℏ=1)
    """
    L_r_3 = 1j * np.array([[0, 0, 0],
                           [0, 0, -1],
                           [0, 1, 0]], dtype=complex)
    
    L_phi_3 = 1j * np.array([[0, 0, 1],
                             [0, 0, 0],
                             [-1, 0, 0]], dtype=complex)
    
    L_z_3 = 1j * np.array([[0, -1, 0],
                           [1, 0, 0],
                           [0, 0, 0]], dtype=complex)
    
    return L_r_3, L_phi_3, L_z_3


def get_oam_matrices_6x6() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return 6×6 OAM matrices for double helix in basis [r1, φ1, z1, r2, φ2, z2].
    
    Block-diagonal: each strand has same 3×3 matrices.
    """
    L_r_3, L_phi_3, L_z_3 = get_oam_matrices_3x3_real_p()
    I_2 = np.eye(2, dtype=complex)
    
    L_r = np.kron(I_2, L_r_3)
    L_phi = np.kron(I_2, L_phi_3)
    L_z = np.kron(I_2, L_z_3)
    
    return L_r, L_phi, L_z


def verify_commutation_relations(L_r: np.ndarray, L_phi: np.ndarray, L_z: np.ndarray,
                                  tol: float = 1e-12) -> bool:
    """
    Verify [L_α, L_β] = i ε_{αβγ} L_γ for 6×6 matrices.
    
    With ℏ=1: [L_r, L_φ] = i L_z, [L_φ, L_z] = i L_r, [L_z, L_r] = i L_φ
    """
    comm_r_phi = L_r @ L_phi - L_phi @ L_r
    comm_phi_z = L_phi @ L_z - L_z @ L_phi
    comm_z_r = L_z @ L_r - L_r @ L_z
    
    ok = True
    if not np.allclose(comm_r_phi, 1j * L_z, atol=tol):
        print(f"FAIL: [L_r, L_φ] = {comm_r_phi[0,1]:.2e}, expected i L_z")
        ok = False
    if not np.allclose(comm_phi_z, 1j * L_r, atol=tol):
        print(f"FAIL: [L_φ, L_z] = {comm_phi_z[0,1]:.2e}, expected i L_r")
        ok = False
    if not np.allclose(comm_z_r, 1j * L_phi, atol=tol):
        print(f"FAIL: [L_z, L_r] = {comm_z_r[0,1]:.2e}, expected i L_φ")
        ok = False
    
    if ok:
        print("✓ Commutation relations verified: [L_α, L_β] = i ε_{αβγ} L_γ")
    return ok


def verify_test_states():
    """Verify OAM matrix elements against elementary test states."""
    L_r_3, L_phi_3, L_z_3 = get_oam_matrices_3x3_real_p()
    
    # Test states in (r, φ, z) basis
    p_r = np.array([1, 0, 0], dtype=complex)
    p_phi = np.array([0, 1, 0], dtype=complex)
    p_z = np.array([0, 0, 1], dtype=complex)
    
    # L_z |p_r> = i |p_φ>, L_z |p_φ> = -i |p_r>
    Lz_pr = L_z_3 @ p_r
    Lz_pphi = L_z_3 @ p_phi
    
    print("=== Test state verification (3×3) ===")
    print(f"L_z |p_r> = {Lz_pr}  (expected: i|p_φ> = [0, i, 0])")
    print(f"L_z |p_φ> = {Lz_pphi}  (expected: -i|p_r> = [-i, 0, 0])")
    
    # L_r |p_φ> = -i |p_z>, L_r |p_z> = i |p_φ>
    Lr_pphi = L_r_3 @ p_phi
    Lr_pz = L_r_3 @ p_z
    print(f"L_r |p_φ> = {Lr_pphi}  (expected: -i|p_z> = [0, 0, -i])")
    print(f"L_r |p_z> = {Lr_pz}  (expected: i|p_φ> = [0, i, 0])")
    
    # L_φ |p_z> = i |p_r>, L_φ |p_r> = -i |p_z>
    Lphi_pz = L_phi_3 @ p_z
    Lphi_pr = L_phi_3 @ p_r
    print(f"L_φ |p_z> = {Lphi_pz}  (expected: i|p_r> = [i, 0, 0])")
    print(f"L_φ |p_r> = {Lphi_pr}  (expected: -i|p_z> = [0, 0, -i])")
    
    # Expectation values for real orbitals should be zero
    for name, state in [('p_r', p_r), ('p_φ', p_phi), ('p_z', p_z)]:
        for L_name, L in [('L_r', L_r_3), ('L_φ', L_phi_3), ('L_z', L_z_3)]:
            expval = np.real(np.vdot(state, L @ state))
            print(f"⟨{name}|{L_name}|{name}⟩ = {expval:.2e} (expected 0 for real orbitals)")


def conventional_current_matrix(v_z: np.ndarray, L_alpha: np.ndarray,
                                 eigvecs: np.ndarray) -> np.ndarray:
    """
    Compute full conventional current matrix J^{(L_α)} = ½{v_z, L_α} in eigenbasis.
    
    J_{nn} = ½ ⟨n|{v_z, L_α}|n⟩ = v_n ⟨L_α⟩_n + Re Σ_{m≠n} (v_z)_{nm} (L_α)_{mn}
    
    Args:
        v_z: velocity operator in original basis (6×6 or 60×60)
        L_alpha: OAM operator in original basis (same size)
        eigvecs: eigenvectors as columns (unitary matrix)
    
    Returns:
        Diagonal elements J_{nn} in eigenbasis (band-resolved current)
    """
    # Transform to eigenbasis
    v_z_eig = eigvecs.conj().T @ v_z @ eigvecs
    L_alpha_eig = eigvecs.conj().T @ L_alpha @ eigvecs
    
    # Anticommutator in eigenbasis
    anticomm = 0.5 * (v_z_eig @ L_alpha_eig + L_alpha_eig @ v_z_eig)
    
    # Diagonal elements are the band-resolved conventional currents
    J_diag = np.real(np.diag(anticomm))
    
    return J_diag


def convective_current(v_n: np.ndarray, L_alpha_nn: np.ndarray) -> np.ndarray:
    """
    Convective approximation: J_conv = v_n(k) ⟨L_α⟩_n
    
    Args:
        v_n: band velocities (1D array)
        L_alpha_nn: diagonal OAM textures (1D array)
    
    Returns:
        Convective current (1D array)
    """
    return v_n * L_alpha_nn


def compute_oam_textures(eigvecs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute ⟨L_r⟩, ⟨L_φ⟩, ⟨L_z⟩ for each band from eigenvectors.
    
    Args:
        eigvecs: 6×6 or 60×60 eigenvector matrix (columns = states)
    
    Returns:
        tex_r, tex_phi, tex_z: expectation values for each band
    """
    L_r, L_phi, L_z = get_oam_matrices_6x6()
    N_bands = eigvecs.shape[1]
    
    tex_r = np.zeros(N_bands)
    tex_phi = np.zeros(N_bands)
    tex_z = np.zeros(N_bands)
    
    for n in range(N_bands):
        state = eigvecs[:, n]
        tex_r[n] = np.real(np.vdot(state, L_r @ state))
        tex_phi[n] = np.real(np.vdot(state, L_phi @ state))
        tex_z[n] = np.real(np.vdot(state, L_z @ state))
    
    return tex_r, tex_phi, tex_z


def compute_oam_textures_60band(eigvecs: np.ndarray, N_rungs: int = 10) -> Tuple:
    """
    Compute OAM textures for 60-orbital supercell.
    
    Returns strand-resolved and total textures.
    """
    # 60×60 OAM matrices (block diagonal, same 3×3 for each site)
    L_r_3, L_phi_3, L_z_3 = get_oam_matrices_3x3_real_p()
    I_N = np.eye(N_rungs, dtype=complex)
    I_2 = np.eye(2, dtype=complex)
    
    L_r_60 = np.kron(I_N, np.kron(I_2, L_r_3))
    L_phi_60 = np.kron(I_N, np.kron(I_2, L_phi_3))
    L_z_60 = np.kron(I_N, np.kron(I_2, L_z_3))
    
    N_bands = eigvecs.shape[1]
    tex_r = np.zeros(N_bands)
    tex_phi = np.zeros(N_bands)
    tex_z = np.zeros(N_bands)
    
    # Strand-resolved
    tex_r_1 = np.zeros(N_bands)
    tex_phi_1 = np.zeros(N_bands)
    tex_z_1 = np.zeros(N_bands)
    tex_r_2 = np.zeros(N_bands)
    tex_phi_2 = np.zeros(N_bands)
    tex_z_2 = np.zeros(N_bands)
    
    for n in range(N_bands):
        state = eigvecs[:, n]
        tex_r[n] = np.real(np.vdot(state, L_r_60 @ state))
        tex_phi[n] = np.real(np.vdot(state, L_phi_60 @ state))
        tex_z[n] = np.real(np.vdot(state, L_z_60 @ state))
        
        # Strand 1 (orbitals 0,1,2, 6,7,8, ...)
        strand1_mask = np.zeros(60, dtype=bool)
        strand2_mask = np.zeros(60, dtype=bool)
        for rung in range(N_rungs):
            strand1_mask[6*rung:6*rung+3] = True
            strand2_mask[6*rung+3:6*rung+6] = True
        
        psi_1 = state.copy()
        psi_1[~strand1_mask] = 0
        psi_2 = state.copy()
        psi_2[~strand2_mask] = 0
        
        norm_1 = np.real(np.vdot(psi_1, psi_1))
        norm_2 = np.real(np.vdot(psi_2, psi_2))
        
        if norm_1 > 1e-12:
            tex_r_1[n] = np.real(np.vdot(psi_1, L_r_60 @ psi_1)) / norm_1
            tex_phi_1[n] = np.real(np.vdot(psi_1, L_phi_60 @ psi_1)) / norm_1
            tex_z_1[n] = np.real(np.vdot(psi_1, L_z_60 @ psi_1)) / norm_1
        
        if norm_2 > 1e-12:
            tex_r_2[n] = np.real(np.vdot(psi_2, L_r_60 @ psi_2)) / norm_2
            tex_phi_2[n] = np.real(np.vdot(psi_2, L_phi_60 @ psi_2)) / norm_2
            tex_z_2[n] = np.real(np.vdot(psi_2, L_z_60 @ psi_2)) / norm_2
    
    return (tex_r, tex_phi, tex_z,
            tex_r_1, tex_phi_1, tex_z_1,
            tex_r_2, tex_phi_2, tex_z_2)


def rotate_strand2_to_strand1_frame(tex_r_2: np.ndarray, tex_phi_2: np.ndarray,
                                      phi0: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Rotate strand-2 local (r, φ) components into strand-1 (lab) frame.
    
    Strand 2 is rotated by φ0 relative to strand 1.
    In lab frame: L_r^lab = cos(φ0) L_r^local - sin(φ0) L_φ^local
                  L_φ^lab = sin(φ0) L_r^local + cos(φ0) L_φ^local
    
    Args:
        tex_r_2, tex_phi_2: strand-2 local textures
        phi0: groove offset angle (radians)
    
    Returns:
        tex_r_2_lab, tex_phi_2_lab: rotated to lab frame
    """
    c = np.cos(phi0)
    s = np.sin(phi0)
    tex_r_2_lab = c * tex_r_2 - s * tex_phi_2
    tex_phi_2_lab = s * tex_r_2 + c * tex_phi_2
    return tex_r_2_lab, tex_phi_2_lab


if __name__ == '__main__':
    # Test OAM matrices
    L_r, L_phi, L_z = get_oam_matrices_6x6()
    verify_commutation_relations(L_r, L_phi, L_z)
    verify_test_states()
    
    print("\n=== 6×6 matrix shapes ===")
    print(f"L_r: {L_r.shape}, L_φ: {L_phi.shape}, L_z: {L_z.shape}")
    print(f"L_r block diag: {np.allclose(L_r[:3,:3], L_r[3:,3:])}")