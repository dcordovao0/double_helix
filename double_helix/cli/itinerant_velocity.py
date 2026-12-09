#!/usr/bin/env python3
"""
Itinerant orbital angular momentum (IOAMT) L_z(k) for the asymmetric B-DNA
double helix, evaluated on the 6-band screw-symmetric Hamiltonian.

Implements thesis Eq. (Lz_it_double_helix):

    L_{z,n}(k) = (2 m_e / g_L hbar) * sum_{m!=n}
                 Im[ <u_n|D_x|u_m> <u_m|D_y|u_n> ] / (E_m - E_n)

with D_x, D_y the transverse generating derivatives (Eqs. Dx_exact, Dy_exact),
i.e. each hopping weighted by its Cartesian x/y displacement and Bloch phase.

This replaces the previous 60-orbital supercell path, which applied a uniform
phase exp(i k h_z) to every bond of a 10-rung cell. That built a flux ring
rather than a translational supercell, folding 10 copies of the bands into the
same zone and producing spurious crossings -> rapid oscillations/leaps.
"""
import numpy as np
import pandas as pd
import sys

sys.path.insert(0, '/home/dcordova/double_helix')
from double_helix.parameters import get_all_parameters
from double_helix.hamiltonian import construct_hamiltonian_6band

# ---------------------------------------------------------------------------
# Units: express L_z in units of hbar.
# 2 m_e / hbar^2 = 2 m_e c^2 / (hbar c)^2
#                = 2 * 510998.95 eV / (197.327 eV nm)^2
#                = 26.2472 1/(eV nm^2)
# (energies in eV, lengths in nm -> dimensionless L_z/hbar)
# ---------------------------------------------------------------------------
PREF = 2.0 * 510998.95 / (197.327 ** 2)     # ~26.2472 1/(eV nm^2), g_L = 1
DEGEN_EPS = 1e-9                             # eV, skip near-degenerate denominators


def compute_bond_vectors(params):
    """
    Lab-frame bond displacement vectors for the representative cell (n=0).

    Returns:
        d_intra_1 : strand 1, rung 0 -> rung 1
        d_intra_2 : strand 2, rung 0 -> rung 1
        d_inter   : strand 1 -> strand 2 at the same rung
    All in nm. z-components carry h_z (intra) and z0 (inter).
    """
    g = params['geometry']
    a, dphi, h_z, phi0, z0 = g['a'], g['dphi'], g['h_z'], g['phi0'], g['z0']

    d_intra_1 = np.array([
        a * np.cos(dphi) - a,
        a * np.sin(dphi),
        h_z
    ])

    d_intra_2 = np.array([
        a * np.cos(dphi + phi0) - a * np.cos(phi0),
        a * np.sin(dphi + phi0) - a * np.sin(phi0),
        h_z
    ])

    d_inter = np.array([
        a * np.cos(phi0) - a,
        a * np.sin(phi0),
        z0
    ])

    return d_intra_1, d_intra_2, d_inter


def construct_intra_T(params):
    """
    Intra-strand hopping matrix T (strand n -> strand n+1), same for both
    helices, in the local (r, phi, z) basis. Matches the block used in
    construct_hamiltonian_6band, i.e.
        H_mu(k) = E_mu + T e^{ik h_z} + T^dagger e^{-ik h_z}.
    """
    t = params['intra_hopping_eV']
    return np.array([
        [t['t_rr'],    t['t_rphi'],   t['t_rz']],
        [-t['t_rphi'], t['t_phiphi'], t['t_phiz']],
        [-t['t_rz'],   t['t_phiz'],   t['t_zz']]
    ], dtype=complex)


def construct_inter_T(params):
    """
    Inter-strand hopping matrix T_inter (rung coupling). In the 6x6
    Hamiltonian the (1,2) block is T_inter and the (2,1) block is
    T_inter^dagger.
    """
    t = params['inter_hopping_eV']
    return np.array([
        [t['t_out_rr'],   t['t_out_rphi'],   t['t_out_rz']],
        [t['t_out_phir'], t['t_out_phiphi'], t['t_out_phiz']],
        [t['t_out_zr'],   t['t_out_zphi'],   t['t_out_zz']]
    ], dtype=complex)


def construct_Dx_Dy_6band(k, params):
    """
    Build the 6x6 transverse generating derivatives D_x(k), D_y(k).

    For each hopping process with displacement d and amplitude t(d) e^{ik d_z},
        [D_alpha]_{ab} = i * sum_d d_alpha * t_ab(d) * e^{ik d_z}.

    Intra-strand: forward hop (T, +d_intra, phase e^{+ik h_z}) and backward
    hop (T^dagger, -d_intra, phase e^{-ik h_z}) combine into
        i d_alpha ( T e^{ik h_z} - T^dagger e^{-ik h_z} ).
    Strand 1 and strand 2 use the SAME T but DIFFERENT lab-frame displacements
    (their backbones sit at different azimuths), so they are weighted separately.

    Inter-strand: (1,2) block hops strand2->strand1 with displacement -d_inter;
    (2,1) block hops strand1->strand2 with displacement +d_inter. Both carry
    the z-shear phase e^{ik z0}.
    """
    h_z = params['geometry']['h_z']
    z0 = params['geometry']['z0']
    d_i1, d_i2, d_inter = compute_bond_vectors(params)

    T_intra = construct_intra_T(params)
    T_inter = construct_inter_T(params)

    ph_intra = np.exp(1j * k * h_z)
    ph_inter = np.exp(1j * k * z0)

    # Antisymmetric intra-strand combination (anti-Hermitian -> i*it = Hermitian)
    intra_comb = T_intra * ph_intra - T_intra.conj().T * np.conj(ph_intra)

    Dx = np.zeros((6, 6), dtype=complex)
    Dy = np.zeros((6, 6), dtype=complex)

    # Strand 1 intra-strand block
    Dx[0:3, 0:3] = 1j * d_i1[0] * intra_comb
    Dy[0:3, 0:3] = 1j * d_i1[1] * intra_comb

    # Strand 2 intra-strand block (same T, rotated displacement)
    Dx[3:6, 3:6] = 1j * d_i2[0] * intra_comb
    Dy[3:6, 3:6] = 1j * d_i2[1] * intra_comb

    # Inter-strand blocks
    # (1,2): hop strand2 -> strand1, displacement -d_inter, phase e^{-ik z0}
    Dx[0:3, 3:6] = -1j * d_inter[0] * T_inter * np.conj(ph_inter)
    Dy[0:3, 3:6] = -1j * d_inter[1] * T_inter * np.conj(ph_inter)
    # (2,1): hop strand1 -> strand2, displacement +d_inter, phase e^{+ik z0}
    Dx[3:6, 0:3] = 1j * d_inter[0] * T_inter.conj().T * ph_inter
    Dy[3:6, 0:3] = 1j * d_inter[1] * T_inter.conj().T * ph_inter

    # Sanity checks: D_x, D_y must be Hermitian generators
    assert np.allclose(Dx, Dx.conj().T, atol=1e-12), "D_x is not Hermitian"
    assert np.allclose(Dy, Dy.conj().T, atol=1e-12), "D_y is not Hermitian"

    return Dx, Dy


def compute_itinerant_Lz_6band(k, params):
    """
    Evaluate L_z(k) for all six bands using the modern-theory / k.p expression.
    Returns (evals, Lz) with Lz in units of hbar.
    """
    H = construct_hamiltonian_6band(k, params)
    Dx, Dy = construct_Dx_Dy_6band(k, params)

    evals, evecs = np.linalg.eigh(H)
    idx = np.argsort(evals)
    evals, evecs = evals[idx], evecs[:, idx]

    # Interband matrix elements in the band basis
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


def main():
    params = get_all_parameters()
    h_z = params['geometry']['h_z']

    # Screw Brillouin zone for the 6-band model: one period h_z
    N_k = 600
    k_grid = np.linspace(-np.pi / h_z, np.pi / h_z, N_k)

    print("Computing itinerant L_z(k) via 6-band screw Hamiltonian (D_x, D_y)...")
    all_evals = []
    all_Lz = []
    for i, k in enumerate(k_grid):
        if i % 50 == 0:
            print(f"  k index {i}/{N_k}")
        evals, Lz = compute_itinerant_Lz_6band(k, params)
        all_evals.append(evals)
        all_Lz.append(Lz)

    all_evals = np.array(all_evals)
    all_Lz = np.array(all_Lz)

    df = pd.DataFrame({'k': k_grid})
    for n in range(6):
        df[f'E_{n+1}'] = all_evals[:, n]
        df[f'Lz_{n+1}'] = all_Lz[:, n]

    output_path = '/home/dcordova/double_helix/double_helix/data/itinerant_Lz.csv'
    df.to_csv(output_path, index=False)
    print(f"Saved itinerant L_z to {output_path}")

    for n in range(6):
        print(f"Band {n+1}: L_z range = "
              f"[{np.min(all_Lz[:, n]):.4f}, {np.max(all_Lz[:, n]):.4f}] hbar")

    # Time-reversal self-check: L_z(k) must be odd in k for each band.
    # Compare L_z(k) with -L_z(-k) on the mirrored grid.
    if N_k % 2 == 0:
        mid = N_k // 2
        odd_err = np.max(np.abs(all_Lz[:mid] + all_Lz[mid:][::-1]))
        print(f"TR odd-parity check max|Lz(k)+Lz(-k)| = {odd_err:.3e} hbar")


if __name__ == '__main__':
    main()