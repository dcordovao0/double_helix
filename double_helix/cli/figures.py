#!/usr/bin/env python3
"""
Generate all figures for the revised manuscript.
Figure formatting:
- Band energies only with legend
- Response figures: no legends, no titles
- (a),(b),(c) labels in top-left INSIDE the plot
- Energy x-limits [-4.51, -3.69] eV
- Atomic textures/response: 3 panels vertical
- Itinerant: only Lz component
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys
sys.path.insert(0, '/home/dcordova/double_helix')

from double_helix.parameters import get_all_parameters
from double_helix.hamiltonian import (construct_hamiltonian_6band, 
                                       construct_velocity_operator_6band,
                                       build_translational_hamiltonian,
                                       diagonalize_and_sort)
from double_helix.operators import (get_oam_matrices_6x6, compute_oam_textures,
                                     compute_oam_textures_60band,
                                     conventional_current_matrix,
                                     rotate_strand2_to_strand1_frame)
from scipy.integrate import trapezoid

# Physical constants
hbar_eVs = 6.582119569e-16
e_charge = 1.0
tau = 1.0e-12
kB = 8.617333262e-5
spin_factor = 2

params = get_all_parameters()
h_z = params['geometry']['h_z']

# Color scheme for bands
band_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']

# Energy limits for response figures
EMIN, EMAX = -4.51, -3.69

def fermi_dirac(E, mu, T):
    if T == 0:
        return (E < mu).astype(float)
    x = (E - mu) / (kB * T)
    x = np.clip(x, -100, 100)
    return 1.0 / (np.exp(x) + 1.0)


def add_panel_label(ax, label, loc='upper left'):
    """Add (a), (b), (c) label in top-left INSIDE the plot."""
    ax.text(0.02, 0.98, f'({label})', transform=ax.transAxes,
            fontsize=12, fontweight='bold', va='top', ha='left')


# ============================================================
# FIGURE 1: Band structure (with legend, no title)
# ============================================================
def generate_figure1():
    print("Generating Figure 1: Band structure...")
    N_k = 400
    k_array = np.linspace(-np.pi/h_z, np.pi/h_z, N_k)
    bands = np.zeros((N_k, 6))
    
    for i, k in enumerate(k_array):
        H = construct_hamiltonian_6band(k, params)
        evals, _ = diagonalize_and_sort(H)
        bands[i, :] = evals
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 3.5))
    
    # Panel (a): Lower energy bands (ν=1,2)
    for nu in range(2):
        ax1.plot(k_array, bands[:, nu], color=band_colors[nu], linewidth=1.5, label=f'$\\nu={nu+1}$')
    ax1.set_xlabel('$k$ (1/nm)')
    ax1.set_ylabel('Energy (eV)')
    # NO title
    ax1.legend(fontsize=9, loc='upper right')
    ax1.grid(True, alpha=0.3)
    ax1.axvline(x=0, color='k', linestyle=':', alpha=0.3)
    ax1.axvline(x=np.pi/h_z, color='k', linestyle=':', alpha=0.3)
    ax1.axvline(x=-np.pi/h_z, color='k', linestyle=':', alpha=0.3)
    add_panel_label(ax1, 'a')
    
    # Panel (b): Higher energy bands (ν=3-6)
    for nu in range(2, 6):
        ax2.plot(k_array, bands[:, nu], color=band_colors[nu], linewidth=1.5, label=f'$\\nu={nu+1}$')
    ax2.set_xlabel('$k$ (1/nm)')
    ax2.set_ylabel('Energy (eV)')
    # NO title
    ax2.legend(fontsize=9, loc='upper right')
    ax2.grid(True, alpha=0.3)
    ax2.axvline(x=0, color='k', linestyle=':', alpha=0.3)
    ax2.axvline(x=np.pi/h_z, color='k', linestyle=':', alpha=0.3)
    ax2.axvline(x=-np.pi/h_z, color='k', linestyle=':', alpha=0.3)
    add_panel_label(ax2, 'b')
    
    plt.tight_layout()
    plt.savefig('/home/dcordova/double_helix/Figures/fig_band_structure.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('/home/dcordova/double_helix/Figures/fig_band_structure.png', dpi=300, bbox_inches='tight')
    plt.close()


# ============================================================
# FIGURE 2: Atomic OAM textures (3 panels vertical, no legend, no title)
# ============================================================
def generate_figure2():
    print("Generating Figure 2: Atomic OAM textures...")
    N_k = 400
    k_array = np.linspace(-np.pi/h_z, np.pi/h_z, N_k)
    
    tex_r = np.zeros((N_k, 6))
    tex_phi = np.zeros((N_k, 6))
    tex_z = np.zeros((N_k, 6))
    
    for i, k in enumerate(k_array):
        H = construct_hamiltonian_6band(k, params)
        evals, evecs = diagonalize_and_sort(H)
        tex_r[i, :], tex_phi[i, :], tex_z[i, :] = compute_oam_textures(evecs)
    
    fig, axes = plt.subplots(3, 1, figsize=(4.5, 7.5))
    
    for nu in range(6):
        axes[0].plot(k_array, tex_r[:, nu], color=band_colors[nu], linewidth=1.2)
        axes[1].plot(k_array, tex_phi[:, nu], color=band_colors[nu], linewidth=1.2)
        axes[2].plot(k_array, tex_z[:, nu], color=band_colors[nu], linewidth=1.2)
    
    for ax in axes:
        ax.set_xlabel('$k$ (1/nm)')
        ax.axhline(y=0, color='k', linestyle='-', alpha=0.3)
        ax.axvline(x=0, color='k', linestyle=':', alpha=0.3)
        ax.axvline(x=np.pi/h_z, color='k', linestyle=':', alpha=0.3)
        ax.axvline(x=-np.pi/h_z, color='k', linestyle=':', alpha=0.3)
        ax.grid(True, alpha=0.3)
        # NO legend
    
    axes[0].set_ylabel('$\\langle L_r \\rangle$ ($\\hbar$)')
    axes[1].set_ylabel('$\\langle L_\\phi \\rangle$ ($\\hbar$)')
    axes[2].set_ylabel('$\\langle L_z \\rangle$ ($\\hbar$)')
    # NO titles
    add_panel_label(axes[0], 'a')
    add_panel_label(axes[1], 'b')
    add_panel_label(axes[2], 'c')
    
    plt.tight_layout()
    plt.savefig('/home/dcordova/double_helix/Figures/fig_orbital_textures.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('/home/dcordova/double_helix/Figures/fig_orbital_textures.png', dpi=300, bbox_inches='tight')
    plt.close()


# ============================================================
# FIGURE 3: Atomic Edelstein response vs temperature (3 panels vertical)
# ============================================================
def generate_figure3():
    print("Generating Figure 3: Atomic Edelstein response vs T...")
    df = pd.read_csv('/home/dcordova/double_helix/double_helix/data/atomic_response_T.csv')
    T = df['T'].values
    
    fig, axes = plt.subplots(3, 1, figsize=(4.5, 7.5))
    
    for i, (ax, component) in enumerate(zip(axes, ['chi_r', 'chi_phi', 'chi_z'])):
        ax.plot(T, df[component], 'k-', linewidth=1.5)
        ax.set_xlabel('$T$ (K)')
        ax.set_ylabel(f'$\\chi_{{{component[4:]}}}$ (a.u.)')
        ax.grid(True, alpha=0.3)
        add_panel_label(ax, chr(97+i))
    
    plt.tight_layout()
    plt.savefig('/home/dcordova/double_helix/Figures/fig_er_temperature.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('/home/dcordova/double_helix/Figures/fig_er_temperature.png', dpi=300, bbox_inches='tight')
    plt.close()


# ============================================================
# FIGURE 4: Second-order conductivity vs temperature (3 panels vertical)
# ============================================================
def generate_figure4():
    print("Generating Figure 4: Second-order conductivity vs T...")
    df = pd.read_csv('/home/dcordova/double_helix/double_helix/data/quadratic_response.csv')
    mu = df['Chemical_Potential_eV'].values
    
    fig, axes = plt.subplots(3, 1, figsize=(4.5, 7.5))
    
    for i, (ax, component) in enumerate(zip(axes, ['J_r', 'J_phi', 'J_z'])):
        for T in [5.0, 300.0]:
            col = f'{component}_{int(T)}K'
            if col in df.columns:
                ax.plot(mu, df[col], label=f'{int(T)} K', linewidth=1.5)
        ax.set_xlabel('$\\mu$ (eV)')
        ax.set_ylabel(f'$\\sigma^{{(2)}}_{{{component[2:]}}}$ (a.u.)')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        add_panel_label(ax, chr(97+i))
    
    plt.tight_layout()
    plt.savefig('/home/dcordova/double_helix/Figures/fig_cr_temperature.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('/home/dcordova/double_helix/Figures/fig_cr_temperature.png', dpi=300, bbox_inches='tight')
    plt.close()


# ============================================================
# FIGURE 5: Itinerant Lz texture (only z component, with legend)
# ============================================================
def generate_figure5():
    print("Generating Figure 5: Itinerant Lz texture...")
    df = pd.read_csv('/home/dcordova/double_helix/double_helix/data/itinerant_Lz.csv')
    k = df['k'].values
    
    fig, ax = plt.subplots(1, 1, figsize=(4.5, 3.5))
    
    for nu in range(6):
        col = f'Lz_{nu+1}'
        if col in df.columns:
            ax.plot(k, df[col], color=band_colors[nu], linewidth=1.5, label=f'$\\nu={nu+1}$')
    
    ax.set_xlabel('$k$ (1/nm)')
    ax.set_ylabel('$L_z^{\\mathrm{it}}$ ($\\hbar$)')
    # NO title
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    ax.axvline(x=0, color='k', linestyle=':', alpha=0.3)
    ax.axvline(x=np.pi/h_z, color='k', linestyle=':', alpha=0.3)
    ax.axvline(x=-np.pi/h_z, color='k', linestyle=':', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('/home/dcordova/double_helix/Figures/fig_ioamt.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('/home/dcordova/double_helix/Figures/fig_ioamt.png', dpi=300, bbox_inches='tight')
    plt.close()


# ============================================================
# FIGURE 6: Itinerant Edelstein response vs temperature (only Lz, 3 panels but only z has data)
# ============================================================
def generate_figure6():
    print("Generating Figure 6: Itinerant Edelstein response vs T...")
    df = pd.read_csv('/home/dcordova/double_helix/double_helix/data/itinerant_response_T.csv')
    T = df['T'].values
    
    fig, axes = plt.subplots(3, 1, figsize=(4.5, 7.5))
    
    for i, ax in enumerate(axes):
        if i == 2:  # Longitudinal (z component)
            ax.plot(T, df['chi_z'], 'k-', linewidth=1.5)
        else:
            ax.text(0.5, 0.5, 'Not computed', transform=ax.transAxes, ha='center', va='center')
        
        ax.set_xlabel('$T$ (K)')
        ax.set_ylabel(f'$\\chi_{{{["r","\\phi","z"][i]}}}^{{\\mathrm{{it}}}}$ (a.u.)')
        ax.grid(True, alpha=0.3)
        add_panel_label(ax, chr(97+i))
    
    plt.tight_layout()
    plt.savefig('/home/dcordova/double_helix/Figures/fig_ier_temperature.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('/home/dcordova/double_helix/Figures/fig_ier_temperature.png', dpi=300, bbox_inches='tight')
    plt.close()


# ============================================================
# FIGURE 7: Atomic vs Itinerant comparison (μ dependence, z component only, 4 lines)
# ============================================================
def generate_figure7():
    print("Generating Figure 7: Atomic vs Itinerant comparison (μ dep)...")
    df_at_mu = pd.read_csv('/home/dcordova/double_helix/double_helix/data/atomic_response_mu.csv')
    df_it_mu = pd.read_csv('/home/dcordova/double_helix/double_helix/data/itinerant_response_mu.csv')
    mu = df_at_mu['mu'].values
    
    fig, axes = plt.subplots(3, 1, figsize=(4.5, 7.5))
    
    # Panel (a): Linear response z component
    ax = axes[0]
    ax.plot(mu, df_at_mu['chi_z_5.0K'], 'g-', linewidth=1.5, label='Atomic 5 K')
    ax.plot(mu, df_at_mu['chi_z_300.0K'], 'g--', linewidth=1.5, label='Atomic 300 K')
    ax.plot(mu, df_it_mu['chi_z_5.0K'], 'b-', linewidth=1.5, label='Itinerant 5 K')
    ax.plot(mu, df_it_mu['chi_z_300.0K'], 'b--', linewidth=1.5, label='Itinerant 300 K')
    ax.set_xlabel('$\\mu$ (eV)')
    ax.set_ylabel('$\\chi_{L_z}$ (a.u.)')
    ax.set_xlim(EMIN, EMAX)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    add_panel_label(ax, 'a')
    
    # Panel (b): Quadratic conductivity z component - atomic
    df_quad = pd.read_csv('/home/dcordova/double_helix/double_helix/data/quadratic_response.csv')
    ax = axes[1]
    ax.plot(df_quad['Chemical_Potential_eV'], df_quad['J_z_5.0K'], 'g-', linewidth=1.5, label='Atomic 5 K')
    ax.plot(df_quad['Chemical_Potential_eV'], df_quad['J_z_300.0K'], 'g--', linewidth=1.5, label='Atomic 300 K')
    # Itinerant quadratic not computed, but we can add placeholder or note
    ax.set_xlabel('$\\mu$ (eV)')
    ax.set_ylabel('$\\sigma^{(2)}_{L_z}$ (a.u.)')
    ax.set_xlim(EMIN, EMAX)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    add_panel_label(ax, 'b')
    
    # Panel (c): Comparison at T=300K - atomic vs itinerant linear response
    ax = axes[2]
    ax.plot(mu, df_at_mu['chi_z_300.0K'], 'g-', linewidth=2, label='Atomic $\\chi_{L_z}$')
    ax.plot(mu, df_it_mu['chi_z_300.0K'], 'b-', linewidth=2, label='Itinerant $\\chi^{\\mathrm{it}}_{L_z}$')
    ax.set_xlabel('$\\mu$ (eV)')
    ax.set_ylabel('$\\chi_{L_z}$ (a.u.)')
    ax.set_xlim(EMIN, EMAX)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    add_panel_label(ax, 'c')
    
    plt.tight_layout()
    plt.savefig('/home/dcordova/double_helix/Figures/fig_responses_it_at.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('/home/dcordova/double_helix/Figures/fig_responses_it_at.png', dpi=300, bbox_inches='tight')
    plt.close()


# ============================================================
# FIGURE 8: Atomic orbital response vs μ (3 panels vertical, z component focus)
# ============================================================
def generate_figure8():
    print("Generating Figure 8: Atomic orbital response vs μ...")
    df = pd.read_csv('/home/dcordova/double_helix/double_helix/data/atomic_response_mu.csv')
    mu = df['mu'].values
    
    fig, axes = plt.subplots(3, 1, figsize=(4.5, 7.5))
    
    for i, (ax, component) in enumerate(zip(axes, ['chi_r', 'chi_phi', 'chi_z'])):
        ax.plot(mu, df[f'{component}_5.0K'], 'b-', linewidth=1.5, label='5 K')
        ax.plot(mu, df[f'{component}_300.0K'], 'r-', linewidth=1.5, label='300 K')
        ax.set_xlabel('$\\mu$ (eV)')
        ax.set_ylabel(f'$\\chi_{{{component[4:]}}}$ (a.u.)')
        ax.set_xlim(EMIN, EMAX)
        ax.grid(True, alpha=0.3)
        # NO legend
        add_panel_label(ax, chr(97+i))
    
    plt.tight_layout()
    plt.savefig('/home/dcordova/double_helix/Figures/fig_atomic_mu.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('/home/dcordova/double_helix/Figures/fig_atomic_mu.png', dpi=300, bbox_inches='tight')
    plt.close()


# ============================================================
# FIGURE 9: Itinerant orbital response vs μ (only Lz, 3 panels vertical)
# ============================================================
def generate_figure9():
    print("Generating Figure 9: Itinerant orbital response vs μ...")
    df = pd.read_csv('/home/dcordova/double_helix/double_helix/data/itinerant_response_mu.csv')
    mu = df['mu'].values
    
    fig, axes = plt.subplots(3, 1, figsize=(4.5, 7.5))
    
    for i, ax in enumerate(axes):
        if i == 2:  # Longitudinal
            ax.plot(mu, df['chi_z_5.0K'], 'b-', linewidth=1.5, label='5 K')
            ax.plot(mu, df['chi_z_300.0K'], 'r-', linewidth=1.5, label='300 K')
        else:
            ax.text(0.5, 0.5, 'Not computed', transform=ax.transAxes, ha='center', va='center')
        
        ax.set_xlabel('$\\mu$ (eV)')
        ax.set_ylabel(f'$\\chi_{{{["r","\\phi","z"][i]}}}^{{\\mathrm{{it}}}}$ (a.u.)')
        ax.set_xlim(EMIN, EMAX)
        ax.grid(True, alpha=0.3)
        add_panel_label(ax, chr(97+i))
    
    plt.tight_layout()
    plt.savefig('/home/dcordova/double_helix/Figures/fig_itinerant_mu.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('/home/dcordova/double_helix/Figures/fig_itinerant_mu.png', dpi=300, bbox_inches='tight')
    plt.close()


# ============================================================
# Main
# ============================================================
def main():
    import os
    os.makedirs('/home/dcordova/double_helix/Figures', exist_ok=True)
    
    print("=" * 60)
    print("GENERATING ALL FIGURES FOR REVISED MANUSCRIPT")
    print("=" * 60)
    
    generate_figure1()
    generate_figure2()
    generate_figure3()
    generate_figure4()
    generate_figure5()
    generate_figure6()
    generate_figure7()
    generate_figure8()
    generate_figure9()
    
    print("=" * 60)
    print("ALL FIGURES GENERATED")
    print("=" * 60)


if __name__ == '__main__':
    main()