"""
Unified Hamiltonian parameters from consistent Slater-Koster derivation.

Single source of truth for all tight-binding parameters.
Derived from slater_Koster_parameters_updated.tex geometry and overlap integrals.
"""
from dataclasses import dataclass
import numpy as np
import json


@dataclass(frozen=True)
class Geometry:
    """B-DNA geometry parameters."""
    a: float = 1.0              # nm, helix radius
    dphi: float = np.deg2rad(36.0)   # twist per step (36°)
    h_z: float = 0.34           # nm, axial rise per base
    phi0: float = np.deg2rad(150.0)  # groove offset (150°)
    # Vertical shear z0 derived from inter-strand distance
    # d_inter = sqrt(d_perp^2 + z0^2), d_perp = 2*a*sin(phi0/2)
    # For standard B-DNA, z0 = 0.15 Å = 0.015 nm (vertical offset between paired bases)
    z0: float = 0.015


@dataclass(frozen=True)
class OverlapIntegrals:
    """Slater-Koster overlap integrals in eV."""
    # Intra-strand (from Table in slater_Koster_parameters_updated.tex)
    V_pp_sigma: float = 133.9e-3   # eV
    V_pp_pi: float = 24.6e-3       # eV
    # Inter-strand
    V_pp_sigma_perp: float = 20.0e-3   # eV
    V_pp_pi_perp: float = 10.0e-3      # eV


@dataclass(frozen=True)
class OnSiteEnergies:
    """On-site energies in eV (strand-dependent: G-rich vs C-rich)."""
    # Strand 1 (Guanine-rich)
    eps_1_r: float = -3.87
    eps_1_phi: float = -3.91
    eps_1_z: float = -4.02
    # Strand 2 (Cytosine-rich)
    eps_2_r: float = -4.18
    eps_2_phi: float = -4.22
    eps_2_z: float = -4.33


def compute_intra_hoppings(geo: Geometry, ov: OverlapIntegrals) -> dict:
    """
    Compute intra-strand hopping parameters from SK formulas.
    
    Eqs from slater_Koster_parameters_updated.tex (Eqs 115-125):
    t_rr = V_pp_pi cos(dphi) - Delta_pp * alpha^2
    t_phiphi = V_pp_pi cos(dphi) + Delta_pp * beta^2
    t_zz = V_pp_pi + Delta_pp * gamma^2
    t_rphi = -V_pp_pi sin(dphi) + Delta_pp * alpha * beta
    t_rz = Delta_pp * alpha * gamma
    t_phiz = Delta_pp * beta * gamma
    
    where Delta_pp = V_pp_sigma - V_pp_pi
    alpha = a(cos(dphi)-1)/d_intra
    beta = a sin(dphi)/d_intra
    gamma = h_z/d_intra
    d_intra = sqrt(4*a^2*sin^2(dphi/2) + h_z^2)
    """
    Delta_pp = ov.V_pp_sigma - ov.V_pp_pi
    
    d_intra = np.sqrt(4 * geo.a**2 * np.sin(geo.dphi / 2)**2 + geo.h_z**2)
    alpha = geo.a * (np.cos(geo.dphi) - 1) / d_intra
    beta = geo.a * np.sin(geo.dphi) / d_intra
    gamma = geo.h_z / d_intra
    
    # Verify normalization
    assert np.abs(alpha**2 + beta**2 + gamma**2 - 1.0) < 1e-10
    
    t_rr = ov.V_pp_pi * np.cos(geo.dphi) - Delta_pp * alpha**2
    t_phiphi = ov.V_pp_pi * np.cos(geo.dphi) + Delta_pp * beta**2
    t_zz = ov.V_pp_pi + Delta_pp * gamma**2
    t_rphi = -ov.V_pp_pi * np.sin(geo.dphi) + Delta_pp * alpha * beta
    t_rz = Delta_pp * alpha * gamma
    t_phiz = Delta_pp * beta * gamma
    
    return {
        't_rr': t_rr,
        't_phiphi': t_phiphi,
        't_zz': t_zz,
        't_rphi': t_rphi,
        't_rz': t_rz,
        't_phiz': t_phiz,
    }


def compute_inter_hoppings(geo: Geometry, ov: OverlapIntegrals) -> dict:
    """
    Compute inter-strand hopping parameters from SK formulas.
    
    Eqs from slater_Koster_parameters_updated.tex (Eqs 171-188):
    d_perp = 2*a*sin(phi0/2)
    d_inter = sqrt(d_perp^2 + z0^2)
    alpha_int = a(cos(phi0)-1)/d_inter
    beta_int = a sin(phi0)/d_inter
    gamma_int = z0/d_inter
    Delta_perp = V_pp_sigma_perp - V_pp_pi_perp
    
    Diagonal:
    t_perp_rr = V_pp_pi_perp cos(phi0) - Delta_perp sin^2(phi0/2)(1-gamma_int^2)
    t_perp_phiphi = V_pp_pi_perp cos(phi0) + Delta_perp cos^2(phi0/2)(1-gamma_int^2)
    t_perp_zz = V_pp_pi_perp + Delta_perp gamma_int^2
    
    In-plane cross (groove asymmetry):
    t_perp_rphi = -sin(phi0)[V_pp_pi_perp + Delta_perp/2*(1-gamma_int^2)]
    t_perp_phir = -t_perp_rphi
    
    Out-of-plane cross (vertical shear z0 = 0.015 nm):
    t_perp_rz = -Delta_perp sin(phi0/2) sqrt(1-gamma_int^2) gamma_int
    t_perp_zr = -t_perp_rz
    t_perp_phiz = Delta_perp cos(phi0/2) sqrt(1-gamma_int^2) gamma_int
    t_perp_zphi = -t_perp_phiz
    """
    Delta_perp = ov.V_pp_sigma_perp - ov.V_pp_pi_perp
    
    d_perp = 2 * geo.a * np.sin(geo.phi0 / 2)
    d_inter = np.sqrt(d_perp**2 + geo.z0**2)
    
    alpha_int = geo.a * (np.cos(geo.phi0) - 1) / d_inter
    beta_int = geo.a * np.sin(geo.phi0) / d_inter
    gamma_int = geo.z0 / d_inter
    
    # Diagonal elements
    t_perp_rr = (ov.V_pp_pi_perp * np.cos(geo.phi0) 
                 - Delta_perp * np.sin(geo.phi0 / 2)**2 * (1 - gamma_int**2))
    t_perp_phiphi = (ov.V_pp_pi_perp * np.cos(geo.phi0) 
                     + Delta_perp * np.cos(geo.phi0 / 2)**2 * (1 - gamma_int**2))
    t_perp_zz = ov.V_pp_pi_perp + Delta_perp * gamma_int**2
    
    # In-plane cross-coupling (groove asymmetry)
    t_perp_rphi = (-np.sin(geo.phi0) 
                   * (ov.V_pp_pi_perp + Delta_perp / 2 * (1 - gamma_int**2)))
    t_perp_phir = -t_perp_rphi
    
    # Out-of-plane cross-coupling (vertical shear)
    sqrt_term = np.sqrt(1 - gamma_int**2) if gamma_int**2 < 1 else 0.0
    t_perp_rz = -Delta_perp * np.sin(geo.phi0 / 2) * sqrt_term * gamma_int
    t_perp_zr = -t_perp_rz
    t_perp_phiz = Delta_perp * np.cos(geo.phi0 / 2) * sqrt_term * gamma_int
    t_perp_zphi = -t_perp_phiz
    
    return {
        't_out_rr': t_perp_rr,
        't_out_phiphi': t_perp_phiphi,
        't_out_zz': t_perp_zz,
        't_out_rphi': t_perp_rphi,
        't_out_phir': t_perp_phir,
        't_out_rz': t_perp_rz,
        't_out_zr': t_perp_zr,
        't_out_phiz': t_perp_phiz,
        't_out_zphi': t_perp_zphi,
    }


def get_all_parameters() -> dict:
    """Get complete parameter dictionary in eV."""
    geo = Geometry()
    ov = OverlapIntegrals()
    onsite = OnSiteEnergies()
    
    intra = compute_intra_hoppings(geo, ov)
    inter = compute_inter_hoppings(geo, ov)
    
    params = {
        'geometry': {
            'a': geo.a,
            'dphi': geo.dphi,
            'h_z': geo.h_z,
            'phi0': geo.phi0,
            'z0': geo.z0,
        },
        'overlap_integrals_eV': {
            'V_pp_sigma': ov.V_pp_sigma,
            'V_pp_pi': ov.V_pp_pi,
            'V_pp_sigma_perp': ov.V_pp_sigma_perp,
            'V_pp_pi_perp': ov.V_pp_pi_perp,
        },
        'on_site_eV': {
            'eps_1_r': onsite.eps_1_r,
            'eps_1_phi': onsite.eps_1_phi,
            'eps_1_z': onsite.eps_1_z,
            'eps_2_r': onsite.eps_2_r,
            'eps_2_phi': onsite.eps_2_phi,
            'eps_2_z': onsite.eps_2_z,
        },
        'intra_hopping_eV': intra,
        'inter_hopping_eV': inter,
    }
    return params


def export_parameters_json(filepath: str = None):
    """Export parameters to JSON for reproducibility."""
    params = get_all_parameters()
    if filepath is None:
        filepath = '/home/dcordova/double_helix/double_helix/data/parameters.json'
    with open(filepath, 'w') as f:
        json.dump(params, f, indent=2, default=str)
    return params


def validate_at_high_symmetry():
    """Validate Hamiltonian at Γ and zone boundary."""
    from .hamiltonian import construct_hamiltonian_6band
    
    params = get_all_parameters()
    intra = params['intra_hopping_eV']
    inter = params['inter_hopping_eV']
    onsite = params['on_site_eV']
    h_z = params['geometry']['h_z']
    
    # Print parameters for verification
    print("=== Unified SK Parameters (eV) ===")
    print(f"On-site strand 1: r={onsite['eps_1_r']:.4f}, φ={onsite['eps_1_phi']:.4f}, z={onsite['eps_1_z']:.4f}")
    print(f"On-site strand 2: r={onsite['eps_2_r']:.4f}, φ={onsite['eps_2_phi']:.4f}, z={onsite['eps_2_z']:.4f}")
    print(f"Intra: t_rr={intra['t_rr']:.4f}, t_φφ={intra['t_phiphi']:.4f}, t_zz={intra['t_zz']:.4f}")
    print(f"       t_rφ={intra['t_rphi']:.4f}, t_rz={intra['t_rz']:.4f}, t_φz={intra['t_phiz']:.4f}")
    print(f"Inter: t_⊥rr={inter['t_out_rr']:.4f}, t_⊥φφ={inter['t_out_phiphi']:.4f}, t_⊥zz={inter['t_out_zz']:.4f}")
    print(f"       t_⊥rφ={inter['t_out_rphi']:.4f}, t_⊥φr={inter['t_out_phir']:.4f}")
    print(f"       t_⊥rz={inter['t_out_rz']:.6f}, t_⊥zr={inter['t_out_zr']:.6f}")
    print(f"       t_⊥φz={inter['t_out_phiz']:.6f}, t_⊥zφ={inter['t_out_zphi']:.6f}")
    
    # Diagonalize at high-symmetry points
    for k_label, k_val in [('Γ', 0.0), ('ZB', np.pi/h_z)]:
        H = construct_hamiltonian_6band(k_val, params)
        evals = np.linalg.eigvalsh(H)
        evals_sorted = np.sort(evals)
        print(f"\n{k_label} point (k={k_val:.4f}):")
        for i, e in enumerate(evals_sorted):
            print(f"  Band {i+1}: {e:.6f} eV")
    
    return params


if __name__ == '__main__':
    params = get_all_parameters()
    export_parameters_json()
    validate_at_high_symmetry()