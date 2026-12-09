"""
double_helix: Unified package for MW10452 revision.

Orbital Angular Momentum Currents and Textures in a Multiorbital Double Helix.
"""
from .parameters import (Geometry, OverlapIntegrals, OnSiteEnergies,
                          compute_intra_hoppings, compute_inter_hoppings,
                          get_all_parameters, export_parameters_json)
from .hamiltonian import (construct_hamiltonian_6band, construct_velocity_operator_6band,
                           build_translational_hamiltonian, diagonalize_and_sort)
from .operators import (get_oam_matrices_3x3_real_p, get_oam_matrices_6x6,
                         verify_commutation_relations, verify_test_states,
                         conventional_current_matrix, convective_current,
                         compute_oam_textures, compute_oam_textures_60band,
                         rotate_strand2_to_strand1_frame)
from .validation import run_all_validations

__version__ = '1.0.0'
__author__ = 'Danny Córdova, Edwin Vásconez, Ernesto Medina'