#!/usr/bin/env python3
"""
Generate OAM texture data for the double-helix model.

Outputs: double_helix/data/textures.csv with columns k, Lr_1..Lr_6, Lphi_1..Lphi_6, Lz_1..Lz_6
"""
import numpy as np
import pandas as pd
import sys
sys.path.insert(0, '/home/dcordova/double_helix')

from double_helix.parameters import get_all_parameters
from double_helix.hamiltonian import construct_hamiltonian_6band, diagonalize_and_sort
from double_helix.operators import compute_oam_textures


def main():
    params = get_all_parameters()
    h_z = params['geometry']['h_z']
    
    N_k = 400
    k_array = np.linspace(-np.pi/h_z, np.pi/h_z, N_k)
    
    tex_r = np.zeros((N_k, 6))
    tex_phi = np.zeros((N_k, 6))
    tex_z = np.zeros((N_k, 6))
    
    for i, k in enumerate(k_array):
        H = construct_hamiltonian_6band(k, params)
        evals, evecs = diagonalize_and_sort(H)
        tex_r[i, :], tex_phi[i, :], tex_z[i, :] = compute_oam_textures(evecs)
    
    df = pd.DataFrame({'k': k_array})
    for nu in range(6):
        df[f'Lr_{nu+1}'] = tex_r[:, nu]
        df[f'Lphi_{nu+1}'] = tex_phi[:, nu]
        df[f'Lz_{nu+1}'] = tex_z[:, nu]
    
    output_path = '/home/dcordova/double_helix/double_helix/data/textures.csv'
    df.to_csv(output_path, index=False)
    print(f"Saved OAM textures to {output_path}")
    print(f"L_r range: [{np.min(tex_r):.4f}, {np.max(tex_r):.4f}]")
    print(f"L_φ range: [{np.min(tex_phi):.4f}, {np.max(tex_phi):.4f}]")
    print(f"L_z range: [{np.min(tex_z):.4f}, {np.max(tex_z):.4f}]")


if __name__ == '__main__':
    main()