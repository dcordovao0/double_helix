#!/usr/bin/env python3
"""
Generate band structure data for the double-helix model.

Outputs: double_helix/data/bands.csv with columns k, E_1..E_6
"""
import numpy as np
import pandas as pd
import sys
sys.path.insert(0, '/home/dcordova/double_helix')

from double_helix.parameters import get_all_parameters
from double_helix.hamiltonian import construct_hamiltonian_6band, diagonalize_and_sort


def main():
    params = get_all_parameters()
    h_z = params['geometry']['h_z']
    
    # Dense k-grid for smooth bands
    N_k = 400
    k_array = np.linspace(-np.pi/h_z, np.pi/h_z, N_k)
    bands = np.zeros((N_k, 6))
    
    for i, k in enumerate(k_array):
        H = construct_hamiltonian_6band(k, params)
        evals, _ = diagonalize_and_sort(H)
        bands[i, :] = evals
    
    # Save to CSV
    df = pd.DataFrame({'k': k_array})
    for nu in range(6):
        df[f'E_{nu+1}'] = bands[:, nu]
    
    output_path = '/home/dcordova/double_helix/double_helix/data/bands.csv'
    df.to_csv(output_path, index=False)
    print(f"Saved band structure to {output_path}")
    print(f"k range: [{k_array[0]:.4f}, {k_array[-1]:.4f}] 1/nm")
    print(f"Energy range: [{np.min(bands):.4f}, {np.max(bands):.4f}] eV")


if __name__ == '__main__':
    main()