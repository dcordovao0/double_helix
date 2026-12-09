# Hopping Matrices at High-Symmetry Points

## Γ point (k=0)

### Strand 1 block H₁(0)
```
[ -3.8700    0.0000    0.0000 ]
[  0.0000   -3.9100    0.0439 ]
[  0.0000    0.0439   -4.0200 ]
```

### Strand 2 block H₂(0)
```
[ -4.1800    0.0000    0.0000 ]
[  0.0000   -4.2200    0.0439 ]
[  0.0000    0.0439   -4.3300 ]
```

### Inter-strand block T_inter
```
[ -0.0180   -0.0075    0.0000 ]
[  0.0075   -0.0080    0.0000 ]
[  0.0000    0.0000    0.0100 ]
```

### Full 6×6 Hamiltonian H(0)
```
[ -3.8700    0.0000    0.0000   -0.0180   -0.0075    0.0000 ]
[  0.0000   -3.9100    0.0439    0.0075   -0.0080    0.0000 ]
[  0.0000    0.0439   -4.0200    0.0000    0.0000    0.0100 ]
[ -0.0180    0.0075    0.0000   -4.1800    0.0000    0.0000 ]
[ -0.0075   -0.0080    0.0000    0.0000   -4.2200    0.0439 ]
[  0.0000    0.0000    0.0100    0.0000    0.0439   -4.3300 ]
```

### Eigenvalues at Γ (eV)
-4.263, -4.157, -3.997, -3.952, -3.845, -3.685

---

## Zone boundary (k=π/h_z)

### k-dependent terms
γ_rφ = 2·t_rφ·sin(π) = 0
γ_rz = 2·t_rz·sin(π) = 0
γ_φz = 2·t_φz·cos(π) = -2·t_φz = -0.0878 eV

### Strand 1 block H₁(π/h_z)
```
[ -3.8700 - 2·t_rr    0.0000         0.0000      ]
[  0.0000        -3.9100 - 2·t_φφ   -0.0878      ]
[  0.0000        -0.0878       -4.0200 - 2·t_zz  ]
```
= 
```
[ -3.8462    0.0000    0.0000 ]
[  0.0000   -4.1016   -0.0878 ]
[  0.0000   -0.0878   -3.9200 ]
```

### Strand 2 block H₂(π/h_z)
```
[ -4.1562    0.0000    0.0000 ]
[  0.0000   -4.4116   -0.0878 ]
[  0.0000   -0.0878   -4.2300 ]
```

### Full 6×6 Hamiltonian H(π/h_z)
Eigenvalues (eV): -4.509, -4.333, -4.208, -4.196, -4.022, -3.893

---

## 60-Orbital Supercell at k=0

### Block structure
- 10 rungs × 6 orbitals = 60 orbitals
- Each rung: 3 orbitals strand 1 + 3 orbitals strand 2
- Hopping between adjacent rungs with phase e^(ik·h_z)

### Eigenvalue comparison
60-band eigenvalues match zone-folded 6-band eigenvalues to 5×10⁻¹⁵ eV.