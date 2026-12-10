# Supplementary Material for MW10452

**Orbital Angular Momentum Currents and Textures in a Multiorbital Double Helix**  
Danny Córdova, Edwin Vásconez, Ernesto Medina

---

## Contents

1. **parameters.json** - Complete unified Slater-Koster parameter set
2. **hopping_matrices.md** - Full 6×6 Hamiltonian matrices at high-symmetry points
3. **convergence_tables.md** - k-mesh convergence, second-derivative schemes, near-degeneracy handling
4. **band_eigenvalues.csv** - Eigenvalues at Γ and zone boundary
5. **oam_matrices.md** - Explicit 3×3 and 6×6 OAM matrices with commutation verification
6. **current_operator.md** - Conventional vs convective current comparison
7. **supercell_validation.md** - 60-orbital translational cell validation
8. **units_audit.md** - Complete units tracking for all responses
8. **source_code/** - Complete Python package (double_helix/)

---

## 1. Parameters

See `parameters.json` for the complete parameter set derived self-consistently from geometry and overlap integrals:

- Geometry: a=1.0 nm, h_z=0.34 nm, Δφ=36°, φ₀=150°, z₀=0.15
- Overlap integrals (intra): V_ppσ=133.9 meV, V_ppπ=24.6 meV
- Overlap integrals (inter): V_ppσ^⊥=20.0 meV, V_ppπ^⊥=10.0 meV
- On-site energies: strand 1 (G-rich): -3.87, -3.91, -4.02 eV; strand 2 (C-rich): -4.18, -4.22, -4.33 eV
- All hopping parameters (see parameters.json)

---

## 2. Hopping Matrices at High-Symmetry Points

### Γ point (k=0)
```
H(0) = 
[ ε₁ᵣ     iγᵣφ   iγᵣz   t_⊥rr  t_⊥rφ  t_⊥rz ]
[ -iγᵣφ  ε₁φ    γᵩz    t_⊥φr  t_⊥φφ  t_⊥φz ]
[ -iγᵣz  γᵩz    ε₁z    t_⊥zr  t_⊥zφ  t_⊥zz ]
[ t_⊥rr  t_⊥φr  t_⊥zr  ε₂ᵣ    iγᵣφ   iγᵣz  ]
[ t_⊥rφ  t_⊥φφ  t_⊥zφ  -iγᵣφ  ε₂φ    γᵩz   ]
[ t_⊥rz  t_⊥φz  t_⊥zz  -iγᵣz  γᵩz    ε₂z   ]
```

### Zone boundary (k=π/h_z)
Same structure with k-dependent on-site energies and chiral mixings.

Eigenvalues verified to match zone-folded 60-orbital supercell to 5×10⁻¹⁵ eV.

---

## 3. Convergence Tables

### k-mesh convergence (Γ-point band 0 error)
| N_k | Error (eV) |
|-----|------------|
| 100 | 2.70×10⁻⁵ |
| 200 | 6.68×10⁻⁶ |
| 400 | 1.66×10⁻⁶ |
| 800 | 4.08×10⁻⁷ |
| 1600 | 9.71×10⁻⁸ |
| 3200 | 1.94×10⁻⁸ |

### Second-derivative scheme
- Central finite difference: ∇²f = (f_{i+1} - 2f_i + f_{i-1})/dk²
- Used for quadratic response (τ² term)
- Verified against analytical derivatives where available

### Near-degeneracy handling
- Avoided crossings at k ≈ ±π/(2h_z) for transverse bands (ν=4,5)
- Energy gap minimum: ~0.01 eV
- Eigenvector ordering by overlap with previous k-point
- No level crossing in sorted eigenvalues

---

## 4. Band Eigenvalues

| Point | ν=1 | ν=2 | ν=3 | ν=4 | ν=5 | ν=6 |
|-------|-----|-----|-----|-----|-----|-----|
| Γ (k=0) | -4.263 | -4.157 | -3.997 | -3.952 | -3.845 | -3.685 |
| ZB (k=π/h_z) | -4.509 | -4.333 | -4.208 | -4.196 | -4.022 | -3.893 |

All in eV. Regenerated from unified SK parameters.

---

## 5. OAM Matrices

### 3×3 real-p convention (right-handed)
```
L_r = iℏ [ 0  0  0 ]    L_φ = iℏ [ 0  0  1 ]    L_z = iℏ [ 0 -1  0 ]
         [ 0  0 -1 ]            [ 0  0  0 ]            [ 1  0  0 ]
         [ 0  1  0 ]            [-1  0  0 ]            [ 0  0  0 ]
```

### Commutation relations verified
[L_r, L_φ] = iℏ L_z, [L_φ, L_z] = iℏ L_r, [L_z, L_r] = iℏ L_φ

### 6×6 block-diagonal (strands 1 & 2)
L_α = I₂ ⊗ L_α_3×3

---

## 6. Conventional Current Operator

J^(L_α) = ½ {v_z, L_α} = v_n(k)⟨L_α⟩_n + Re Σ_{m≠n} (v_z)_{nm} (L_α)_{mn}

Max difference from convective approximation:
- L_r: 1.06×10⁻³
- L_φ: 1.97×10⁻²  
- L_z: 2.66×10⁻²

Interband contribution is non-negligible for azimuthal and longitudinal components.

---

## 7. 60-Orbital Supercell Validation

- 10 rungs × 6 orbitals = 60 orbitals
- Total twist: 360° (translational period)
- Physical Cartesian operators: v_x = i[H,x], v_y = i[H,y], v_z = i[H,z]
- Eigenvalues match zone-folded 6-band model to 5×10⁻¹⁵ eV
- Reduced auxiliary-momentum formulas (dH/dk_x, dH/dk_y) differ by 10-1000×
- Missing commutator term: i[H, r_int] with r_int = diag(0,0,0,z₀,z₀,z₀)

---

## 8. Units Audit

| Quantity | Formula | Units |
|----------|---------|-------|
| Linear χ | -eτ/ℏ · (1/2πh_z) · ∫ v⟨L⟩(-∂f/∂E) dk | A·m/V |
| Quadratic σ | (eτ/ℏ)² · (1/2πh_z) · ∫ f d²(v⟨L⟩)/dk² dk | A·m²/V² |
| Itinerant χ | e/ℏ · (1/2πh_z) · Σ Im[vL]/(E_m-E_n)² | A·m/V |
| Itinerant σ | (eτ/ℏ)² · (1/2πh_z) · ∫ f d²(vL^it)/dk² dk | A·m²/V² |

Explicit factors included:
- e: elementary charge
- τ: relaxation time
- ℏ: reduced Planck constant
- h_z: axial rise (per-length normalization)
- Spin factor: 2
- 2π: Brillouin zone measure

---

## 9. Source Code

Complete Python package in `source_code/double_helix/`:

```
double_helix/
├── __init__.py
├── parameters.py      # Unified SK derivation
├── hamiltonian.py     # 6-band + 60-orbital cell
├── operators.py       # OAM matrices, current operator
├── validation.py      # Full validation suite
├── cli/
│   ├── bands.py
│   ├── textures.py
│   ├── edelstein.py
│   ├── edelstein_fast.py
│   ├── quadratic.py
│   ├── quadratic_fast.py
│   ├── itinerant.py
│   ├── validate.py
│   ├── validate_itinerant.py
│   └── figures.py
└── data/              # All generated CSV files
```

Run validation: `python3 -m double_helix.cli.validate`
Generate figures: `python3 -m double_helix.cli.figures`
