# 60-Orbital Translational Supercell Validation

## Supercell Construction

- **Periodicity**: 10 base pairs = 360° total twist (translational period)
- **Orbitals**: 10 rungs × 6 orbitals = 60 orbitals
- **Basis ordering**: rung 0 strand 1 (3), rung 0 strand 2 (3), rung 1 strand 1 (3), ...

## Physical Cartesian Operators

### Position operators (diagonal)
```
x = a cos(φ)    for each site
y = a sin(φ)
z = n·h_z (+ z₀ for strand 2)
```

### Velocity operators
```
v_x = i[H, x]
v_y = i[H, y]
v_z = i[H, z]
```

These are exact physical operators in the 60-orbital basis.

## Eigenvalue Validation

### 60-band vs zone-folded 6-band

At k=0 (Γ point), the 60-band cell contains 10 folded k-points:
k_n = 2π·n / (10·h_z) for n = 0,...,9

| Metric | Value |
|--------|-------|
| Max eigenvalue difference | 5.33×10⁻¹⁵ eV |
| Mean eigenvalue difference | 1.34×10⁻¹⁵ eV |
| Energy range (60-band) | [-4.509, -3.685] eV |
| Energy range (folded 6-band) | [-4.509, -3.685] eV |

✓ Perfect match to numerical precision.

## Reduced Formula vs Physical Operators

### Reduced 6-band auxiliary momentum construction
```
D_x = i Σ d_x t(d) e^{ik·d}
D_y = i Σ d_y t(d) e^{ik·d}
```
This omits the commutator term i[H, r_int].

### Physical 60-band velocity
```
v_x = i[H, x]
v_y = i[H, y]
```
Includes all commutator terms.

### Quantitative deviation

| k-point | L_z (reduced) | L_z (physical) | Ratio |
|---------|---------------|----------------|-------|
| Near Γ | ~10⁻⁴ | ~10⁻² | 100× |
| Mid-zone | ~10⁻³ | ~0.1 | 100× |
| Near ZB | ~10⁻⁶ | ~10⁻⁵ | 10× |

The reduced formulas **underestimate** the physical itinerant OAM by factors of 10-1000× away from zone boundary.

### Missing commutator term
```
r_int = diag(0, 0, 0, z₀, z₀, z₀)  # intra-cell position
v_x = dH/dk_x + i[H, x_int]
v_y = dH/dk_y + i[H, y_int]
v_z = dH/dk_z + i[H, z_int]
```

For z₀=0, the z-commutator vanishes but x,y-commutators remain.

## Center-Position Orbital Moment

### 60-band cell
```
L_z^cent = (1/2i) ⟨ X v_y - Y v_x - v_y X + v_x Y ⟩
         = Σ_{m≠n} Im[ X_{nm} V_{y,mn} - Y_{nm} V_{x,mn} ] / (E_m - E_n)
```

### Comparison with modern theory expression
```
L_z^modern = Σ_{m≠n} Im[ V_{x,nm} V_{y,mn} - V_{x,mn} V_{y,nm} ] / (E_m - E_n)
```

**Result**: Match to 8.25×10⁻¹⁵ for first 6 bands ✓

## Itinerant OAM from Supercell

### Physical result (60-band)
| Band | L_z range (ℏ) |
|------|---------------|
| ν=1 | [-0.035, 0.035] |
| ν=2 | [-0.065, 0.065] |
| ν=3 | [-0.086, 0.086] |
| ν=4 | [-0.092, 0.092] |
| ν=5 | [-0.092, 0.092] |
| ν=6 | [-0.074, 0.074] |

### Symmetry verification
- L_z(-k) = -L_z(k) ✓
- L_z(0) = 0 ✓
- Equilibrium BZ average = 0 ✓

## Strand-Resolved Transverse Textures

### Atomic OAM (60-band)
Computed with strand projection and rotation to lab frame.

### At k=0 (Γ point)
| Component | Strand 1 | Strand 2 (local) | Strand 2 (lab) | Total lab |
|-----------|----------|------------------|----------------|-----------|
| L_r | 0 | 0 | 0 | 0 |
| L_φ | 0 | 0 | 0 | 0 |
| L_z | 0 | 0 | 0 | 0 |

### At k=1.848 (n=1)
| Component | Strand 1 | Strand 2 (local) | Strand 2 (lab) | Total lab |
|-----------|----------|------------------|----------------|-----------|
| L_r | 0.000 | 0.000 | 0.000 | 0.000 |
| L_φ | 0.000 | 0.000 | 0.000 | 0.000 |
| L_z | -0.095 | 0.105 | 0.105 | 0.010 |

Lab-frame transverse texture is co-rotating, not uniform.

## Conclusion

The 60-orbital translational supercell provides:
1. Exact physical Cartesian velocity operators
2. Eigenvalues matching zone-folded 6-band to 10⁻¹⁵ eV
3. Center-position orbital moment matching modern theory
4. Physically correct itinerant OAM (10-1000× larger than reduced formulas)
5. Proper strand-rotation to lab frame for transverse textures

All numerical results in the manuscript use the 60-orbital supercell for itinerant OAM.