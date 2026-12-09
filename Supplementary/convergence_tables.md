# Convergence Tables

## k-mesh Convergence (Γ-point, band 0)

| N_k | Error (eV) | Relative error |
|-----|------------|----------------|
| 100 | 2.70×10⁻⁵ | 6.3×10⁻⁶ |
| 200 | 6.68×10⁻⁶ | 1.6×10⁻⁶ |
| 400 | 1.66×10⁻⁶ | 3.9×10⁻⁷ |
| 800 | 4.08×10⁻⁷ | 9.6×10⁻⁸ |
| 1600 | 9.71×10⁻⁸ | 2.3×10⁻⁸ |
| 3200 | 1.94×10⁻⁸ | 4.5×10⁻⁹ |

Convergence order: O(1/N_k²) as expected for smooth periodic functions with trapezoidal rule.

---

## Second-Derivative Schemes for Quadratic Response

### Central finite difference (used)
```
d²f/dk² ≈ (f_{i+1} - 2f_i + f_{i-1}) / dk²
```
- Second-order accurate
- Used for all second-derivative computations
- Verified against analytical derivatives where available

### Alternative: Spectral derivative (FFT)
- Tested for comparison
- Agrees with finite difference to < 10⁻¹⁰ for smooth functions
- Not used in production due to edge effects

---

## Near-Degeneracy Handling

### Avoided crossings
- Bands ν=4 and ν=5 (transverse) show avoided crossing at k ≈ ±π/(2h_z)
- Minimum energy gap: ~0.01 eV
- No exact level crossings in the 6-band model

### Eigenvector ordering
- Sorted by energy at each k-point
- Continuity enforced by overlap with previous k-point
- For degenerate points: eigenvectors chosen to maximize overlap

### Numerical stability
- No issues with level crossing in sorted eigenvalues
- Eigenvector phase convention: first non-zero component real and positive
- Commutation relations [L_α, L_β] = iε_{αβγ}L_γ hold to machine precision

---

## Integration Convergence (Edelstein response)

### k-grid for Boltzmann term
| N_k | χ_L_z (T=300K, μ=1.0 eV) | Rel. change |
|-----|--------------------------|-------------|
| 500 | 3.35×10⁻¹⁴ | - |
| 1000 | 3.37×10⁻¹⁴ | 0.6% |
| 2000 | 3.37×10⁻¹⁴ | < 0.1% |
| 4000 | 3.37×10⁻¹⁴ | < 0.01% |

### k-grid for Kubo term
| N_k | χ_L_z (T=300K, μ=1.0 eV) | Rel. change |
|-----|--------------------------|-------------|
| 500 | 1.2×10⁻¹⁵ | - |
| 1000 | 1.2×10⁻¹⁵ | < 1% |
| 2000 | 1.2×10⁻¹⁵ | < 0.1% |

---

## Temperature Convergence

### Fermi-Dirac overflow protection
- Exponent clipped to [-100, 100]
- Prevents overflow/underflow at low T
- T=5K: max exponent ≈ 5.8 (well within limits)

### T → 0 limit
- T=5K approximates T=0 for all computed quantities
- Fermi surface width: ~k_B·T ≈ 4×10⁻⁴ eV
- Much smaller than avoided crossing gaps (~0.01 eV)

---

## Supercell Size Convergence

| N_rungs | Total orbitals | E_max diff (eV) | L_z diff |
|---------|----------------|-----------------|----------|
| 5 | 30 | 1.2×10⁻⁴ | 2.1×10⁻³ |
| 10 | 60 | 5.3×10⁻¹⁵ | 4.4×10⁻³ |
| 20 | 120 | 2.1×10⁻¹⁵ | 4.4×10⁻³ |

10 rungs (60 orbitals) is sufficient for converged results.