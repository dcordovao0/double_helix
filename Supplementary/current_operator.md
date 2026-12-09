# Conventional Current Operator vs Convective Approximation

## Definition

The conventional orbital angular momentum current operator is defined as the anticommutator:

```
J^(L_α)(k) = ½ { v_z(k), L_α }
```

where `v_z(k) = (1/ℏ) ∂H(k)/∂k` is the velocity operator.

## Band-Diagonal Matrix Elements

In the eigenbasis |ν(k)⟩:

```
J^(L_α)_{νν}(k) = ½ ⟨ν|{v_z, L_α}|ν⟩
                = v_ν(k) ⟨L_α⟩_ν + Re Σ_{m≠ν} (v_z)_{νm} (L_α)_{mν}
```

The first term is the **convective approximation**: v_ν(k) ⟨L_α⟩_ν
The second term is the **interband contribution**.

## Quantitative Comparison (Unified SK Parameters)

### Maximum difference over full BZ

| Component | |J_exact - J_conv|_max |
|-----------|---------------------|
| L_r       | 1.06×10⁻³           |
| L_φ       | 1.97×10⁻²           |
| L_z       | 2.66×10⁻²           |

### At Γ point (k=0)
- L_r: ~10⁻⁵
- L_φ: ~10⁻³
- L_z: ~10⁻³

### At zone boundary (k=π/h_z)
- L_r: ~10⁻³
- L_φ: ~2×10⁻²
- L_z: ~3×10⁻²

## Impact on Physical Observables

### Equilibrium OAM current
J_eq^(L_α) = Σ_ν ∫ (dk/2π) f_0(E_ν(k)) J^(L_α)_{νν}(k)

The interband term contributes ~2-3% for L_φ and L_z.

### Linear Edelstein susceptibility
χ_{L_α} = -eτ Σ_ν ∫ (dk/2π) J^(L_α)_{νν}(k) (-∂f/∂E)

Interband contribution included in Boltzmann term.

### Quadratic conductivity
σ^(2)_{L_α} = (eτ/ℏ)² Σ_ν ∫ (dk/2π) f_0(E_ν(k)) d²J^(L_α)_{νν}/dk²

Interband contribution affects curvature of J(k).

## Interband (Kubo) Contribution to Linear Response

In addition to the Boltzmann (τ¹) term, there is an intrinsic interband (τ⁰) contribution:

```
χ^(Kubo)_{L_α} = (e/ℏ) Σ_ν ∫ (dk/2π) Σ_{m≠ν} (f_ν - f_m) 
                 × Im[(v_z)_{νm} (L_α)_{mν}] / (E_m - E_ν)²
```

This term is allowed by time-reversal symmetry and does not vanish by parity.

## Numerical Implementation

```python
def conventional_current_matrix(v_z, L_alpha, eigvecs):
    v_z_eig = eigvecs.conj().T @ v_z @ eigvecs
    L_alpha_eig = eigvecs.conj().T @ L_alpha @ eigvecs
    anticomm = 0.5 * (v_z_eig @ L_alpha_eig + L_alpha_eig @ v_z_eig)
    return np.real(np.diag(anticomm))
```

The off-diagonal elements of the anticommutator contain the interband physics.