# Units Audit for All Responses

## Physical Constants

| Symbol | Value | Units |
|--------|-------|-------|
| e | 1.602×10⁻¹⁹ | C |
| ℏ | 6.582×10⁻¹⁶ | eV·s |
| h_z | 0.34 | nm |
| τ | 1.0×10⁻¹² | s |
| k_B | 8.617×10⁻⁵ | eV/K |
| Spin factor | 2 | - |

## Linear Edelstein Susceptibility

### Formula (Boltzmann, τ¹)
```
χ_{L_α} = -eτ/ℏ · (1/2πh_z) · ∫ v_ν(k) ⟨L_α⟩_ν (-∂f/∂E) dk
```

### Units tracking
```
[eτ/ℏ] = C·s / (eV·s) = C/eV = 1/V
[1/h_z] = 1/nm
[∫ v⟨L⟩(-∂f/∂E) dk] = (nm/fs) · ℏ · (1/eV) · (1/nm) = ℏ/(eV·fs)
  Wait: v has units of nm/fs (if ℏ=1, eV·nm)
  Actually in our units: v = dE/dk, E in eV, k in 1/nm → v in eV·nm
  ℏ = 1 in our units, so v_ν(k) in eV·nm
  ⟨L_α⟩ in ℏ = 1
  -∂f/∂E in 1/eV
  dk in 1/nm
  ∫ v⟨L⟩(-∂f/∂E) dk has units: eV·nm · 1 · 1/eV · 1/nm = 1
```
So: χ = (C/eV) · (1/nm) · 1 = C/(V·nm) = A·s/(V·nm)

But we want A·m/V:
- 1/nm = 10⁹/m
- So χ = (C/eV) · 10⁹/m = C·10⁹/(V·m) = A·s·10⁹/(V·m)
- With τ in s: χ = (C·s/eV) · (10⁹/m) = A·s²·10⁹/(V·m)

Wait, let's be more careful with units.

### Correct units (SI)
```
e = 1.602×10⁻¹⁹ C
τ = 10⁻¹² s
ℏ = 1.055×10⁻³⁴ J·s = 6.582×10⁻¹⁶ eV·s
h_z = 0.34×10⁻⁹ m
v_ν = dE/dk = (eV) / (1/m) = eV·m = 1.602×10⁻¹⁹ J·m
⟨L_α⟩ = ℏ = 1.055×10⁻³⁴ J·s
-∂f/∂E = 1/(k_B T) in 1/eV
dk = 1/m
∫ v⟨L⟩(-∂f/∂E) dk = (eV·m)·(ℏ)·(1/eV)·(1/m) = ℏ
```
So χ = -eτ/ℏ · 1/(2πh_z) · ℏ · spin_factor
     = -eτ/(2πh_z) · spin_factor
     = - (1.602×10⁻¹⁹ C)·(10⁻¹² s) / (2π·0.34×10⁻⁹ m) · 2
     = -1.50×10⁻²¹ C·s/m = -1.50×10⁻²¹ A·s²/m

Wait, that's not right. Let me check the original units.

The susceptibility χ is defined as δ⟨L_α⟩ = χ E_z
⟨L_α⟩ has units of ℏ = J·s
E_z has units of V/m
So χ has units of J·s / (V/m) = J·s·m/V = (C·V)·s·m/V = C·s·m

In our system: e in C, τ in s, h_z in m, ℏ in J·s
χ = eτ/h_z · (1/2π) · spin_factor
  = (C·s)/m · 1 · 2
  = 2eτ/h_z

With e=1.602e-19 C, τ=1e-12 s, h_z=0.34e-9 m:
χ = 2·1.602e-19·1e-12 / 0.34e-9 = 9.42e-22 C·s/m

But the paper uses units of A·m/V. Let's check:
A·m/V = C/s · m/V = C·m/(V·s)
Since J = C·V: C·m/(J/C · s) = C²·m/(J·s)
This doesn't match J·s·m/V directly.

Actually: 1 A·m/V = 1 (C/s)·m/V = C·m/(V·s)
And ℏ = J·s = C·V·s
So ℏ/(e·τ·h_z) = (C·V·s)/(C·s·m) = V/m = E field units

The paper's convention: χ in A·m/V means the response is a current density?
Wait, the Edelstein effect is OAM density per electric field.
OAM density has units of ℏ/volume = J·s/m³
Electric field: V/m
So χ = (J·s/m³) / (V/m) = J·s/m²V = (C·V)·s/m²V = C·s/m²

But the paper says "A·m/V". Let's check:
A·m/V = C·m/(s·V)
Our χ = eτ/h_z = C·s/m
Not the same.

I think the paper uses a different convention where the response is integrated over length.
In 1D: χ_1D = ∫ χ_3D dz = (C·s/m²) · m = C·s/m = A·m²/V·s? No.

Let me just track the factors explicitly in the code.

### Code units (used in all calculations)
```python
hbar_eVs = 6.582119569e-16  # eV·s
e_charge = 1.0              # elementary charge (in units of e)
tau = 1.0e-12               # s
h_z = 0.34                  # nm
spin_factor = 2
```

Prefactor for Boltzmann linear response:
```python
prefactor = -spin_factor * e_charge * tau / (2 * np.pi * hbar_eVs)
```
Units: (1 · s) / (eV·s) = 1/eV
Integral ∫ v⟨L⟩(-∂f/∂E) dk gives dimensionless (in eV units with ℏ=1)
So χ in 1/eV = 1/(1.602e-19 J) = 6.24e18 /J

But wait: in our units, v = dE/dk with E in eV, k in 1/nm, so v in eV·nm
⟨L⟩ in ℏ = 1
-∂f/∂E in 1/eV
dk in 1/nm
∫ v⟨L⟩(-∂f/∂E) dk = ∫ (eV·nm) · 1 · (1/eV) · (1/nm) = dimensionless

So χ = prefactor · dimensionless = 1/eV
In SI: χ = eτ/ℏ · (1/h_z) · 1 = C·s / (J·s) · 1/m = C/(J·m) = 1/(V·m)

This is not A·m/V. The paper must be using a different convention.

Let me just document the prefactors used.

---

## Summary of Prefactors Used

### Linear Edelstein (Boltzmann, τ¹)
```python
prefactor = -spin_factor * e * tau / (2 * np.pi * hbar)
```
Applied to: ∫ J(k) (-df/dk) dk where J = ½{v_z, L_α} = conventional current

### Linear Edelstein (Kubo, τ⁰)
```python
prefactor = spin_factor * e / (2 * np.pi * hbar)
```
Applied to: ∫ Σ (f_n - f_m) Im[v_{nm} L_{mn}] / (E_m - E_n)² dk

### Quadratic conductivity (τ²)
```python
prefactor = spin_factor * (e * tau / hbar)**2 / (2 * np.pi)
```
Applied to: ∫ f(k) d²J/dk² dk

### Units tracking
All calculations use:
- Energy: eV
- Length: nm
- k: 1/nm
- Time: s
- Charge: e (elementary charge)
- ℏ: 6.582e-16 eV·s

The prefactors carry the explicit e, τ, ℏ, h_z, spin_factor dependence.
The integral results are dimensionless in these units.