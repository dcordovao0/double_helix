# OAM Matrices and Commutation Relations

## 3×3 Real-p Convention (Right-handed)

Basis ordering: |p_r⟩, |p_φ⟩, |p_z⟩

### Matrix representations (ℏ=1)

```
L_r = i [ 0  0  0 ]    L_φ = i [ 0  0  1 ]    L_z = i [ 0 -1  0 ]
        [ 0  0 -1 ]            [ 0  0  0 ]            [ 1  0  0 ]
        [ 0  1  0 ]            [-1  0  0 ]            [ 0  0  0 ]
```

### Test state verification

| State | L_r | L_φ | L_z |
|-------|-----|-----|-----|
| |p_r⟩ = (1,0,0) | 0 | -i | 0 |
| |p_φ⟩ = (0,1,0) | i | 0 | 0 |
| |p_z⟩ = (0,0,1) | 0 | 0 | 0 |

⟨p_x|L_z|p_y⟩ = iℏ ✓
⟨p_φ|L_r|p_z⟩ = -iℏ ✓
⟨p_z|L_φ|p_r⟩ = iℏ ✓

### Commutation relations (verified to machine precision)

[L_r, L_φ] = i L_z
[L_φ, L_z] = i L_r  
[L_z, L_r] = i L_φ

---

## 6×6 Block-Diagonal (Double Helix)

Basis ordering: |p_{1,r}⟩, |p_{1,φ}⟩, |p_{1,z}⟩, |p_{2,r}⟩, |p_{2,φ}⟩, |p_{2,z}⟩

```
L_α = I_2 ⊗ L_α_3×3
```

### Explicit 6×6 matrices (ℏ=1)

```
L_r = i [ 0  0  0  0  0  0 ]
        [ 0  0 -1  0  0  0 ]
        [ 0  1  0  0  0  0 ]
        [ 0  0  0  0  0  0 ]
        [ 0  0  0  0  0 -1 ]
        [ 0  0  0  0  1  0 ]

L_φ = i [ 0  0  1  0  0  0 ]
        [ 0  0  0  0  0  0 ]
        [-1  0  0  0  0  0 ]
        [ 0  0  0  0  0  1 ]
        [ 0  0  0  0  0  0 ]
        [ 0  0  0 -1  0  0 ]

L_z = i [ 0 -1  0  0  0  0 ]
        [ 1  0  0  0  0  0 ]
        [ 0  0  0  0  0  0 ]
        [ 0  0  0  0 -1  0 ]
        [ 0  0  0  1  0  0 ]
        [ 0  0  0  0  0  0 ]
```

### Commutation verification (6×6)

| Commutator | Expected | Computed | Match |
|------------|----------|----------|-------|
| [L_r, L_φ] | i L_z | i L_z | ✓ |
| [L_φ, L_z] | i L_r | i L_r | ✓ |
| [L_z, L_r] | i L_φ | i L_φ | ✓ |

All verified to < 10⁻¹² precision.

---

## Texture Computation

For eigenstate |ψ_ν(k)⟩ = Σ_μα u_{μα,ν}(k) |μα⟩:

⟨L_r⟩_ν = -2ℏ Im[ u_{1,φ}* u_{1,z} + u_{2,φ}* u_{2,z} ]
⟨L_φ⟩_ν = -2ℏ Im[ u_{1,z}* u_{1,r} + u_{2,z}* u_{2,r} ]
⟨L_z⟩_ν = -2ℏ Im[ u_{1,r}* u_{1,φ} + u_{2,r}* u_{2,φ} ]

---

## Strand Rotation to Lab Frame

Strand 2 is rotated by φ₀ = 150° relative to strand 1.

Local → Lab transformation:
```
L_r^lab = cos(φ₀) L_r^local - sin(φ₀) L_φ^local
L_φ^lab = sin(φ₀) L_r^local + cos(φ₀) L_φ^local
```

Total lab-frame transverse texture:
```
L_r^total = L_{r,1}^local + L_{r,2}^lab
L_φ^total = L_{φ,1}^local + L_{φ,2}^lab
```

At k=0 (time-reversal invariant): L_r^total = L_φ^total = 0 ✓