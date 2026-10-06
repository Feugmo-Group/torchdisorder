# Boundary between TorchDisorder and the fractional-memory project

**Canonical copy:** `torchdisorder/docs/PROJECT_BOUNDARY.md`
**Mirror:** `Fractional_Calculus-lips-diffusion/docs/PROJECT_BOUNDARY.md`
**If the two diverge, the canonical copy wins.** Same discipline as keeping one
copy of `gfckit` so three manuscript folders cannot drift.

**Date:** 24 September 2026

---

## Why this file exists

The two projects share a test system (Li-P-S), a cluster, a scientific
motivation (solid-state electrolytes) and a methodological instinct (asking what
the data cannot determine). Without an agreed boundary they will overlap, and
the overlap will surface as two papers making adjacent claims about the same
material — which is worse for both than either claim alone.

## The boundary: statics and structure, versus dynamics and memory

| | **TorchDisorder** | **Fractional / gfckit** |
|---|---|---|
| owns | atomic structure, and everything harmonic | time evolution, memory, transport |
| method | constrained refinement against scattering; Hessian at a minimum | MD trajectories; kernel identification |
| outputs | structures, F_IS, Γ and Γ_i, VDOS, boson peak, G, G*(ω), κ | MSD, α, the memory kernel ν(t), identifiability bounds |
| does **not** claim | diffusion coefficients, ionic conductivity, transport mechanisms | structure determination, elastic moduli, vibrational spectra |

The dividing line is the one the physics already draws: a Hessian is defined at
a minimum and describes the harmonic bath; a trajectory samples the anharmonic
landscape and describes how the system moves through it.

## The interface: what crosses, in each direction

**TorchDisorder → fractional**

- Validated structures (`lips70_glass_lips25_1200.cif`, and its relaxed form
  `lips70_vib_relaxed.cif`) as MD starting configurations.
- The harmonic bath: eigenmodes, VDOS, participation ratios.
- Per-atom Γ_i, the mode-weighted nonaffine softness, as a candidate structural
  predictor of the local landscape width E₀.
- The species decomposition of the affine force field (Li 1.1%, P 38.2%,
  S 60.6% in a-Li₇P₃S₁₁).

**fractional → TorchDisorder**

- The measured non-Markovian friction ν̃(ω), which closes the only free
  parameter in `complex_shear_modulus`.
- Its functional form (tempered power law) and temperature dependence.

Nothing else crosses without being written into this file first.

## Publication claims: who says what

**TorchDisorder papers may claim:** structure recovered from scattering data;
elastic, vibrational and thermal properties that follow from it; what the
diffraction data does and does not determine.

**Fractional papers may claim:** identification of the memory kernel; what the
observation window does and does not permit; the dynamical consequences.

**Neither claims alone:** the link from a static structural descriptor to a
dynamical exponent. If Γ_i predicts E₀ and therefore α, that is **a joint
paper**, and it should be written as one rather than half-claimed in each.

**A second joint candidate:** identifiability boundaries in inverse problems for
disordered materials. Manuscript A measures that a distributed order spectrum
needs ~3.1 decades of observation against 1.23–2.24 available; TorchDisorder
measures how much freedom diffraction leaves in a structural variable. Same
question, two domains. Neither project has to leave its main line to write it.

**Announced 5 Oct 2026 (fractional side): a learned hop-rate model.** The fractional
project is testing whether static geometry predicts measured Li hop rates g_ij
(`gfckit/examples/rate_descriptors.py`, then a graph network; plan in
`manuscripts/lips_fracmd/SUBMISSION_PLAN_MTE.md`, part B). The rate-to-transport layer
(network -> D, MSD, sigma(omega), memory kernel) is fractional-only. The
structure -> rate map is the joint link named above: it stays exploratory and
internal, and no paper claims it without a joint agreement. Structural inputs are
our MD frames only; TorchDisorder structures are not used without asking.

## Shared assets, and where they live

| asset | canonical location | notes |
|---|---|---|
| a-Li₇P₃S₁₁ glass | `torchdisorder/data/crystal-structures/lips70_glass_lips25_1200.cif` | validated, both gates; **only this composition** — 67 and 75 are not yet built |
| relaxed form + Hessian output | `torchdisorder/results/lips70_vib*` | 672 atoms, 0 imaginary modes |
| MD trajectories | Nibi, not in git | ~1.3 GB per run; only reduced MSD tiers are tracked |
| fracMD glasses, x = 67, 70, 75 | `Fractional_Calculus-lips-diffusion/gfckit/data/fracmd/structures/` | ~8070 atoms, class2 (Ariga) melt-quench; **not validated against scattering**, including x = 70, which is not the validated lips70. See the caveat below. |
| beta-Li3PS4 crystal (announced 1 Oct 2026) | published structure, COD 1570310 (Homma et al., Solid State Ionics 182, 53 (2011), 637 K) | used by the fractional side only as an MD starting configuration (LiPS-25 MACE) for transport and anion-rotation interventions; no structure refinement, no claims about the structure |
| x = 75 MACE glass (announced 6 Oct 2026) | Rorqual `$SCRATCH/glass_mace/` while running; archived in `~/projects/def-ctetsass/ctetsass/lips_diffusion_calculations/glass_mace/` | 2304 atoms (Li3PS4, exactly x = 75), melt-quenched under LiPS-25 MACE from the beta-Li3PS4 cell at its crystal density (NVT, 1000 K melt, quench to 300 K), 3 independent seeds; used only as MD starting configurations for the MACE anion-rotation interventions; **not validated against scattering**, no structural claims; TorchDisorder may take it for validation if useful |
| MLIP environments | `~/mlipenv` on Nibi and Rorqual | pin **e3nn 0.4.4**, or the MACE checkpoint will not unpickle |

### What the fracMD structures can and cannot support

Measured from the files (24 Sep 2026), using x = (Li/P)/(1 + Li/P):

| file | Li/P | actual x | label | atoms | rho |
|---|---|---|---|---|---|
| 67Li2S-33P2S5 | 2.038 | 67.1% | 67 | 8020 | 1.848 |
| 70Li2S-30P2S5 | 2.166 | 68.4% | 70 | 8069 | 1.843 |
| 75Li2S-25P2S5 | 2.582 | 72.1% | 75 | 8071 | 1.850 |

Compositions are close to their labels, with x = 75 running ~3 points low.
Charge balance is off by ~2% (Li + 5P = 8664 against 2S = 8482 for the x = 70
file), i.e. slightly sulfur-deficient.

**The binding caveat is the force field, not the composition.** These are class2
files carrying explicit bonded topology — 4745 bonds, 5 bond types, angles and
dihedrals. Bonds cannot break or form, so the **speciation is imposed by the
input file rather than emergent from the physics**.

Consequences both projects should respect:

- **Do not run the chemistry gate on them.** It would confirm a topology someone
  typed in, which is circular. `assess_glass` chemistry results on these files
  are meaningless.
- **The disorder gate and a fit to measured S(Q) are valid** and worth doing.
  Those test the arrangement, which the force field did not dictate.
- **Composition trends in speciation are not evidence.** If PS4 / P2S7 fractions
  vary across x in these files, that is the construction, not a result.
- **They remain useful for transport**, which is what they were built for, and
  for any question that does not depend on speciation being emergent.

**The composition series is gated on structure.** Every fractional-side LiPS
result across compositions (the parent paper's 54 runs, the rotation campaigns,
the transport-network analysis) uses the unvalidated fracMD glasses above, so any
composition trend it reports carries that caveat. Two steps lift it: validated
67 and 75 structures, and a validated glass at a size usable for transport (the
validated lips70 has 672 atoms; the transport runs use ~8000).

If either project produces a new LiPS structure, it goes in the TorchDisorder
data directory and is announced in this file, so both are working from the same
atoms.

## Compute, to avoid contention

- GPU jobs on either cluster: `--account=def-ctetsass`. The `rrg-ctetsass` RAC is
  **CPU-only**, and a GPU job submitted against it fails with a bare
  "Unspecified error".
- Rorqual has far more H100s available than Nibi and is the better default for
  GPU work.
- **Nibi VASP works when launched with `mpirun vasp_std`**; `srun` dies at MPI_Init ("Missing hostname ... business card"). Jobs 23337183 (6.6.0) and 23337208 (6.6.1) ran clean; module chains in `torchdisorder/calculations/Li2HfCl6/README.md`.

## Keeping this file honest

Update it when: a new shared asset appears, a claim moves across the boundary, or
a joint paper is started or abandoned. Both projects should treat an
unannounced overlap as a bug.
