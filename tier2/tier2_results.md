# Tier 2 analysis of the RBH-1 runs (referee report)

No new simulations. All numbers are for frame 60 unless stated otherwise. Frame 60 is code time t = 60, which is **58.7 Myr** because the time unit is 0.978 Myr. Scripts are in `tier2/`. Run each one from the repo root with `python -m tier2.<script>`. Plots and JSON files with every number are written to `tier2/output/`. Per-frame reductions are cached in `tier2/output/cache/` (gitignored), so plots can be redrawn without reading the data again.

The scripts reuse the existing code:

- readers: `SimulationData`, `plotting.quantities.get`;
- temperature: `temp` is the true T from the `uvb_table` cooling (the same T the paper's cold masses use);
- units: `utils/units.py`;
- the [O III] projection, PSF and surface brightness from `emission/projection.py` and `emission/fig7.py`, with the `config.FIG7` / `EMISSION` settings: i = 29°, 0.05″ pixels at 7.95 kpc/arcsec, black hole at r = 63 kpc, PSF FWHM 0.15″, the HM12 0.2 Z☉ table, metal lines scaled by Z/0.2 Z☉ with Z = (0.2 + 0.8 f) Z☉, and no emission where f < 10⁻³.

No existing script or figure was changed for Items 1–6. Afterwards, Fig. 9 (`emission/fig7.py`) was changed to take D_L from the same 7.95 kpc/″ scale as its pixels, and was regenerated (see Item 4).

## Runs

| Run | Output directory (under `/data/data_meemik/RunawayBH/sim_data/`) |
|---|---|
| ucgm_v200_uvb | `uCGM/athenak_3d/ucgm_v200_uvb/bin/` |
| tcgm_v200_uvb | `tCGM/athenak_3D_runs/tcgm_v200_uvb/bin/` |
| tcgm_v200_turb_uvb | `turb_tcgm/athenak_3d_runs/tcgm_v200_turb_uvb/bin/` |
| tcgm_v200_heavy_turb_uvb | `turb_tcgm/athenak_3d_runs/tcgm_v200_heavy_turb_uvb/bin/` (files named `tcgm_v200_turb_uvb.*`, its athinput's basename) |
| tcgm_v3000_turb_uvb | `turb_tcgm/athenak_3d_runs/tcgm_v3000_turb_uvb/bin/` |

The reader returns a uniform 4096 × 256 × 256 grid, so cells are 15.6 pc.

**Cold-mass check.** The paper's cold masses are reproduced:

| Run | Paper (M☉) | Here (M☉) |
|---|---|---|
| tCGM-v200-turb | 9.7 × 10⁷ | 9.66 × 10⁷ |
| tCGM-v200 | 8.6 × 10⁷ | 8.56 × 10⁷ |
| uCGM-v200 | 7.2 × 10⁴ | 7.2 × 10⁴ (timeseries cache) |
| tCGM-v200-heavy-turb | 3.1 × 10⁸ | 3.07 × 10⁸ (timeseries cache) |
| tCGM-v3000-turb | 1.6 × 10⁸ | 1.57 × 10⁸ |

---

## Item 1. Ambient velocity far from the axis

- **Script:** `tier2/item1_ambient_velocity.py`
- **Plot:** `tier2/output/item1_ambient_velocity.png` (t = 20, 40, 60)
- **Numbers:** `item1_ambient_velocity.json`

Δv_x = v_x + v_BH, in km/s. Δv_x > 0 means the gas has slowed down relative to the imposed inflow.

| t (code) | Run | max \|Δv_x\|, corners (\|y\|,\|z\| ≥ 1.6) | at x [kpc] | line y = z = 1.8* | at x |
|---|---|---|---|---|---|
| 20 | tCGM-v200 | 24.3 | −12.6 | 24.3 | −12.6 |
| 20 | uCGM-v200 | 10.0 (6.5 ambient only) | −9.5 | 14.7 | −8.0 |
| 20 | tCGM − uCGM | 23.2 | −13.4 | | |
| 40 | tCGM-v200 | 49.7 | −28.8 | 49.7 | −28.8 |
| 40 | uCGM-v200 | 10.7 (4.7 ambient only) | −8.3 | 13.4 | −7.7 |
| 40 | tCGM − uCGM | 49.7 | −28.3 | | |
| **60** | **tCGM-v200** | **76.2** | **−44.4** | **76.1** | **−44.4** |
| 60 | uCGM-v200 | 22.7 (14.9 ambient only) | −9.2 (−25.5) | 35.2 | −8.1 |
| 60 | **tCGM − uCGM** | **76.0** | **−44.8** | | |

\* The cell column nearest to the line, at y = z = 1.805 kpc.

**Where the gas is not ambient.** A corner cell counts as shocked or polluted if T_μ > 1.2 T_cgm or f ≥ 10⁻³. The plot shades every x where more than 5 % of the corner cells are like this.

- In tCGM-v200 no x is shaded at any of the three times: the bow-shock cone never reaches the corners, so all the corner gas is ambient.
- In uCGM-v200 the cone reaches the corners at:
  - x ≈ −13 to −6 kpc and in patches between −28 and −17 kpc at t = 60;
  - x ≈ −11 to −5 kpc at t = 40;
  - x ≈ −11 to −7 kpc at t = 20.
- The larger uCGM values (22.7 and 35.2 km/s) lie in these shocked regions. Its ambient-only maximum is 15 km/s.

**What it means.**

- In tCGM the ambient gas is decelerated: Δv_x rises almost linearly from 0 at the inflow face (x = +4) to **76 km/s at x ≈ −44 kpc** at t = 60. Further downstream it falls to 16 km/s at the outflow face.
- The corner mean and the single line agree to < 1 km/s, so the effect is uniform across the section.
- uCGM shows no such trend. Its ambient gas stays within ±15 km/s.
- The slope matches a simple estimate for gas at T_cgm = 10⁶ K whose density at fixed time rises downstream with scale length L = v_BH · dt_ncgm = 10 kpc:
  - a = c_T²/L, with c_T² = kT/(0.6 m_u) = (118 km/s)²;
  - so Δv = (c_T²/v_BH) · (4 − x)/L ≈ 1.4 km/s per kpc;
  - measured: about 1.5 km/s per kpc (36 km/s at x = −20).
- The referee's ~85 km/s estimate is confirmed to within ~10 %. The effect grows with time: 24, 50 and 76 km/s at t = 20, 40 and 60.

---

## Item 2. Cold mass by wind fraction

- **Script:** `tier2/item2_cold_by_wind.py`
- **Plot:** `tier2/output/item2_cold_by_wind.png` (the histogram in log f, and the mass-weighted ⟨log f⟩ vs x)
- **Numbers:** `item2_cold_by_wind.json`

Cold gas means T < 2 × 10⁴ K. f is the wind mass fraction s_00.

| Run | M_cold (M☉) | f < 10⁻³ | 10⁻³ ≤ f < 10⁻² | f ≥ 10⁻² | 10⁻³ ≤ f < 2 × 10⁻³ |
|---|---|---|---|---|---|
| tCGM-v200, all x | 8.56e7 | 0.6 % | 95.6 % | 3.9 % | 57 % |
| tCGM-v200, x < −40 | 8.01e7 | 0.6 % | 99.4 % | 0.0 % | |
| tCGM-v200-turb, all x | 9.66e7 | 6.7 % | 91.4 % | 1.9 % | 73 % |
| tCGM-v200-turb, x < −40 | 6.94e7 | 9.1 % | 90.9 % | 0.0 % | |
| tCGM-v3000-turb, all x | 1.57e8 | 4.7 % | 94.3 % | 1.0 % | 69 % |
| tCGM-v3000-turb, x < −40 | 9.46e7 | 7.5 % | 92.5 % | 0.0 % | |

No cold gas has f < 10⁻⁶. The histogram starts at log f ≈ −3.3.

**What it means.**

- Almost all of the cold gas has 10⁻³ ≤ f < 10⁻². Most of it lies in the first 0.3 dex above the cooling threshold: 57–73 % of all cold mass has 10⁻³ ≤ f < 2 × 10⁻³.
- In the far tail the mass-weighted ⟨log f⟩ falls to −3.0 in the turbulent runs and to −2.8 in the laminar run. So the far-tail cold gas is CGM gas that holds just enough wind material to be allowed to cool.
- The cold gas with f < 10⁻³ (1–9 %) most likely cooled while it was above the threshold and was diluted afterwards. Masked cells are neither cooled nor heated, so it stays cold.
- **Flag:** the far-tail cold mass (60–94 % of the total lies at x < −40 kpc) is set by where the f = 10⁻³ cooling threshold sits. A lower threshold would very likely give more cold mass, and a higher one less. That dependence would need a run with another `cool_mask_threshold` to quantify.

---

## Item 3. Velocity jump across the head

- **Script:** `tier2/item3_head_velocity.py`
- **Plots:** `tier2/output/item3_head_velocity_map.png` (SB and ⟨v_LOS⟩_[OIII] maps), `tier2/output/item3_head_velocity_profile.png` (profiles along r with the digitized Fig. 7 Keck/JWST points)
- **Numbers:** `item3_head_velocity.json`
- **Run:** tCGM-v200-turb

**Method.**

- The [O III] 5007 map is built exactly as the Fig. 7 comparison map. Its L map is identical to `fig7.py`'s cached map (maximum difference 0).
- Per pixel, the code also sums L · v_LOS, with v_LOS = −[(v_x + v_BH) sin i + v_z cos i] in the CGM frame.
- Both sums are convolved with the PSF before dividing.
- The task's "Fig. 9 map" is taken to be this map, made by `emission/fig7.py` from `config.FIG7`.

| | PSF 0.15″ | no PSF |
|---|---|---|
| [O III] peak (r, b) [kpc] | 62.40, 0.20 | 62.80, 0.20 |
| v_LOS at the peak | **−380 km/s** | −395 km/s |
| min … max within 1 kpc of the peak, pixels > 10 % of peak | −403 … −357 | −443 … −352 |
| **max − min** | **46 km/s** (21 pixels) | 91 km/s (8 pixels) |
| max − min along the peak's row (bright part) | 44 km/s | 63 km/s |
| L-weighted mean v in that region | −381 km/s | −388 km/s |

**What it means.**

- The simulated head has **no velocity jump**. v_LOS drifts smoothly from about −360 km/s at r ≈ 61.6 kpc to −400 km/s at r ≈ 63.2 kpc, and is about −420 km/s at the front.
- The digitized Fig. 7 points go from −560 km/s (r ≈ 62.1 kpc) to +70 km/s (r ≈ 62.9 kpc), a ~600 km/s jump within ~0.8 kpc.
- The simulated value at the peak (−380 km/s) matches the observed points at r ≈ 62.2–62.4 kpc (−370 km/s), and the trend behind the head (−230 to −330 km/s at r = 55–60 kpc) is close to Keck.
- **Flag:** the model does not reproduce the observed velocity jump. Even with no PSF the range is under 100 km/s.

---

## Item 4. Absolute [O III] surface brightness of the head

- **Script:** `tier2/item4_head_brightness.py`
- **Plot:** `tier2/output/item4_head_brightness.png` (the simulated and observed maps with their half-peak regions)
- **Numbers:** `item4_head_brightness.json`

**Is the (1+z)⁴ dimming included?** Yes.

- `emission.projection.observed` computes SB = L_pix / (4π D_L²) / Ω_pix. With D_L = (1+z)² D_A this equals (L/A) / (4π (1+z)⁴), with 1/(1+z)⁴ = 0.068.
- **Fixed on 2026-12-11.** The pixel size in kpc used the paper's 7.95 kpc/arcsec, while D_L came from Planck18, whose scale is 8.16 kpc/arcsec. A 0.3975 kpc pixel was therefore 0.0487″ on the sky, not 0.05″, and the map was 5.3 % too faint (peak 1.67 × 10⁻²⁰).
- `fig7.py` now takes D_L = (1+z)² D_A from the same 7.95 kpc/″ (`emission.projection.luminosity_distance_from_scale`, D_L = 6299 Mpc), which keeps the pixels on the observed map's grid. The peak now equals the Tolman value exactly (ratio 1.000). All numbers below are after the fix.
- Only [O III] 5007 is mapped; 4959 is not included.

**Units:** erg s⁻¹ cm⁻² arcsec⁻², the same as the Fig. 7 colour bar. tCGM-v200-turb:

| | Simulated, PSF 0.15″ | Simulated, no PSF | Observed (digitized) |
|---|---|---|---|
| Peak SB | **1.76 × 10⁻²⁰** at r = 62.40 | 5.19 × 10⁻²⁰ at r = 62.80 | not available (colour rank) |
| Half-peak region | 14 px, 0.035 arcsec², 2.2 kpc², r = 61.6–63.2 | 4 px, 0.63 kpc² | 27 px, 4.3 kpc², r = 61.3–63.7 (in colour value) |
| [O III] 5007 flux in the half-peak region | **4.5 × 10⁻²² erg s⁻¹ cm⁻²** (L = 2.2 × 10³⁶ erg/s) | 4.4 × 10⁻²² | not available |
| Flux in the whole window (r = 50–65, \|b\| ≤ 2.2) | 9.8 × 10⁻²² | 9.8 × 10⁻²² | not available |
| Ratio sim/obs | **cannot be computed from the repo** | | |

**What it means.**

- The digitized map in `emission/data/vandokkum2026_fig7_oiii_strip.csv` stores positions along the figure's colour map: a brightness rank with a saturated core, not flux (see `emission/FIG7.md`). The repo has no observed [O III] flux or surface brightness, so the requested ratios cannot be computed from it.
- With the paper's measured peak SB and head flux, the script gives the ratios: `python -m tier2.item4_head_brightness --obs-peak-sb <value> --obs-flux <value>`.
- In size, the simulated half-peak region (2.2 kpc²) is about half the observed one (4.3 kpc², measured in colour value), as `FIG7.md` already notes.

---

## Item 5. Head size vs wind mass-loss rate

- **Script:** `tier2/item5_head_size.py`
- **Plot:** `tier2/output/item5_head_size.png` (T_μ and Δv_x on the axis with the standoffs and R₀; N_cold(y) at x = 0 and −0.5)
- **Numbers:** `item5_head_size.json`

**Method.**

- R₀ = (Ṁ v_w / (4π ρ_CGM v_BH²))^½.
- Ṁ = Mdot0: the `turb_tcgm` pgen injects a constant Ṁ₀ and ignores dt_mdot.
- v_w = 200 km/s and v_BH = 1000 km/s.
- ρ_CGM is the mean density of the inflow at x = 3.5–4 kpc at frame 60. In the tCGM runs it is 2.54 × 10⁻³ cm⁻³, close to n₀ e^(−6) = 2.48 × 10⁻³; in uCGM it is 1.0 × 10⁻³ (n = ρ/(0.6 m_u)).
- Standoff: the outermost x > 0 on the axis where T_μ > 1.5 × T_inflow. The criterion Δv_x > 250 km/s gives the same cell in all three runs.
- Cell size: 15.6 pc.

| Run | Ṁ (M☉/yr) | n_CGM (cm⁻³) | R₀ (pc) | Standoff (pc) | Standoff / R₀ | Wind f > 0.5 out to (pc) | Cold width at x = 0 (kpc) | Cold width at x = −0.5 (kpc) | 2√3 R₀ (kpc) |
|---|---|---|---|---|---|---|---|---|---|
| uCGM-v200 | 0.01 | 1.0e-3 | 103 | 195 | 1.9 | 148 | 0.31 | 0.66 | 0.36 |
| tCGM-v200-turb | 0.01 | 2.54e-3 | 64 | 86 | 1.3 | 55 | 0.016 (1 cell) | 0.53 | 0.22 |
| tCGM-v200-heavy-turb | 0.1 | 2.54e-3 | 204 | 180 | 0.9 | 102 | 0.56 | 1.31 | 0.71 |

The cold widths are the full y extent of the columns, projected along z, that hold any T < 2 × 10⁴ K gas. Requiring N_cold > 10¹⁸ cm⁻² gives the same widths.

**What it means.**

- The head size scales with Ṁ, but less steeply than R₀ ∝ Ṁ^½ (a factor √10 = 3.2):
  - from Ṁ = 0.01 to 0.1 the standoff grows ×2.1;
  - the cold width at x = −0.5 kpc grows ×2.5.
- The measured standoff is 0.9–1.9 R₀.
- At x = 0 the fiducial run has almost no cold gas: one cell, so its cold head starts just behind the black hole. The other two runs have cold gas there.
- **Caveat:** R₀ of the fiducial run is only 4 cells, so its standoff and widths are uncertain to about ±1 cell (±16 pc).

---

## Item 6 (optional): surface-brightness profile along the tail

**Skipped.** The repo has no observed [O III] or Hα surface-brightness profile along the tail. It has only:

- the digitized Fig. 7 head map (r = 50–65 kpc, colour rank, not flux);
- the digitized Fig. 7 and Fig. 10 velocity points.

---

## Things that disagree with the paper, or need checking

1. **Velocity jump (Item 3).** The fiducial run has no ~600 km/s jump across the head: the range is 46 km/s through the PSF and 91 km/s without it.
2. **Cooling threshold (Item 2).** The far-tail cold mass is gas just above f = 10⁻³; ⟨log f⟩ is about −3 at x < −45 kpc. The tail's cold mass therefore depends on this numerical choice.
3. **Ambient deceleration in tCGM (Item 1)** is real: 76 km/s at x ≈ −44 kpc at t = 60, 0 at the inflow face, and growing with time. uCGM's ambient gas stays within 15 km/s.
4. **Absolute SB (Item 4)** cannot be compared without an observed flux. The map includes the (1+z)⁴ dimming. Its 5 % deficit from mixing 7.95 kpc/″ with Planck18 is now fixed, and Fig. 9 has been regenerated. Fig. 10 (`velocity.py`) uses no angular scale or distance, and regenerating it gives a pixel-identical image. The Fig. 9 caption's PSF has been corrected from 0.1″ to 0.15″.
5. **Time label.** Frame 60 is t = 58.7 Myr, not 60 Myr, because the time unit is 0.978 Myr.
6. **Cold masses and inflow density** match the paper and the athinputs. No tail lengths were measured here.
7. The constant Ṁ was checked in the local AthenaK checkout (`~/Meemik/athenak_MR`, branch `feature/metallicity`, `src/pgen/turb_tcgm.cpp`: `MdotT` returns `mdot0`). Branch `remote/rohini` was not checked.
