# Figure 7 comparison: [O III] map of the wake vs JWST

How `fig7_OIII_i29.00060.png` is made. It compares run `tcgm_v200_turb_uvb`, frame 60, with the [O III] map of RBH-1 in Fig. 7 of van Dokkum et al. (2026, ApJL 998, L27).

Reproduce it with

    python main.py fig7                 # settings in config.FIG7 (and EMISSION for the table)

The image is written to `<run out>/emission/fig7_OIII_i29.00060.png`. The code is in `emission/fig7.py`, which reuses the projection in `emission/projection.py`.

## Panel (a): observed map

- We have no access to the JWST data cube. The map was digitized from the Fig. 7 image instead, one value per 0.05″ NIRSpec pixel, and stored in `emission/data/vandokkum2026_fig7_oiii_strip.csv`.
- Each value is the pixel's position along the figure's colour map, from 0 (darkest blue) to 1 (red). The colour map is blue → cyan → green → yellow → red, spaced evenly in RGB distance.
- The paper does not give its stretch, so these values rank the brightness; they are not flux. The bright core is saturated in the paper's figure.
- r is the paper's distance from the galaxy in kpc, and b = arcsec × 7.95 kpc/arcsec (the paper's scale).
- The panel is drawn linearly from 0 to 1 in the same colours.

## Panel (b): simulated map

1. **Gas state per cell.**
   - n_H = X_H ρ / m_H, with X_H taken from the emission table.
   - T is the true temperature from the run's `uvb_table` Grackle cooling table at (n_H, T/μ), so μ varies from ~0.6 to ~1.2. This is the same T the simulation cools with.
2. **Line emissivity.**
   - ε([O III] 5007) is read from the Cloudy table `emis_HM12_z0.96_Z0.2.h5`: log ε/n_H² on a (log n_H, log T) grid, computed with the HM12 UV background at z = 0.96 (the same background as the cooling), T ≥ 100 K, Z = 0.2 Z☉.
   - The metallicity follows the run's own: Z = Z_cgm + (Z_wind − Z_cgm) f, where f is the wind mass fraction (passive scalar `s_00`, clipped to [0, 1]), Z_cgm = 0.2 Z☉ and Z_wind = 1 Z☉, as in the athinput's `cool_metal_scalar`, `cool_Z_cgm` and `cool_Z_wind`.
   - Metal lines are scaled by Z / 0.2 Z☉. An optically thin metal line is linear in its abundance at fixed n_H and T; this agrees to < 0.5% with a 1 Z☉ Cloudy table. H and He lines are not scaled.
   - Cells the run's cooling skips (wind fraction f < `cool_mask_threshold` = 10⁻³) emit nothing (`EMISSION["mask"] = "run"`), since they do not radiate in the simulation. Without this, mixed gas just below the threshold piles up near 10⁵ K and gives 99.95% of the box's [O III] (frame 60, tcgm_v200_turb_uvb), all at r ≈ 10–25 kpc; the Fig. 7 window (r = 50–65 kpc) is unchanged by it.
   - In the window the [O III] comes from wind-enriched gas: with Z = 0.2 Z☉ everywhere it would be 4.3× fainter (frame 60), with the same peak position.
3. **Projection on the sky.**
   - The black hole moves along x1, which is tilted towards the observer by i = 29°. The line of sight is (sin i, 0, cos i) in (x1, x2, x3).
   - Sky coordinates are r = r_bh + x1 cos i − x3 sin i and b = x2, with the black hole at r_bh = 63 kpc on the paper's r.
   - Each cell's luminosity ε dV is summed into 0.05″ pixels (0.3975 kpc at 7.95 kpc/arcsec), the same grid as the digitized map.
4. **Surface brightness.** SB = L_pixel / (4π D_L²) / (0.05″)², in erg s⁻¹ cm⁻² arcsec⁻², at z = 0.96. D_L = (1+z)² D_A with D_A from the same 7.95 kpc/arcsec that sizes the pixels, so SB = (L/A) / (4π (1+z)⁴) exactly (the (1+z)⁴ dimming is included). Before 2026-12-11 D_L came from Planck18 (8.16 kpc/arcsec), which made the map 5.3% too faint.
5. **PSF.** The map is convolved with a Gaussian PSF of FWHM 0.15″.
6. **Colour scale.**
   - Log, from the brightest pixel in the window shown (1.76 × 10⁻²⁰ erg s⁻¹ cm⁻² arcsec⁻²) down 1.5 decades (5.6 × 10⁻²²). Fainter pixels get the lowest colour.
   - The colours are the same as in panel (a), but zero flux sits at 0.1 along the colour map, not at the darkest blue (the `floor` setting).

Both maps are shown for 50 < r < 65 kpc and |b| < 2.2 kpc. The brightness is compared in shape only: panel (a) has no flux scale.

## How the display settings were chosen

The display settings (PSF, colour stretch, floor) were fitted by comparing the run's map, converted to colour values, with the digitized map pixel by pixel (RMS of the difference). The simulation itself was not changed.

| Setting | RMS | Note |
|---|---|---|
| PSF 0.1″, log 2.5 decades, no floor | 0.154 | starting point |
| PSF 0.2″, linear, floor 0.1 | 0.069 | best fit |
| PSF 0.2″, log 1 decade, floor 0.1 | 0.078 | best log fit |
| PSF 0.15″, log 1.5 decades, floor 0.1 | — | used |

- **Floor 0.1.** The observed sky and noise sit at a colour value of ~0.06–0.12, not 0. Without a floor, the empty background dominated the mismatch.
- **Black-hole position.** r_bh = 63 kpc was already the best fit.
- **PSF.** 0.2–0.25″ matches the observed width best, and 0.3″ or more is worse.
- **Stretch.** Linear fits the pixels best, which suggests the paper's figure is linear. Log over 1.5 decades was chosen instead to show the faint tail behind the head (r ≈ 53–60 kpc, with a knot at r ≈ 54 kpc).
- **Final PSF.** With the log stretch, a 0.2″ PSF makes the head look larger than observed, so 0.15″ is used. With 0.1″ the tail breaks into patches.

## Result (frame 60)

| | [O III] peak | Above half the peak (\|b\| ≤ 0.6 kpc) |
|---|---|---|
| JWST | r = 62.93 kpc | 61.34–63.73 kpc |
| tCGM-v200-turb | r = 62.40 kpc | 61.61–63.20 kpc |

Differences left:

- The observed bright region extends further along r.
- The observed map has brighter patches at r ≈ 50–51 and 56–59 kpc, partly off the axis, where the run's wake is uniformly faint.
- The inclination was kept at the paper's 29° and was not fitted.

## Options

The command-line flags override `config.FIG7`:

- `--stretch linear` gives the best pixel match.
- `--decades`, `--saturate`, `--floor` and `--psf-fwhm` change the display.
- `--vmax` sets a fixed top of the colour scale, so different runs can be compared on one scale.
- `--profile-panel` adds the profiles along r.
- `--velocity-panel` adds v_LOS with the Fig. 7 Keck and JWST points.
- `--run` selects another run.
