"""
Item 3: [O III]-weighted line-of-sight velocity across the head.

    python -m tier2.item3_head_velocity
    python -m tier2.item3_head_velocity --run tcgm_v200_turb_uvb --frame 60 --recompute

Compare with the ~600 km/s jump across the head seen with JWST.  The map is
made exactly as the [O III] map of emission/fig7.py (config.FIG7 and
EMISSION: [O III] 5007 from the HM12 0.2 Zsun Cloudy table, metal lines
scaled by Z/0.2 Zsun with Z = (0.2 + 0.8 f) Zsun, no emission where f < 1e-3,
i = 29 deg, 0.05" pixels at 7.95 kpc/arcsec, BH at r = 63 kpc, Gaussian PSF
FWHM 0.15"), plus, per pixel, the sum of L v_LOS with

    v_LOS = -[(v_x + v_BH) sin i + v_z cos i]      (km/s, CGM frame, as velocity.py)

Both L and L v_LOS are convolved with the PSF, so the velocity map is
<v_LOS> = PSF*(L v) / PSF*(L), what a spectrum of each pixel gives.  The L map
is checked against fig7's cached map.

Printed and saved: v_LOS at the [O III] peak (within r = 50-65 kpc,
|b| <= 2.2 kpc, as fig7), max - min of v_LOS over the pixels within 1 kpc of
the peak that are brighter than 10% of it, and the same with no PSF; profiles
of SB and v_LOS along r through the peak (the peak's b row, and the mean over
|b| <= 0.6 kpc weighted by L).

Output: tier2/output/item3_head_velocity_map.png, item3_head_velocity_profile.png
(+ .json); per-pixel sums cached in tier2/output/cache/item3_<run>.<NNNNN>.npz.
"""

from __future__ import annotations

import argparse
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

from .common import (LABELS, OUT, Units, config, coords_kpc, get_frame, load_sim,  # noqa: E402
                     read_cache, save_json, v_bh_code, write_cache)

if "." in __package__:
    from ..emission import table as emission_table
    from ..emission.projection import FWHM_SIGMA, frame_maps, luminosity_distance_from_scale, sky_edges
    from ..plotting.quantities import emitting, get, hydrogen_density, metallicity
else:
    from emission import table as emission_table
    from emission.projection import FWHM_SIGMA, frame_maps, luminosity_distance_from_scale, sky_edges
    from plotting.quantities import emitting, get, hydrogen_density, metallicity

NEAR = 1.0      # kpc around the peak
BRIGHT = 0.1    # fraction of the peak SB
PROFILE_B = 0.6  # kpc


def fig7_opts(outdir) -> dict:
    """The sky/projection settings of emission/fig7.py (config.FIG7)."""
    fc = config.FIG7
    return dict(line=fc["line"], lines=[fc["line"]], ratios=[], split_wind=False,
                inclination=fc["inclination"], z=fc["z"], pixel=fc["pixel"],
                pixel_kpc=fc["pixel"] * fc["kpc_per_arcsec"], D_L=luminosity_distance_from_scale(fc["z"], fc["kpc_per_arcsec"]),
                psf_fwhm=fc["psf_fwhm"], subsample=fc["subsample"], r_bh=fc["r_bh"],
                r_range=tuple(fc["r_range"]), b_max=fc["b_max"], outdir=outdir)


def configure_emission() -> None:
    em = config.EMISSION
    emission_table.configure(config.emission_table_path(em["table"]), em.get("sums", {}),
                             em.get("metallicity", "run"), em.get("mask", "run"))


def project_lv(frame, params, opts) -> dict:
    """Per sky pixel: L and L v_LOS of opts["line"] (erg/s, erg/s km/s), as emission.projection.project."""
    table = emission_table.default_table()
    u = Units.from_params(params)
    line = opts["line"]
    frame.load(["dens", "velx", "velz", "eint", "s_00"])
    nH = hydrogen_density(frame, params, table.X_H)
    T = np.asarray(get(frame, "temp", params, units="K"), dtype=float)
    L = emission_table.line_emissivities(table, [line], nH, T, metallicity(frame, params))[line]
    del nH, T
    on = emitting(frame, params)
    if on is not None:
        L = np.where(on, L, 0.0)
        del on
    v1, v2, v3 = frame.cell_volume_factors
    L *= (v3[:, None, None] * v2[None, :, None] * v1[None, None, :]) * u.length_cgs**3

    c, s = math.cos(math.radians(opts["inclination"])), math.sin(math.radians(opts["inclination"]))
    kms = u.factor("velocity", "km/s")
    v = -((np.asarray(get(frame, "velx", params), dtype=float) + v_bh_code(params)) * (s * kms))
    v -= np.asarray(get(frame, "velz", params), dtype=float) * (c * kms)
    Lv = L * v
    del v

    x1v, x2v, x3v, *_ = coords_kpc(frame, params)
    r_edges, b_edges = sky_edges(frame, params, opts["inclination"], opts["pixel_kpc"])
    n_r, n_b = r_edges.size - 1, b_edges.size - 1
    r = x1v[None, :] * c - x3v[:, None] * s
    ir = np.clip(((r - r_edges[0]) / opts["pixel_kpc"]).astype(np.int64), 0, n_r - 1)
    ib = np.clip(((x2v - b_edges[0]) / opts["pixel_kpc"]).astype(np.int64), 0, n_b - 1)
    index = (ir[:, None, :] * n_b + ib[None, :, None]).ravel()
    out = dict(r_edges=r_edges, b_edges=b_edges, time=np.array(frame.time))
    out["L"] = np.bincount(index, weights=L.ravel(), minlength=n_r * n_b).reshape(n_r, n_b)
    out["Lv"] = np.bincount(index, weights=Lv.ravel(), minlength=n_r * n_b).reshape(n_r, n_b)
    return out


def psf(a: np.ndarray, opts: dict) -> np.ndarray:
    if opts["psf_fwhm"] <= 0:
        return a
    return gaussian_filter(a, opts["psf_fwhm"] / FWHM_SIGMA / opts["pixel"], mode="constant")


def sb(L: np.ndarray, opts: dict) -> np.ndarray:
    """erg/s per pixel -> erg/s/cm^2/arcsec^2 (as emission.projection.observed, after the PSF)."""
    return L / (4.0 * math.pi * opts["D_L"]**2) / opts["pixel"]**2


def head_numbers(L, Lv, rc, bc, window, opts, with_psf: bool) -> dict:
    o = dict(opts, psf_fwhm=opts["psf_fwhm"] if with_psf else 0.0)
    Ls, Lvs = psf(L, o), psf(Lv, o)
    S = sb(Ls, o)
    with np.errstate(divide="ignore", invalid="ignore"):
        V = np.where(Ls > 0, Lvs / Ls, np.nan)
    Sw = np.where(window, S, -np.inf)
    ip, jp = np.unravel_index(int(np.argmax(Sw)), S.shape)
    peak = S[ip, jp]
    dist = np.hypot(rc[:, None] - rc[ip], bc[None, :] - bc[jp])
    sel = window & (dist <= NEAR) & (S >= BRIGHT * peak)
    vs = V[sel]
    imax, imin = np.argmax(np.where(sel, V, -np.inf)), np.argmin(np.where(sel, V, np.inf))
    loc = lambda k: (rc[np.unravel_index(k, S.shape)[0]], bc[np.unravel_index(k, S.shape)[1]])  # noqa: E731
    # along r through the peak, within the bright part of that row
    row = (S[:, jp] >= BRIGHT * peak) & (np.abs(rc - rc[ip]) <= NEAR)
    return dict(S=S, V=V, ip=ip, jp=jp, sel=sel, numbers=dict(
        psf_fwhm_arcsec=o["psf_fwhm"], peak_sb=peak, peak_r=rc[ip], peak_b=bc[jp], v_at_peak=V[ip, jp],
        n_pixels=int(sel.sum()), v_max=vs.max(), v_min=vs.min(), v_max_minus_min=vs.max() - vs.min(),
        v_max_at_rb=loc(imax), v_min_at_rb=loc(imin),
        L_weighted_mean_v=float((Lvs[sel]).sum() / Ls[sel].sum()),
        row_through_peak_v_max_minus_min=float(np.nanmax(V[row, jp]) - np.nanmin(V[row, jp])),
    ))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default=config.FIG7.get("run") or "tcgm_v200_turb_uvb")
    p.add_argument("--frame", type=int, default=60)
    p.add_argument("--recompute", action="store_true")
    args = p.parse_args(argv)

    configure_emission()
    sim, settings = load_sim(args.run)
    frame = get_frame(sim, args.frame)
    opts = fig7_opts(settings["out"])
    name = f"item3_{args.run}.{args.frame:05d}"
    data = {} if args.recompute else read_cache(name)
    try:
        if not data:
            data = project_lv(frame, sim.params, opts)
            write_cache(name, data)
        ref = frame_maps(frame, sim.params, opts)  # fig7's cached map (computed if missing)
    finally:
        frame.unload()
    L, Lv = data["L"], data["Lv"]
    check = float(np.abs(L - ref[opts["line"]]).max() / ref[opts["line"]].max())
    print(f"  L map vs fig7's cached map: max |diff| / max = {check:.2e}")

    r_bh = opts["r_bh"]
    rc = 0.5 * (data["r_edges"][1:] + data["r_edges"][:-1]) + r_bh
    bc = 0.5 * (data["b_edges"][1:] + data["b_edges"][:-1])
    window = (((rc >= opts["r_range"][0]) & (rc <= opts["r_range"][1]))[:, None]
              & (np.abs(bc) <= opts["b_max"])[None, :])
    res = head_numbers(L, Lv, rc, bc, window, opts, True)
    raw = head_numbers(L, Lv, rc, bc, window, opts, False)
    S, V, ip, jp = res["S"], res["V"], res["ip"], res["jp"]

    # profiles along r through the peak
    Ls, Lvs = psf(L, opts), psf(Lv, opts)
    band = np.abs(bc) <= PROFILE_B
    with np.errstate(divide="ignore", invalid="ignore"):
        v_band = Lvs[:, band].sum(axis=1) / Ls[:, band].sum(axis=1)
    sb_band = S[:, band].mean(axis=1)
    rwin = (rc >= opts["r_range"][0]) & (rc <= opts["r_range"][1])
    numbers = dict(run=args.run, frame=args.frame, time_code=float(data["time"]),
                   L_map_check_vs_fig7=check, with_psf=res["numbers"], no_psf=raw["numbers"],
                   profile=dict(r=rc[rwin], sb_row=S[rwin, jp], v_row=V[rwin, jp],
                                sb_band_mean=sb_band[rwin], v_band=v_band[rwin], band_b=PROFILE_B))
    for tag, n in (("PSF 0.15\"", res["numbers"]), ("no PSF", raw["numbers"])):
        print(f"  {tag}: peak SB {n['peak_sb']:.3g} at r = {n['peak_r']:.2f}, b = {n['peak_b']:.2f}; "
              f"v_LOS at peak {n['v_at_peak']:.0f} km/s; within {NEAR:g} kpc & > {BRIGHT:g} peak "
              f"({n['n_pixels']} px): {n['v_min']:.0f} .. {n['v_max']:.0f}, range {n['v_max_minus_min']:.0f} km/s; "
              f"row through peak: range {n['row_through_peak_v_max_minus_min']:.0f}")

    label = LABELS.get(args.run, args.run)
    re_, be_ = data["r_edges"] + r_bh, data["b_edges"]
    # map
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.0, 4.6), sharex=True, layout="constrained")
    from matplotlib.colors import LogNorm
    im = a1.imshow(np.where(S > 0, S, np.nan).T, origin="lower", extent=(re_[0], re_[-1], be_[0], be_[-1]),
                   norm=LogNorm(res["numbers"]["peak_sb"] * 10**-1.5, res["numbers"]["peak_sb"]),
                   cmap="inferno", aspect="equal", interpolation="nearest")
    fig.colorbar(im, ax=a1, label="[O III] SB\nerg s$^{-1}$ cm$^{-2}$ arcsec$^{-2}$", pad=0.01)
    Vshow = np.where(S >= BRIGHT * res["numbers"]["peak_sb"] * 0.1, V, np.nan)
    im2 = a2.imshow(Vshow.T, origin="lower", extent=(re_[0], re_[-1], be_[0], be_[-1]),
                    cmap="RdBu_r", vmin=-600, vmax=200, aspect="equal", interpolation="nearest")
    fig.colorbar(im2, ax=a2, label=r"$\langle v_{\rm LOS}\rangle_{\rm [OIII]}$ [km s$^{-1}$]", pad=0.01)
    for a in (a1, a2):
        a.contour(rc, bc, (S / res["numbers"]["peak_sb"]).T, levels=[BRIGHT, 0.5], colors=["w", "k"] if a is a1 else ["0.4", "k"],
                  linewidths=0.7)
        a.add_patch(plt.Circle((rc[ip], bc[jp]), NEAR, fill=False, ls=":", color="g", lw=0.9))
        a.plot(rc[ip], bc[jp], "+", color="g")
        a.set_ylim(-2.2, 2.2)
        a.set_ylabel("b [kpc]")
    a2.set_xlim(57, 65)
    a2.set_xlabel("r [kpc]")
    a1.set_title(f"{label}, t = {args.frame}, i = {opts['inclination']:g}°, PSF {opts['psf_fwhm']:g}\" "
                 f"(contours 10%, 50% of peak; circle 1 kpc)", fontsize="small")
    path_map = OUT / "item3_head_velocity_map.png"
    path_map.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path_map, dpi=200)
    plt.close(fig)

    # profile
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(5.5, 4.5), sharex=True, layout="constrained")
    a1.plot(rc[rwin], S[rwin, jp] / res["numbers"]["peak_sb"], drawstyle="steps-mid", color="k",
            label=f"row b = {bc[jp]:.2f} kpc (peak)")
    a1.plot(rc[rwin], sb_band[rwin] / sb_band[rwin].max(), drawstyle="steps-mid", color="tab:green",
            label=f"mean |b| ≤ {PROFILE_B:g} kpc")
    a1.set_ylabel("[O III] / peak")
    a1.legend(fontsize="x-small")
    a2.plot(rc[rwin], V[rwin, jp], drawstyle="steps-mid", color="k")
    a2.plot(rc[rwin], v_band[rwin], drawstyle="steps-mid", color="tab:green")
    pts = np.loadtxt(config.FIG7["points"] if config.FIG7["points"].startswith("/") else
                     (OUT.parents[1] / config.FIG7["points"]), delimiter=",", comments="#", ndmin=2)
    a2.errorbar(pts[:, 0], pts[:, 1], yerr=pts[:, 2], fmt="o", ms=3, color="tab:red", elinewidth=0.8,
                label="Fig. 7 Keck + JWST (digitized)")
    a2.legend(fontsize="x-small")
    for a in (a1, a2):
        a.axvline(rc[ip], color="0.5", ls=":", lw=0.8)
        a.grid(alpha=0.3)
    a2.set_ylabel(r"$\langle v_{\rm LOS}\rangle_{\rm [OIII]}$ [km s$^{-1}$]")
    a2.set_xlabel("r [kpc]")
    a2.set_xlim(55, 65)
    path_prof = OUT / "item3_head_velocity_profile.png"
    fig.savefig(path_prof, dpi=200)
    plt.close(fig)
    print(f"saved {path_map}\nsaved {path_prof}\nsaved {save_json('item3_head_velocity', numbers)}")


if __name__ == "__main__":
    main()
