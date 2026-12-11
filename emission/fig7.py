"""
A run against Fig. 7 of the JWST paper (van Dokkum et al. 2026): the [O III]
map near the tip (top of Fig. 7) and v_LOS along it (middle panel).

    python main.py fig7                              # config.FIG7
    python main.py fig7 --run tcgm_v200 --name fig7_laminar
    python main.py fig7 --saturate 0.5 --psf-fwhm 0.15

Panels, top to bottom, all on the paper's r (kpc from the galaxy; the black
hole at r_bh):

  1. observed [O III] map, digitized from Fig. 7 (emission/data/
     vandokkum2026_fig7_oiii_strip.csv; per 0.05" pixel, value = position along
     the figure's colour map, 0 = darkest blue .. 1 = red; the paper's stretch
     is not given, so it ranks brightness, it is not a flux);
  2. the run's [O III] map on the same grid (0.05" pixels of the paper's
     kpc_per_arcsec, Gaussian PSF, i, the projection of emission/projection.py;
     surface brightness with D_L = (1+z)^2 D_A of that same scale, so pixel
     size and distance come from one cosmology),
     linear from 0 (or, with ``stretch`` "log", ``decades`` below the top) to
     its brightest pixel times ``saturate``, or to a fixed ``vmax`` (the same
     for every run), brighter = red, in the same colours, zero flux at
     ``floor`` along them (the observed sky sits at ~0.1, not darkest blue);
  3. profiles along r of both maps, mean over |b| <= profile_b, each scaled
     to its peak (observed: colour value, simulated: flux / peak);
  4. v_LOS: the run's [O III]-weighted mean (velocity.py's sums, bins of
     ``v_bin``, cut where there is no cold gas) and the Fig. 7 points
     (Keck r < 61 kpc, JWST r > 61 kpc; emission/data/
     vandokkum2026_fig7_velocity.csv); with ``axis`` also the gas on the
     motion axis: v_LOS = -[(v_x + v_bh) sin i + v_z cos i] of the cells with
     |y|, |z| < axis_radius, averaged per x, at r = r_bh + x cos i (thin), and
     the same seen through the PSF (thick): Gaussian of FWHM psf_fwhm along r,
     weighted by volume (axis_weight "volume": every on-axis cell counts, as
     if all of them emitted alike) or by [O III] ("line": only what emits).
     The PSF also mixes in off-axis gas across b, which is left out here.

The fluxes are compared in shape only (both normalised).  Printed: the r of
each map's peak and the r range where each profile is above half its peak.
Images go to ``<out>/emission/<name>.<NNNNN>.<format>``; the map and v_LOS
sums are cached as for ``emission`` and ``velocity``, the on-axis profile in
``<out>/emission/cache/axis_<table>_a<axis_radius>.<NNNNN>.npz``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402

if "." in __package__:  # imported as vis_athenak.emission
    from .. import config
    from ..plotting.quantities import emission_tag, emitting, get, hydrogen_density, metallicity
    from ..plotting.slice2d import apply_fonts, parse_frames, time_title
    from ..simulation_data import SimulationData
    from ..utils.units import Units
else:  # run from the repo root
    import config
    from plotting.quantities import emission_tag, emitting, get, hydrogen_density, metallicity
    from plotting.slice2d import apply_fonts, parse_frames, time_title
    from simulation_data import SimulationData
    from utils.units import Units

from . import table as emission_table  # noqa: E402
from .projection import (FWHM_SIGMA, KPC_CGS, frame_maps, line_label,  # noqa: E402
                         luminosity_distance_from_scale, observed, read_cache, write_cache)
from .velocity import COLD, bh_velocity, frame_sums, read_points, rebin, weight_label  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
# Fig. 7's colour map (digitized): blue, cyan, green, yellow, red
FIG7_COLORS = [(15, 43, 245), (117, 252, 253), (117, 252, 76), (252, 255, 84), (234, 51, 35)]


def fig7_cmap():
    """The colours of Fig. 7, equally spaced by RGB distance as in the digitizing."""
    nodes = np.array(FIG7_COLORS, float)
    steps = np.linalg.norm(np.diff(nodes, axis=0), axis=1)
    pos = np.concatenate([[0], np.cumsum(steps)]) / steps.sum()
    cmap = LinearSegmentedColormap.from_list("fig7", list(zip(pos, nodes / 255.0)))
    cmap.set_over(nodes[-1] / 255.0)
    return cmap


def read_strip(path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(r centres, b centres, value[n_r, n_b]) of the digitized Fig. 7 map."""
    d = np.loadtxt(path, delimiter=",", comments="#", ndmin=2)
    r, b = np.unique(d[:, 0]), np.unique(d[:, 1])
    value = np.full((r.size, b.size), np.nan)
    value[np.searchsorted(r, d[:, 0]), np.searchsorted(b, d[:, 1])] = d[:, 2]
    return r, b, value


def _edges(centres: np.ndarray) -> np.ndarray:
    step = np.median(np.diff(centres))
    return np.concatenate([centres - 0.5 * step, [centres[-1] + 0.5 * step]])


def profile(value: np.ndarray, r: np.ndarray, b: np.ndarray, half_width: float,
            r_range) -> np.ndarray:
    """Mean over |b| <= half_width, scaled to its peak within r_range."""
    p = np.nanmean(value[:, np.abs(b) <= half_width], axis=1)
    return p / np.nanmax(p[(r >= r_range[0]) & (r <= r_range[1])])


def half_range(r: np.ndarray, p: np.ndarray) -> tuple[float, float, float]:
    """(r of the peak, lowest and highest r of the contiguous part above 1/2 around it)."""
    k = int(np.nanargmax(p))
    lo = hi = k
    while lo > 0 and p[lo - 1] >= 0.5:
        lo -= 1
    while hi < p.size - 1 and p[hi + 1] >= 0.5:
        hi += 1
    return r[k], r[lo], r[hi]


# ── Gas on the motion axis ───────────────────────────────────────────────

def axis_project(frame, params: dict, radius: float, line: str, table) -> dict:
    """Per x cell of the cells with |y|, |z| < radius (kpc): x (kpc), the mean
    v_x + v_bh and v_z (km/s, CGM frame), the line luminosity (erg/s) and the
    luminosity-weighted sums of both velocities."""
    if frame.coordinates != "cartesian":
        raise NotImplementedError(f"needs a Cartesian run, not {frame.coordinates!r}")
    u = Units.from_params(params)
    length = u.length_cgs / KPC_CGS
    x1, x2, x3 = (np.asarray(frame.grid[k], dtype=float) * length for k in ("x1v", "x2v", "x3v"))
    j = np.flatnonzero(np.abs(x2) < radius)
    k = np.flatnonzero(np.abs(x3) < radius)
    if j.size == 0 or k.size == 0:  # thinner than a cell: the cells nearest the axis
        j, k = np.array([np.argmin(np.abs(x2))]), np.array([np.argmin(np.abs(x3))])
    cut = (slice(k[0], k[-1] + 1), slice(j[0], j[-1] + 1), slice(None))
    kms = u.factor("velocity", "km/s")
    vx = np.asarray(get(frame, "velx", params), dtype=float)[cut] * kms + bh_velocity(params) * kms
    vz = np.asarray(get(frame, "velz", params), dtype=float)[cut] * kms
    nH = np.asarray(hydrogen_density(frame, params, table.X_H), dtype=float)[cut]
    T = np.asarray(get(frame, "temp", params, units="K"), dtype=float)[cut]
    v1, v2, v3 = frame.cell_volume_factors
    dV = (v3[cut[0], None, None] * v2[None, cut[1], None] * v1[None, None, :]) * u.length_cgs**3
    Z = metallicity(frame, params)
    lum = emission_table.line_emissivities(table, [line], nH, T,
                                           None if Z is None else Z[cut])[line] * dV
    on = emitting(frame, params)  # no emission from cells the run does not cool
    if on is not None:
        lum = np.where(on[cut], lum, 0.0)
    return dict(x=x1, vx=vx.mean(axis=(0, 1)), vz=vz.mean(axis=(0, 1)),
                lum=lum.sum(axis=(0, 1)), lum_vx=(lum * vx).sum(axis=(0, 1)),
                lum_vz=(lum * vz).sum(axis=(0, 1)), time=np.array(frame.time))


def frame_axis(frame, params: dict, opts: dict, recompute: bool = False) -> dict:
    """`axis_project`, from the cache where possible."""
    table = emission_table.default_table()
    path = (Path(opts["outdir"]) / "emission" / "cache"
            / f"axis_{Path(table.path.name).stem}{emission_tag(params)}_{opts['line']}_a{opts['axis_radius']:g}"
              f".{frame.number:05d}.npz")
    prof = {} if recompute else read_cache(path)
    if not prof:
        prof = axis_project(frame, params, opts["axis_radius"], opts["line"], table)
        write_cache(path, prof)
    return prof


def axis_vlos(prof: dict, opts: dict):
    """(r, v_LOS on the axis, v_LOS seen through the PSF along r), km/s."""
    i = np.radians(opts["inclination"])
    s, c = np.sin(i), np.cos(i)
    r = opts["r_bh"] + prof["x"] * c
    v = -(prof["vx"] * s + prof["vz"] * c)
    if opts["axis_weight"] == "line":
        w, wv = prof["lum"], -(prof["lum_vx"] * s + prof["lum_vz"] * c)
    else:  # every on-axis cell alike
        w, wv = np.ones_like(v), v
    sigma = opts["psf_fwhm"] * opts["kpc_per_arcsec"] / FWHM_SIGMA / np.median(np.diff(r))  # cells
    if sigma > 0:
        w_s = gaussian_filter1d(w, sigma, mode="nearest")
        with np.errstate(divide="ignore", invalid="ignore"):
            v_psf = np.where(w_s > 0, gaussian_filter1d(wv, sigma, mode="nearest") / w_s, np.nan)
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            v_psf = np.where(w > 0, wv / w, np.nan)
    return r, v, v_psf


# ── Plot ─────────────────────────────────────────────────────────────────

def simulated_map(maps: dict, opts: dict):
    """
    The run's map as observed (PSF, surface brightness) on the paper's r:
    (map, r centres, b centres, r edges, b edges).
    """
    sim = observed(maps[opts["line"]], opts)
    re, be = maps["r_edges"] + opts["r_bh"], maps["b_edges"]
    return sim, 0.5 * (re[1:] + re[:-1]), 0.5 * (be[1:] + be[:-1]), re, be


def draw_maps(ax_obs, ax_sim, maps: dict, opts: dict, fonts: dict | None = None,
              colorbar: bool = True, labels: bool = True):
    """
    The observed (digitized) [O III] map on ``ax_obs`` and the run's on
    ``ax_sim`` in the same colours (``stretch``, ``decades``, ``floor``), over
    the same b; with ``colorbar`` the simulated map's colour bar right of
    ``ax_sim``, with ``labels`` the panel labels and b axis labels.  Returns
    the simulated map's image.
    """
    fonts = fonts or {}
    r_bh, rlim = opts["r_bh"], opts["r_range"]
    cmap = fig7_cmap()
    ro, bo, vo = read_strip(opts["strip"])
    sim, rs, bs, re, be = simulated_map(maps, opts)
    window = ((rs >= rlim[0]) & (rs <= rlim[1]))[:, None] & (np.abs(bs) <= opts["b_max"])[None, :]
    peak = sim[window].max()
    # colour scale: fixed (vmax, same for every run) or this run's brightest pixel x saturate
    vmax = opts.get("vmax") or opts["saturate"] * peak
    log = opts["stretch"] == "log"
    vmin = vmax * 10.0 ** -opts["decades"] if log else 0.0
    print(f"  map: brightest pixel {peak:.3g}, colour scale {vmin:.3g}-{vmax:.3g} erg/s/cm^2/arcsec^2"
          f" ({opts['stretch']})")
    ax_obs.imshow(vo.T, origin="lower", extent=(*_edges(ro)[[0, -1]], *_edges(bo)[[0, -1]]),
                  cmap=cmap, norm=Normalize(0, 1), interpolation="nearest", aspect="auto")
    # floor: colour of zero flux, as the observed map's sky/noise sits above the darkest blue
    sim_cmap = (LinearSegmentedColormap.from_list("fig7_floor", cmap(np.linspace(opts["floor"], 1.0, 256)))
                if opts["floor"] > 0 else cmap)
    sim_cmap.set_over(cmap(1.0))
    ax_sim.set_facecolor(sim_cmap(0.0))
    im = ax_sim.imshow(sim.T, origin="lower", extent=(re[0], re[-1], be[0], be[-1]), cmap=sim_cmap,
                       norm=LogNorm(vmin, vmax, clip=True) if log else Normalize(0, vmax),
                       interpolation="nearest",
                       aspect="auto")
    # colour bar of the simulated map, outside the panel (keeps the panels aligned)
    if colorbar:
        cax = ax_sim.inset_axes([1.015, 0.0, 0.025, 1.0])
        cbar = ax_sim.figure.colorbar(im, cax=cax, extend="max" if vmax < peak else "neither")
        cbar.set_label("erg s$^{-1}$ cm$^{-2}$\narcsec$^{-2}$", fontsize=fonts.get("ticks") or "small")
        cbar.ax.tick_params(labelsize=fonts.get("ticks") or "small")
        if not log:  # log ticks are already 10^n
            cbar.formatter.set_powerlimits((0, 0))
            cbar.ax.yaxis.get_offset_text().set_fontsize(fonts.get("ticks") or "small")
    # both maps over the same b: the shown range, within the digitized map's extent
    bo_edges = _edges(bo)
    blim = (max(-opts["b_max"], bo_edges[0]), min(opts["b_max"], bo_edges[-1]))
    texts = [t.replace("<run>", opts["label"]) for t in opts["panel_labels"]]
    for ax, text in ((ax_obs, texts[0]), (ax_sim, texts[1])):
        ax.set_ylim(*blim)
        if not labels:
            ax.axvline(r_bh, color="w", lw=0.6, ls=":")
            continue
        ax.set_ylabel("b [kpc]")
        ax.text(0.01, 0.92, text, transform=ax.transAxes, ha="left", va="top", color="w",
                fontsize=fonts.get("legend") or "small")
        ax.axvline(r_bh, color="w", lw=0.6, ls=":")

    return im


def plot_fig7(maps: dict, sums: dict, frame, params: dict, opts: dict, path: Path,
              axis: dict | None = None) -> Path:
    apply_fonts()
    fonts = opts.get("fonts") or {}
    plt.rcParams.update({k: v for k, v in {
        "axes.labelsize": fonts.get("label"), "xtick.labelsize": fonts.get("ticks"),
        "ytick.labelsize": fonts.get("ticks"), "legend.fontsize": fonts.get("legend")}.items()
        if v is not None})
    if fonts.get("weight"):  # e.g. "normal" instead of config.FONTS' bold, for this figure
        weight = fonts["weight"]
        plt.rcParams.update({"font.weight": weight, "axes.labelweight": weight,
                             "axes.titleweight": weight, "figure.titleweight": weight,
                             "mathtext.default": "bf" if weight == "bold" else "regular"})
    r_bh, rlim = opts["r_bh"], opts["r_range"]
    ro, bo, vo = read_strip(opts["strip"])
    sim, rs, bs, _, _ = simulated_map(maps, opts)
    p_panel, v_panel = opts["profile_panel"], opts["velocity_panel"]
    heights = [1.0, 1.0] + ([1.1] if p_panel else []) + ([2.4] if v_panel else [])
    w, h = opts["figsize"]  # for the figure with all four panels; shorter with fewer
    if not v_panel:
        h *= (sum(heights) + 0.6) / (1.0 + 1.0 + 1.1 + 2.4 + 1.4)
    fig, axes = plt.subplots(len(heights), 1, figsize=(w, h), sharex=True, layout="constrained",
                             gridspec_kw=dict(height_ratios=heights))
    axes = list(axes)
    ax_obs, ax_sim = axes.pop(0), axes.pop(0)
    ax_p = axes.pop(0) if p_panel else None
    ax_v = axes.pop(0) if v_panel else None
    draw_maps(ax_obs, ax_sim, maps, opts, fonts)
    # profiles along r
    po = profile(vo, ro, bo, opts["profile_b"], rlim)
    ps = profile(sim, rs, bs, opts["profile_b"], rlim)
    if ax_p is not None:
        ax_p.plot(ro, po, color="k", drawstyle="steps-mid", label="JWST (colour value)")
        ax_p.plot(rs, ps, color=opts["color"], drawstyle="steps-mid", label=f"{opts['label']} (flux)")
        ax_p.set_ylim(0, 1.08)
        ax_p.set_ylabel("[O III] / peak")
        ax_p.legend(loc="upper left", frameon=False)
        ax_p.grid(alpha=0.3)
    for name, r, p in (("JWST", ro, po), (opts["label"], rs[(rs >= rlim[0]) & (rs <= rlim[1])],
                                          ps[(rs >= rlim[0]) & (rs <= rlim[1])])):
        rp, r0, r1 = half_range(r, p)
        print(f"  {name}: [O III] peak at r = {rp:.2f} kpc, above half the peak at "
              f"r = {r0:.2f}-{r1:.2f} kpc (|b| <= {opts['profile_b']:g} kpc)")

    if ax_v is None:
        bottom = ax_p if ax_p is not None else ax_sim
        bottom.set_xlabel("r [kpc]")
        bottom.set_xlim(*rlim)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=opts["dpi"], bbox_inches="tight")
        plt.close(fig)
        return path

    # v_LOS
    r, mean, spread, _ = rebin(sums, opts["line"], opts["v_bin"])
    _, _, _, cold = rebin(sums, COLD, opts["v_bin"])
    mean, spread = np.where(cold <= 0, np.nan, mean), np.where(cold <= 0, np.nan, spread)
    ax_v.plot(r + r_bh, mean, color=opts["color"], lw=1.5,
              label=f"{weight_label(opts['line'])}-weighted")
    ax_v.fill_between(r + r_bh, mean - spread, mean + spread, color=opts["color"], alpha=0.2, lw=0)
    if axis is not None:
        ra, va, va_psf = axis_vlos(axis, opts)
        where = f"$|y|, |z| < {opts['axis_radius']:g}$ kpc"
        ax_v.plot(ra, va, color=opts["axis_color"], lw=0.8, label=f"on axis, {where}")
        if opts["psf_fwhm"] > 0:
            weight = "[O III]-weighted" if opts["axis_weight"] == "line" else "volume-weighted"
            ax_v.plot(ra, va_psf, color=opts["axis_color"], lw=2.0,
                      label=f"on axis through the PSF ({opts['psf_fwhm']:g}\", {weight})")
    pts = read_points(opts["points"])
    for src, marker, name in ((0, "o", "Keck/LRIS"), (1, "s", "JWST/NIRSpec")):
        p = pts[pts[:, 4] == src]
        ax_v.errorbar(p[:, 0], p[:, 1], yerr=p[:, 2], xerr=p[:, 3] if src else None, fmt=marker,
                      ms=3, color="k", elinewidth=0.8, capsize=0, label=name, zorder=5)
    ax_v.axhline(0.0, color="0.5", lw=0.8, ls=":")
    ax_v.axvline(r_bh, color="0.5", lw=0.8, ls=":")
    ax_v.set_ylim(*opts["v_lim"])
    ax_v.set_ylabel(r"$v_{\rm LOS}$ [km s$^{-1}$]")
    ax_v.set_xlabel("r [kpc]")
    ax_v.set_xlim(*rlim)
    ax_v.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False,
                title=opts["label"], title_fontsize=fonts.get("legend") or "medium",
                fontsize=fonts.get("legend") or "small")
    ax_v.text(0.99, 0.97, f"{time_title(frame, params, opts)}, i = {opts['inclination']:g}°",
              transform=ax_v.transAxes, ha="right", va="top", color="0.3",
              fontsize=fonts.get("legend") or "small")
    ax_v.grid(alpha=0.3)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=opts["dpi"], bbox_inches="tight")
    plt.close(fig)
    return path


# ── Command line ─────────────────────────────────────────────────────────

def default_opts(run: str, outdir: Path | None = None, **overrides) -> dict:
    """
    FIG7's settings as ``main`` builds them with no flags, for other figures
    (e.g. plotting.hst_compare) that draw the same maps; the emission table
    must be configured (`emission_table.configure`) before `frame_maps`.
    """
    fc, plot = config.FIG7, config.PLOT
    outdir = outdir or config.resolve(run)["out"]
    data = {k: (Path(fc[k]) if Path(fc[k]).is_absolute() else REPO / fc[k]) for k in ("strip", "points")}
    opts = dict(line=fc["line"], lines=[fc["line"]], ratios=[], split_wind=False,
                inclination=fc["inclination"], z=fc["z"], pixel=fc["pixel"],
                pixel_kpc=fc["pixel"] * fc["kpc_per_arcsec"],
                D_L=luminosity_distance_from_scale(fc["z"], fc["kpc_per_arcsec"]),
                psf_fwhm=fc["psf_fwhm"], subsample=fc["subsample"], r_bh=fc["r_bh"],
                r_range=tuple(fc["r_range"]), b_max=fc["b_max"], saturate=fc["saturate"],
                vmax=fc.get("vmax"), stretch=fc.get("stretch", "linear"),
                decades=fc.get("decades", 2.5), floor=fc.get("floor", 0.0),
                kpc_per_arcsec=fc["kpc_per_arcsec"],
                panel_labels=fc.get("panel_labels") or ["RBH-1, JWST [O III]", "<run> [O III]"],
                label=(fc.get("labels") or {}).get(run, run), outdir=outdir, **data,
                time_units=plot["time_units"], time_decimals=plot["time_decimals"])
    opts.update(overrides)
    return opts


def main(argv=None):
    if not hasattr(config, "FIG7"):
        raise SystemExit("main.py fig7: config.py has no FIG7")
    fc, em, vc, plot = config.FIG7, config.EMISSION, config.VELOCITY, config.PLOT
    parser = argparse.ArgumentParser(prog="main.py fig7", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    run_default = fc.get("run") or config.RUN
    parser.add_argument("--run", default=run_default, choices=list(config.SIMULATIONS),
                        help=f"run (default: {run_default})")
    parser.add_argument("--frames", nargs="+",
                        default=[str(f) for f in fc["frames"]] if fc.get("frames") else None,
                        help="frame numbers or ranges (default: FIG7['frames'], else the run's)")
    parser.add_argument("--inclination", type=float, default=fc["inclination"], help="degrees")
    parser.add_argument("--psf-fwhm", type=float, default=fc["psf_fwhm"], help="arcsec; 0 = none")
    parser.add_argument("--r-bh", type=float, default=fc["r_bh"], help="BH on the paper's r, kpc")
    parser.add_argument("--r-range", type=float, nargs=2, default=fc["r_range"], help="kpc")
    parser.add_argument("--saturate", type=float, default=fc["saturate"],
                        help="simulated map: red above this fraction of its brightest pixel")
    parser.add_argument("--vmax", type=float, default=fc.get("vmax"),
                        help="simulated map: fixed top of the colour scale, erg/s/cm^2/arcsec^2 "
                             "(same for every run; overrides --saturate)")
    parser.add_argument("--stretch", choices=["log", "linear"], default=fc.get("stretch", "linear"),
                        help="simulated map's colour scale")
    parser.add_argument("--decades", type=float, default=fc.get("decades", 2.5),
                        help="log stretch: decades shown below the top of the colour scale")
    parser.add_argument("--floor", type=float, default=fc.get("floor", 0.0),
                        help="simulated map: position along the colour map of zero flux (0 = darkest blue)")
    parser.add_argument("--profile-b", type=float, default=fc["profile_b"],
                        help="profiles: mean over |b| <= this, kpc")
    parser.add_argument("--v-bin", type=float, default=fc["v_bin"], help="v_LOS bins, kpc")
    parser.add_argument("--panel-labels", nargs=2, default=fc.get("panel_labels"),
                        metavar=("OBSERVED", "SIMULATED"),
                        help="labels of the two maps; <run> = the run's label")
    parser.add_argument("--profile-panel", action=argparse.BooleanOptionalAction,
                        default=fc.get("profile_panel", False),
                        help="the panel of both [O III] profiles along r (always printed)")
    parser.add_argument("--velocity-panel", action=argparse.BooleanOptionalAction,
                        default=fc.get("velocity_panel", False),
                        help="the v_LOS panel (with the Fig. 7 points) under the maps and profiles")
    parser.add_argument("--axis", action=argparse.BooleanOptionalAction, default=fc.get("axis", True),
                        help="v_LOS of the gas on the motion axis, also through the PSF")
    parser.add_argument("--axis-radius", type=float, default=fc.get("axis_radius", 0.05),
                        help="on axis = |y|, |z| < this, kpc")
    parser.add_argument("--axis-weight", choices=["volume", "line"], default=fc.get("axis_weight", "volume"),
                        help="PSF smoothing weighted by volume (all on-axis gas) or by [O III]")
    parser.add_argument("--name", default=fc["name"])
    parser.add_argument("--outdir", help="folder holding emission/ and velocity/ (default: the run's out)")
    parser.add_argument("--dpi", type=int, default=plot["dpi"])
    parser.add_argument("--format", default=plot["format"])
    parser.add_argument("--metallicity", choices=list(emission_table.METALLICITY_MODES),
                        default=em.get("metallicity", "run"),
                        help="run: metal lines follow the Z the run's cooling uses (cool_metal_scalar); "
                             f"table: the table's Z everywhere (default: {em.get('metallicity', 'run')})")
    parser.add_argument("--mask", choices=list(emission_table.MASK_MODES),
                        default=em.get("mask", "run"),
                        help="run: no line emission from cells the run's cooling skips "
                             "(cool_mask_scalar < cool_mask_threshold); none: every cell emits "
                             f"(default: {em.get('mask', 'run')})")
    parser.add_argument("--recompute", action="store_true", help="ignore the cached maps and sums")
    args = parser.parse_args(argv)

    try:
        settings = config.resolve(args.run)
        table_path = config.emission_table_path(em["table"])
        emission_table.configure(table_path, em.get("sums", {}), args.metallicity, args.mask)
    except (RuntimeError, OSError, ValueError) as err:
        parser.error(str(err))
    sim = SimulationData(settings["athinput"], settings["data"], outputs=settings["outputs"],
                         basename=settings.get("basename"))
    wanted = parse_frames(args.frames)
    if wanted is None and settings["frames"] is not None:
        wanted = set(settings["frames"])
    frames = [f for f in sim.frames if wanted is None or f.number in wanted]
    if not frames:
        parser.error(f"no frames selected; run has frames {sim.frame_numbers}")

    outdir = Path(args.outdir) if args.outdir else settings["out"]
    data = {k: (Path(fc[k]) if Path(fc[k]).is_absolute() else REPO / fc[k]) for k in ("strip", "points")}
    opts = dict(line=fc["line"], lines=[fc["line"]], ratios=[], split_wind=False,
                inclination=args.inclination, z=fc["z"], pixel=fc["pixel"],
                pixel_kpc=fc["pixel"] * fc["kpc_per_arcsec"], D_L=luminosity_distance_from_scale(fc["z"], fc["kpc_per_arcsec"]),
                psf_fwhm=args.psf_fwhm, subsample=fc["subsample"], r_bh=args.r_bh,
                r_range=tuple(args.r_range), b_max=fc["b_max"], saturate=args.saturate, vmax=args.vmax,
                stretch=args.stretch, decades=args.decades, floor=args.floor,
                profile_b=args.profile_b, v_bin=args.v_bin, kpc_per_arcsec=fc["kpc_per_arcsec"],
                axis_radius=args.axis_radius, axis_weight=args.axis_weight,
                velocity_panel=args.velocity_panel, profile_panel=args.profile_panel,
                panel_labels=args.panel_labels or ["RBH-1, JWST [O III]", "<run> [O III]"],
                axis_color=fc.get("axis_color", "tab:purple"), v_lim=fc["v_lim"],
                label=(fc.get("labels") or {}).get(args.run, args.run), color=fc["color"],
                fonts=fc.get("fonts"), figsize=fc["figsize"], name=args.name, dpi=args.dpi,
                format=args.format, outdir=outdir, **data,
                time_units=plot["time_units"], time_decimals=plot["time_decimals"])
    # v_LOS sums as velocity.py makes them (same cache)
    vopts = dict(weights=[fc["line"], COLD], inclination=args.inclination, v_bh_override=vc["v_bh"],
                 dr=vc["dr"], dv=vc["dv"], v_range=tuple(vc["v_range"]), T_cold=vc["T_cold"],
                 b_range=vc["b_range"],
                 cache_dir=(outdir / "velocity" / "cache" / args.run) if args.outdir
                 else outdir / "velocity" / "cache")
    print(f"{args.run}: {len(frames)} frames, {line_label(fc['line'])}, pixel {opts['pixel_kpc']:.4g} kpc")
    for frame in frames:
        try:
            maps = frame_maps(frame, sim.params, opts, args.recompute)
            sums = frame_sums(frame, sim.params, vopts, args.recompute) if args.velocity_panel else None
            axis = (frame_axis(frame, sim.params, opts, args.recompute)
                    if args.velocity_panel and args.axis else None)
        finally:
            frame.unload()
        path = outdir / "emission" / f"{args.name}.{frame.number:05d}.{args.format}"
        print(f"  saved {plot_fig7(maps, sums, frame, sim.params, opts, path, axis)}", flush=True)


if __name__ == "__main__":
    main()
