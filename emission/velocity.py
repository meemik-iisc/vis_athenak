"""
Line-of-sight velocity along the wake, for comparison with Fig. 10 (and,
zoomed in, Fig. 7) of van Dokkum et al. (2026, JWST paper).

    python main.py velocity                              # config.VELOCITY
    python main.py velocity --runs tcgm_v200_turb tcgm_v200 --frames 60
    python main.py velocity --xlim 59 65 --bin 0.25 --name velocity_tip   # tip, cf. Fig. 7
    python main.py velocity --keck keck_fig10.csv        # digitized Keck points on top

Geometry as in emission/projection.py: the line of sight is
n = (sin i, 0, cos i) in (x1, x2, x3), the observer is on the +n side (so the
black hole, moving along +x1 through the CGM, comes toward the observer), and

    r = x1 cos i - x3 sin i       projected distance along the motion (BH at 0)
    v_LOS = -u . n = -[(v1 + v_BH) sin i + v3 cos i]

with u = (v1 + v_BH, v2, v3) the velocity in the CGM frame (the simulation
runs in the BH frame, the CGM flowing in -x1 at v_BH).  v_LOS < 0 is
blueshifted, as in the paper.  The paper's r (distance from the galaxy) is
r_obs = r_bh + r, with r_bh = 62 kpc the paper's r• of Eq. 19.

For every weight (an emission line from the Cloudy table, luminosity
eps dV; or ``cold``, the mass of gas below T_cold) each cell is binned in
(r, v_LOS): a position-velocity diagram, like the Keck 2D spectrum behind
Fig. 10.  The weighted mean v_LOS and dispersion per r bin come from exact
sums (sum w, sum w v, sum w v^2), not from the velocity bins.  Sums are cached
per frame in ``<out>/velocity/cache/<table>_i<i>_dr<dr>_dv<dv>_T<T_cold>.NNNNN.npz``;
--recompute ignores the cache.

Several runs go on one figure (--runs; colour = run, line style = weight).
The figure shows the diagram of one weight of the first run (grey, each r
column scaled to its peak by default), the mean v_LOS of each run and weight with a band of
± the weighted standard deviation of v_LOS in each bin, the paper's Eq. 19 fit
(v0 = -301 km/s, delay 16 kpc, mixing length 26 kpc), Eq. 19 fitted to the
simulation, and optionally Keck points from a CSV file (columns r [kpc],
v [km/s], optional v error).  Eq. 19:

    v(d) = v0 exp(-max(0, d - d_delay) / l_mix),   d = r_bh - r_obs

With ``axis`` (--axis) also all gas on the motion axis, any temperature:
the volume- (or mass-) weighted mean v_LOS of the cells with |y|, |z| <
axis_radius in each x cell, at r = r_bh + x cos i (dash-dotted, the run's
colour), cached in ``<cache>/axis_a<axis_radius>.NNNNN.npz``.

Images go to ``<out>/velocity/<name>.<NNNNN>.<format>``.  Cartesian runs
only; every frame is read whole.
"""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm, Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.optimize import curve_fit  # noqa: E402

if "." in __package__:  # imported as vis_athenak.emission
    from .. import config
    from ..plotting.quantities import emission_tag, emitting, get, hydrogen_density, metallicity
    from ..plotting.slice2d import apply_fonts, n_workers, parse_frames, time_title
    from ..plotting.timeseries import draw_note
    from ..simulation_data import SimulationData
    from ..utils.units import Units
else:  # run from the repo root
    import config
    from plotting.quantities import emission_tag, emitting, get, hydrogen_density, metallicity
    from plotting.slice2d import apply_fonts, n_workers, parse_frames, time_title
    from plotting.timeseries import draw_note
    from simulation_data import SimulationData
    from utils.units import Units

from . import table as emission_table  # noqa: E402
from .projection import KPC_CGS, _edges, line_label  # noqa: E402

COLD = "cold"  # weight name: mass of gas below T_cold


def weight_label(name: str) -> str:
    return "cold gas mass" if name == COLD else line_label(name)


def bh_velocity(params: dict) -> float:
    """v_bh of the athinput's <problem>, code units (CGM flows in -x1 at this speed)."""
    try:
        return float(params["problem"]["v_bh"])
    except KeyError:
        raise KeyError("athinput has no <problem> v_bh; give --v-bh") from None


# ── Position-velocity sums ───────────────────────────────────────────────

def pv_project(frame, params: dict, weights: list[str], table, inclination: float,
               v_bh: float, dr: float, v_edges: np.ndarray, T_cold: float,
               b_range=None) -> dict:
    """
    For one frame: {"r_edges" (kpc), "v_edges" (km/s), and per weight w
    "<w>/pv": (n_r, n_v) sum of w in (r, v_LOS) bins, "<w>/sum", "<w>/sum_v",
    "<w>/sum_v2": (n_r,) sums of w, w v, w v^2 per r bin}.  Line weights are
    erg/s, ``cold`` is g; v_bh in code units.  See the module doc.
    """
    if frame.coordinates != "cartesian":
        raise NotImplementedError(f"velocity maps need Cartesian runs, not {frame.coordinates!r}")
    u = Units.from_params(params)
    length = u.length_cgs / KPC_CGS
    c, s = math.cos(math.radians(inclination)), math.sin(math.radians(inclination))

    # Line-of-sight velocity of each cell, km/s (k, j, i)
    kms = u.factor("velocity", "km/s")
    v_los = -((np.asarray(get(frame, "velx", params), dtype=float) + v_bh) * (s * kms))
    v_los -= np.asarray(get(frame, "velz", params), dtype=float) * (c * kms)

    # Weights of each cell
    v1, v2, v3 = frame.cell_volume_factors
    dV = (v3[:, None, None] * v2[None, :, None] * v1[None, None, :]) * u.length_cgs**3
    T = np.asarray(get(frame, "temp", params, units="K"), dtype=float)
    w = {}
    lines = [n for n in weights if n != COLD]
    if lines:
        nH = hydrogen_density(frame, params, table.X_H)
        eps = emission_table.line_emissivities(table, lines, nH, T, metallicity(frame, params))
        del nH
        on = emitting(frame, params)  # no emission from cells the run does not cool
        if on is not None:
            eps = {n: np.where(on, e, 0.0) for n, e in eps.items()}
            del on
        w.update({n: eps.pop(n) * dV for n in lines})
    if COLD in weights:
        rho = np.asarray(get(frame, "dens", params), dtype=float) * u.density_cgs
        w[COLD] = np.where(T < T_cold, rho * dV, 0.0)
        del rho
    del T, dV

    # Sky position: r of each (k, i), b of each j
    x1v, x2v, x3v = (np.asarray(frame.grid[k], dtype=float) * length
                     for k in ("x1v", "x2v", "x3v"))
    x1f, x3f = (np.asarray(frame.grid[k], dtype=float) * length for k in ("x1f", "x3f"))
    corners = [a * c - b * s for a in x1f[[0, -1]] for b in x3f[[0, -1]]]
    r_edges = _edges(min(corners), max(corners), dr)
    n_r, n_v = r_edges.size - 1, v_edges.size - 1
    r = x1v[None, :] * c - x3v[:, None] * s                                   # (k, i)
    ir = np.clip(((r - r_edges[0]) / dr).astype(np.int64), 0, n_r - 1)
    ir = np.broadcast_to(ir[:, None, :], v_los.shape)                         # (k, j, i)
    keep = np.ones(v_los.shape, dtype=bool)
    if b_range is not None:
        inside = (x2v >= b_range[0]) & (x2v <= b_range[1])
        keep &= inside[None, :, None]
    iv = np.searchsorted(v_edges, v_los, side="right") - 1
    in_v = keep & (iv >= 0) & (iv < n_v)

    out = {"r_edges": r_edges, "v_edges": np.asarray(v_edges, dtype=float)}
    ir_k, v_k = ir[keep], v_los[keep]
    pv_index = ir[in_v] * n_v + iv[in_v]
    for name, weight in w.items():
        wk = weight[keep]
        out[f"{name}/sum"] = np.bincount(ir_k, weights=wk, minlength=n_r)
        out[f"{name}/sum_v"] = np.bincount(ir_k, weights=wk * v_k, minlength=n_r)
        out[f"{name}/sum_v2"] = np.bincount(ir_k, weights=wk * v_k**2, minlength=n_r)
        out[f"{name}/pv"] = np.bincount(pv_index, weights=weight[in_v],
                                        minlength=n_r * n_v).reshape(n_r, n_v)
    return out


def cache_path(cache_dir: Path, table_name: str, opts: dict, number: int, z_tag: str = "") -> Path:
    v0, v1 = opts["v_range"]
    tag = (f"{Path(table_name).stem}{z_tag}_i{opts['inclination']:g}_dr{opts['dr']:g}"
           f"_dv{opts['dv']:g}_v{v0:g}_{v1:g}_T{opts['T_cold']:g}")
    if opts["b_range"] is not None:
        tag += f"_b{opts['b_range'][0]:g}_{opts['b_range'][1]:g}"
    if opts["v_bh_override"] is not None:
        tag += f"_vbh{opts['v_bh_override']:g}"
    return Path(cache_dir) / f"{tag}.{number:05d}.npz"


def frame_sums(frame, params: dict, opts: dict, recompute: bool = False) -> dict:
    """`pv_project` of the weights in opts, from the cache where possible."""
    from .projection import read_cache, write_cache
    table = emission_table.default_table()
    path = cache_path(opts["cache_dir"], table.path.name, opts, frame.number, emission_tag(params))
    sums = {} if recompute else read_cache(path)
    missing = [n for n in opts["weights"] if f"{n}/pv" not in sums]
    if missing:
        v_bh = opts["v_bh_override"] if opts["v_bh_override"] is not None else bh_velocity(params)
        v_edges = np.arange(opts["v_range"][0], opts["v_range"][1] + 0.5 * opts["dv"], opts["dv"])
        sums.update(pv_project(frame, params, missing, table, opts["inclination"], v_bh,
                               opts["dr"], v_edges, opts["T_cold"], opts["b_range"]))
        sums["time"] = np.array(frame.time)
        write_cache(path, sums)
    return sums


# ── All gas on the motion axis ───────────────────────────────────────────

def axis_project(frame, params: dict, radius: float, v_bh: float) -> dict:
    """
    Per x1 cell, the cells with |x2|, |x3| < radius (kpc; the cells nearest
    the axis if thinner): "x" (kpc) and the volume and mass sums "vol",
    "vol_vx", "vol_vz", "mass", "mass_vx", "mass_vz" (cm^3, g, times km/s),
    with v_x = v1 + v_bh in the CGM frame.  All temperatures.
    """
    if frame.coordinates != "cartesian":
        raise NotImplementedError(f"velocity maps need Cartesian runs, not {frame.coordinates!r}")
    u = Units.from_params(params)
    length = u.length_cgs / KPC_CGS
    x1, x2, x3 = (np.asarray(frame.grid[k], dtype=float) * length for k in ("x1v", "x2v", "x3v"))
    j = np.flatnonzero(np.abs(x2) < radius)
    k = np.flatnonzero(np.abs(x3) < radius)
    if j.size == 0:
        j = np.array([np.argmin(np.abs(x2))])
    if k.size == 0:
        k = np.array([np.argmin(np.abs(x3))])
    cut = (slice(k[0], k[-1] + 1), slice(j[0], j[-1] + 1), slice(None))
    kms = u.factor("velocity", "km/s")
    vx = (np.asarray(get(frame, "velx", params), dtype=float)[cut] + v_bh) * kms
    vz = np.asarray(get(frame, "velz", params), dtype=float)[cut] * kms
    v1, v2, v3 = frame.cell_volume_factors
    dV = (v3[cut[0], None, None] * v2[None, cut[1], None] * v1[None, None, :]) * u.length_cgs**3
    dm = np.asarray(get(frame, "dens", params), dtype=float)[cut] * u.density_cgs * dV
    return {"x": x1, "vol": dV.sum(axis=(0, 1)), "vol_vx": (dV * vx).sum(axis=(0, 1)),
            "vol_vz": (dV * vz).sum(axis=(0, 1)), "mass": dm.sum(axis=(0, 1)),
            "mass_vx": (dm * vx).sum(axis=(0, 1)), "mass_vz": (dm * vz).sum(axis=(0, 1)),
            "time": np.array(frame.time)}


def frame_axis(frame, params: dict, opts: dict, recompute: bool = False) -> dict:
    """`axis_project`, from ``<cache_dir>/axis_a<radius>[_vbh<v>].NNNNN.npz`` where possible."""
    from .projection import read_cache, write_cache
    tag = f"axis_a{opts['axis_radius']:g}"
    if opts["v_bh_override"] is not None:
        tag += f"_vbh{opts['v_bh_override']:g}"
    path = Path(opts["cache_dir"]) / f"{tag}.{frame.number:05d}.npz"
    prof = {} if recompute else read_cache(path)
    if not prof:
        v_bh = opts["v_bh_override"] if opts["v_bh_override"] is not None else bh_velocity(params)
        prof = axis_project(frame, params, opts["axis_radius"], v_bh)
        write_cache(path, prof)
    return prof


def axis_vlos(prof: dict, inclination: float, weight: str = "volume"):
    """(r from the BH = x cos i, kpc; v_LOS = -(v_x sin i + v_z cos i), km/s)
    of the on-axis gas, ``weight`` "volume" or "mass" mean per x cell."""
    i = math.radians(inclination)
    key = "vol" if weight == "volume" else "mass"
    w = prof[key]
    with np.errstate(divide="ignore", invalid="ignore"):
        v = -(prof[f"{key}_vx"] * math.sin(i) + prof[f"{key}_vz"] * math.cos(i)) / w
    return prof["x"] * math.cos(i), np.where(w > 0, v, np.nan)


# ── Profiles and Eq. 19 ──────────────────────────────────────────────────

def rebin(sums: dict, name: str, width: float):
    """(r centres, weighted mean v, dispersion, total weight) per bin of
    ``width`` kpc, from the fine sums of ``name``."""
    r_edges = sums["r_edges"]
    dr = r_edges[1] - r_edges[0]
    k = max(int(round(width / dr)), 1)
    n = (r_edges.size - 1) // k * k
    total = {q: sums[f"{name}/{q}"][:n].reshape(-1, k).sum(axis=1)
             for q in ("sum", "sum_v", "sum_v2")}
    edges = r_edges[:n + 1:k]
    with np.errstate(divide="ignore", invalid="ignore"):
        good = total["sum"] > 0
        mean = np.where(good, total["sum_v"] / total["sum"], np.nan)
        var = np.where(good, total["sum_v2"] / total["sum"] - mean**2, np.nan)
    return 0.5 * (edges[1:] + edges[:-1]), mean, np.sqrt(np.clip(var, 0.0, None)), total["sum"]


def eq19(d, v0, d_delay, l_mix):
    """JWST paper Eq. 19 vs distance d behind the BH (kpc, projected)."""
    return v0 * np.exp(-np.maximum(0.0, d - d_delay) / l_mix)


def fit_eq19(d, v, d_range):
    """Least-squares (v0, d_delay, l_mix) and their 1-sigma errors, or None."""
    lo, hi = d_range
    sel = np.isfinite(v) & (d >= (lo if lo is not None else -np.inf)) \
        & (d <= (hi if hi is not None else np.inf))
    if sel.sum() < 4:
        return None
    p0 = (np.nanmean(v[sel & (d < np.nanpercentile(d[sel], 20))]), 5.0, 20.0)
    try:
        p, cov = curve_fit(eq19, d[sel], v[sel], p0=p0,
                           bounds=([-2000.0, 0.0, 0.1], [2000.0, 200.0, 1e4]))
    except (RuntimeError, ValueError):
        return None
    return p, np.sqrt(np.diag(cov))


def read_points(path) -> np.ndarray:
    """Digitized points: rows of r [kpc], v [km/s] and optionally v error."""
    return np.loadtxt(path, delimiter=",", comments="#", ndmin=2)


# ── Plot ─────────────────────────────────────────────────────────────────

WEIGHT_LINESTYLES = {"OIII_5007": "-", "Ha": "-.", COLD: "--"}  # others: ":"
AXIS_LINESTYLE = (0, (3, 1, 1, 1, 1, 1))  # all gas on the motion axis
RUN_COLORS = ["tab:blue", "tab:red", "tab:green", "tab:purple", "tab:orange", "tab:brown"]


def _pv_image(ax, sums: dict, weight: str, opts: dict) -> None:
    """Grey position-velocity diagram of ``weight``, r_obs on x."""
    pv = np.array(sums[f"{weight}/pv"], dtype=float)
    if opts["pv_norm"] == "column":
        peak = pv.max(axis=1, keepdims=True)
        pv = np.divide(pv, peak, out=np.zeros_like(pv), where=peak > 0)
        norm = Normalize(0.0, 1.0)
    elif opts["pv_norm"] == "log":
        top = pv.max() if pv.max() > 0 else 1.0
        pv = np.where(pv > 0, pv, np.nan)
        norm = LogNorm(top * 10.0 ** -opts["pv_decades"], top, clip=True)
    else:
        norm = Normalize(0.0, pv.max() if pv.max() > 0 else 1.0)
    re, ve = sums["r_edges"] + opts["r_bh"], sums["v_edges"]
    cmap = plt.get_cmap("Greys").copy()
    cmap.set_bad("white")
    ax.imshow(pv.T, origin="lower", extent=(re[0], re[-1], ve[0], ve[-1]), norm=norm,
              cmap=cmap, aspect="auto", interpolation="nearest", alpha=0.8)


def plot_velocity(runs: list[tuple[str, dict, str, dict | None]], frame, params: dict, opts: dict,
                  path: Path) -> Path:
    """
    Mean v_LOS vs r_obs of each run in ``runs`` [(label, sums, colour, axis)], one
    line style per weight; the diagram of the first run in grey behind them.
    With ``axis`` (frame_axis' sums, or None) also the v_LOS of all gas on the
    motion axis per x cell, at r = x cos i (dash-dotted, the run's colour).
    ``frame``/``params`` (of the first run) give the time in the note.
    Two legends: the runs (colour; only if more than one) at legend_loc, and
    the weights (line style), fits and data at legend2_loc.  With one weight
    there is a single legend at legend_loc: the runs, fits and data.
    Curves are cut upstream of the BH and in bins where mask_weight (e.g.
    the cold gas mass) is at most mask_min of the run's total.
    """
    apply_fonts()
    fonts = opts.get("fonts") or {}  # this figure only, e.g. smaller for one column
    plt.rcParams.update({k: v for k, v in {
        "axes.labelsize": fonts.get("label"), "xtick.labelsize": fonts.get("ticks"),
        "ytick.labelsize": fonts.get("ticks")}.items() if v is not None})
    lw = opts.get("linewidth", 2.0)
    r_bh = opts["r_bh"]
    fig, ax = plt.subplots(figsize=opts["figsize"], layout="constrained")
    if opts["pv_weight"]:
        _pv_image(ax, runs[0][1], opts["pv_weight"], opts)

    d = np.linspace(0.0, r_bh, 400)
    extra = []  # fits, observed curve, data: in the second legend
    if opts.get("axis") and any(axis is not None for *_, axis in runs):
        extra.append(Line2D([], [], color="0.3", lw=opts.get("axis_linewidth", lw), ls=AXIS_LINESTYLE,
                            label=f"all gas on axis, $|y|, |z| < {opts['axis_radius']:g}$ kpc "
                                  f"({opts['axis_weight']}-weighted)"))
    for label, sums, color, axis in runs:
        if axis is not None:  # all gas on the motion axis
            r, v = axis_vlos(axis, opts["inclination"], opts["axis_weight"])
            if opts.get("cut_upstream", True):
                v = np.where(r > 0, np.nan, v)
            ax.plot(r + r_bh, v, color=color, ls=AXIS_LINESTYLE, lw=opts.get("axis_linewidth", lw))
        cut = None
        if opts.get("mask_weight"):  # bins without (enough) cold gas, say
            _, _, _, mass = rebin(sums, opts["mask_weight"], opts["bin"])
            cut = mass <= (opts.get("mask_min") or 0.0) * mass.sum()
        for name in opts["curves"]:
            r, mean, spread, _ = rebin(sums, name, opts["bin"])
            cut = np.zeros(r.shape, bool) if cut is None else cut
            if opts.get("cut_upstream", True):
                cut = cut | (r > 0)
            mean, spread = np.where(cut, np.nan, mean), np.where(cut, np.nan, spread)
            ax.plot(r + r_bh, mean, lw=lw, color=color, ls=WEIGHT_LINESTYLES.get(name, ":"))
            if opts["band"]:  # weighted standard deviation of v_LOS in each bin
                ax.fill_between(r + r_bh, mean - spread, mean + spread, color=color,
                                alpha=opts["band_alpha"], lw=0)
            if not (opts["fit"] and name == opts["fit_weight"]):
                continue
            fit = fit_eq19(-r, mean, opts["fit_range"])
            if fit is None:
                print(f"  {label}: Eq. 19 fit failed")
                continue
            (v0, dd, lm), (e0, ed, el) = fit
            extra.append(ax.plot(
                r_bh - d, eq19(d, v0, dd, lm), color=color, ls=":", lw=1.5,
                label=f"Eq. 19 fit: $v_0$ = {v0:.0f}, $\\Delta r$ = {dd:.1f}, $l$ = {lm:.1f}")[0])
            print(f"  {label}: Eq. 19 fit to {weight_label(name)}: v0 = {v0:.0f} ± {e0:.0f} km/s, "
                  f"d_delay = {dd:.1f} ± {ed:.1f} kpc, l_mix = {lm:.1f} ± {el:.1f} kpc")
    obs = opts["observed"]
    if obs:
        extra += ax.plot(r_bh - d, eq19(d, obs["v0"], obs["d_delay"], obs["l_mix"]), color="k", lw=1.5,
                label=(f"Eq. 19, observed: $v_0$ = {obs['v0']:g}, $\\Delta r$ = {obs['d_delay']:g}, "
                       f"$l$ = {obs['l_mix']:g}"))
    if opts["keck"] is not None:
        pts = read_points(opts["keck"])
        err = pts[:, 2] if pts.shape[1] > 2 else None
        extra.append(ax.errorbar(pts[:, 0], pts[:, 1], yerr=err, fmt="o", ms=opts.get("markersize", 3), color="k",
                                 ecolor="k", elinewidth=0.8, capsize=0,
                                 label="Keck/LRIS [O III]", zorder=5))

    sums0 = runs[0][1]
    ax.axhline(0.0, color="0.5", lw=0.8, ls=":")
    ax.axvline(r_bh, color="0.5", lw=0.8, ls=":")
    ax.set_xlim(*(opts["xlim"] or (sums0["r_edges"][0] + r_bh, sums0["r_edges"][-1] + r_bh)))
    ax.set_ylim(*(opts["ylim"] or opts["v_range"]))
    ax.set_xlabel((opts.get("xlabel") or "r [kpc]   (black hole at <r_bh> kpc)")
                  .replace("<r_bh>", f"{r_bh:g}"))
    ax.set_ylabel(r"$v_{\rm LOS}$ [km s$^{-1}$]")
    ax.grid(alpha=0.3)
    # legends: runs by colour; weights by line style (in grey), then fits and data
    run_handles = [Line2D([], [], color=color, lw=lw, label=label) for label, _, color, _ in runs]
    if len(opts["curves"]) == 1:  # one legend: runs, then fits and data
        ax.legend(handles=run_handles + extra, loc=opts["legend_loc"],
                  fontsize=opts["legend_fontsize"])
    else:
        weights = [Line2D([], [], color="0.3", lw=lw, ls=WEIGHT_LINESTYLES.get(name, ":"),
                          label=f"{weight_label(name)}-weighted") for name in opts["curves"]]
        second = ax.legend(handles=weights + extra, loc=opts["legend2_loc"],
                           fontsize=opts["legend_fontsize"])
        if len(runs) > 1:
            ax.add_artist(second)
            ax.legend(handles=run_handles, loc=opts["legend_loc"],
                      fontsize=opts["legend_fontsize"])
    note = opts.get("note")
    if note and note.get("text"):  # e.g. the time and inclination
        draw_note(ax, note, note["text"].replace("<run>", runs[0][0])
                  .replace("<time>", time_title(frame, params, opts))
                  .replace("<i>", f"{opts['inclination']:g}"))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=opts["dpi"])
    plt.close(fig)
    return path


def _frame_job(job) -> Path:
    """Worker: sums (cached or computed) of frame ``number`` of every run, and the figure."""
    number, runs, opts, table_path, sums_def, recompute = job
    emission_table.configure(table_path, sums_def, opts["metallicity"], opts["mask"])
    curves = []
    for label, frame, params, cache_dir, color in runs:
        o = {**opts, "cache_dir": cache_dir}
        try:
            sums = frame_sums(frame, params, o, recompute)
            axis = frame_axis(frame, params, o, recompute) if opts["axis"] else None
            curves.append((label, sums, color, axis))
        finally:
            frame.unload()
    path = Path(opts["outdir"]) / "velocity" / f"{opts['name']}.{number:05d}.{opts['format']}"
    return plot_velocity(curves, runs[0][1], runs[0][2], opts, path)


# ── Command line ─────────────────────────────────────────────────────────

def _none_or_float(text: str):
    return None if text.lower() == "none" else float(text)


def main(argv=None):
    if not hasattr(config, "VELOCITY"):
        raise SystemExit("main.py velocity: config.py has no VELOCITY settings")
    vc, plot, em = config.VELOCITY, config.PLOT, config.EMISSION
    parser = argparse.ArgumentParser(
        prog="main.py velocity",
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    runs_default = vc.get("runs") or [config.RUN]
    parser.add_argument("--runs", "--run", nargs="+", default=runs_default,
                        choices=list(config.SIMULATIONS),
                        help=f"simulations on one plot, the first one's diagram in grey (default: {runs_default})")
    parser.add_argument("--frames", nargs="+",
                        help=f"frame numbers and/or ranges like 0:61:5 (default: {vc['frames']})")
    parser.add_argument("--table", default=em["table"],
                        help=f"emission table, relative to $EMISSION_TABLE_DIR (default: {em['table']})")
    parser.add_argument("--weights", nargs="+", default=vc["weights"],
                        help=f"table lines, sums or 'cold' (default: {vc['weights']})")
    parser.add_argument("--pv-weight", default=vc["pv_weight"],
                        help=f"weight of the grey diagram; 'none' = no diagram (default: {vc['pv_weight']})")
    parser.add_argument("--pv-norm", choices=["column", "log", "linear"], default=vc["pv_norm"],
                        help=f"diagram scaling (default: {vc['pv_norm']})")
    parser.add_argument("--inclination", type=float, default=vc["inclination"],
                        help=f"degrees (default: {vc['inclination']:g})")
    parser.add_argument("--v-bh", type=_none_or_float, default=vc["v_bh"],
                        help="BH speed, code units; none = athinput's <problem> v_bh "
                             f"(default: {vc['v_bh']})")
    parser.add_argument("--r-bh", type=float, default=vc["r_bh"],
                        help=f"black hole's distance from the galaxy, kpc (default: {vc['r_bh']:g})")
    parser.add_argument("--dr", type=float, default=vc["dr"],
                        help=f"fine r bins of the cached sums, kpc (default: {vc['dr']:g})")
    parser.add_argument("--dv", type=float, default=vc["dv"],
                        help=f"velocity bins, km/s (default: {vc['dv']:g})")
    parser.add_argument("--v-range", type=float, nargs=2, default=vc["v_range"],
                        help=f"velocity bins span, km/s (default: {vc['v_range']})")
    parser.add_argument("--b-range", type=float, nargs=2, default=vc["b_range"],
                        help=f"slit: b range used, kpc (default: {vc['b_range']}, None = all)")
    parser.add_argument("--T-cold", type=float, default=vc["T_cold"],
                        help=f"K, for the cold weight (default: {vc['T_cold']:g})")
    parser.add_argument("--bin", type=float, default=vc["bin"],
                        help=f"r bins of the mean curves, kpc (default: {vc['bin']:g})")
    parser.add_argument("--band", action=argparse.BooleanOptionalAction, default=vc["band"],
                        help="shade mean ± the weighted spread of v_LOS in each bin "
                             f"(default: {vc['band']})")
    parser.add_argument("--fit", action=argparse.BooleanOptionalAction, default=vc["fit"],
                        help=f"fit Eq. 19 to the simulation (default: {vc['fit']})")
    parser.add_argument("--fit-weight", default=vc["fit_weight"],
                        help=f"curve fitted (default: {vc['fit_weight']})")
    parser.add_argument("--fit-range", type=_none_or_float, nargs=2, default=vc["fit_range"],
                        help=f"distance d behind the BH fitted, kpc; none = open (default: {vc['fit_range']})")
    parser.add_argument("--keck", default=vc["keck"],
                        help=f"CSV of digitized Keck points r,v[,err] (default: {vc['keck']})")
    parser.add_argument("--axis", action=argparse.BooleanOptionalAction, default=vc.get("axis", False),
                        help="v_LOS of all gas on the motion axis (|y|, |z| < --axis-radius) per x "
                             f"(default: {vc.get('axis', False)})")
    parser.add_argument("--axis-radius", type=float, default=vc.get("axis_radius", 0.05),
                        help=f"on axis = |y|, |z| < this, kpc (default: {vc.get('axis_radius', 0.05):g})")
    parser.add_argument("--axis-weight", choices=["volume", "mass"], default=vc.get("axis_weight", "volume"),
                        help=f"mean over the on-axis cells of each x (default: {vc.get('axis_weight', 'volume')})")
    parser.add_argument("--xlim", type=float, nargs=2, default=vc["xlim"],
                        help=f"r_obs shown, kpc (default: {vc['xlim']})")
    parser.add_argument("--ylim", type=float, nargs=2, default=vc["ylim"],
                        help=f"v shown, km/s (default: {vc['ylim']}, None = v_range)")
    parser.add_argument("--note", default=(vc.get("note") or {}).get("text"),
                        help="text inside the panel at VELOCITY['note'] x, y; <time> = "
                             "'t = ... Myr', <i> = inclination, <run> = the first run; '' = none")
    parser.add_argument("--name", default=vc["name"], help=f"file name stem (default: {vc['name']})")
    parser.add_argument("--outdir", help="folder holding velocity/ (default: the first run's out; "
                             "caches then go to velocity/cache/<run>/ in it)")
    parser.add_argument("--dpi", type=int, default=plot["dpi"])
    parser.add_argument("--format", default=plot["format"], help="image format")
    parser.add_argument("--metallicity", choices=list(emission_table.METALLICITY_MODES),
                        default=em.get("metallicity", "run"),
                        help="run: metal lines follow the Z the run's cooling uses (cool_metal_scalar); "
                             f"table: the table's Z everywhere (default: {em.get('metallicity', 'run')})")
    parser.add_argument("--mask", choices=list(emission_table.MASK_MODES),
                        default=em.get("mask", "run"),
                        help="run: no line emission from cells the run's cooling skips "
                             "(cool_mask_scalar < cool_mask_threshold); none: every cell emits "
                             f"(default: {em.get('mask', 'run')})")
    parser.add_argument("--recompute", action="store_true", help="ignore the cached sums")
    parser.add_argument("-w", "--workers", "-c", "--cores", dest="workers", type=int,
                        default=n_workers(),
                        help=f"parallel worker processes, 1 = serial (default: {n_workers()})")
    args = parser.parse_args(argv)
    pv_weight = None if str(args.pv_weight).lower() == "none" else args.pv_weight
    mask_weight = vc.get("mask_weight")
    weights = list(dict.fromkeys([*args.weights, *([pv_weight] if pv_weight else []),
                                  *([args.fit_weight] if args.fit else []),
                                  *([mask_weight] if mask_weight else [])]))

    try:
        settings = {run: config.resolve(run) for run in args.runs}
        table_path = config.emission_table_path(args.table)
        emission_table.configure(table_path, em.get("sums", {}), args.metallicity, args.mask)
        table = emission_table.default_table()
    except (RuntimeError, OSError, ValueError, KeyError) as err:
        parser.error(str(err))
    for line in weights:
        if line == COLD:
            continue
        unknown = [c for c in emission_table.components(line) if c not in table.lines]
        if unknown:
            parser.error(f"weight {line!r}: {unknown} not in {table.path.name} "
                         f"(lines {table.lines}, sums {list(emission_table.sums())}, or 'cold')")
    if args.keck is not None:  # relative paths: from here, else from the repo root
        keck = Path(args.keck)
        if not keck.is_absolute() and not keck.is_file():
            keck = Path(__file__).resolve().parents[1] / keck
        if not keck.is_file():
            parser.error(f"--keck: no file {args.keck}")
        args.keck = keck

    sims = {run: SimulationData(st["athinput"], st["data"], outputs=st["outputs"],
                                basename=st.get("basename")) for run, st in settings.items()}
    first = args.runs[0]
    wanted = parse_frames(args.frames)
    if wanted is None:
        wanted = set(vc["frames"]) if vc["frames"] is not None else (
            set(settings[first]["frames"]) if settings[first]["frames"] is not None else None)
    numbers = [n for n in sims[first].frame_numbers if wanted is None or n in wanted]
    if not numbers:
        parser.error(f"no frames selected; {first} has frames {sims[first].frame_numbers}")
    outdir = Path(args.outdir) if args.outdir else settings[first]["out"]
    colors = vc.get("colors") or {}
    labels = vc.get("labels") or {}

    opts = dict(weights=weights, curves=args.weights, mask_weight=mask_weight,
                mask_min=vc.get("mask_min"), pv_weight=pv_weight, pv_norm=args.pv_norm,
                pv_decades=vc.get("pv_decades", 3.0), inclination=args.inclination,
                v_bh_override=args.v_bh, r_bh=args.r_bh, dr=args.dr, dv=args.dv,
                v_range=tuple(args.v_range), b_range=args.b_range, T_cold=args.T_cold,
                bin=args.bin, band=args.band, band_alpha=vc.get("band_alpha", 0.2), fit=args.fit, fit_weight=args.fit_weight,
                fit_range=tuple(args.fit_range), observed=vc["observed"], keck=args.keck,
                xlim=args.xlim, ylim=args.ylim, name=args.name, dpi=args.dpi,
                format=args.format,
                legend_loc=vc["legend_loc"],
                legend2_loc=vc.get("legend2_loc", "lower right"),
                note={**(vc.get("note") or {}), "text": args.note}, legend_fontsize=vc["legend_fontsize"],
                figsize=vc["figsize"], fonts=vc.get("fonts"), xlabel=vc.get("xlabel"),
                linewidth=vc.get("linewidth", 2.0), markersize=vc.get("markersize", 3),
                cut_upstream=vc.get("cut_upstream", True), metallicity=args.metallicity, mask=args.mask,
                axis=args.axis, axis_radius=args.axis_radius, axis_weight=args.axis_weight,
                axis_linewidth=vc.get("axis_linewidth", vc.get("linewidth", 2.0)),
                outdir=outdir,
                time_units=plot["time_units"], time_decimals=plot["time_decimals"])
    print(f"{', '.join(args.runs)}: frames {numbers}, weights {weights}, table {table}")

    jobs = []
    for number in numbers:
        runs = []
        for k, run in enumerate(args.runs):
            frame = next((f for f in sims[run].frames if f.number == number), None)
            if frame is None:
                print(f"  {run} has no frame {number}; left out of that figure")
                continue
            cache_dir = (outdir / "velocity" / "cache" / run if args.outdir
                         else settings[run]["out"] / "velocity" / "cache")
            runs.append((labels.get(run, run), frame, sims[run].params, cache_dir,
                         colors.get(run, RUN_COLORS[k % len(RUN_COLORS)])))
        jobs.append((number, runs, opts, table_path, emission_table.sums(), args.recompute))
    workers = min(args.workers, len(jobs))
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for path in pool.map(_frame_job, jobs):
                print(f"  saved {path}", flush=True)
    else:
        for job in jobs:
            print(f"  saved {_frame_job(job)}", flush=True)


if __name__ == "__main__":
    main()
