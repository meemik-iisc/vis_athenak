"""
The tip of the wake in one emission line (sum), styled like Fig. 3 (left) of
the JWST paper (van Dokkum et al. 2026), with its parabola fit.

    python main.py tip                               # config.TIP
    python main.py tip --frames 60 --psf-fwhm 0.15 --contour 0.02
    python main.py tip --run tcgm_v200 --name tip_laminar

The map is the projected line emission of emission/projection.py (same sky
geometry, cache and units: surface brightness at redshift z, Gaussian PSF),
for one line, with r on the paper's scale: r = r_bh + (x1 cos i - x3 sin i),
the black hole at r_bh.  Pixels outside the simulated box are empty.

The bow shock geometry is measured as in Sec. 3 of the paper: a parabola

    r = r_apex - b^2 / (2 R_c)          (symmetric about b = 0)

is fitted (least squares) to a faint contour of the map, at ``contour`` times
the brightest pixel (the simulation has no noise, so no "1 sigma above the
background"), using only the contour within ``fit_depth`` kpc behind its
tip (the paper: 63 <= r <= 65 kpc, apex at 64.6 kpc).  The fit gives the apex
r_apex, the radius of curvature R_c and the standoff distance R0 = (2/3) R_c
(Wilkin 1996), i.e. the black hole expected at r_apex - R0; printed and drawn
as the thick black line (paper: r_apex = 64.6, R_c = 1.8, R0 = 1.2 kpc).

Images go to ``<out>/emission/<name>.<NNNNN>.<format>``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import contourpy  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize  # noqa: E402

if "." in __package__:  # imported as vis_athenak.emission
    from .. import config
    from ..plotting.slice2d import apply_fonts, n_workers, parse_frames, time_title
    from ..plotting.timeseries import draw_note
    from ..simulation_data import SimulationData
else:  # run from the repo root
    import config
    from plotting.slice2d import apply_fonts, n_workers, parse_frames, time_title
    from plotting.timeseries import draw_note
    from simulation_data import SimulationData

from . import table as emission_table  # noqa: E402
from .projection import (KPC_CGS, frame_maps, kpc_per_arcsec, line_label,  # noqa: E402
                         luminosity_distance_cm, observed)

# Colours of Fig. 3: pale background, blue, purple, near black; saturated top orange
FIG3_COLORS = ["#e4e0e8", "#a9bfdc", "#6f86c0", "#6a4a9e", "#5b2479", "#2b0b35"]
FIG3_OVER = "#f29b1d"


def fig3_cmap(colors=None, over=None, name=None):
    """Colour map: matplotlib's ``name`` (e.g. "jet", as Fig. 7), else the list
    ``colors`` or Fig. 3's; pixels above the top in ``over`` (orange for Fig. 3)."""
    if name:
        cmap = plt.get_cmap(name).copy()
        if over:
            cmap.set_over(over)
    else:
        cmap = LinearSegmentedColormap.from_list("fig3", colors or FIG3_COLORS)
        cmap.set_over(over or FIG3_OVER)
    cmap.set_bad(cmap(0.0))
    cmap.set_under(cmap(0.0))
    return cmap


# ── Parabola fit ─────────────────────────────────────────────────────────

def outer_contour(image: np.ndarray, r: np.ndarray, b: np.ndarray, level: float):
    """(r, b) points of the contour of ``image`` (on pixel centres r, b) at
    ``level`` that reaches furthest upstream (largest r), or None."""
    lines = contourpy.contour_generator(b, r, image, name="serial").lines(level)
    lines = [np.asarray(p) for p in lines if len(p) > 2]
    if not lines:
        return None
    best = max(lines, key=lambda p: p[:, 1].max())  # columns (b, r)
    return best[:, 1], best[:, 0]


def fit_parabola(r: np.ndarray, b: np.ndarray, depth: float, r_range=None):
    """Least-squares r = r_apex - b^2/(2 R_c) to the points within ``depth``
    of the largest r (or with r in ``r_range``); dict or None."""
    if r_range is not None:
        sel = (r >= r_range[0]) & (r <= r_range[1])
    else:
        sel = r >= r.max() - depth
    if sel.sum() < 3:
        return None
    A = np.column_stack([np.ones(sel.sum()), b[sel] ** 2])
    (apex, c), *_ = np.linalg.lstsq(A, r[sel], rcond=None)
    if c >= 0:  # not opening downstream
        return None
    rc = -0.5 / c
    return dict(r_apex=apex, R_c=rc, R0=2.0 * rc / 3.0, n=int(sel.sum()),
                r_fit=(r[sel].min(), r[sel].max()))


# ── Plot ─────────────────────────────────────────────────────────────────

def plot_tip(maps: dict, frame, params: dict, opts: dict, path: Path) -> Path:
    """Fig. 3-style map of opts["line"] with the parabola fit; see the module doc."""
    apply_fonts()
    fonts = opts.get("fonts") or {}  # this figure only
    plt.rcParams.update({k: v for k, v in {
        "axes.labelsize": fonts.get("label"), "xtick.labelsize": fonts.get("ticks"),
        "ytick.labelsize": fonts.get("ticks")}.items() if v is not None})
    r_bh = opts["r_bh"]
    image = observed(maps[opts["line"]], opts)  # (n_r, n_b)
    re, be = maps["r_edges"] + r_bh, maps["b_edges"]
    rc, bc = 0.5 * (re[1:] + re[:-1]), 0.5 * (be[1:] + be[:-1])

    # Colour scale from the brightest pixel in the window
    rlim, blim = opts["r_range"], opts["b_range"]
    inside = ((rc >= rlim[0]) & (rc <= rlim[1]))[:, None] & ((bc >= blim[0]) & (bc <= blim[1]))[None, :]
    peak = image[inside].max() if inside.any() else image.max()
    top = opts["saturate"] * peak
    norm = (LogNorm(top * 10.0 ** -opts["decades"], top) if opts["stretch"] == "log"
            else Normalize(0.0, top))
    cmap = fig3_cmap(opts.get("colors"), opts.get("over"), opts.get("cmap"))

    fig, ax = plt.subplots(figsize=opts["figsize"], layout="constrained")
    ax.set_facecolor(cmap(0.0))  # outside the simulated box
    shown = np.where(image > 0, image, np.nan) if opts["stretch"] == "log" else image
    ax.imshow(shown.T, origin="lower", extent=(re[0], re[-1], be[0], be[-1]), norm=norm,
              cmap=cmap, interpolation="nearest", aspect="equal")

    fit = None
    if opts["fit"]:
        level = opts["contour"] * peak
        points = outer_contour(image, rc, bc, level)
        fit = fit_parabola(*points, opts["fit_depth"], opts["fit_range"]) if points else None
        if opts["show_contour"] and points:
            ax.plot(*points, color="0.3", lw=0.6, ls=":")
        if fit is None:
            print(f"  frame {frame.number}: no parabola fit (contour {opts['contour']:g} x peak)")
        else:
            bb = np.sqrt(2.0 * fit["R_c"] * opts["draw_depth"])
            b = np.linspace(-bb, bb, 200)
            ax.plot(fit["r_apex"] - b**2 / (2.0 * fit["R_c"]), b, color="k", lw=opts["fit_lw"])
            print(f"  frame {frame.number}: parabola to the {opts['contour']:g} x peak contour "
                  f"({fit['n']} points, r = {fit['r_fit'][0]:.2f}-{fit['r_fit'][1]:.2f} kpc): "
                  f"r_apex = {fit['r_apex']:.2f} kpc, R_c = {fit['R_c']:.2f} kpc, "
                  f"R0 = {fit['R0']:.2f} kpc -> BH expected at {fit['r_apex'] - fit['R0']:.2f} kpc "
                  f"(r_bh = {r_bh:g}; apex {fit['r_apex'] - r_bh:+.2f} kpc from the BH)")
    if opts.get("mark_bh"):
        ax.plot([r_bh], [0.0], marker="+", color="w", ms=6, mew=1.2)

    ax.set_xlim(*rlim)
    ax.set_ylim(*blim)
    ax.set_xlabel("r [kpc]")
    ax.set_ylabel("b [kpc]")
    scale = opts["pixel_kpc"] / opts["pixel"]  # kpc per arcsec
    to_arcsec = (lambda x: x / scale, lambda x: x * scale)
    ax.secondary_xaxis("top", functions=to_arcsec).set_xlabel("r [arcsec]")
    ax.secondary_yaxis("right", functions=to_arcsec).set_ylabel("b [arcsec]")
    note = opts.get("note")
    if note and note.get("text"):
        text = (note["text"].replace("<time>", time_title(frame, params, opts))
                .replace("<i>", f"{opts['inclination']:g}").replace("<line>", line_label(opts["line"])))
        if fit is not None:
            text = (text.replace("<r_apex>", f"{fit['r_apex']:.1f}")
                    .replace("<R_c>", f"{fit['R_c']:.1f}").replace("<R0>", f"{fit['R0']:.1f}"))
        draw_note(ax, note, text)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=opts["dpi"])
    plt.close(fig)
    return path


def _frame_job(job) -> Path:
    """Worker: maps (cached or computed) and figure of one frame."""
    frame, params, opts, table_path, sums, recompute = job
    emission_table.configure(table_path, sums, opts.get("metallicity"), opts.get("mask"))
    try:
        maps = frame_maps(frame, params, opts, recompute)
        path = Path(opts["outdir"]) / "emission" / f"{opts['name']}.{frame.number:05d}.{opts['format']}"
        return plot_tip(maps, frame, params, opts, path)
    finally:
        frame.unload()


# ── Command line ─────────────────────────────────────────────────────────

def main(argv=None):
    if not hasattr(config, "TIP"):
        raise SystemExit("main.py tip: config.py has no TIP")
    tc, em, plot = config.TIP, config.EMISSION, config.PLOT
    parser = argparse.ArgumentParser(prog="main.py tip", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    run_default = tc.get("run") or config.RUN
    parser.add_argument("--run", default=run_default, choices=list(config.SIMULATIONS),
                        help=f"run (default: {run_default})")
    parser.add_argument("--frames", nargs="+",
                        default=[str(f) for f in tc["frames"]] if tc.get("frames") else None,
                        help="frame numbers or ranges (default: TIP['frames'], else the run's)")
    parser.add_argument("--table", default=em["table"], help="emission table (EMISSION['table'])")
    parser.add_argument("--line", default=tc["line"], help="table line or EMISSION sum")
    parser.add_argument("--inclination", type=float, default=tc["inclination"], help="degrees")
    parser.add_argument("--z", type=float, default=tc["z"], help="redshift")
    parser.add_argument("--pixel", type=float, default=tc["pixel"], help="arcsec")
    parser.add_argument("--psf-fwhm", type=float, default=tc["psf_fwhm"], help="arcsec; 0 = none")
    parser.add_argument("--subsample", type=int, default=tc["subsample"])
    parser.add_argument("--r-bh", type=float, default=tc["r_bh"], help="BH position on r, kpc")
    parser.add_argument("--r-range", type=float, nargs=2, default=tc["r_range"], help="kpc")
    parser.add_argument("--b-range", type=float, nargs=2, default=tc["b_range"], help="kpc")
    parser.add_argument("--cmap", default=tc.get("cmap"),
                        help="matplotlib colour map, e.g. jet (Fig. 7); default: Fig. 3's colours")
    parser.add_argument("--stretch", choices=["log", "linear"], default=tc["stretch"])
    parser.add_argument("--decades", type=float, default=tc["decades"],
                        help="log stretch: decades below the saturation level")
    parser.add_argument("--saturate", type=float, default=tc["saturate"],
                        help="saturation level (orange above), fraction of the brightest pixel")
    parser.add_argument("--fit", action=argparse.BooleanOptionalAction, default=tc["fit"],
                        help="parabola fit")
    parser.add_argument("--contour", type=float, default=tc["contour"],
                        help="fitted contour, fraction of the brightest pixel")
    parser.add_argument("--fit-depth", type=float, default=tc["fit_depth"],
                        help="contour fitted within this distance behind its tip, kpc")
    parser.add_argument("--fit-range", type=float, nargs=2, default=tc.get("fit_range"),
                        help="instead: contour with r in this range fitted, kpc")
    parser.add_argument("--draw-depth", type=float, default=tc.get("draw_depth", 4.0),
                        help="parabola drawn to this distance behind the apex, kpc")
    parser.add_argument("--show-contour", action=argparse.BooleanOptionalAction,
                        default=tc.get("show_contour", False), help="the fitted contour, dotted")
    parser.add_argument("--mark-bh", action=argparse.BooleanOptionalAction,
                        default=tc.get("mark_bh", False), help="+ at the BH (r_bh, 0)")
    parser.add_argument("--name", default=tc["name"])
    parser.add_argument("--outdir", help="folder holding emission/ (default: the run's out)")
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
    parser.add_argument("--recompute", action="store_true", help="ignore the cached maps")
    parser.add_argument("-w", "--workers", "-c", "--cores", dest="workers", type=int,
                        default=n_workers(), help="parallel worker processes (each holds a 3D frame)")
    args = parser.parse_args(argv)

    try:
        settings = config.resolve(args.run)
        table_path = config.emission_table_path(args.table)
        emission_table.configure(table_path, em.get("sums", {}), args.metallicity, args.mask)
        table = emission_table.default_table()
    except (RuntimeError, OSError, ValueError) as err:
        parser.error(str(err))
    unknown = [c for c in emission_table.components(args.line) if c not in table.lines]
    if unknown:
        parser.error(f"line {args.line!r}: {unknown} not in {table.path.name}")

    sim = SimulationData(settings["athinput"], settings["data"], outputs=settings["outputs"],
                         basename=settings.get("basename"))
    wanted = parse_frames(args.frames)
    if wanted is None and settings["frames"] is not None:
        wanted = set(settings["frames"])
    frames = [f for f in sim.frames if wanted is None or f.number in wanted]
    if not frames:
        parser.error(f"no frames selected; run has frames {sim.frame_numbers}")

    scale = kpc_per_arcsec(args.z)
    opts = dict(line=args.line, lines=[args.line], ratios=[], split_wind=False,
                metallicity=args.metallicity, mask=args.mask,
                inclination=args.inclination, z=args.z, pixel=args.pixel,
                pixel_kpc=args.pixel * scale, D_L=luminosity_distance_cm(args.z),
                psf_fwhm=args.psf_fwhm, subsample=args.subsample, r_bh=args.r_bh,
                r_range=tuple(args.r_range), b_range=tuple(args.b_range), stretch=args.stretch,
                decades=args.decades, saturate=args.saturate, fit=args.fit, contour=args.contour,
                fit_depth=args.fit_depth, fit_range=args.fit_range,
                draw_depth=args.draw_depth, fit_lw=tc.get("fit_lw", 2.0),
                show_contour=args.show_contour, mark_bh=args.mark_bh,
                colors=tc.get("colors"), cmap=args.cmap, over=tc.get("over"), note=tc.get("note"),
                fonts=tc.get("fonts"), figsize=tc["figsize"], name=args.name, dpi=args.dpi,
                format=args.format, outdir=Path(args.outdir) if args.outdir else settings["out"],
                time_units=plot["time_units"], time_decimals=plot["time_decimals"])
    print(f"{args.run}: {len(frames)} frames, {line_label(args.line)}, z = {args.z:g} "
          f"({scale:.4g} kpc/arcsec, pixel {opts['pixel_kpc']:.3g} kpc), table {table.path.name}")

    jobs = [(f, sim.params, opts, table_path, emission_table.sums(), args.recompute) for f in frames]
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
