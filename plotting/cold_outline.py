"""
Slices of one variable (default the temperature) for several runs, one panel per run.

Each panel is the slice of ``variable`` normal to ``axis`` at ``position``;
panels are stacked (shared x axis), each run's name written on its right
(wrapped at underscores, centred, in config.FONTS' label size and weight, as
the variable names of the combined figure), one colorbar on top spanning the
panels and ``title`` (e.g. "t = 60 Myr") centred above it.

Optionally (``levels``, off by default) contours of the cold gas column
density N_cold (``column``, default PLOT_VARS "cold_column": the column of gas
below 2e4 K, projected through the whole box along the same normal), e.g. one
line at 1e18 cm^-2: the outline of all the cold gas.  Those projections are
cached like the combined figure's, in
``<run out>/combined/cache/proj_<axis>.<NNNNN>.npz`` (--recompute ignores it).

    python main.py cold_outline                       # COLD_OUTLINE settings
    python main.py cold_outline --frames 60 --xlim -40 4
    python main.py cold_outline --levels 1e18         # with the N_cold outline

Images: ``<outdir>/<name>.<axis>.<NNNNN>.<format>`` (default outdir: the first
run's out/cold_outline).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from matplotlib.transforms import ScaledTranslation, blended_transform_factory  # noqa: E402

if "." in __package__:  # imported as vis_athenak.plotting
    from .. import config
    from ..simulation_data import SimulationData
else:  # run from the repo root
    import config
    from simulation_data import SimulationData

from .projection import ProjectedPlane  # noqa: E402
from .slice2d import (  # noqa: E402
    apply_fonts, frame_plane, n_workers, parse_frames, slice_variable, time_title,
)
from .slices import draw_slice, set_fixed_ticks  # noqa: E402


def run_maps(job) -> dict:
    """
    Worker: (x, y, slice) of ``var`` of frame ``number`` of ``run`` in its
    units, and with contour levels (xc, yc, column) of ``col`` (cell centres).
    """
    run, number, var, col, opts, recompute = job
    apply_fonts()
    st = config.resolve(run)
    sim = SimulationData(st["athinput"], st["data"], outputs=st["outputs"], basename=st.get("basename"))
    frames = [f for f in sim.frames if f.number == number]
    if not frames:
        raise ValueError(f"{run}: no frame {number} (frames {sim.frame_numbers})")
    frame, params = frames[0], sim.params
    out = dict(run=run)
    try:
        out["x"], out["y"], data = slice_variable(frame_plane(frame, params, opts), var, params, opts)
        out["data"] = np.asarray(data)
        if opts["levels"]:
            proj = ProjectedPlane(frame, opts["axis"], default="mean",
                                  cache_dir=st["out"] / "combined" / "cache", recompute=recompute)
            xp, yp, column = slice_variable(proj, col, params, opts)
            out.update(xc=0.5 * (xp[1:] + xp[:-1]), yc=0.5 * (yp[1:] + yp[:-1]),
                       column=np.asarray(column))
        out["time"] = time_title(frame, params, opts)
    finally:
        frame.unload()
    return out


def wrap_name(name: str, width: int) -> str:
    """``name`` in lines of at most about ``width`` characters, broken after
    underscores (tcgm_v200_turb_uvb -> tcgm_v200_\\nturb_uvb)."""
    if width <= 0:
        return name
    parts = [p + "_" for p in name.split("_")]
    parts[-1] = parts[-1][:-1]
    lines, line = [], ""
    for part in parts:
        if line and len(line) + len(part) > width:
            lines.append(line)
            line = ""
        line += part
    lines.append(line)
    return "\n".join(lines)


def _power_label(value: float) -> str:
    """1e18 -> $10^{18}$, 3e17 -> $3\\times10^{17}$."""
    exponent = int(np.floor(np.log10(value)))
    mantissa = value / 10.0**exponent
    if np.isclose(mantissa, 1.0):
        return rf"$\mathbf{{10^{{{exponent}}}}}$"
    return rf"${mantissa:.3g}\times10^{{{exponent}}}$"


def short_name(run: str, suffixes) -> str:
    """``run`` without the first of ``suffixes`` it ends with (e.g. "_uvb")."""
    for suffix in suffixes or ():
        if suffix and run.endswith(suffix):
            return run[:-len(suffix)]
    return run


def _text_size(text: str, fontsize, weight) -> tuple[float, float]:
    """(width, height) in inches of ``text`` drawn at ``fontsize`` / ``weight``."""
    fig = plt.figure()
    artist = fig.text(0, 0, text, fontsize=fontsize, fontweight=weight, multialignment="center")
    box = artist.get_window_extent(fig.canvas.get_renderer())
    plt.close(fig)
    return box.width / fig.dpi, box.height / fig.dpi


def plane_label(axis: str, which: str) -> str:
    """Coordinate name across ("h") or up ("v") a Cartesian slice normal to ``axis``."""
    h, v = {"x": ("y", "z"), "y": ("x", "z"), "z": ("x", "y")}[axis]
    return h if which == "h" else v


def plot_cold_outline(maps: list[dict], var: dict, opts: dict, path: Path) -> Path:
    """
    Stacked panels of ``maps`` (from `run_maps`, one per run) at their true
    aspect, run names on the right, one colorbar on top across the panels'
    width and the title centred above it.  Placed by hand (in inches) so thin
    panels are not shrunk by a layout engine.
    """
    apply_fonts()
    rc = plt.rcParams
    label_pt, tick_pt, title_pt = rc["axes.labelsize"], rc["xtick.labelsize"], rc["figure.titlesize"]
    weight = rc["axes.labelweight"]
    n = len(maps)
    x0, x1 = opts["xlim"] or (maps[0]["x"][0], maps[0]["x"][-1])
    y0, y1 = opts["ylim"] or (maps[0]["y"][0], maps[0]["y"][-1])
    inside = opts.get("label_position", "inside") == "inside"
    names = [opts["labels"].get(m["run"], short_name(m["run"], opts["strip"])) for m in maps]
    if not inside:
        names = [wrap_name(name, opts["name_width"]) for name in names]
    name_w = 0.0 if inside else max(_text_size(s, label_pt, weight)[0] for s in names)
    # y ticks (opts["yticks"], else a few round values); labels at the panel edges are
    # drawn inside the panel (va top/bottom), so stacked panels' labels do not collide
    span = y1 - y0
    ytick_pt = opts.get("ytick_fontsize") or rc["ytick.labelsize"]
    yticks = opts.get("yticks") or list(MaxNLocator(nbins=3, steps=[1, 2, 5, 10]).tick_values(y0, y1))
    yticks = [t for t in yticks if y0 - 0.01 * span <= t <= y1 + 0.01 * span]
    tick_w = max(_text_size(f"{t:g}".replace("-", "−"), ytick_pt, weight)[0] for t in yticks)
    pt = 1 / 72  # inch

    # Layout in inches: [y label] [y ticks] [panels] [names]; title, colorbar, panels, x axis
    width = opts["figsize"][0]
    pad = 0.08
    left = pad + 1.3 * label_pt * pt + tick_w + 0.08 + (rc["ytick.major.size"] + rc["ytick.major.pad"]) / 72
    right = 0.15 if inside else 0.1 + name_w + pad
    name_c = width - pad - 0.5 * name_w                    # centre of the names
    aw = width - left - right
    ph = opts["figsize"][1] or aw * (y1 - y0) / (x1 - x0)  # panel height
    gap = opts.get("gap", 0.0)                             # between panels
    title_h = 1.6 * title_pt * pt if opts["title"] else 0.0  # title plus a gap above the colorbar text
    cbar_text = 1.25 * max(label_pt, 1.4 * tick_pt) * pt   # one row: tick labels, label among them
    cbar_h, cbar_gap = 0.12, 0.05
    xaxis = (1.6 * tick_pt + 1.4 * label_pt) * pt          # x tick labels + x label
    top = title_h + cbar_text + cbar_h + cbar_gap
    height = top + n * ph + (n - 1) * gap + xaxis
    fig = plt.figure(figsize=(width, height))

    def box(x, y, w, h):  # inches from the bottom left -> figure fraction
        return [x / width, y / height, w / width, h / height]

    style = opts["contour"]
    axes = []
    for k, (m, name) in enumerate(zip(maps, names)):
        y = height - top - (k + 1) * ph - k * gap
        ax = fig.add_axes(box(left, y, aw, ph), sharex=axes[0] if axes else None)
        axes.append(ax)
        im = draw_slice(ax, m["x"], m["y"], m["data"], cmap=var["cmap"], norm=var["norm"],
                        vmin=var["vmin"], vmax=var["vmax"], colorbar=False, axis=opts["axis"],
                        length_units=opts["length_units"])
        if opts["levels"] and "column" in m:
            if np.nanmax(m["column"]) > min(opts["levels"]):
                ax.contour(m["xc"], m["yc"], m["column"], levels=sorted(opts["levels"]),
                           colors=style.get("color", "k"), linewidths=style.get("linewidth", 0.8),
                           linestyles=style.get("linestyle", "-"))
            else:
                print(f"  {m['run']}: N_cold below {min(opts['levels']):g} everywhere, no contour")
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        # labels at the panel's edges drawn by hand, inside it (top edge: hanging
        # down, bottom edge: standing up), so stacked panels' labels do not overlap
        edge = {t: ("top" if abs(t - y1) < 0.01 * span else "bottom")
                for t in yticks if abs(t - y1) < 0.01 * span or abs(t - y0) < 0.01 * span}
        ax.set_yticks(yticks, labels=["" if t in edge else f"{t:g}".replace("-", "−")
                                      for t in yticks])
        ax.tick_params(axis="y", labelsize=ytick_pt)
        shift = -(rc["ytick.major.size"] + rc["ytick.major.pad"]) / 72
        at = blended_transform_factory(ax.transAxes, ax.transData) + ScaledTranslation(
            shift, 0, fig.dpi_scale_trans)
        for t, va in edge.items():
            ax.text(0, t, f"{t:g}".replace("-", "−"), transform=at, ha="right", va=va,
                    fontsize=ytick_pt, fontweight=rc["ytick.labelsize"] and weight, clip_on=False)
        ax.set_aspect("auto")  # the box already has the data's aspect
        ax.set_ylabel("")
        # x ticks inside every panel, on both edges, so they show between stacked panels
        ax.tick_params(axis="x", direction="in", top=True, bottom=True)
        if k < n - 1:
            ax.set_xlabel("")
            ax.tick_params(labelbottom=False)
        if inside:  # top left of the panel, typewriter font, on a pale box
            ax.text(0.006, 0.93, name, transform=ax.transAxes, ha="left", va="top",
                    family=opts.get("label_family", "monospace"),
                    fontsize=opts.get("label_fontsize") or label_pt, fontweight=weight,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=1.2))
        else:
            fig.text(name_c / width, (y + 0.5 * ph) / height, name, ha="center", va="center",
                     multialignment="center", fontsize=label_pt, fontweight=weight)

    # one y label, beside the middle of the panels
    mid = height - top - 0.5 * (n * ph + (n - 1) * gap)
    fig.text((pad + 0.65 * label_pt * pt) / width, mid / height,
             f"{plane_label(opts['axis'], 'v')} [{opts['length_units']}]", rotation=90,
             ha="center", va="center", fontsize=label_pt, fontweight=weight)

    # colorbar on top, across the panels' width; title centred above it
    cax = fig.add_axes(box(left, height - top + cbar_gap, aw, cbar_h))
    cbar = fig.colorbar(im, cax=cax, orientation="horizontal")
    cax.xaxis.set_ticks_position("top")
    cax.xaxis.set_label_position("top")
    # label in the tick-label row, centred between the two middle major ticks
    # (e.g. 1e5 and 1e6 K), instead of a row of its own above them
    ticks = [t for t in cbar.get_ticks() if cbar.norm.vmin <= t <= cbar.norm.vmax]
    mid = len(ticks) // 2
    frac = (0.5 * (float(cbar.norm(ticks[mid - 1])) + float(cbar.norm(ticks[mid])))
            if len(ticks) >= 2 else 0.5)
    up = ScaledTranslation(0, (rc["xtick.major.size"] + rc["xtick.major.pad"]) / 72, fig.dpi_scale_trans)
    cax.text(frac, 1.0, var["label"], transform=cax.transAxes + up, ha="center", va="bottom",
             fontsize=opts.get("cbar_label_fontsize") or label_pt, fontweight=weight)
    if var.get("ticks"):
        set_fixed_ticks(cbar, cax.xaxis, var["ticks"])
    if opts["levels"]:  # key of the N_cold contour, top right
        levels = ", ".join(_power_label(v) for v in sorted(opts["levels"]))
        handle = Line2D([], [], color=style.get("color", "k"), lw=1.5 * style.get("linewidth", 0.8),
                        ls=style.get("linestyle", "-"),
                        label=rf"$N_{{\rm cold}}$ = {levels} cm$^{{-2}}$")
        fig.legend(handles=[handle], loc="upper right", bbox_to_anchor=((left + aw) / width, 1.0),
                   frameon=False, borderaxespad=0.0, handlelength=1.6,
                   prop=dict(size=label_pt, weight=weight))
    if opts["title"]:
        times = {m["time"] for m in maps}
        title = opts["title"].replace("<time>", next(iter(times)) if len(times) == 1 else "")
        fig.text((left + 0.5 * aw) / width, 1.0, title, ha="center", va="top",
                 fontsize=title_pt, fontweight=rc["figure.titleweight"])
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=opts["dpi"], bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    return path


def main(argv=None):
    co, plot = config.COLD_OUTLINE, config.PLOT
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", default=co["runs"], choices=list(config.SIMULATIONS),
                        help="one panel each, top to bottom (default: COLD_OUTLINE['runs'])")
    parser.add_argument("--frames", nargs="+",
                        default=[str(f) for f in co["frames"]] if co.get("frames") else None,
                        help="frame numbers or ranges, the same for every run")
    parser.add_argument("--axis", default=co["axis"], choices=["x", "y", "z"],
                        help="slice normal (and projection axis of N_cold)")
    parser.add_argument("--position", type=float, default=co["position"],
                        help="slice position along the normal, length_units (default: midplane)")
    parser.add_argument("--variable", default=co["variable"], help="PLOT_VARS entry of the slice")
    parser.add_argument("--column", default=co["column"],
                        help="PLOT_VARS entry of the contoured column (a cold_dens_<T> quantity)")
    parser.add_argument("--levels", type=float, nargs="*", default=co["levels"],
                        help="contour levels of the column, in its units (e.g. cm^-2); none = no contours")
    parser.add_argument("--xlim", type=float, nargs=2, default=co["xlim"])
    parser.add_argument("--ylim", type=float, nargs=2, default=co["ylim"])
    parser.add_argument("--title", default=co.get("title"),
                        help="centred at the top, e.g. 't = 60 Myr'; <time> = the frame's time; '' = none")
    parser.add_argument("--name", default=co["name"])
    parser.add_argument("--outdir", help="folder of the images (default: <first run's out>/cold_outline)")
    parser.add_argument("--dpi", type=int, default=plot["dpi"])
    parser.add_argument("--format", default=plot["format"])
    parser.add_argument("--recompute", action="store_true", help="ignore the cached projections")
    parser.add_argument("-w", "--workers", "-c", "--cores", dest="workers", type=int,
                        default=n_workers(), help="parallel worker processes (each holds a 3D frame "
                                                  "with --levels, else only slices)")
    args = parser.parse_args(argv)

    var = {**config.plot_var(args.variable), **(co.get("styles") or {}).get(args.variable, {})}
    col = {**config.plot_var(args.column), **(co.get("styles") or {}).get(args.column, {})}
    col["projection"] = "column"
    try:
        settings = {run: config.resolve(run) for run in args.runs}
    except (RuntimeError, OSError, ValueError, KeyError) as err:
        parser.error(str(err))
    wanted = parse_frames(args.frames)
    if wanted is None:
        parser.error("give --frames (or COLD_OUTLINE['frames'])")
    outdir = Path(args.outdir) if args.outdir else settings[args.runs[0]]["out"] / "cold_outline"
    opts = dict(axis=args.axis, position=args.position, length_units=plot["length_units"],
                time_units=plot["time_units"], time_decimals=plot["time_decimals"],
                levels=args.levels or [], xlim=args.xlim, ylim=args.ylim,
                T_cold=float(col["quantity"].removeprefix("cold_dens_")),
                label_position=co.get("label_position", "inside"),
                label_family=co.get("label_family", "monospace"),
                label_fontsize=co.get("label_fontsize"),
                cbar_label_fontsize=co.get("cbar_label_fontsize"),
                labels=co.get("labels") or {}, name_width=co.get("name_width", 10),
                strip=co.get("strip", []), yticks=co.get("yticks"),
                ytick_fontsize=co.get("ytick_fontsize"), gap=co.get("gap", 0.0),
                contour=co.get("contour") or {}, figsize=co["figsize"], title=args.title,
                dpi=args.dpi)

    for number in sorted(wanted):
        jobs = [(run, number, var, col, opts, args.recompute) for run in args.runs]
        print(f"frame {number}: {', '.join(args.runs)}", flush=True)
        if args.workers > 1:
            with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
                maps = list(pool.map(run_maps, jobs))
        else:
            maps = [run_maps(job) for job in jobs]
        path = outdir / f"{args.name}.{args.axis}.{number:05d}.{args.format}"
        print(f"  saved {plot_cold_outline(maps, var, opts, path)}", flush=True)


if __name__ == "__main__":
    main()
