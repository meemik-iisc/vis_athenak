"""
Cold gas mass vs time (top) and cold mass in x slabs vs x (bottom), one
figure with one legend, for one or more runs.

    python main.py mass_panels                                 # config.MASS_PANELS
    python main.py mass_panels --runs ucgm_v200 tcgm_v200 --legend-loc "upper left"

The top panel is the time-series plot (``main.py timeseries``, settings
from config.TIMESERIES: quantities, mdot, match, title, ...) overlaid on one
axes, the bottom one the cold mass along x (``main.py cold_mass``, settings
from config.COLD_MASS: frames, bin_width, length_units, ...), both for the
same runs.  A run has the same colour in both panels, so one legend, inside
the top panel, serves both: the analytic curve first, then the runs in
order.  If a run has several frames in the bottom panel, a small key of the
line styles (the frames' times) goes in the bottom panel.

Both reductions use (and fill) the caches of their own commands.  The figure
goes to ``<outdir>/<name>.<format>``, outdir defaulting to ``timeseries/``
in the plot folder of the first run.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

if "." in __package__:  # imported as vis_athenak.plotting
    from .. import config
else:  # run from the repo root
    import config

from . import cold_mass, timeseries  # noqa: E402
from .slice2d import apply_fonts, n_workers  # noqa: E402


def plot_mass_panels(ts_series: dict, cm_series: dict, labels: dict[str, str],
                     ts_opts: dict, cm_opts: dict, opts: dict, path: Path) -> Path:
    """
    Draw ts_series (see timeseries.plot_timeseries, overlaid) on the top axes
    and cm_series (see cold_mass.plot_cold_mass) on the bottom one, with one
    legend in the top panel; opts: figsize, dpi, legend_loc, legend_fontsize,
    panel_letters.
    """
    apply_fonts()
    fig, (top, bottom) = plt.subplots(2, 1, figsize=opts["figsize"], layout="constrained")
    timeseries.draw_timeseries(fig, [top], ts_series, labels, {**ts_opts, "overlay": True},
                               legend=False)
    cold_mass.draw_cold_mass(bottom, cm_series, labels, cm_opts, legend=False)
    top.legend(handles=timeseries.legend_handles(top), fontsize=opts["legend_fontsize"],
               loc=opts["legend_loc"])

    n_frames = max(len(frames) for frames in cm_series.values())
    if n_frames > 1:  # line style = frame: a key of the times
        first = max(cm_series.values(), key=len)
        decimals, units = cm_opts["time_decimals"], cm_opts["time_units"]
        key = [Line2D([], [], color="0.3", linestyle=cold_mass.LINESTYLES[k % len(cold_mass.LINESTYLES)],
                      label=f"t = {d['time']:.{decimals}f} {units}")
               for k, d in enumerate(first)]
        bottom.legend(handles=key, fontsize=opts["legend_fontsize"], loc="best")

    if opts["panel_letters"]:
        for letter, ax in zip("ab", (top, bottom)):
            ax.text(0.015, 0.97, f"({letter})", transform=ax.transAxes,
                    ha="left", va="top", fontweight="bold")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=opts["dpi"])
    plt.close(fig)
    return path


def main(argv=None):
    if not hasattr(config, "MASS_PANELS"):
        raise SystemExit("main.py mass_panels: config.py has no MASS_PANELS")
    mp, plot = config.MASS_PANELS, config.PLOT
    parser = argparse.ArgumentParser(
        prog="main.py mass_panels",
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    runs_default = (mp.get("runs") or config.TIMESERIES.get("runs")
                    or config.COLD_MASS.get("runs") or [config.RUN])
    parser.add_argument("--runs", nargs="+", choices=list(config.SIMULATIONS),
                        default=runs_default, help=f"runs to plot (default: {runs_default})")
    parser.add_argument("--legend-loc", default=mp["legend_loc"],
                        help=f"matplotlib legend loc in the top panel (default: {mp['legend_loc']!r})")
    parser.add_argument("--legend-fontsize", default=mp["legend_fontsize"],
                        help=f"points, or small, medium, ... (default: {mp['legend_fontsize']})")
    parser.add_argument("--panel-letters", action=argparse.BooleanOptionalAction,
                        default=mp["panel_letters"],
                        help=f"(a), (b) in the panels' corners (default: {mp['panel_letters']})")
    parser.add_argument("--name", default=mp["name"],
                        help=f"figure file name, without extension (default: {mp['name']})")
    parser.add_argument("--outdir", help="figure folder (default: timeseries/ in the plot "
                                         "folder of the first run)")
    parser.add_argument("--figsize", type=float, nargs=2, default=mp["figsize"],
                        help=f"figure size in inches (default: {mp['figsize']})")
    parser.add_argument("--dpi", type=int, default=plot["dpi"])
    parser.add_argument("--format", default=plot["format"], help="image format")
    parser.add_argument("--recompute", action="store_true",
                        help="ignore the cached values and read every frame again")
    parser.add_argument("-w", "--workers", "-c", "--cores", dest="workers", type=int,
                        default=n_workers(),
                        help="parallel worker processes, 1 = serial "
                             f"(default: config.N_WORKERS = {n_workers()})")
    args = parser.parse_args(argv)
    try:
        legend_fontsize = float(args.legend_fontsize)
    except ValueError:
        legend_fontsize = args.legend_fontsize

    common = ["--runs", *args.runs, "--workers", str(args.workers)]
    common += ["--recompute"] if args.recompute else []
    print("── cold mass vs time")
    _, ts_args, runs = timeseries.parse_args(common)
    ts_series = timeseries.load_series(ts_args, runs, parser.error)
    print("── cold mass vs x")
    _, cm_args, runs = cold_mass.parse_args(common)
    cm_series = cold_mass.load_series(cm_args, runs, parser.error)

    labels = (mp.get("labels") or config.TIMESERIES.get("labels")
              or config.COLD_MASS.get("labels") or {})
    outdir = Path(args.outdir) if args.outdir else config.resolve(runs[0])["out"] / "timeseries"
    opts = dict(figsize=args.figsize, dpi=args.dpi, legend_loc=args.legend_loc,
                legend_fontsize=legend_fontsize, panel_letters=args.panel_letters)
    path = plot_mass_panels(ts_series, cm_series, labels, timeseries.plot_options(ts_args),
                            cold_mass.plot_options(cm_args), opts,
                            outdir / f"{args.name}.{args.format}")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
