"""
Representative figure: the observed HST wake of RBH-1 above a run's slice.

(a) The HST/ACS F606W + F814W colour image of van Dokkum et al. (2023, Fig. 1
    bottom left), cut from the published figure and turned so the wake runs
    left to right, host galaxy on the left, the bright knot on the right; axes
    in projected kpc from the galaxy (the paper's scale).
(b) Right under (a), no gap, on the same horizontal axis: the run's
    midplane slice of ``variable`` (default the temperature) over the whole
    box, its x shifted so its black hole (x = 0) is under the observed one
    (``bh_obs``; a dot in each panel, arrows to both from "black hole"),
    stretched across the wake by ``sim_stretch``, with the outline of the cold gas column N_cold
    (``levels``, as in cold_outline, cached in ``<run out>/combined/cache/``).
    The simulation's x is the 3D distance behind the black hole, the HST axis
    a projected one: the panels share the scale, not the geometry.
(c, d) With ``inset``, right of (a, b), one over the other at their true
    aspect: fig7's [O III] maps (FIG7 settings, its cached maps), (c) the
    JWST map of the region boxed in (a), (d) the run's of the region boxed in
    (b), an arrow from each box to its map.

    python main.py hst_compare                 # HST_COMPARE settings
    python main.py hst_compare --run tcgm_v200_uvb --frame 40

The HST figure is not in the repo: HST_COMPARE["image"] is relative to the
.env OBS_DIR.  Image: ``<outdir>/<name>.<NNNNN>.<format>`` (default outdir:
the run's out/hst_compare).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import patheffects  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import ConnectionPatch, Rectangle  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from PIL import Image  # noqa: E402

if "." in __package__:  # imported as vis_athenak.plotting
    from .. import config
    from ..emission import fig7
    from ..emission import table as emission_table
    from ..emission.projection import frame_maps
    from ..simulation_data import SimulationData
    from ..utils.env import env_path
else:  # run from the repo root
    import config
    from emission import fig7
    from emission import table as emission_table
    from emission.projection import frame_maps
    from simulation_data import SimulationData
    from utils.env import env_path

from .cold_outline import run_maps  # noqa: E402
from .slice2d import apply_fonts  # noqa: E402
from .slices import draw_slice  # noqa: E402


def hst_strip(path: Path, crop, origin, px_per_kpc):
    """
    The colour panel of the published figure, rotated so the wake (the
    figure's vertical) runs along +x: (image, extent) for imshow, extent in kpc
    (along the wake from the galaxy, across it).
    """
    img = np.asarray(Image.open(path).convert("RGB"))
    c0, r0, c1, r1 = crop
    cut = img[r0:r1, c0:c1]
    # turned clockwise: the figure's top (far along the wake) goes right,
    # its left (-dx) to the top
    turned = np.rot90(cut, k=-1)
    oc, orow = origin
    along = lambda row: (orow - row) / px_per_kpc   # noqa: E731
    across = lambda col: -(col - oc) / px_per_kpc   # noqa: E731
    extent = (along(r1), along(r0), across(c1), across(c0))  # left, right, bottom, top
    return turned, extent


def plot_hst_compare(strip, extent, m, var, maps, fopts, opts, path: Path) -> Path:
    """
    Left: (a) HST and (b) the slice on one horizontal axis, no gap between
    them.  Right, stacked at their true aspect: (c) the JWST [O III] map of the
    region boxed in (a) and (d) the run's [O III] map of the region boxed in
    (b) (fig7's maps), an arrow from each box to its map.  Placed by hand, in
    inches; the maps' column has the height of (a) + (b).
    """
    apply_fonts()
    rc = plt.rcParams
    pt = 1 / 72
    tick_pt, label_pt = rc["xtick.labelsize"], rc["axes.labelsize"]
    letter_pt = tick_pt
    small = 0.85 * letter_pt
    bold = rc["axes.labelweight"]
    head = 1.5 * letter_pt * pt                     # a panel's label line above it
    ox0, ox1 = opts["obs_xlim"]
    oy0, oy1 = opts["obs_ylim"]
    sx0, sy0, sy1 = opts["sim_xlim"][0], *opts["sim_ylim"]
    shift = opts["bh_obs"][0]                       # sim x = 0 (its black hole) under the observed one
    stretch = opts["sim_stretch"]
    inset = maps is not None
    r0, r1 = opts["map_range"] if inset else (0.0, 1.0)
    b0, b1 = opts["map_ylim"] if inset else (0.0, 1.0)

    width = opts["width"]
    left = 0.1 + 1.3 * label_pt * pt + 3.2 * tick_pt * 0.6 * pt + 0.1
    gutter = 0.6 if inset else 0.0                  # between the two columns: the arrows
    right = (0.15 + 1.3 * label_pt * pt + 2.5 * tick_pt * 0.6 * pt) if inset else 0.15
    # widths: aw (a, b) + wm (maps) = room; heights: h_a + h_b = c * aw,
    # 2 h_m + head = c * aw (maps' column as tall as a + b), wm = k h_m (true aspect)
    room = width - left - gutter - right
    c = ((oy1 - oy0) + stretch * (sy1 - sy0)) / (ox1 - ox0)
    k = (r1 - r0) / (b1 - b0)
    aw = (room + 0.5 * k * head) / (1.0 + 0.5 * k * c) if inset else room
    scale = aw / (ox1 - ox0)                        # inches per kpc along the wake
    h_a = scale * (oy1 - oy0)                       # true aspect
    h_b = stretch * scale * (sy1 - sy0)             # stretched across the wake
    h_m = 0.5 * (h_a + h_b - head) if inset else 0.0
    wm = k * h_m
    xaxis = (1.7 * tick_pt + 1.5 * label_pt) * pt   # tick labels + label under a panel
    cbar_h, cbar_row = 0.1, 0.03 + 1.3 * small * pt     # colour bars under (b) and (d), their names
    height = 0.08 + head + h_a + h_b + xaxis + 0.06 + cbar_h + cbar_row
    fig = plt.figure(figsize=(width, height))

    def box(x, y, w, h):
        return [x / width, y / height, w / width, h / height]

    def letter(ax, text):
        ax.text(0.0, 1.0, text, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=letter_pt, fontweight=bold)

    labels = opts["panel_labels"]
    top = height - 0.08 - head

    # (a) HST, true aspect, no x tick labels: (b) carries the axis
    ax_a = fig.add_axes(box(left, top - h_a, aw, h_a))
    ax_a.imshow(strip, extent=extent, origin="upper", interpolation="lanczos")
    ax_a.set_xlim(ox0, ox1)
    ax_a.set_ylim(oy0, oy1)
    ax_a.set_yticks([-2, 0, 2] if oy1 >= 2 else [0])
    ax_a.tick_params(labelbottom=False, labelsize=letter_pt)
    letter(ax_a, labels[0])
    ax_a.text(3.5, oy1 - 0.4, "host galaxy", color="white", ha="left", va="top", fontsize=letter_pt)
    ax_a.text(opts["tip"], oy1 - 0.4, "knot", color="white", ha="center", va="top", fontsize=letter_pt)

    # (b) the slice right under (a), on its axis: the simulation's x + the knot's distance
    ax_b = fig.add_axes(box(left, top - h_a - h_b, aw, h_b), sharex=ax_a)
    ax_b.set_facecolor("0.85")                      # outside the box
    im = draw_slice(ax_b, m["x"] + shift, m["y"], m["data"], cmap=var["cmap"], norm=var["norm"],
                    vmin=var["vmin"], vmax=var["vmax"], colorbar=False, axis=opts["axis"],
                    length_units=opts["length_units"])
    if opts["levels"] and "column" in m and np.nanmax(m["column"]) > min(opts["levels"]):
        st = opts["contour"]
        ax_b.contour(m["xc"] + shift, m["yc"], m["column"], levels=sorted(opts["levels"]),
                     colors=st.get("color", "k"), linewidths=st.get("linewidth", 0.5))
    ax_b.set_aspect("auto")
    ax_b.set_xlim(ox0, ox1)
    ax_b.set_ylim(sy0, sy1)
    ax_b.set_ylabel("y [kpc]")
    ax_b.tick_params(axis="y", labelsize=letter_pt)
    ax_b.set_xlabel("distance from the host galaxy [kpc]")
    # the grey strip left of the box: the panel's label
    ax_b.text(0.012, 0.94, labels[1], transform=ax_b.transAxes,
              ha="left", va="top", fontsize=letter_pt, fontweight=bold)
    y_cbar = top - h_a - h_b - xaxis - 0.06 - cbar_h

    def bar(im, x, w, ends, label, ends_below=False):
        # horizontal colour bar at (x, y_cbar), w wide: only its two ends and a name; the
        # ends beside the bar, or (ends_below) under its two ends, in the name's row
        cax = fig.add_axes(box(x, y_cbar, w, cbar_h))
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.set_ticks([])
        cb.ax.minorticks_off()
        place = (((0.0, -0.25, "left", "top"), (1.0, -0.25, "right", "top")) if ends_below
                 else ((-0.02, 0.5, "right", "center"), (1.02, 0.5, "left", "center")))
        for (xx, yy, ha, va), text in zip(place, ends):
            cax.text(xx, yy, text, transform=cax.transAxes, ha=ha, va=va,
                     fontsize=small, fontweight=bold)
        cax.text(0.5, -0.25, label, transform=cax.transAxes, ha="center", va="top",
                 fontsize=small, fontweight=bold)

    lo, hi = var["vmin"], var["vmax"]
    bar(im, left + 0.35 * aw, 0.3 * aw,
        (f"10$^{{{np.log10(lo):.0f}}}$ K", f"10$^{{{np.log10(hi):.0f}}}$ K"), "temperature")
    # the black hole: a dot in each panel, "black hole" written between them at the bottom
    # of (a), and an arrow from the words up to the observed one and down to the simulated one
    bx, by = opts["bh_obs"]
    dot = dict(marker="o", ms=4.5, mfc="white", mec="k", mew=0.8, ls="none", zorder=11)
    ax_a.plot([bx], [by], **dot)
    ax_b.plot([shift], [0.0], **dot)
    outline = [patheffects.withStroke(linewidth=2.2, foreground="k")]
    y_words = oy0 + 0.25 + 0.5 * small * pt / scale   # middle of the words, kpc in (a)
    x_words = bx - 2.0
    ax_a.text(x_words, y_words, "black hole", ha="right", va="center", color="white",
              fontsize=small, fontweight=bold, path_effects=outline, zorder=12)
    for ax, end in ((ax_a, (bx, by)), (ax_b, (shift, 0.0))):  # figure artists: over both panels
        fig.add_artist(ConnectionPatch((x_words + 0.3, y_words), end, coordsA="data", axesA=ax_a,
                                       coordsB="data", axesB=ax, arrowstyle="-|>",
                                       mutation_scale=10, color="white", linewidth=1.2,
                                       shrinkA=0, shrinkB=4, path_effects=outline, zorder=12))

    if inset:
        # (c) over (d), true aspect, right of (a, b): (c) as tall as (a) and its label
        # line, (d) ending with (b); b ticks on the right, clear of the arrows
        xm = left + aw + gutter
        ax_c = fig.add_axes(box(xm, top - h_m, wm, h_m))
        ax_d = fig.add_axes(box(xm, top - h_a - h_b, wm, h_m), sharex=ax_c, sharey=ax_c)
        im_d = fig7.draw_maps(ax_c, ax_d, maps, fopts, colorbar=False, labels=False)
        for ax in (ax_c, ax_d):
            ax.set_xlim(r0, r1)
            ax.set_ylim(b0, b1)
            ax.set_aspect("auto")
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            ax.yaxis.tick_right()
            ax.yaxis.set_label_position("right")
            ax.set_ylabel("b [kpc]")
            ax.tick_params(labelsize=letter_pt)
        ax_c.tick_params(labelbottom=False)
        ax_d.set_xlabel("r [kpc]")
        letter(ax_c, labels[2])
        letter(ax_d, labels[3])
        # the boxed regions and an arrow from each to its map
        ax_a.add_patch(Rectangle((r0, b0), r1 - r0, b1 - b0, fill=False, edgecolor="white",
                                 linewidth=1.2))
        pad = 0.04 * (sy1 - sy0)
        ax_b.add_patch(Rectangle((r0, max(b0, sy0) + pad), r1 - r0,
                                 min(b1, sy1) - max(b0, sy0) - 2 * pad, fill=False,
                                 edgecolor="k", linewidth=1.2))
        for src, dst in ((ax_a, ax_c), (ax_b, ax_d)):
            fig.add_artist(ConnectionPatch((r1, 0.0), (0.0, 0.5), coordsA="data", axesA=src,
                                           coordsB="axes fraction", axesB=dst,
                                           arrowstyle="-|>", mutation_scale=10, color="k",
                                           linewidth=1.0, shrinkA=0, shrinkB=2, zorder=10))
        bar(im_d, xm, wm, ("faint", "bright"), "[O III] brightness", ends_below=True)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=opts["dpi"])
    plt.close(fig)
    return path


def main(argv=None):
    hc, plot = config.HST_COMPARE, config.PLOT
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default=hc["run"], choices=list(config.SIMULATIONS))
    parser.add_argument("--label", default=hc["label"], help="the run's name in panel (b)")
    parser.add_argument("--frame", type=int, default=hc["frame"])
    parser.add_argument("--image", default=hc["image"], help="HST figure, relative to OBS_DIR")
    parser.add_argument("--variable", default=hc["variable"], help="PLOT_VARS entry of the slice")
    parser.add_argument("--levels", type=float, nargs="*", default=hc["levels"],
                        help="N_cold outline levels, cm^-2; none = no outline")
    parser.add_argument("--inset", action=argparse.BooleanOptionalAction, default=hc["inset"],
                        help="(c, d): the JWST and the run's [O III] maps of fig7 (FIG7 settings)")
    parser.add_argument("--title", default=hc["title"])
    parser.add_argument("--name", default=hc["name"])
    parser.add_argument("--outdir", help="folder of the image (default: <run out>/hst_compare)")
    parser.add_argument("--dpi", type=int, default=plot["dpi"])
    parser.add_argument("--format", default=plot["format"])
    parser.add_argument("--recompute", action="store_true", help="ignore the cached N_cold map")
    args = parser.parse_args(argv)

    image = Path(args.image)
    if not image.is_absolute():
        image = env_path("OBS_DIR") / image
    if not image.exists():
        parser.error(f"no HST image {image} (set OBS_DIR in .env)")
    st = config.resolve(args.run)
    var = config.plot_var(args.variable)
    col = {**config.plot_var(hc["column"]), "projection": "column"}
    opts = dict(axis="z", position=None, length_units="kpc", time_units=plot["time_units"],
                time_decimals=plot["time_decimals"], levels=args.levels or [],
                obs_xlim=hc["obs_xlim"], obs_ylim=hc["obs_ylim"], sim_xlim=hc["sim_xlim"],
                sim_ylim=hc["sim_ylim"], sim_stretch=hc["sim_stretch"],
                tip=hc["tip"], contour=hc["contour"], panel_labels=hc["panel_labels"], bh_obs=tuple(hc["bh_obs"]),
                map_range=tuple(hc["map_range"]), map_ylim=tuple(hc["map_ylim"]), width=hc["width"], title=args.title,
                label=args.label, dpi=args.dpi)

    strip, extent = hst_strip(image, hc["crop"], hc["origin"], hc["px_per_kpc"])
    m = run_maps((args.run, args.frame, var, col, opts, args.recompute))
    maps = fopts = None
    if args.inset:  # fig7's maps, from its cache (same settings, same files)
        em = config.EMISSION
        emission_table.configure(config.emission_table_path(em["table"]), em.get("sums", {}),
                                 em.get("metallicity", "run"), em.get("mask", "run"))
        fopts = fig7.default_opts(args.run, label=args.label)
        sim = SimulationData(st["athinput"], st["data"], outputs=st["outputs"],
                             basename=st.get("basename"))
        frame = next(f for f in sim.frames if f.number == args.frame)
        try:
            maps = frame_maps(frame, sim.params, fopts, args.recompute)
        finally:
            frame.unload()
    outdir = Path(args.outdir) if args.outdir else st["out"] / "hst_compare"
    path = outdir / f"{args.name}.{args.frame:05d}.{args.format}"
    print(f"saved {plot_hst_compare(strip, extent, m, var, maps, fopts, opts, path)}")


if __name__ == "__main__":
    main()
