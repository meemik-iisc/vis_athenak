"""
Simulations the scripts can work on, and which one they use by default.

Paths are relative to root folders given by the environment variables
``ATHINPUT_DIR`` and ``DATA_DIR`` (machine-specific; ``DATA_DIR`` defaults to
``ATHENAK_DIR``), so this file is the
same on every machine.  They come from the shell or a ``.env`` file (copy
``.env.example``); see ``utils/env.py``.  An
absolute path in an entry is used as is.  Scripts take ``--run <name>`` to
pick another entry, and flags to override any single value.

The second half sets what the plotting scripts draw: PLOT (figure-wide
settings), PLOT_VARS (one entry per variable that can be plotted) and
PLOT_ORDER (which of them are plotted by default), COMBINED (the grid of
panels of the combined figure and its video), SPLIT (one slice cut in two,
a variable on each side), TIMESERIES (gas masses vs time) and MAIN (what
`python main.py` makes).

    from config import resolve
    run = resolve()            # paths of RUN
    run = resolve("cbox_02Myr")
    sim = SimulationData(run["athinput"], run["data"], outputs=run["outputs"])
"""

from __future__ import annotations

if __package__:  # imported as vis_athenak.config
    from .utils.env import env_path
else:            # run from the repo root
    from utils.env import env_path
    
# What `python main.py` (no command) makes; each switch can be flipped on the
# command line, e.g. --no-make-slices or --save-png.
MAIN = dict(
    make_slices=False,    # one image per frame and variable in PLOT_ORDER
    make_combined=False,  # one image per frame of COMBINED["layout"]
    make_split=False,     # False: the split figure (SPLIT) instead of the combined one and its video
    make_video=True,     # a video of the combined images
    save_png=False,       # False: no slices, and the combined images are deleted once in the video
    make_timeseries=False,  # gas masses vs time of TIMESERIES["runs"]
    make_cold_mass=False,   # cold gas mass in x slabs vs x of COLD_MASS["runs"]
    make_mass_panels=False,  # cold mass vs time above cold mass vs x, one figure (MASS_PANELS)
    make_velocity=False,  # v_LOS along the wake vs JWST paper Fig. 10 (VELOCITY)
    make_tip=False,       # [OIII]+Halpha map of the tip vs JWST paper Fig. 3 (TIP)
    make_fig7=True,      # [OIII] map, profile and v_LOS near the tip vs JWST paper Fig. 7 (FIG7)
    make_cold_outline=False,  # T slice with the N_cold outline, one panel per run (COLD_OUTLINE)
)

# Parallel worker processes for plotting frames (slices and combined figures);
# 1 = serial.  Each worker holds one frame of every run it plots in memory, so
# lower this for large runs.  -w/--workers overrides it for one run.
N_WORKERS = 2

RUN = "tcgm_v200_turb_uvb"  # default simulation

SIMULATIONS = {
    "ucgm_v200": dict(
            athinput="/data/data_meemik/RunawayBH/sim_data/uCGM/athenak_3d/ucgm_v200/ucgm_v200_subcycle.athinput",          # relative to $ATHINPUT_DIR
            data="/data/data_meemik/RunawayBH/sim_data/uCGM/athenak_3d/ucgm_v200",       # relative to $DATA_DIR
            out="/data/data_meemik/RunawayBH/sim_data/uCGM/athenak_3d/ucgm_v200/plots",  # relative to $DATA_DIR
            outputs=None,  # output ids, e.g. ["hydro_w"]; None = auto (see SimulationData)
            frames=[60], # frame numbers, e.g. range(0, 21, 5); None = all
            # frames=None,   # frame numbers, e.g. range(0, 21, 5); None = all 
        ),
    "ucgm_v200_uvb": dict(
                athinput="/data/data_meemik/RunawayBH/sim_data/uCGM/athenak_3d/ucgm_v200_uvb/ucgm_v200_uvb.athinput",          # relative to $ATHINPUT_DIR
                data="/data/data_meemik/RunawayBH/sim_data/uCGM/athenak_3d/ucgm_v200_uvb",       # relative to $DATA_DIR
                out="/data/data_meemik/RunawayBH/sim_data/uCGM/athenak_3d/ucgm_v200_uvb/plots",  # relative to $DATA_DIR
                outputs=None,  # output ids, e.g. ["hydro_w"]; None = auto (see SimulationData)
                # frames=[60], # frame numbers, e.g. range(0, 21, 5); None = all
                frames=None,   # frame numbers, e.g. range(0, 21, 5); None = all 
            ),
    "tcgm_v200": dict(
        athinput="/data/data_meemik/RunawayBH/sim_data/tCGM/athenak_3D_runs/tcgm_v200/tcgm_v200.athinput",          # relative to $ATHINPUT_DIR
        data="/data/data_meemik/RunawayBH/sim_data/tCGM/athenak_3D_runs/tcgm_v200",       # relative to $DATA_DIR
        out="/data/data_meemik/RunawayBH/sim_data/tCGM/athenak_3D_runs/tcgm_v200/plots",  # relative to $DATA_DIR
        outputs=None,  # output ids, e.g. ["hydro_w"]; None = auto (see SimulationData)
        frames=[60],   # frame numbers, e.g. range(0, 21, 5); None = all
        # frames=None,   # frame numbers, e.g. range(0, 21, 5); None = all
        
    ),
    "tcgm_v200_uvb": dict(
        athinput="/data/data_meemik/RunawayBH/sim_data/tCGM/athenak_3D_runs/tcgm_v200_uvb/tcgm_v200_uvb.athinput",          # relative to $ATHINPUT_DIR
        data="/data/data_meemik/RunawayBH/sim_data/tCGM/athenak_3D_runs/tcgm_v200_uvb",       # relative to $DATA_DIR
        out="/data/data_meemik/RunawayBH/sim_data/tCGM/athenak_3D_runs/tcgm_v200_uvb/plots",  # relative to $DATA_DIR
        outputs=None,  # output ids, e.g. ["hydro_w"]; None = auto (see SimulationData)
        # frames=[60],   # frame numbers, e.g. range(0, 21, 5); None = all
        frames=None,   # frame numbers, e.g. range(0, 21, 5); None = all
        
    ),
    "tcgm_v200_turb": dict(
                athinput="/data/data_meemik/RunawayBH/sim_data/turb_tcgm/athenak_3d_runs/tcgm_v200_turb/tcgm_v200_turb.athinput",          # relative to $ATHINPUT_DIR
                data="/data/data_meemik/RunawayBH/sim_data/turb_tcgm/athenak_3d_runs/tcgm_v200_turb",       # relative to $DATA_DIR
                out="/data/data_meemik/RunawayBH/sim_data/turb_tcgm/athenak_3d_runs/tcgm_v200_turb/plots",  # relative to $DATA_DIR
                outputs=None,  # output ids, e.g. ["hydro_w"]; None = auto (see SimulationData)
                frames=[60],   # frame numbers, e.g. range(0, 21, 5); None = all
                # frames=None,   # frame numbers, e.g. range(0, 21, 5); None = all
            ),
    "tcgm_v200_turb_uvb": dict(
                athinput="/data/data_meemik/RunawayBH/sim_data/turb_tcgm/athenak_3d_runs/tcgm_v200_turb_uvb/tcgm_v200_turb_uvb.athinput",          # relative to $ATHINPUT_DIR
                data="/data/data_meemik/RunawayBH/sim_data/turb_tcgm/athenak_3d_runs/tcgm_v200_turb_uvb",       # relative to $DATA_DIR
                out="/data/data_meemik/RunawayBH/sim_data/turb_tcgm/athenak_3d_runs/tcgm_v200_turb_uvb/plots",  # relative to $DATA_DIR
                outputs=None,  # output ids, e.g. ["hydro_w"]; None = auto (see SimulationData)
                frames=[60],   # frame numbers, e.g. range(0, 21, 5); None = all
                # frames=None,   # frame numbers, e.g. range(0, 21, 5); None = all
            ),
    "tcgm_v200_heavy_turb_uvb": dict(
                athinput="/data/data_meemik/RunawayBH/sim_data/turb_tcgm/athenak_3d_runs/tcgm_v200_heavy_turb_uvb/tcgm_v200_heavy_turb_uvb.athinput",          # relative to $ATHINPUT_DIR
                data="/data/data_meemik/RunawayBH/sim_data/turb_tcgm/athenak_3d_runs/tcgm_v200_heavy_turb_uvb",       # relative to $DATA_DIR
                out="/data/data_meemik/RunawayBH/sim_data/turb_tcgm/athenak_3d_runs/tcgm_v200_heavy_turb_uvb/plots",  # relative to $DATA_DIR
                outputs=None,  # output ids, e.g. ["hydro_w"]; None = auto (see SimulationData)
                frames=[60],   # frame numbers, e.g. range(0, 21, 5); None = all
                # frames=None,   # frame numbers, e.g. range(0, 21, 5); None = all
            ),
    "tcgm_v200_turb100_uvb": dict(
                    athinput="/data/data_meemik/RunawayBH/sim_data/turb_tcgm/athenak_3d_runs/tcgm_v200_turb100_uvb/tcgm_v200_turb100_uvb.athinput",          # relative to $ATHINPUT_DIR
                    data="/data/data_meemik/RunawayBH/sim_data/turb_tcgm/athenak_3d_runs/tcgm_v200_turb100_uvb",       # relative to $DATA_DIR
                    out="/data/data_meemik/RunawayBH/sim_data/turb_tcgm/athenak_3d_runs/tcgm_v200_turb100_uvb/plots",  # relative to $DATA_DIR
                    outputs=None,  # output ids, e.g. ["hydro_w"]; None = auto (see SimulationData)
                    frames=[60],   # frame numbers, e.g. range(0, 21, 5); None = all
                    # frames=None,   # frame numbers, e.g. range(0, 21, 5); None = all
                ),
    "tcgm_v1000_turb_uvb": dict(
                    athinput="/data/data_meemik/RunawayBH/sim_data/turb_tcgm/athenak_3d_runs/tcgm_v1000_turb_uvb/tcgm_v1000_turb_uvb.athinput",          # relative to $ATHINPUT_DIR
                    data="/data/data_meemik/RunawayBH/sim_data/turb_tcgm/athenak_3d_runs/tcgm_v1000_turb_uvb",       # relative to $DATA_DIR
                    out="/data/data_meemik/RunawayBH/sim_data/turb_tcgm/athenak_3d_runs/tcgm_v1000_turb_uvb/plots",  # relative to $DATA_DIR
                    outputs=None,  # output ids, e.g. ["hydro_w"]; None = auto (see SimulationData)
                    # frames=[60],   # frame numbers, e.g. range(0, 21, 5); None = all
                    frames=None,   # frame numbers, e.g. range(0, 21, 5); None = all
                    ),
    "tcgm_v3000_turb_uvb": dict(
                athinput="/data/data_meemik/RunawayBH/sim_data/turb_tcgm/athenak_3d_runs/tcgm_v3000_turb_uvb/tcgm_v3000_turb_uvb.athinput",          # relative to $ATHINPUT_DIR
                data="/data/data_meemik/RunawayBH/sim_data/turb_tcgm/athenak_3d_runs/tcgm_v3000_turb_uvb",       # relative to $DATA_DIR
                out="/data/data_meemik/RunawayBH/sim_data/turb_tcgm/athenak_3d_runs/tcgm_v3000_turb_uvb/plots",  # relative to $DATA_DIR
                outputs=None,  # output ids, e.g. ["hydro_w"]; None = auto (see SimulationData)
                # frames=[60],   # frame numbers, e.g. range(0, 21, 5); None = all
                frames=None,   # frame numbers, e.g. range(0, 21, 5); None = all
                ),
}


def resolve(run: str = RUN) -> dict:
    """Settings of ``run`` with ``athinput``, ``data``, ``out`` as absolute Paths."""
    if run not in SIMULATIONS:
        raise KeyError(f"unknown run {run!r}; config.SIMULATIONS has {list(SIMULATIONS)}")
    sim = dict(SIMULATIONS[run])
    sim["athinput"] = env_path("ATHINPUT_DIR") / sim["athinput"]
    data_root = env_path("DATA_DIR", fallback="ATHENAK_DIR")
    sim["data"] = data_root / sim["data"]
    sim["out"] = data_root / sim["out"]
    return sim


# ── Plotting ─────────────────────────────────────────────────────────────

PLOT = dict(
    axis="z",             # slice normal: x, y or z (z for 2D runs)
    position=None,        # slice position along axis, in length_units (degrees for an
                          # angle, e.g. phi with axis y in cylindrical); None = midplane
    length_units="kpc",    # axis coordinates: code, cm, pc, kpc
    time_units="Myr",     # time in titles: code, s, yr, kyr, Myr
    time_decimals=0,      # decimal places of the time in titles (0 = whole numbers)
    fig_size_single=(16.0, 1.5),
    panel_size=(16, 1.8),  # combined figure: size of each panel
    dpi=300,
    format="png",
)

# Fonts of every figure (sizes in points).
FONTS = dict(
    weight="bold",  # "bold" or "normal"; also applies to math text such as 10^{-4}
    title=16,       # panel titles (the variable labels)
    suptitle=18,    # time at the top of the figure
    label=12,       # axis labels
    ticks=10,       # tick labels of axes and colorbars
)

# One entry per plottable variable; the key names the output folder and the
# CLI argument.  Fields:
#   quantity  raw variable (dens, velx, eint, s_00, ...) or derived one
#             (pres, temp, vmag, bmag, beta, entropy, t_cool); see plotting/quantities.py
#   units     "code", or a unit of the quantity's dimension (utils/units.py UNIT_NAMES):
#             density g/cm^3 or cm^-3, pressure dyne/cm^2, velocity km/s or cm/s,
#             temperature K, time s/yr/kyr/Myr, magnetic G/uG
#   norm      "log" or None (linear)
#   vmin/vmax colour limits in those units; None = autoscale each frame
PLOT_VARS = {
    "dens": dict(
        label=r"$n$ [cm$^{-3}$]",  # rho/(mu m_u): the athinput's n (rho = mu m_u n)
        quantity="dens", units="cm^-3",
        cmap="viridis", norm="log", vmin=1.0e-4, vmax=1.0e1,
    ),
    "pres": dict(
        label=r"Pressure [$\mathbf{dyne/cm^2}$]",
        quantity="pres", units="dyne/cm^2",
        cmap="viridis", norm="log", vmin=1.0e-12, vmax=1.0e-8,
    ),
    "entropy": dict(
        label="Entropy [code]",
        quantity="entropy", units="code",
        cmap="magma", norm=None, vmin=-20.0, vmax=0.0,
    ),
    "velx": dict(
        label="X Velocity [km/s]",
        quantity="velx", units="km/s",
        cmap="Blues_r", norm=None, vmin=-1.0e3, vmax=0.0,
    ),
    "vely": dict(
        label="Y Velocity [km/s]",
        quantity="vely", units="km/s",
        cmap="seismic", norm=None, vmin=-500.0, vmax=500.0,
    ),
    "temp": dict(
        label="Temperature [K]",
        quantity="temp", units="K",
        cmap="coolwarm", norm="log", vmin=1.0e4, vmax=1.0e7,
    ),
    "t_cool": dict(
        label="Cooling Time [Myr]",
        quantity="t_cool", units="Myr",
        cmap="turbo", norm="log", vmin=1.0e-3, vmax=1.0e3,
    ),
    "emissivity": dict(
        label=r"Emissivity $\mathbf{n^2\Lambda(T)}$ [$\mathbf{erg/cm^3/s}$]",
        quantity="emissivity", units="erg/cm^3/s",
        cmap="inferno", norm="log", vmin=1.0e-18, vmax=1.0e-22,
    ),
    # Line emissivities (any line_<name> works, see EMISSION; these set the style)
    "Ha": dict(
        label=r"H$\mathbf{\alpha}$ emissivity [$\mathbf{erg/cm^3/s}$]",
        quantity="line_Ha", units="erg/cm^3/s",
        cmap="inferno", norm="log", vmin=1.0e-32, vmax=1.0e-24,
    ),
    "OIII": dict(
        label=r"[OIII]5007 emissivity [$\mathbf{erg/cm^3/s}$]",
        quantity="line_OIII_5007", units="erg/cm^3/s",
        cmap="inferno", norm="log", vmin=1.0e-34, vmax=1.0e-26,
    ),
    # Cold gas (T < 2e4 K, as TIMESERIES' T_cold): rho there, 0 elsewhere (any
    # cold_dens_<T in K> works).  Projected with "mean": cold column / path length.
    "cold": dict(
        label=r"$n_{\rm cold}$ [cm$^{-3}$]",
        quantity="cold_dens_2e4", units="cm^-3",
        cmap="viridis", norm="log", vmin=1.0e-4, vmax=1.0e1,
    ),
    # Cold gas column density along the slice normal, sum(rho_cold dl): drawn from a
    # projection of the whole 3D frame even in a figure of slices ("projection" =
    # weighting, see COMBINED["projection"]: "column", "mean" or "mass").
    "cold_column": dict(
        label=r"Cold gas column [$\mathbf{cm^{-2}}$]",
        quantity="cold_dens_2e4", units="cm^-2", projection="column",
        cmap="Blues", norm="log", vmin=1.0e16, vmax=1.0e20,
    ),
    "tracer": dict(
        label="Outflow Tracer",
        quantity="s_00", units="code",
        cmap="Greens", norm="log", vmin=1e-3, vmax=1.0,
    ),
}

# Style of each quantity of the time series (python main.py timeseries), like
# PLOT_VARS for the slices but kept apart, since these are box totals, not
# fields that can be sliced.  Fields:
#   label      legend text, used as written except for these placeholders:
#              <T_cold>, <s_min>  TIMESERIES' thresholds (as LaTeX, so inside $...$)
#              <factor>           " x 0.22" if TIMESERIES["match"] rescaled the
#                                 quantity, else nothing; leave it out to never show it
#   color      matplotlib colour; when several runs are overlaid the colour
#              tells the runs apart instead, and the line style the quantity
#   linestyle  "-", "--", "-.", ":" or a dash tuple like (0, (6, 2, 1, 2))
#   marker     marker at each frame, or None; markersize in points
TIMESERIES_VARS = {
    "cold": dict(
        label=r"(<final>)",  # <final> = mass at the last frame
        color="C0", linestyle="-", marker="o", markersize=2.5,
    ),
    "wind": dict(
        label=r"wind-polluted ($s_{00} > <s_min>$)<factor>",
        color="C1", linestyle="--", marker="o", markersize=2.5,
    ),
    "cold_wind": dict(
        label="cold & polluted<factor>",
        color="C2", linestyle="-.", marker="o", markersize=2.5,
    ),
    "wind_tracer": dict(
        label=r"wind material ($\rho\,s_{00}$)<factor>",
        color="C3", linestyle=(0, (6, 2, 1, 2, 1, 2)), marker="o", markersize=2.5,
    ),
    "analytic": dict(
        label=r"Injected $\int\dot M\,dt$<sep>(<final>)",  # <sep> = TIMESERIES["label_sep"]
        color="k", linestyle=":", marker=None, markersize=2.5,
    ),
    "entrained": dict(
        label=r"entrained CGM (cold $-$ injected)",
        color="C4", linestyle=(0, (3, 1, 1, 1)), marker="o", markersize=2.5,
    ),
}

# Variables plotted when none are named on the command line.
PLOT_ORDER = [
    "dens",
    "pres",
    "temp",
    "tracer",
    "velx",
    "vely",
    "entropy",
    "t_cool",
    "emissivity",
]

# Combined figure (python main.py combined) and its video (python main.py video).
# layout is the grid of panels as a list of rows; each cell is
#   "temp"                    a PLOT_VARS key (or quantity), plotted for RUN
#   ("cbox_tabcool", "temp")  a (run, variable) pair, for comparing runs
#   ("split", "temp", "tracer")  a split panel: one slice cut in two, the first variable
#                             on one side and the second on the other, as set by SPLIT
#                             (cut, at, mirror, cut_line, styles, labels); also
#                             ("split", run, first, second)
#   None                      an empty panel
# With colorbars="auto", a row (or column) holding one variable throughout shares
# one colorbar.
COMBINED = dict(
    name="combined",  # images <name>.<axis>.<NNNNN>.<format>, video <name>.<axis>.mp4
    layout=[
        ["dens"],
        ["temp"],
        ["tracer"],
        ["velx"],
        ["vely"],
        # ["vely"],
    ],
    fps=24,           # video frames per second
    video_max_size=4096,  # video frames scaled down to at most this many pixels per side
                          # (the encoders fail above 4096); None/0 = full size
)
# COMBINED = dict(
#     name="combined_poster",  # images <name>.<axis>.<NNNNN>.<format>, video <name>.<axis>.mp4
#     layout=[
#         ["dens"],
#         ["temp"], 
#         ["cold_column"],  # projected cold gas column density (PLOT_VARS)
#         ["tracer"],  # temp above the cut, tracer below (config.SPLIT)
#         ["vely"],
#     ],
#     colorbars="vertical",  # "right": every variable's colorbar side by side right of the
#                          # figure, each as tall as the panels (needs hspace); "bottom":
#                          # all in one row under the figure (needs hspace); "vertical":
#                          # each panel's own on its
#                          # right (a split panel: a short one beside each half);
#                          # "horizontal": below each panel (a split panel's above and
#                          # below; hspace=None); "auto": shared by a row/column of one
#                          # variable, else one per panel on its right
#     cbar_length=0.75,  # vertical/horizontal colorbar length, fraction of the panel's side
#     xlim=(None, 2.0),   # (min, max) of the x axis in length_units, None = that end of
#                         # the domain; None = full domain
#     ylim=(-1.5, 1.5),   # (min, max) of the y axis
#     sharex=True,      # share the x axis: tick labels on the bottom row only
#     hspace=0.05,      # gap between rows, fraction of a panel's height: panels stacked by
#                       # hand, the figure as tall as their aspect needs (vertical or auto
#                       # colorbars); None = matplotlib's constrained layout
#     title=True,       # time as the figure title (False: give it in the caption)
#     title_text="t = 60 Myr",  # written instead of the computed time, on every frame
#                               # (last frame, code t = 60 = 58.7 Myr); None = the time
#     panel_letters="upper left",  # (a), (b), ... in this corner of each panel, in reading
#                                  # order ("upper/lower left/right"); None = no letters
#     # Style of each variable in this figure only (PLOT_VARS stays as it is for the
#     # other plots; split panels: over SPLIT["styles"]): any of cmap, norm, vmin, vmax,
#     # label, under, vcenter (as SPLIT["styles"]), plus ticks (colorbar ticks).
#     styles={
#         "dens": dict(cmap="viridis", norm="log", vmin=1.0e-4, vmax=1.0,
#                      label="$n$ [cm$^{-3}$]", ticks=[1.0e-4, 1.0e-2, 1.0]),
#         # Cold vs hot: white at 10^5.5 K, near the cooling curve's peak, so the
#         # intermediate mixing layers show up white.
#         "temp": dict(cmap="RdBu_r", norm="log", vmin=1.0e4, vcenter=10**5.5, vmax=1.0e7,
#                      label="$T$ [K]", ticks=[1.0e4, 10**5.5, 1.0e7]),
#         # Log, so the 1-10% wind fractions of the far tail stay visible.
#         # Cold gas: white where a line of sight (or cell) has none.
#         "cold": dict(cmap="Blues", norm="log", vmin=1.0e-4, vmax=1.0, under="w",
#                      label="$n_{\\rm cold}$\n[cm$^{-3}$]", ticks=[1.0e-4, 1.0e-2, 1.0]),
#         "tracer": dict(cmap="BuGn", norm="log", vmin=1.0e-3, vmax=1.0,
#                        label="wind\nfraction", ticks=[1.0e-3, 10**-1.5, 1.0]),
#         # Projected cold column; white where a line of sight has no cold gas.
#         "cold_column": dict(cmap="Blues", norm="log", vmin=1.0e16, vmax=1.0e20, under="w",
#                             label="$N_{\\rm cold}$\n[cm$^{-2}$]",
#                             ticks=[1.0e16, 1.0e18, 1.0e20]),
#         # Saturates the bow shock for contrast in the Kelvin-Helmholtz region.
#         "vely": dict(cmap="RdBu_r", norm=None, vmin=-100.0, vmax=100.0,
#                      label="$v_y$\n[km/s]", ticks=[-100, 0, 100]),
#     },
#     fps=24,           # video frames per second
#     video_max_size=4096,  # video frames scaled down to at most this many pixels per side
#                           # (the encoders fail above 4096); None/0 = full size
# )
# # Comparing runs, one row per variable and one column per run:
# # COMBINED = dict(
# #     name="compare_sigv_30_75",  # images <name>.<axis>.<NNNNN>.<format>, video <name>.<axis>.mp4
# #     layout=[[(run, var) for run in ["turb_sigv_30", "turb_sigv_75"]]
# #                       for var in ["dens", "temp","velx","vely"]],
# #     fps=24,           # video frames per second
# #     video_max_size=4096,  # video frames scaled down to at most this many pixels per side
# #                           # (the encoders fail above 4096); None/0 = full size
# # )


# # Split figure (python main.py split): one slice cut in two, a different
# # variable on each side of the cut, each with its own colorbar on the right
# # (e.g. density above y = 0 and temperature below).  Uses PLOT["axis"] /
# # PLOT["position"] for the slice and length_units for the coordinates below.
# SPLIT = dict(
#     name="split",          # images <name>.<axis>.<NNNNN>.<format> in <out>/split/
#     vars=["dens", "temp"], # PLOT_VARS keys (their cmap, norm, vmin/vmax, unless styled below):
#                            # [top, bottom] for a horizontal cut, [left, right] for a vertical one
#     # Style of each variable in this figure only (PLOT_VARS stays as it is for the
#     # other plots): any of cmap, norm, vmin, vmax, label, plus `under`, the colour of
#     # values below vmin (e.g. the sink, held far below the ambient density), and
#     # `vcenter`, the value at the colormap's middle (for diverging maps; log or linear).
#     # Ranges fitted to the data so the colormaps' full range is used: viridis/inferno
#     # change brightness steadily and look clearly different from each other.
#     styles={
#         "dens": dict(cmap="viridis", vmin=1.0e-4, vmax=1.0e-2, under="k"),
#         # Ambient T_cgm = 1e6 K at the map's middle: cooled gas blue, shocked gas red,
#         # each side using its full half however many decades it spans.
#         "temp": dict(cmap="coolwarm", vmin=1.0e4, vmax=1.0e7),
#     },
#     cut="horizontal",      # "horizontal": cut along the plot's x axis (top/bottom halves);
#                            # "vertical": cut along the plot's y axis (left/right halves)
#     at=0.0,                # cut position along the plot's y (horizontal) or x (vertical)
#                            # axis, in length_units; None = middle of the shown range
#     mirror=False,          # False: each variable on its own true half;
#                            # True: both show the first variable's half, the second reflected
#     xlim=None,             # (min, max) of the plot's x axis in length_units; None = full domain
#     ylim=None,             # (min, max) of the plot's y axis; None = full domain
#     cut_line=dict(color="k", linewidth=0.5),  # line along the cut; None = no line
#     labels=None,           # colorbar labels [first, second]; None = the PLOT_VARS labels
#                            # (short ones read better on a paper figure, e.g. r"$n$ [cm$^{-3}$]")
#     cbar_length=1.0,       # colorbar length, fraction of the plot's width (height for a
#                            # vertical cut); horizontal cut: first's above, second's below
#     title=True,            # time as the title
#     fig_size=(7.0, 2.0),   # inches; ~7 in = two-column paper width, ~3.5 in = one column
#     dpi=300,               # for raster formats
#     format="png",          # pdf/svg for the paper (vector), png for quick looks
# )



# Cold gas mass in slabs along x (python main.py cold_mass): cold mass in slabs
# of bin_width spanning the whole y and z extent, vs x, one line per run (and
# frame); the legend gives each run's total.  Cached per run in <out>/cold_mass/.
COLD_MASS = dict(
    name="cold_mass_vs_x",  # figure <outdir>/<name>.<format>; outdir = cold_mass/ of the first run
    runs=["ucgm_v200_uvb", "tcgm_v200_uvb", "tcgm_v200_turb_uvb"],  # runs to plot; None = RUN
    frames=[60],          # frame numbers for every run; None = each run's frames in SIMULATIONS
    labels={"ucgm_v200_uvb": "ucgm_v200", "tcgm_v200_uvb": "tcgm_v200", "tcgm_v200_turb_uvb": "tcgm_v200_turb"},
    T_cold=2e4,           # K; cold gas is T < T_cold
    bin_width=1.0,        # slab thickness along x, in length_units; None = no binning,
                          # dM/dx per grid cell drawn as a continuous line
    length_units="kpc",   # x axis and bin_width: code, pc, kpc
    mass_units="Msun",    # g or Msun
    logy=True,            # logarithmic mass axis
    cumulative=False,     # True: M_cold(> x), the cold mass from x to the box's +x end, as a line
    ylim=[1e2, 2e7],      # mass axis limits in mass_units; None = automatic (either end may be None)
    # title="Cold mass per <bin_width> bin at t = 60 Myr",  # <time> = latest frame time,
                          # also <T_cold> (LaTeX: inside $...$), <bin_width>; None = no title
    ylabel=r"$M_{\rm cold}$ [<units>]",  # mass axis; <units> = mass_units; None = automatic
    note=dict(            # text inside the panel; None or text=None = none
        text="Cold mass\nper <bin_width> bin\nat t = 60 Myr",  # <time> = latest frame time, also <T_cold>, <bin_width>
        x=0.97, y=0.95,   # position in axes coordinates (0-1)
        ha="right",       # horizontal alignment: left, center, right
        color="0.4",      # text colour: grey level "0" (black) to "1" (white), or a name; None = black
        ma="center",      # alignment of the lines among themselves: left, center, right
        va="top",         # vertical alignment: top (y = top of the text), center, bottom
        fontsize=12,    # points, or "small", ...; None = default
    ),
    legend_fontsize=12,   # points, or "small", "medium", ...
    legend_loc="upper right",  # matplotlib legend loc, e.g. "best", "upper right"
    figsize=(6.8, 4.8),   # inches; 2x the (3.4, 2.4) single-column size, so the
                          # fonts are half size when scaled down to one column
)


# Cold mass vs time (top) and vs x (bottom) in one figure, one legend
# (python main.py mass_panels).  The panels take their settings from
# TIMESERIES (top) and COLD_MASS (bottom), and use their caches.
MASS_PANELS = dict(
    name="cold_mass_panels_all",  # figure <outdir>/<name>.<format>; outdir = timeseries/ of the first run
    runs=["ucgm_v200_uvb", "tcgm_v200_uvb", "tcgm_v200_turb_uvb", "tcgm_v200_heavy_turb_uvb",
          "tcgm_v200_turb100_uvb", "tcgm_v1000_turb_uvb", "tcgm_v3000_turb_uvb"],
                          # runs to plot; None = TIMESERIES["runs"]
    labels={              # run -> legend label (the paper's names); None = TIMESERIES["labels"]
        "ucgm_v200_uvb": "uCGM-v200",
        "tcgm_v200_uvb": "tCGM-v200",
        "tcgm_v200_turb_uvb": "tCGM-v200-turb",
        "tcgm_v200_heavy_turb_uvb": "tCGM-v200-heavy-turb",
        "tcgm_v200_turb100_uvb": "tCGM-v200-turb100",
        "tcgm_v1000_turb_uvb": "tCGM-v1000-turb",
        "tcgm_v3000_turb_uvb": "tCGM-v3000-turb",
    },
    styles={              # run -> line style, the same in both panels (colour-blind-safe Okabe-Ito
                          # colours; the runs without turbulence dashed and grey/black)
        "ucgm_v200_uvb": dict(color="#7B3294", linestyle="-", marker=None, linewidth=2.0),
        "tcgm_v200_uvb": dict(color="#8C510A", linestyle="-", marker=None, linewidth=2.0),
        "tcgm_v200_turb_uvb": dict(color="#0072B2", linestyle="-", marker=None, linewidth=2.0),
        "tcgm_v200_heavy_turb_uvb": dict(color="#CC79A7", linestyle="-", marker=None, linewidth=2.0),
        "tcgm_v200_turb100_uvb": dict(color="#009E73", linestyle="-", marker=None, linewidth=2.0),
        "tcgm_v1000_turb_uvb": dict(color="#E69F00", linestyle="-", marker=None, linewidth=2.0),
        "tcgm_v3000_turb_uvb": dict(color="#D55E00", linestyle="-", marker=None, linewidth=2.0),
    },
    mdot=None,            # injected-mass curves: None = each run's own Mdot0 from its athinput
                          # (one grey dotted curve per injection history); a number = that constant
                          # rate (Msun/yr) for all; "timeseries" = TIMESERIES["mdot"]
    all_frames=True,      # time series of every frame of each run (else SIMULATIONS' frames)
    timeseries=dict(note=None, title=r"Total cold gas mass ($T < <T_cold>$ K)",
                    quantity_labels={"cold": "(<final>)", "analytic": "(<final>)"}),  # legend: name (mass at the end)
                          # TIMESERIES plot settings changed for this figure only
    cold_mass=dict(note=dict(text="t = 60 Myr", x=0.97, y=0.95, ha="right", va="top", color="0.2"), cumulative=True, ylabel=None, ylim=[1e3, 1e9],
                   title="Cold gas mass from x to the black hole"),
                          # COLD_MASS plot settings changed for this figure only
    legend_loc="below",   # "above" / "below": one legend above / below both panels; else a loc
                          # inside the top panel
    legend_ncol=2,
    legend_fontsize=9,   # points, or "small", "medium", ...
    panel_letters=True,   # (a), (b) in the panels' upper left corners
    groups=None,          # one cold-mass-vs-x panel per list of runs (sharing x); None = one panel
    # groups=[            # e.g. the per-slab histograms (cumulative=False) split in two:
    #     ["ucgm_v200_uvb", "tcgm_v200_uvb", "tcgm_v200_turb_uvb"],  # (b) the main runs
    #     ["tcgm_v200_turb_uvb", "tcgm_v200_heavy_turb_uvb", "tcgm_v200_turb100_uvb",
    #      "tcgm_v1000_turb_uvb", "tcgm_v3000_turb_uvb"],              # (c) variations + fiducial
    # ],
    figsize=(7.0, 9.0),   # inches, whole figure (11 with two cold-mass panels)
)


# Gas masses vs time (python main.py timeseries).  Values are cached per run
# in <out>/timeseries/, so adding a run to the plot only reads that run.
TIMESERIES = dict(
    name="compare_mass_vs_time",  # figure <outdir>/<name>.<format>; outdir = timeseries/ of the first run
    # runs=["turb_sigv_75"],  # runs to plot; None = RUN
    runs=["ucgm_v200_uvb","tcgm_v200_uvb", "tcgm_v200_turb_uvb"],  # runs to plot; None = RUN
    labels={"ucgm_v200_uvb": "ucgm_v200", "tcgm_v200_uvb": "tcgm_v200", "tcgm_v200_turb_uvb": "tcgm_v200_turb"},
    quantities=["cold", "analytic"],  # any of: cold (T < T_cold),
    # quantities=["cold", "analytic","entrained"],  # any of: cold (T < T_cold),
    
                          # wind (s_00 > s_min), cold_wind (both), wind_tracer (sum of rho s_00 dV),
                          # analytic (injected wind mass Mdot0 dt_mdot (1 - e^-t/dt_mdot) for
                          # Mdot(t) = Mdot0 e^-t/dt_mdot, both from the athinput's <problem>),
                          # entrained (entrained CGM = cold - analytic, using the matched cold mass when cold is in match)
    ylabel=r"$M_{\rm cold}$ [<units>]",  # mass axis; <units> = mass_units; None = "M [<units>]"
    ylim=[1e3, 3e9],      # mass axis limits in mass_units; None = automatic (either end may be None);
                          # the top raised to leave room for the note above the curves
    note=dict(            # text inside the panel (as COLD_MASS["note"]); None or text=None = none
        text="Total cold mass\n$T < <T_cold>$ K",  # <T_cold> = T_cold as LaTeX (2\times10^{4}), inside $...$
        x=0.97, y=0.95,   # position in axes coordinates (0-1)
        ha="right",       # horizontal alignment: left, center, right
        ma="center",      # alignment of the lines among themselves
        va="top",         # vertical alignment: top (y = top of the text), center, bottom
        color="0.4",      # grey level "0" (black) to "1" (white), or a name; None = black
        fontsize=12,    # points, or "small", ...; None = default
    ),
    label_sep=" ",        # legend: between a run's name and its mass, and at <sep> in a
                          # TIMESERIES_VARS label: " " or ": " = same line, "\n" = new line
    # title="Total cold mass v/s Time",  # <T_cold> = T_cold as LaTeX, inside $...$; None/"" = no title
    mdot=0.01,            # Msun/yr; analytic = mdot t (constant injection rate);
                          # None = Mdot0 from each run's athinput
    mdot_decay=False,     # with mdot=None: Mdot0 e^-t/dt_mdot from the athinput; False = constant
                          # Mdot0 (AthenaK's turb_tcgm pgen reads dt_mdot but ignores it)
    # match=["cold"],       # quantities rescaled to equal `analytic` at time match_at (a constant
                          # factor per run, shown in the legend); [] = no rescaling
    match=[],       # quantities rescaled to equal `analytic` at time match_at (a constant
    match_at=1.0,         # in time_units
    overlay=True,        # True: one axes (colour = run, line style = quantity);
                          # False: a panel per run, stacked
    T_cold=2e4,           # K; cold gas is T < T_cold
    s_min=1e-3,           # wind-polluted gas is s_00 > s_min (as the run's cooling mask)
    mass_units="Msun",    # g or Msun
    time_units="Myr",     # None = PLOT["time_units"]
    logy=True,            # logarithmic mass axis,
    legend_fontsize=12,   # points, or "small", "medium", ...
    figsize=(6.8, 4.8),   # inches; height is per panel when overlay is False
)


# Temperature slice with the cold gas outline (python main.py cold_outline): one panel per
# run (stacked, shared x), the slice of `variable` with contours of the cold gas column
# (`column`, projected through the box along the same normal) at `levels`.  Projections
# cached in <run out>/combined/cache/; images <outdir>/<name>.<axis>.<NNNNN>.<format>
# (default outdir <first run's out>/cold_outline).
COLD_OUTLINE = dict(
    runs=["tcgm_v200_turb_uvb", "tcgm_v200_heavy_turb_uvb", "tcgm_v200_turb100_uvb",
          "tcgm_v1000_turb_uvb", "tcgm_v3000_turb_uvb"],  # top to bottom
    labels={              # run -> panel label (the paper's names); default the run name
        "tcgm_v200_turb_uvb": "tCGM-v200-turb",
        "tcgm_v200_heavy_turb_uvb": "tCGM-v200-heavy-turb",
        "tcgm_v200_turb100_uvb": "tCGM-v200-turb100",
        "tcgm_v1000_turb_uvb": "tCGM-v1000-turb",
        "tcgm_v3000_turb_uvb": "tCGM-v3000-turb",
    },
    label_position="inside",  # "inside": top left of each panel; "right": beside it, wrapped
    label_family="monospace", # font of the inside labels (typewriter, like \texttt)
    label_fontsize=None,  # points, inside labels; None = FONTS label size
    strip=["_uvb"],       # suffixes dropped from the default names (tcgm_v200_turb_uvb -> tcgm_v200_turb)
    name_width=10,        # names wrapped after underscores at about this many characters; 0 = no wrap
    frames=[60],          # the same frame of every run (--frames)
    axis="z",             # slice normal (z: the x-y plane); also N_cold's projection axis
    position=None,        # slice position along axis, length_units; None = midplane
    variable="temp",      # PLOT_VARS entry of the slice
    column="cold_column", # PLOT_VARS entry contoured: a cold_dens_<T> quantity, as a column
    levels=[1.0e18],      # N_cold contour levels, cm^-2 (--levels): the outline of all cold gas
                          # along the line of sight, also out of the slice's plane; [] = none
    contour=dict(color="0.3", linewidth=0.55, linestyle="-"),  # thin dark grey
    styles={},            # PLOT_VARS overrides for this figure, e.g. {"temp": dict(vmin=1e4)}
    xlim=None,            # (min, max) kpc (--xlim); None = whole box (x = -60..4)
    ylim=None,            # None = whole box (|y| <= 2 kpc)
    yticks=[-2, 0, 2],    # y ticks, kpc; edge labels are drawn inside their panel; None = automatic
    ytick_fontsize=None,  # points, the y tick labels only (thin panels); None = FONTS ticks
    cbar_label_fontsize=14,  # points, the colorbar's label (Temperature [K]); None = FONTS label
    gap=0.0,              # inches between panels
    title="t = 60 Myr",   # centred at the top (--title); "<time>" = the frame's time; None = none
    figsize=(14.0, None), # width, height per panel in inches; None = the panel's true aspect
                          # (14 in = the combined figures' width, so fonts match at equal size)
                          # (fonts are config.FONTS, as in the combined figure)
    name="cold_outline",
)

# Representative figure (python main.py hst_compare), for a general audience:
# (a) the observed HST wake of RBH-1 (van Dokkum et al. 2023, Fig. 1 bottom
# left: ACS F606W + F814W colour image, axes in projected kpc from the host
# galaxy) over (b) a run's temperature slice on the same horizontal axis, the
# simulated black hole under the observed one (a dot in each); right of them,
# (c) the JWST [O III] map and (d) the run's (fig7's maps), boxed in (a) and (b).
# The HST figure is not in the repo (published image): image is relative to
# .env OBS_DIR (absolute = as is).
HST_COMPARE = dict(
    run="tcgm_v200_turb_uvb",   # --run
    label="tCGM-v200-turb",     # the run's name (fig7's map labels)
    frame=60,                   # --frame
    image="vandokkum2023_fig1_overview.png",
    # the colour panel in that image: pixel box (col0, row0, col1, row1) inside its frame,
    # and the pixel of (dx, dy) = (0, 0) with the scale; dy = along the wake (kpc)
    crop=(182, 1212, 545, 1888), origin=(363.0, 1756.0), px_per_kpc=6.825,
    tip=62.0,                   # kpc from the galaxy: the knot in the HST panel (its label)
    bh_obs=(63.0, -0.2),        # kpc: where the black hole is in (a) (a dot, arrows from "black hole"):
                                # r_bh of the JWST paper (FIG7 r_bh) on the wake's centreline there;
                                # the slice is shifted so its black hole (x = 0) is right under it
    obs_xlim=(-6.0, 68.0),      # kpc along the wake, (a) and (b) (grey in (b): outside the box)
    obs_ylim=(-4.0, 4.0),       # kpc across it (true aspect)
    variable="temp",            # PLOT_VARS entry of the slice (--variable)
    column="cold_column",       # PLOT_VARS entry contoured (N_cold, projected along z)
    levels=[1.0e18],            # cm^-2; [] = no outline
    contour=dict(color="0.15", linewidth=0.5),
    sim_xlim=(-60.0, 4.0),      # kpc, simulation x (black hole at 0)
    sim_ylim=(-1.5, 1.5),       # kpc across the wake, the slice
    sim_stretch=2.0,            # the slice stretched across the wake by this factor (1 = true aspect)
    inset=True,                 # (c, d): fig7's JWST and simulated [O III] maps of the tip (--inset)
    map_range=(55.0, 65.0),     # kpc, r shown in those maps (boxed in (a) and (b))
    map_ylim=(-1.5, 1.5),       # kpc, b shown in them (true aspect: their size follows)
    panel_labels=["(a) Observed: HST image", "(b) Simulated",
                  "(c) Observed: JWST [O III]", "(d) Simulated: [O III]"],
    width=12.0,                 # inches; (a, b) and the maps' column share it (true kpc per inch)
    title=None,                 # e.g. "t = 60 Myr"; None = none
    name="hst_compare",
)

# Line emission from a table of eps/n_H^2 (n_H, T) made outside vis_athenak,
# e.g. by Cloudy (see emission/table.py for the format): the line_<name>
# quantities (slices of e.g. line_Ha) and projected sky maps
# (python main.py emission, see emission/projection.py).
EMISSION = dict(
    table="emis_HM12_z0.96_Z0.2.h5",  # relative to $EMISSION_TABLE_DIR (absolute = as is);
                          # HM12 = the UV background of the uvb_table cooling; T from 100 K
                          # (was emis_KS19_z0.96_Z0.2.h5: KS19, T >= 1e4 K)
    metallicity="run",    # "run": metal lines scaled to each cell's Z = Z_cgm + (Z_wind - Z_cgm) s_00
                          # where the run's cooling sets it (cool_metal_scalar; H lines unchanged);
                          # "table": the table's Z everywhere (--metallicity)
    mask="run",           # "run": no line emission from cells the run's cooling skips (passive scalar
                          # cool_mask_scalar < cool_mask_threshold: they neither cool nor radiate);
                          # "none": every cell emits (--mask); caches tagged _masks00_0.001
    sums={                # line name -> table lines added up for it
        "SII": ["SII_6716", "SII_6731"],
        "SIII": ["SIII_9069", "SIII_9531"],
        "OIII": ["OIII_5007", "OIII_4959"],
        "OIII_Ha": ["OIII_5007", "Ha"],  # JWST paper Fig. 3: [OIII]5007 + Halpha
    },
    # Projected maps, set up as JWST/NIRSpec Fig. 3 of van Dokkum et al. (2026)
    run=None,   # None = RUN
    name="emission_i29_jwst_zoom",      # files <out>/emission/<name>.<NNNNN>.<format> (+ .npz cache)
    lines=["OIII_Ha", "OIII_5007", "Ha"],  # one panel each (table lines or sums)
    ratios=[("OIII_5007", "Ha")],  # one ratio panel each
    split_wind=False,     # also panels of the wind (s_00) and CGM (1 - s_00) parts of each line
    inclination=0.0,     # degrees; motion axis (x1) tilted toward the observer, about x2
                          # (line of sight (sin i, 0, cos i) in (x1, x2, x3); 0 = along x3)
    z=None,               # redshift for distance and angles (Planck18); None = no observer:
                          # maps of luminosity per area [erg/s/kpc^2], pixel and psf in kpc
    pixel=0.03,           # pixel size, arcsec (kpc if z is None); NIRSpec cube grid
    psf_fwhm=0,        # Gaussian PSF FWHM, arcsec (kpc if z is None); 0 = none;
                          # NIRSpec IFU ~0.06-0.15 (diffraction 0.03-0.04 at [OIII]/Halpha)
    subsample=1,          # each cell split n x n across the line of sight before binning
                          # (avoids moire when pixels are only a few cells); 1 = cell centres
    r_range=None,  # zoom: projected distance from the black hole shown, kpc; None = all
                          # (JWST paper r = this + ~63 kpc; Fig. 3 spans r = 55..66 kpc)
    b_range=None,  # zoom: b shown, kpc; None = all
    sb_range=(None, None),  # colour range of the maps (erg/s/cm^2/arcsec^2, or erg/s/kpc^2);
                          # None = top: brightest pixel shown, bottom: sb_decades below the top
    sb_decades=3.0,       # decades shown when the lower end of sb_range is None
    ratio_range=(1e-3, 10.0),  # colour range of the ratio maps
    ratio_min_sb=1e-21,   # ratio shown only where the denominator line is brighter than this
    cmap="inferno",
    ratio_cmap="RdBu_r",
    panel_size=(9.0, 3.2),  # inches per panel; panels are stacked vertically
)


# Tip of the wake in [OIII]5007 + Halpha with a parabola fit (python main.py tip),
# styled like Fig. 3 (left) of the JWST paper.  Table and sums from EMISSION; maps
# cached with the emission ones in <out>/emission/cache/.
TIP = dict(
    run="tcgm_v200_turb",  # None = RUN
    frames=[60],          # None = the run's frames in SIMULATIONS
    name="tip_OIII_Ha_i29",  # files <out>/emission/<name>.<NNNNN>.<format>
    line="OIII_Ha",       # table line or EMISSION sum
    inclination=29.0,     # degrees
    z=0.96,               # redshift (Planck18): surface brightness and arcsec axes
    pixel=0.05,           # arcsec; the NIRSpec IFU cubes' grid
    psf_fwhm=0.1,         # arcsec, Gaussian; 0 = none (not given in the paper)
    subsample=1,          # cells split n x n x n before binning (see EMISSION)
    r_bh=63.0,            # BH on the paper's r, kpc (Sec. 3: r ~ 63; Eq. 19 uses 62)
    r_range=(54.0, 67.5),  # window of Fig. 3, kpc
    b_range=(-4.5, 4.5),  # (the simulated box spans only b = -2..2 kpc)
    stretch="log",        # "log" or "linear"
    decades=2.5,          # log stretch: decades below the saturation level
    saturate=0.8,         # brighter than this fraction of the brightest pixel = orange
    cmap=None,            # matplotlib colour map, e.g. "jet" (Fig. 7 top); None = colors
    colors=None,          # colour map list, pale to dark; None = Fig. 3 look-alike
    over=None,            # colour of the saturated pixels; None = orange
    fit=True,             # parabola fit r = r_apex - b^2/(2 R_c), R0 = (2/3) R_c
    contour=0.01,         # fitted contour, fraction of the brightest pixel (paper: 1 sigma)
    fit_depth=1.6,        # fit the contour within this distance behind its tip, kpc
                          # (paper: 63-65 kpc with the apex at 64.6)
    fit_range=None,       # instead: fit the contour within (r0, r1) kpc
    draw_depth=4.0,       # parabola drawn to this distance behind the apex, kpc
    fit_lw=2.0,
    show_contour=True,    # the fitted contour, dotted
    mark_bh=True,         # + at the BH (r_bh, 0)
    note=None,            # e.g. dict(text="<time>, i = <i>°\n$R_c$ = <R_c> kpc", x=0.03, y=0.95,
                          # ha="left"); also <line>, <r_apex>, <R0>
    fonts=None,           # e.g. dict(label=8, ticks=7); None = FONTS
    figsize=(5.0, 3.6),
)


# A run against Fig. 7 of the JWST paper (python main.py fig7): observed and simulated
# [O III] maps near the tip (top of Fig. 7, digitized), their profiles along r, and v_LOS
# with the Fig. 7 points.  Table/sums from EMISSION; v_LOS sums (and their cache) as in
# VELOCITY (dr, dv, v_range, T_cold, b_range, v_bh).
FIG7 = dict(
    run="tcgm_v200_turb_uvb",  # None = RUN
    frames=[60],
    name="fig7_OIII_i29_masked",  # files <out>/emission/<name>.<NNNNN>.<format>; masked = no emission from
                          # cells the cooling skips (EMISSION["mask"]); fig7_OIII_i29 = made without it
    labels={"ucgm_v200": "uCGM-v200", "tcgm_v200": "tCGM-v200", "tcgm_v200_turb": "tCGM-v200-turb",
            "tcgm_v200_turb_uvb": "tCGM-v200-turb"},
    color="tab:green",    # the run's profile and v_LOS curve
    line="OIII_5007",
    inclination=29.0,
    z=0.96,               # surface brightness (only the shape is compared)
    pixel=0.05,           # arcsec, as the NIRSpec map
    kpc_per_arcsec=7.95,  # the paper's scale (its axes), so the pixels match Fig. 7's
    psf_fwhm=0.15,        # arcsec; 0.2-0.25 best match the observed map's width (frame 60, _uvb), but with
                          # the log stretch 0.15 keeps the head as compact as observed
    subsample=1,
    r_bh=63.0,            # BH on the paper's r, kpc
    r_range=(50.0, 65.0), # Fig. 7's r
    b_max=2.2,            # maps shown for |b| <= b_max, kpc (Fig. 7: 0.28" = 2.2 kpc)
    saturate=1.0,         # simulated map red above this fraction of its brightest pixel
    stretch="log",        # simulated map's colour scale: "log" or "linear" (--stretch); log shows
                          # the faint tail (linear matches the observed map's pixels slightly better)
    decades=1.5,          # log stretch: decades shown below the top (--decades)
    floor=0.1,            # simulated map: zero flux at this point of the colour map, as the observed
                          # sky (~0.1) (--floor; 0 = darkest blue)
    # vmax=5.6e-21,         # fixed top of the simulated map's colour scale, erg/s/cm^2/arcsec^2, the
                          # same for every run (--vmax); None = saturate x the run's brightest pixel.
                          # 5.6e-21: frame 60 of tcgm_v200_turb (peak 1.85e-21) and _uvb (5.53e-21)
    profile_b=0.6,        # profiles: mean over |b| <= this, kpc
    v_bin=0.25,           # v_LOS bins, kpc (multiple of VELOCITY["dr"])
    profile_panel=False,  # the panel of both [O III] profiles along r (--profile-panel; always printed)
    velocity_panel=False, # the v_LOS panel with the Fig. 7 points (--velocity-panel)
    v_lim=(-750.0, 200.0),
    axis=True,            # v_LOS of the gas on the motion axis (thin) and through the PSF (thick)
    axis_radius=0.05,     # on axis = |y|, |z| < this, kpc
    axis_weight="volume", # PSF smoothing weighted by "volume" (all on-axis gas) or "line" ([O III])
    axis_color="tab:purple",
    strip="emission/data/vandokkum2026_fig7_oiii_strip.csv",  # digitized; relative = repo root
    points="emission/data/vandokkum2026_fig7_velocity.csv",
    fonts=None,           # this figure only, e.g. dict(weight="normal", label=8, ticks=7, legend=7);
                          # None = config.FONTS (bold)
    panel_labels=["(a) RBH-1, JWST [O III]", "(b) <run> [O III]"],  # <run> = labels[run]
    figsize=(5.5, 8.8),   # with all four panels; shorter with fewer
)


# Line-of-sight velocity along the wake vs the paper's r (python main.py velocity),
# for comparison with Fig. 10 (and, with xlim ~ (59, 65), Fig. 7) of the JWST paper.
# Lines come from EMISSION's table and sums.  Sums cached per frame in <out>/velocity/cache/.
VELOCITY = dict(
    runs=["ucgm_v200_uvb", "tcgm_v200_uvb", "tcgm_v200_turb_uvb"],  # runs on one plot (colour = run); the first one's
    # runs=["ucgm_v200","ucgm_v200_uvb"],  # runs on one plot (colour = run); the first one's
                          # diagram is drawn in grey; None = [RUN]
    frames=[60],          # frame numbers of every run; None = the first run's frames in SIMULATIONS
    labels={"ucgm_v200_uvb": "uCGM-v200", "tcgm_v200_uvb": "tCGM-v200", "tcgm_v200_turb_uvb": "tCGM-v200-turb"},  # run -> legend label; default the run name
    colors={},            # run -> colour; default tab:blue, tab:red, tab:green, ...
    name="velocity_i29",  # files <out>/velocity/<name>.<NNNNN>.<format>
    weights=["OIII_5007"],  # mean v_LOS curves: table lines, sums, "cold" (mass of T < T_cold)
    pv_weight=None,       # e.g. "OIII_5007": grey position-velocity diagram behind the curves; None = none
    pv_norm="column",     # "column" (each r column scaled to its peak, like a spectrum's
                          # velocity profile), "log" (pv_decades below the peak) or "linear"
    pv_decades=3.0,
    inclination=29.0,     # degrees, JWST paper Sec. 4.4; BH moving toward the observer
    v_bh=None,            # BH speed, code units; None = athinput's <problem> v_bh
    r_bh=63.0,            # BH on the paper's r, kpc (Sec. 3: r ~ 63, as FIG7; Eq. 19 uses r• = 62)
    dr=0.25,              # fine r bins of the cached sums, kpc (projected)
    dv=10.0,              # velocity bins of the diagram, km/s
    v_range=(-800.0, 300.0),  # velocity bins span, km/s
    b_range=None,         # slit: b range used, kpc; None = whole box (Keck slit is wider)
    T_cold=2e4,           # K, for the "cold" weight
    bin=1.0,              # r bins of the mean curves, kpc
    band=True,            # shade mean ± the weighted spread (std) of v_LOS in each bin
    band_alpha=0.2,       # opacity of the band
    fit=False,            # fit Eq. 19 to the simulated curve of fit_weight (drawn and printed)
    fit_weight="OIII_5007",
    fit_range=(0.0, None),  # distance behind the BH fitted, kpc; None = open
    observed=None,        # Eq. 19 best fit of the paper, e.g. dict(v0=-301.0, d_delay=16.0,
                          # l_mix=26.0); None = not drawn
    keck="emission/data/vandokkum2026_fig10_keck.csv",  # Fig. 10 Keck points: r [kpc], v [km/s][, v error]
                          # (relative = from the repo root); None = none
    xlim=(0.0, 66.0),     # r shown, kpc; None = the box
    ylim=(-450.0, 50.0),  # km/s; None = v_range
    cut_upstream=True,    # no curves upstream of the BH (r > r_bh)
    mask_weight="cold",   # no curves in bins without this weight (cold gas); None = no cut
    mask_min=0.0,         # ... or with at most this fraction of the run's total of it
    axis=False,            # v_LOS of all gas (any T) on the motion axis per x, at r = r_bh + x cos i (--axis)
    axis_radius=0.05,     # on axis = |y|, |z| < this, kpc
    axis_weight="mass", # mean over the on-axis cells of each x: "volume" or "mass"
    axis_linewidth=0.8,   # thinner than the mean curves
    note=dict(            # text inside the panel; None or text=None = none
        text=None,        # e.g. "t = 60 Myr, i = <i>°" (now in the caption); <time> = "t = ... Myr", <i> = inclination, <run> = first run
        x=0.40, y=0.97,   # position in axes coordinates (0-1)
        ha="left",        # horizontal alignment: left, center, right
        va="top",
        color="0.3",      # grey level "0" (black) to "1" (white), or a name; None = black
        ma="center",      # alignment of the lines among themselves: left, center, right
    ),
    legend_loc="lower left",    # runs (colour); with one weight also fits and Keck points
    legend2_loc="lower right",  # more than one weight: weights (line style), fits, Keck points
    legend_fontsize=6,
    xlabel="r (kpc)",     # <r_bh> = r_bh; None = "r [kpc]   (black hole at <r_bh> kpc)"
    fonts=dict(label=6, ticks=6),  # this figure only (config.FONTS otherwise); one column
    linewidth=1.2,        # mean curves
    markersize=2.0,       # Keck points
    figsize=(3.4, 2.5),   # single column
)


def emission_table_path(table: str | None = None):
    """Absolute path of an emission table (default EMISSION["table"])."""
    return env_path("EMISSION_TABLE_DIR") / (table or EMISSION["table"])


def plot_var(name: str) -> dict:
    """
    Settings of PLOT_VARS[name]; a name not in PLOT_VARS is taken as a
    quantity and plotted in code units with a linear viridis map.
    """
    defaults = dict(label=name, quantity=name, units="code",
                    cmap="viridis", norm=None, vmin=None, vmax=None)
    return {**defaults, **PLOT_VARS.get(name, {})}


def timeseries_var(name: str) -> dict:
    """Settings of TIMESERIES_VARS[name], with defaults for anything missing."""
    defaults = dict(label=name, color=None, linestyle="-", marker="o", markersize=2.5)
    return {**defaults, **TIMESERIES_VARS.get(name, {})}
