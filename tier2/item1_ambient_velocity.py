"""
Item 1: velocity of the ambient gas far from the axis.

    python -m tier2.item1_ambient_velocity                       # t = 20, 40, 60
    python -m tier2.item1_ambient_velocity --frames 60 --recompute

Does the unbalanced pressure gradient of the declining-density (tCGM) inflow
accelerate the ambient gas?  For each run and frame, Delta v_x = v_x + v_BH
(km/s; 0 for gas moving with the imposed inflow, > 0 = decelerated, i.e.
moving with the black hole) as a function of x:

  - mean over the four corner strips |y| >= 1.6 kpc and |z| >= 1.6 kpc
    (uniform cells, so volume-weighted = plain mean);
  - along the single line y = z = 1.8 kpc (the cell column nearest to it).

Shocked / wind-polluted gas in the corners is not ambient: per x, the
fraction of corner cells with T_mu > 1.2 T_cgm (T_mu = P/rho at mu = 0.6,
T_cgm of the athinput) or wind fraction s_00 >= 1e-3.  x where that fraction
exceeds 5% are shaded and left out of the "ambient" maxima.  Also saved: the
mean n = rho/(mu m_u) and T_mu in the corners vs x.

Output: tier2/output/item1_ambient_velocity.png (+ .json numbers);
per-frame reductions cached in tier2/output/cache/item1_<run>.<NNNNN>.npz.
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .common import (COLORS, LABELS, OUT, Units, coords_kpc, get_frame, load_sim,  # noqa: E402
                     read_cache, save_json, v_bh_code, write_cache)

if "." in __package__:
    from ..plotting.quantities import get
else:
    from plotting.quantities import get

RUNS = ["tcgm_v200_uvb", "ucgm_v200_uvb"]
CORNER = 1.6        # kpc
LINE_YZ = 1.8       # kpc
SHOCK_T = 1.2       # x T_cgm
SHOCK_F = 1.0e-3    # wind fraction
SHOCK_FRAC = 0.05   # fraction of corner cells above which an x is "not ambient"


def reduce(frame, params) -> dict:
    u = Units.from_params(params)
    kms = u.factor("velocity", "km/s")
    x1v, x2v, x3v, *_ = coords_kpc(frame, params)
    frame.load(["dens", "velx", "eint", "s_00"])
    corner = (np.abs(x3v)[:, None] >= CORNER) & (np.abs(x2v)[None, :] >= CORNER)  # (k, j)
    k_line, j_line = int(np.argmin(np.abs(x3v - LINE_YZ))), int(np.argmin(np.abs(x2v - LINE_YZ)))

    dvx = (np.asarray(get(frame, "velx", params), dtype=float) + v_bh_code(params)) * kms
    out = dict(x=x1v, dvx_corner=dvx[corner].mean(axis=0), dvx_line=dvx[k_line, j_line, :].copy(),
               line_yz=np.array([x2v[j_line], x3v[k_line]]), time=np.array(frame.time))
    # the four lines (+-1.8, +-1.8), averaged
    kk = [int(np.argmin(np.abs(x3v - s * LINE_YZ))) for s in (1, -1)]
    jj = [int(np.argmin(np.abs(x2v - s * LINE_YZ))) for s in (1, -1)]
    out["dvx_4lines"] = np.mean([dvx[k, j, :] for k in kk for j in jj], axis=0)
    del dvx

    rho = np.asarray(get(frame, "dens", params), dtype=float)
    out["n_corner"] = (rho[corner] * u.number_density_cgs).mean(axis=0)
    T_mu = np.asarray(get(frame, "pres", params), dtype=float) / rho * u.temperature_cgs
    del rho
    f = np.asarray(get(frame, "s_00", params), dtype=float)
    T_cgm = float(params["problem"]["T_cgm"])
    shocked = (T_mu[corner] > SHOCK_T * T_cgm) | (f[corner] >= SHOCK_F)
    out["T_corner"] = T_mu[corner].mean(axis=0)
    out["shocked_frac"] = shocked.mean(axis=0)
    return out


def get_reduction(run: str, number: int, recompute: bool) -> dict:
    name = f"item1_{run}.{number:05d}"
    data = {} if recompute else read_cache(name)
    if not data:
        sim, _ = load_sim(run)
        frame = get_frame(sim, number)
        try:
            data = reduce(frame, sim.params)
        finally:
            frame.unload()
        write_cache(name, data)
        print(f"  {run} frame {number}: reduced", flush=True)
    return data


def spans(x: np.ndarray, flag: np.ndarray) -> list[tuple[float, float]]:
    """Contiguous x ranges (cell edges) where flag is True."""
    dx = np.median(np.diff(x))
    out, start = [], None
    for xi, fl in zip(x, flag):
        if fl and start is None:
            start = xi - 0.5 * dx
        if not fl and start is not None:
            out.append((start, xi - 0.5 * dx))
            start = None
    if start is not None:
        out.append((start, x[-1] + 0.5 * dx))
    return out


def stats(x, dv, ok) -> dict:
    """max |dv| (and its x) over all x and over x flagged ambient (ok)."""
    i = int(np.argmax(np.abs(dv)))
    res = dict(max_abs=abs(dv[i]), value=dv[i], x=x[i])
    if ok.any():
        k = np.flatnonzero(ok)[int(np.argmax(np.abs(dv[ok])))]
        res.update(max_abs_ambient=abs(dv[k]), value_ambient=dv[k], x_ambient=x[k])
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", default=RUNS)
    p.add_argument("--frames", nargs="+", type=int, default=[20, 40, 60])
    p.add_argument("--recompute", action="store_true")
    args = p.parse_args(argv)

    data = {(r, n): get_reduction(r, n, args.recompute) for n in args.frames for r in args.runs}
    numbers = {}
    fig, axes = plt.subplots(len(args.frames), 1, figsize=(8, 2.6 * len(args.frames)), sharex=True,
                             squeeze=False, layout="constrained")
    for ax, n in zip(axes[:, 0], args.frames):
        numbers[n] = {}
        for run in args.runs:
            d = data[(run, n)]
            x = d["x"]
            ok = d["shocked_frac"] <= SHOCK_FRAC
            c = COLORS.get(run)
            ax.plot(x, d["dvx_corner"], color=c, lw=1.3, label=f"{LABELS[run]}: corners |y|,|z| ≥ {CORNER:g}")
            ax.plot(x, d["dvx_line"], color=c, lw=0.7, ls="--",
                    label=f"{LABELS[run]}: line y = z = {LINE_YZ:g}")
            for a, b in spans(x, ~ok):
                ax.axvspan(a, b, color=c, alpha=0.12, lw=0)
            numbers[n][run] = dict(
                time_code=float(d["time"]),
                corners=stats(x, d["dvx_corner"], ok), line=stats(x, d["dvx_line"], ok),
                line_yz_cell=d["line_yz"],
                four_lines=stats(x, d["dvx_4lines"], ok),
                not_ambient_x=spans(x, ~ok),
                n_corner_at=dict(zip(["x=+3.9", "x=-20", "x=-40", "x=-59.9"],
                                     [float(np.interp(v, x, d["n_corner"])) for v in (3.9, -20, -40, -59.9)])),
            )
        if len(args.runs) == 2:
            a, b = args.runs
            diff = data[(a, n)]["dvx_corner"] - data[(b, n)]["dvx_corner"]
            ok = (data[(a, n)]["shocked_frac"] <= SHOCK_FRAC) & (data[(b, n)]["shocked_frac"] <= SHOCK_FRAC)
            x = data[(a, n)]["x"]
            numbers[n][f"{a} - {b} (corners)"] = stats(x, diff, ok)
            ax.plot(x, diff, color="k", lw=1.0, label=f"{LABELS[a]} − {LABELS[b]} (corners)")
        ax.axhline(0, color="0.5", lw=0.6, ls=":")
        ax.set_ylabel(r"$\Delta v_x = v_x + v_{\rm BH}$ [km s$^{-1}$]")
        ax.text(0.01, 0.95, f"t = {n} (code; {n * 0.978:.1f} Myr)", transform=ax.transAxes,
                va="top", fontsize="small")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize="x-small", ncol=2, loc="lower left")
    axes[-1, 0].set_xlabel("x [kpc]  (black hole at 0, CGM enters at x = +4)")
    fig.suptitle("Ambient gas far from the axis; shaded: > 5% of corner cells shocked or wind-polluted",
                 fontsize="small")
    path = OUT / "item1_ambient_velocity.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"saved {path}\nsaved {save_json('item1_ambient_velocity', numbers)}")
    for n in args.frames:
        for k, v in numbers[n].items():
            c = v.get("corners", v)
            print(f"  t={n} {k}: corners max|dv| = {c['max_abs']:.1f} km/s at x = {c['x']:.2f}; "
                  f"ambient only: {c.get('max_abs_ambient', float('nan')):.1f} at x = {c.get('x_ambient', float('nan')):.2f}")


if __name__ == "__main__":
    main()
