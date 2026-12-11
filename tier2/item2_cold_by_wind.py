"""
Item 2: cold gas mass by wind fraction.

    python -m tier2.item2_cold_by_wind
    python -m tier2.item2_cold_by_wind --runs tcgm_v200_uvb --recompute

Does the cooling threshold (no cooling for wind fraction f = s_00 < 1e-3)
set the far-tail cold mass?  For each run at frame 60, the cold gas
(T < 2e4 K, the true T of the run's uvb_table cooling, as in the paper's
cold masses):

  - mass histogram in log10 f, -6..0 in 0.1 dex bins (f <= 1e-6 counted
    apart as "below"; f > 1 counted in the last bin);
  - mass-weighted mean log10 f vs x in 1 kpc bins (f floored at 1e-8);
  - mass fractions with f < 1e-3, 1e-3 <= f < 1e-2, f >= 1e-2, for the
    whole box and for x < -40 kpc, and the total cold mass next to the
    paper's.

Output: tier2/output/item2_cold_by_wind.png (+ .json); cache
tier2/output/cache/item2_<run>.<NNNNN>.npz.
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .common import (COLORS, F_MASK, LABELS, MSUN_CGS, OUT, PAPER_COLD_MASS, T_COLD,  # noqa: E402
                     Units, coords_kpc, get_frame, load_sim, read_cache, save_json, write_cache)

if "." in __package__:
    from ..plotting.quantities import get
else:
    from plotting.quantities import get

RUNS = ["tcgm_v200_uvb", "tcgm_v200_turb_uvb", "tcgm_v3000_turb_uvb"]
LOGF_EDGES = np.round(np.arange(-6.0, 0.0 + 1e-9, 0.1), 10)
X_EDGES = np.arange(-60.0, 4.0 + 1e-9, 1.0)
F_FLOOR = 1e-8
CLASSES = [("f < 1e-3", -np.inf, 1e-3), ("1e-3 <= f < 1e-2", 1e-3, 1e-2), ("f >= 1e-2", 1e-2, np.inf)]


def reduce(frame, params) -> dict:
    u = Units.from_params(params)
    x1v, *_ = coords_kpc(frame, params)
    frame.load(["dens", "eint", "s_00"])
    T = np.asarray(get(frame, "temp", params, units="K"), dtype=float)
    cold = T < T_COLD
    del T
    k, j, i = np.nonzero(cold)
    del cold
    v1, v2, v3 = frame.cell_volume_factors
    dV = v3[k] * v2[j] * v1[i] * u.length_cgs**3
    m = np.asarray(get(frame, "dens", params), dtype=float)[k, j, i] * u.density_cgs * dV / MSUN_CGS
    f = np.asarray(get(frame, "s_00", params), dtype=float)[k, j, i]
    x = x1v[i]
    logf = np.log10(np.maximum(f, F_FLOOR))
    hist, _ = np.histogram(np.clip(logf, LOGF_EDGES[0] - 1, -1e-12), bins=LOGF_EDGES, weights=m)
    ix = np.clip(np.searchsorted(X_EDGES, x, side="right") - 1, 0, X_EDGES.size - 2)
    nx = X_EDGES.size - 1
    out = dict(time=np.array(frame.time), total=np.array(m.sum()), hist=hist,
               below=np.array(m[f <= 1e-6].sum()),
               x_mass=np.bincount(ix, weights=m, minlength=nx),
               x_mass_logf=np.bincount(ix, weights=m * logf, minlength=nx))
    for tag, sel in (("all", np.ones_like(x, bool)), ("xlt-40", x < -40.0)):
        out[f"class_{tag}"] = np.array([m[sel & (f >= lo) & (f < hi)].sum() for _, lo, hi in CLASSES])
    for c, (_, lo, hi) in enumerate(CLASSES):
        out[f"x_class{c}"] = np.bincount(ix, weights=m * ((f >= lo) & (f < hi)), minlength=nx)
    return out


def get_reduction(run: str, number: int, recompute: bool) -> dict:
    name = f"item2_{run}.{number:05d}"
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


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", default=RUNS)
    p.add_argument("--frame", type=int, default=60)
    p.add_argument("--recompute", action="store_true")
    args = p.parse_args(argv)

    numbers = {}
    fig, (ax_h, ax_x) = plt.subplots(2, 1, figsize=(7.5, 7.0), layout="constrained")
    xc = 0.5 * (X_EDGES[1:] + X_EDGES[:-1])
    for run in args.runs:
        d = get_reduction(run, args.frame, args.recompute)
        c, lab = COLORS.get(run), LABELS.get(run, run)
        total = float(d["total"])
        ax_h.stairs(d["hist"] / total, LOGF_EDGES, color=c, lw=1.4, label=lab)
        with np.errstate(divide="ignore", invalid="ignore"):
            mean = np.where(d["x_mass"] > 0, d["x_mass_logf"] / d["x_mass"], np.nan)
        ax_x.plot(xc, mean, color=c, marker="o", ms=2.5, lw=1.2, label=lab)
        fr = {tag: dict(zip([n for n, *_ in CLASSES], d[f"class_{tag}"] / max(d[f"class_{tag}"].sum(), 1e-300)))
              for tag in ("all", "xlt-40")}
        numbers[run] = dict(
            time_code=float(d["time"]), cold_mass_Msun=total, paper_cold_mass_Msun=PAPER_COLD_MASS.get(run),
            cold_mass_xlt40_Msun=float(d["class_xlt-40"].sum()),
            fractions=fr, below_1em6_fraction=float(d["below"]) / total,
            fraction_1em3_to_2em3=float(d["hist"][(LOGF_EDGES[:-1] > -3.0 - 1e-9) & (LOGF_EDGES[:-1] < -2.7 - 1e-9)].sum()) / total,
            mean_logf_by_x=dict(x_centre=xc, mean_logf=mean, mass_Msun=d["x_mass"]),
            mass_by_class_and_x={n: d[f"x_class{k}"] for k, (n, *_) in enumerate(CLASSES)},
        )
        print(f"  {lab}: cold {total:.3g} Msun (paper {PAPER_COLD_MASS.get(run, float('nan')):.2g}); "
              + "; ".join(f"{tag}: " + ", ".join(f"{k} {v:.3f}" for k, v in fr[tag].items()) for tag in fr))
    for ax in (ax_h, ax_x):
        ax.grid(alpha=0.3)
    ax_h.axvline(np.log10(F_MASK), color="k", ls="--", lw=0.9)
    ax_h.text(np.log10(F_MASK) - 0.05, 0.5, "cooling threshold\nf = 10$^{-3}$", transform=ax_h.get_xaxis_transform(),
              va="center", ha="right", fontsize="small")
    ax_h.set_xlabel(r"log$_{10}$ f  (wind mass fraction, s$_{00}$)")
    ax_h.set_ylabel("cold mass fraction per 0.1 dex")
    ax_h.set_yscale("log")
    ax_h.legend(fontsize="small", loc="upper left")
    ax_h.set_title(f"Cold gas (T < {T_COLD:.0e} K), t = {args.frame} (code)", fontsize="medium")
    ax_x.axhline(np.log10(F_MASK), color="k", ls="--", lw=0.9)
    ax_x.set_xlabel("x [kpc]")
    ax_x.set_ylabel(r"mass-weighted $\langle$log$_{10}$ f$\rangle$ of cold gas")
    ax_x.set_xlim(-60, 4)
    path = OUT / "item2_cold_by_wind.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"saved {path}\nsaved {save_json('item2_cold_by_wind', numbers)}")


if __name__ == "__main__":
    main()
