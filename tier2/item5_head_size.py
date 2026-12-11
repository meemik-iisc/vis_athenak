"""
Item 5: head size vs wind mass-loss rate.

    python -m tier2.item5_head_size
    python -m tier2.item5_head_size --runs ucgm_v200_uvb --recompute

For each run at frame 60:

  (a) bow-shock standoff on the +x axis (mean of the 2 x 2 cell columns
      around y = z = 0): the largest x > 0 where T_mu = P/rho (mu = 0.6)
      exceeds 1.5x its inflow value (cell next to x = +4), and the largest
      x > 0 where Delta v_x = v_x + v_BH exceeds 0.25 v_BH; also the largest
      x where the wind fraction f > 0.5 (wind/CGM contact);
  (b) full width in y of the cold gas (T < 2e4 K, true T) at x = 0 and
      x = -0.5 kpc (the x cell nearest), projected along z: the y extent of
      the columns holding any cold cell, and of those with cold column
      N_cold = sum n dz > 1e18 cm^-2 (n = rho / (0.6 m_u)).

Next to them R0 = sqrt(Mdot v_w / (4 pi rho_CGM v_BH^2)) with Mdot = Mdot0
(the pgen injects a constant Mdot0), v_w = vw0, and rho_CGM the mean density
of the inflow at x in [3.5, 4] kpc at this frame (and the athinput's
n_cgm0 exp(-t/dt_ncgm) for comparison).  For a thin-shell bow shock (Wilkin
1996) the standoff is R0 and the full width at x = 0 is 2 sqrt(3) R0.

Output: tier2/output/item5_head_size.png (+ .json); cache
tier2/output/cache/item5_<run>.<NNNNN>.npz.
"""

from __future__ import annotations

import argparse
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .common import (COLORS, KPC_CGS, LABELS, MSUN_CGS, OUT, T_COLD, Units, coords_kpc,  # noqa: E402
                     get_frame, load_sim, read_cache, save_json, v_bh_code, write_cache)

if "." in __package__:
    from ..plotting.quantities import get
    from ..utils.units import ATOMIC_MASS_UNIT_CGS, YR_CGS
else:
    from plotting.quantities import get
    from utils.units import ATOMIC_MASS_UNIT_CGS, YR_CGS

RUNS = ["ucgm_v200_uvb", "tcgm_v200_turb_uvb", "tcgm_v200_heavy_turb_uvb"]
X_CUTS = (0.0, -0.5)
N_MIN = 1e18
MU = 0.6


def reduce(frame, params) -> dict:
    u = Units.from_params(params)
    kms = u.factor("velocity", "km/s")
    x1v, x2v, x3v, x1f, x2f, x3f = coords_kpc(frame, params)
    frame.load(["dens", "velx", "eint", "s_00"])
    jc = np.argsort(np.abs(x2v))[:2]
    kc = np.argsort(np.abs(x3v))[:2]
    axis = (slice(min(kc), max(kc) + 1), slice(min(jc), max(jc) + 1))
    rho = np.asarray(get(frame, "dens", params), dtype=float)
    out = dict(x=x1v, y=x2v, time=np.array(frame.time))
    out["rho_inflow_cgs"] = np.array(rho[:, :, x1v >= 3.5].mean() * u.density_cgs)
    out["axis_T_mu"] = (np.asarray(get(frame, "pres", params), dtype=float)[axis] / rho[axis]).mean(axis=(0, 1)) \
        * u.temperature_cgs
    out["axis_dvx"] = (np.asarray(get(frame, "velx", params), dtype=float)[axis].mean(axis=(0, 1))
                       + v_bh_code(params)) * kms
    out["axis_f"] = np.asarray(get(frame, "s_00", params), dtype=float)[axis].mean(axis=(0, 1))
    T = np.asarray(get(frame, "temp", params, units="K"), dtype=float)
    dz = np.diff(x3f) * KPC_CGS
    n = rho * u.density_cgs / (MU * ATOMIC_MASS_UNIT_CGS)
    for x0 in X_CUTS:
        i = int(np.argmin(np.abs(x1v - x0)))
        cold = T[:, :, i] < T_COLD                      # (k, j)
        out[f"Ncold_{x0:g}"] = (np.where(cold, n[:, :, i], 0.0) * dz[:, None]).sum(axis=0)
        out[f"xcell_{x0:g}"] = np.array(x1v[i])
    return out


def get_reduction(run: str, number: int, recompute: bool) -> tuple[dict, dict]:
    sim, _ = load_sim(run)
    name = f"item5_{run}.{number:05d}"
    data = {} if recompute else read_cache(name)
    if not data:
        frame = get_frame(sim, number)
        try:
            data = reduce(frame, sim.params)
        finally:
            frame.unload()
        write_cache(name, data)
        print(f"  {run} frame {number}: reduced", flush=True)
    return data, sim.params


def width(y: np.ndarray, on: np.ndarray) -> float:
    """y extent (cell edges) of the cells where on is True; 0 if none."""
    if not on.any():
        return 0.0
    dy = np.median(np.diff(y))
    return float(y[on].max() - y[on].min() + dy)


def outermost(x: np.ndarray, on: np.ndarray) -> float:
    sel = on & (x > 0)
    return float(x[sel].max()) if sel.any() else float("nan")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", default=RUNS)
    p.add_argument("--frame", type=int, default=60)
    p.add_argument("--recompute", action="store_true")
    args = p.parse_args(argv)

    numbers = {}
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(6.5, 8.0), layout="constrained")
    for run in args.runs:
        d, params = get_reduction(run, args.frame, args.recompute)
        u = Units.from_params(params)
        pr = params["problem"]
        x, y = d["x"], d["y"]
        dx = float(np.median(np.diff(x)))
        mdot = float(pr["Mdot0"]) * MSUN_CGS / YR_CGS
        v_w = float(pr["vw0"]) * u.velocity_cgs
        v_bh = v_bh_code(params) * u.velocity_cgs
        rho = float(d["rho_inflow_cgs"])
        R0 = math.sqrt(mdot * v_w / (4 * math.pi * rho * v_bh**2)) / KPC_CGS
        t = float(d["time"])
        if "dt_ncgm" in pr:
            n_model = float(pr["n_cgm0"]) * math.exp(-t / float(pr["dt_ncgm"]))
        else:
            n_model = float(pr["n_cgm0"])
        T_in = d["axis_T_mu"][np.argmax(x)]
        sx_T = outermost(x, d["axis_T_mu"] > 1.5 * T_in)
        sx_v = outermost(x, d["axis_dvx"] > 0.25 * v_bh / 1e5)
        sx_f = outermost(x, d["axis_f"] > 0.5)
        widths = {}
        for x0 in X_CUTS:
            N = d[f"Ncold_{x0:g}"]
            widths[f"x={x0:g}"] = dict(x_cell=float(d[f"xcell_{x0:g}"]), any_cold_kpc=width(y, N > 0),
                                       N_gt_1e18_kpc=width(y, N > N_MIN), N_max=float(N.max()))
        numbers[run] = dict(
            time_code=t, cell_kpc=dx, Mdot_Msun_yr=float(pr["Mdot0"]), v_w_kms=v_w / 1e5,
            rho_inflow_gcc=rho, n_inflow_mu06=rho / (MU * ATOMIC_MASS_UNIT_CGS),
            n_cgm_athinput_formula=n_model, R0_kpc=R0, wilkin_full_width_x0_kpc=2 * math.sqrt(3) * R0,
            standoff_T_kpc=sx_T, standoff_v_kpc=sx_v, wind_contact_f05_kpc=sx_f,
            standoff_over_R0=dict(T=sx_T / R0, v=sx_v / R0), cold_width=widths,
        )
        c, lab = COLORS.get(run), LABELS.get(run, run)
        print(f"  {lab}: n_inflow {numbers[run]['n_inflow_mu06']:.3g} cm^-3 (formula {n_model:.3g}), "
              f"R0 = {R0 * 1e3:.0f} pc; standoff T {sx_T * 1e3:.0f} pc, v {sx_v * 1e3:.0f} pc, wind f>0.5 to "
              f"{sx_f * 1e3:.0f} pc; cold widths " + ", ".join(
                  f"{k}: any {w['any_cold_kpc']:.2f}, N>1e18 {w['N_gt_1e18_kpc']:.2f} kpc" for k, w in widths.items()))
        a1.plot(x, d["axis_T_mu"], color=c, label=f"{lab} (R$_0$ = {R0 * 1e3:.0f} pc)")
        a1.axvline(sx_T, color=c, ls=":", lw=0.8)
        a1.axvline(R0, color=c, ls="--", lw=0.8)
        a2.plot(x, d["axis_dvx"], color=c)
        a2.axvline(sx_v, color=c, ls=":", lw=0.8)
        for x0, ls in zip(X_CUTS, ("-", "--")):
            a3.plot(y, np.maximum(d[f"Ncold_{x0:g}"], 1e14), color=c, ls=ls,
                    label=f"{lab}, x = {x0:g}" if run == args.runs[0] or x0 == 0 else None)
    a1.set_yscale("log")
    a1.set_xlim(-0.5, 1.5)
    a1.set_ylabel(r"$T_\mu$ on axis [K]")
    a1.legend(fontsize="x-small")
    a1.set_title(f"t = {args.frame} (code); dotted: measured standoff, dashed: R$_0$", fontsize="small")
    a2.set_xlim(-0.5, 1.5)
    a2.set_ylabel(r"$\Delta v_x$ on axis [km s$^{-1}$]")
    a2.set_xlabel("x [kpc]")
    a3.set_yscale("log")
    a3.set_ylim(1e15, None)
    a3.axhline(N_MIN, color="0.5", lw=0.8, ls=":")
    a3.set_xlabel("y [kpc]")
    a3.set_ylabel(r"N$_{\rm cold}$ (along z) [cm$^{-2}$]")
    a3.legend(fontsize="x-small", ncol=2)
    for a in (a1, a2, a3):
        a.grid(alpha=0.3)
    path = OUT / "item5_head_size.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"saved {path}\nsaved {save_json('item5_head_size', numbers)}")


if __name__ == "__main__":
    main()
