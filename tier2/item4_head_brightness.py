"""
Item 4: absolute [O III] surface brightness of the head.

    python -m tier2.item4_head_brightness
    python -m tier2.item4_head_brightness --obs-peak-sb 3e-17 --obs-flux 2e-17   # with observed values

Uses the existing Fig. 7 map (emission/fig7.py's cached [O III] 5007 map,
erg/s per 0.05" pixel, config.FIG7 settings) and the digitized observed map
(emission/data/vandokkum2026_fig7_oiii_strip.csv).

Checks how the surface brightness is made (emission.projection.observed):
SB = L_pixel / (4 pi D_L^2) / (pixel in arcsec)^2.  With the pixel solid
angle Omega = A / D_A^2 and D_L = (1+z)^2 D_A this is SB = (L/A) / (4 pi
(1+z)^4): the (1+z)^4 dimming is included.  fig7 sizes the pixels with the
paper's 7.95 kpc/arcsec and (since 2026-12-11) takes D_L = (1+z)^2 D_A of
that same scale; the peak is checked against (L/A) / (4 pi (1+z)^4)
(peak_sb_tolman; ratio 1).  Before, D_L was Planck18's (8.16 kpc/arcsec),
which made the map 5.3% too faint.

Reported for the simulation: the peak SB (after the 0.15" PSF and without
it), and the total [O III] 5007 flux (erg/s/cm^2) and luminosity inside the
half-peak contour (the connected region of pixels >= half the peak around
it) in the window r = 50-65 kpc, |b| <= 2.2 kpc.  The digitized observed map
holds colour-map positions (a brightness rank), not flux, so only its
half-peak region's size can be compared; give --obs-peak-sb / --obs-flux
(from the paper) to get the ratios.

Output: tier2/output/item4_head_brightness.png (+ .json).
"""

from __future__ import annotations

import argparse
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import label  # noqa: E402

from .common import KPC_CGS, LABELS, OUT, config, get_frame, load_sim, save_json  # noqa: E402
from .item3_head_velocity import configure_emission, fig7_opts, psf, sb  # noqa: E402

if "." in __package__:
    from ..emission.fig7 import read_strip
    from ..emission.projection import frame_maps
else:
    from emission.fig7 import read_strip
    from emission.projection import frame_maps

REPO = OUT.parents[1]


def half_region(img: np.ndarray, window: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    """Connected pixels >= half the window's peak that contain the peak."""
    w = np.where(window, img, -np.inf)
    ip, jp = np.unravel_index(int(np.argmax(w)), img.shape)
    lab, _ = label(window & (img >= 0.5 * img[ip, jp]))
    return lab == lab[ip, jp], (ip, jp)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default=config.FIG7.get("run") or "tcgm_v200_turb_uvb")
    p.add_argument("--frame", type=int, default=60)
    p.add_argument("--obs-peak-sb", type=float, help="observed peak [O III] SB, erg/s/cm^2/arcsec^2")
    p.add_argument("--obs-flux", type=float, help="observed [O III] flux in the half-peak contour, erg/s/cm^2")
    args = p.parse_args(argv)

    configure_emission()
    sim, settings = load_sim(args.run)
    frame = get_frame(sim, args.frame)
    opts = fig7_opts(settings["out"])
    try:
        maps = frame_maps(frame, sim.params, opts)
    finally:
        frame.unload()
    z = opts["z"]
    L = maps[opts["line"]]
    rc = 0.5 * (maps["r_edges"][1:] + maps["r_edges"][:-1]) + opts["r_bh"]
    bc = 0.5 * (maps["b_edges"][1:] + maps["b_edges"][:-1])
    window = (((rc >= opts["r_range"][0]) & (rc <= opts["r_range"][1]))[:, None]
              & (np.abs(bc) <= opts["b_max"])[None, :])
    pix_as2 = opts["pixel"]**2

    numbers = dict(run=args.run, frame=args.frame, line=opts["line"], z=z,
                   psf_fwhm_arcsec=opts["psf_fwhm"], pixel_arcsec=opts["pixel"],
                   pixel_kpc=opts["pixel_kpc"])
    # what the SB includes
    scale = opts["pixel_kpc"] / opts["pixel"]  # kpc per arcsec of the pixels
    A_cm2 = (opts["pixel_kpc"] * KPC_CGS)**2
    numbers["sb_definition"] = dict(
        formula="SB = L_pix / (4 pi D_L^2) / pixel_arcsec^2  (emission.projection.observed)",
        D_L_Mpc=opts["D_L"] / KPC_CGS / 1e3,
        kpc_per_arcsec_of_D_L=opts["D_L"] / (1 + z)**2 / KPC_CGS * (math.pi / 180 / 3600),
        kpc_per_arcsec_used_for_pixels=scale,
        dimming_1_over_1pz4=(1 + z)**-4,
        includes_1pz4_dimming=True,
    )

    out = {}
    for tag, o in (("psf", opts), ("no_psf", dict(opts, psf_fwhm=0.0))):
        Ls = psf(L, o)
        S = sb(Ls, o)
        reg, (ip, jp) = half_region(S, window)
        flux = float(S[reg].sum() * pix_as2)            # erg/s/cm^2
        lum = float(Ls[reg].sum())                       # erg/s
        # check: SB from intrinsic L/A with (1+z)^4, for the peak pixel
        intrinsic = Ls[ip, jp] / A_cm2                   # erg/s/cm^2 (per proper area)
        sb_check = intrinsic / (4 * math.pi * (1 + z)**4) * (math.pi / 180 / 3600)**2  # per arcsec^2
        out[tag] = dict(S=S, reg=reg, ip=ip, jp=jp)
        numbers[tag] = dict(
            peak_sb=S[ip, jp], peak_r=rc[ip], peak_b=bc[jp],
            peak_sb_tolman=sb_check, peak_sb_tolman_over_map=sb_check / S[ip, jp],
            half_peak_pixels=int(reg.sum()), half_peak_area_arcsec2=reg.sum() * pix_as2,
            half_peak_area_kpc2=reg.sum() * opts["pixel_kpc"]**2,
            half_peak_r_range=(rc[reg.any(axis=1)].min(), rc[reg.any(axis=1)].max()),
            half_peak_flux=flux, half_peak_luminosity=lum,
            window_flux=float(S[window].sum() * pix_as2),
        )

    # observed (digitized colour values)
    ro, bo, vo = read_strip(REPO / config.FIG7["strip"])
    win_o = ((ro >= opts["r_range"][0]) & (ro <= opts["r_range"][1]))[:, None] & (np.abs(bo) <= opts["b_max"])[None, :]
    vo0 = np.nan_to_num(vo, nan=0.0)
    reg_o, (io, jo) = half_region(vo0, win_o)
    numbers["observed_digitized"] = dict(
        note="colour-map position (brightness rank, saturated core), not flux: no absolute SB or flux",
        peak_value=vo0[io, jo], peak_r=ro[io], peak_b=bo[jo],
        half_peak_pixels=int(reg_o.sum()), half_peak_area_arcsec2=reg_o.sum() * pix_as2,
        half_peak_area_kpc2=reg_o.sum() * opts["pixel_kpc"]**2,
        half_peak_r_range=(ro[reg_o.any(axis=1)].min(), ro[reg_o.any(axis=1)].max()),
    )
    if args.obs_peak_sb:
        numbers["ratio_peak_sb_sim_over_obs"] = numbers["psf"]["peak_sb"] / args.obs_peak_sb
    if args.obs_flux:
        numbers["ratio_flux_sim_over_obs"] = numbers["psf"]["half_peak_flux"] / args.obs_flux

    for tag in ("psf", "no_psf"):
        n = numbers[tag]
        print(f"  sim ({tag}): peak SB {n['peak_sb']:.3g} erg/s/cm^2/arcsec^2 at r = {n['peak_r']:.2f}; "
              f"half-peak region {n['half_peak_pixels']} px ({n['half_peak_area_kpc2']:.2f} kpc^2), "
              f"flux {n['half_peak_flux']:.3g} erg/s/cm^2, L {n['half_peak_luminosity']:.3g} erg/s")
    n = numbers["observed_digitized"]
    print(f"  observed (colour rank): half-peak region {n['half_peak_pixels']} px ({n['half_peak_area_kpc2']:.2f} kpc^2), "
          f"r = {n['half_peak_r_range'][0]:.2f}-{n['half_peak_r_range'][1]:.2f}")
    print(f"  SB definition: {numbers['sb_definition']}")

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6, 4.2), sharex=True, layout="constrained")
    S, reg = out["psf"]["S"], out["psf"]["reg"]
    re_, be_ = maps["r_edges"] + opts["r_bh"], maps["b_edges"]
    from matplotlib.colors import LogNorm
    im = a1.imshow(np.where(S > 0, S, np.nan).T, origin="lower", extent=(re_[0], re_[-1], be_[0], be_[-1]),
                   norm=LogNorm(S[window].max() * 10**-1.5, S[window].max()), cmap="inferno", aspect="auto")
    fig.colorbar(im, ax=a1, label="erg s$^{-1}$ cm$^{-2}$ arcsec$^{-2}$", pad=0.01)
    a1.contour(rc, bc, reg.T.astype(float), levels=[0.5], colors="c", linewidths=0.9)
    a1.set_title(f"(sim) {LABELS.get(args.run, args.run)} [O III] 5007, PSF {opts['psf_fwhm']:g}\": half-peak region",
                 fontsize="small")
    ro_e = np.concatenate([ro - 0.5 * np.median(np.diff(ro)), [ro[-1] + 0.5 * np.median(np.diff(ro))]])
    bo_e = np.concatenate([bo - 0.5 * np.median(np.diff(bo)), [bo[-1] + 0.5 * np.median(np.diff(bo))]])
    im2 = a2.imshow(vo.T, origin="lower", extent=(ro_e[0], ro_e[-1], bo_e[0], bo_e[-1]), cmap="viridis",
                    vmin=0, vmax=1, aspect="auto")
    fig.colorbar(im2, ax=a2, label="colour value (rank)", pad=0.01)
    a2.contour(ro, bo, reg_o.T.astype(float), levels=[0.5], colors="r", linewidths=0.9)
    a2.set_title("(obs) JWST [O III], digitized Fig. 7 colour values: half-peak region", fontsize="small")
    for a in (a1, a2):
        a.set_xlim(58, 65)
        a.set_ylim(-2.2, 2.2)
        a.set_ylabel("b [kpc]")
    a2.set_xlabel("r [kpc]")
    path = OUT / "item4_head_brightness.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"saved {path}\nsaved {save_json('item4_head_brightness', numbers)}")


if __name__ == "__main__":
    main()
