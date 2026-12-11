"""
Shared helpers of the Tier 2 (referee) analyses of the RBH-1 runs.

Every script in this folder is run from the repo root, e.g.

    python -m tier2.item1_ambient_velocity

and writes its plot (PNG), its numbers (JSON) and a per-frame cache of the
reductions (npz, so plots can be redrawn without re-reading the frame) to
``tier2/output/``.  Runs are config.SIMULATIONS entries; frames are read
whole, one at a time (one process: a frame with the uvb_table temperature
lookup takes ~16 GB).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

if "." in __package__:  # imported as vis_athenak.tier2
    from .. import config
    from ..simulation_data import SimulationData
    from ..utils.units import MSUN_CGS, PC_CGS, Units
else:  # run from the repo root
    import config
    from simulation_data import SimulationData
    from utils.units import MSUN_CGS, PC_CGS, Units

KPC_CGS = 1e3 * PC_CGS
HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
CACHE = OUT / "cache"

T_COLD = 2.0e4     # K
F_MASK = 1.0e-3    # wind fraction below which the runs do not cool (cool_mask_threshold)

# Paper names of the runs
LABELS = {
    "ucgm_v200_uvb": "uCGM-v200",
    "tcgm_v200_uvb": "tCGM-v200",
    "tcgm_v200_turb_uvb": "tCGM-v200-turb",
    "tcgm_v200_heavy_turb_uvb": "tCGM-v200-heavy-turb",
    "tcgm_v3000_turb_uvb": "tCGM-v3000-turb",
}
COLORS = {
    "ucgm_v200_uvb": "tab:blue",
    "tcgm_v200_uvb": "tab:red",
    "tcgm_v200_turb_uvb": "tab:green",
    "tcgm_v200_heavy_turb_uvb": "tab:purple",
    "tcgm_v3000_turb_uvb": "tab:orange",
}
# Cold mass (T < 2e4 K) at t = 60 Myr quoted in the paper, Msun
PAPER_COLD_MASS = {
    "tcgm_v200_turb_uvb": 9.7e7,
    "tcgm_v200_uvb": 8.6e7,
    "ucgm_v200_uvb": 7.2e4,
    "tcgm_v200_heavy_turb_uvb": 3.1e8,
    "tcgm_v3000_turb_uvb": 1.6e8,
}


def load_sim(run: str) -> tuple[SimulationData, dict]:
    """(SimulationData, resolved config entry) of a config.SIMULATIONS run."""
    settings = config.resolve(run)
    sim = SimulationData(settings["athinput"], settings["data"], outputs=settings["outputs"],
                         basename=settings.get("basename"))
    return sim, settings


def get_frame(sim: SimulationData, number: int):
    for frame in sim.frames:
        if frame.number == number:
            return frame
    raise ValueError(f"{sim.basename}: no frame {number}; frames {sim.frame_numbers}")


def coords_kpc(frame, params) -> tuple[np.ndarray, ...]:
    """Cell centres x1v, x2v, x3v and faces x1f, x2f, x3f in kpc."""
    length = Units.from_params(params).length_cgs / KPC_CGS
    return tuple(np.asarray(frame.grid[k], dtype=float) * length
                 for k in ("x1v", "x2v", "x3v", "x1f", "x2f", "x3f"))


def v_bh_code(params) -> float:
    return float(params["problem"]["v_bh"])


def cache_path(name: str) -> Path:
    return CACHE / f"{name}.npz"


def read_cache(name: str) -> dict:
    path = cache_path(name)
    if not path.is_file():
        return {}
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def write_cache(name: str, data: dict) -> None:
    path = cache_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **data)
    tmp.replace(path)


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def save_json(name: str, data: dict) -> Path:
    path = OUT / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(data), indent=2) + "\n")
    return path


__all__ = ["KPC_CGS", "MSUN_CGS", "OUT", "CACHE", "T_COLD", "F_MASK", "LABELS", "COLORS",
           "PAPER_COLD_MASS", "load_sim", "get_frame", "coords_kpc", "v_bh_code",
           "read_cache", "write_cache", "save_json", "config", "Units"]
