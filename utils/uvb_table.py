"""
AthenaK's 2D cooling table (``cool_model = uvb_table``), for the gas
temperature of runs made with it.

AthenaK evolves P/rho, i.e. T/mu = (P/rho) m_u / k_B, and takes the true
temperature and mean molecular weight from the table, tabulated against
x = log10 n_H (n_H = X_H rho / m_H, X_H from the table) and y = log10(T/mu)
(Grackle Cloudy tables, ionisation equilibrium in the UV background; mu goes
from ~0.6 for ionised gas to ~1.2 for neutral gas).  ``temperature`` gives
that T, bilinear in (x, y) and clamped at the table's edges like the code.

Table file (text, written by athenak_MR/cooling_tables/scripts/make_uvb_table.py):

    # comment lines
    nx ny x0 dx y0 dy X_H logzero
    nx * ny rows (y fastest): logL_prim logG_prim logL_metal logG_metal mu logT

Located from the athinput's ``<hydro_srcterms> cool_table_file``; if that
path does not exist on this machine, by its file name under the ``.env``
folder ``COOL_TABLE_DIR``.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

if "." in __package__:  # imported as vis_athenak.utils
    from .env import env_path
else:  # run from the repo root
    from utils.env import env_path

M_H_CGS = 1.6735575e-24  # g, hydrogen atom
CHUNK = 1 << 22           # cells per table lookup in `temperature` (~32 MB per float64 temporary)


class CoolTable:
    def __init__(self, path):
        self.path = Path(path)
        with open(self.path) as f:
            rows = (line for line in f if line.strip() and not line.lstrip().startswith("#"))
            head = next(rows).split()
            nx, ny = int(head[0]), int(head[1])
            self.x0, self.dx, self.y0, self.dy, self.X_H = (float(v) for v in head[2:7])
            data = np.loadtxt(rows, dtype=float)
        if data.shape != (nx * ny, 6):
            raise ValueError(f"{self.path}: {data.shape} values, header gives {nx} x {ny} rows of 6")
        data = data.reshape(nx, ny, 6)
        self.mu, self.log_T = data[..., 4], data[..., 5]

    def __repr__(self) -> str:
        nx, ny = self.log_T.shape
        return (f"CoolTable({self.path.name}: log n_H {self.x0:g}..{self.x0 + (nx - 1) * self.dx:g}, "
                f"log T/mu {self.y0:g}..{self.y0 + (ny - 1) * self.dy:g}, X_H={self.X_H:g})")

    def temperature(self, nH, T_over_mu):
        """True T [K] at n_H [cm^-3] and T/mu [K] (arrays of the same shape).
        Looked up in chunks of CHUNK cells, so a whole 3D frame needs little
        memory beyond the result."""
        nH, Tm = np.broadcast_arrays(np.asarray(nH), np.asarray(T_over_mu))
        out = np.empty(nH.shape)
        flat_nH, flat_Tm, flat_out = nH.reshape(-1), Tm.reshape(-1), out.reshape(-1)
        for start in range(0, flat_out.size, CHUNK):
            part = slice(start, start + CHUNK)
            flat_out[part] = self._lookup(flat_nH[part], flat_Tm[part])
        return out

    def _lookup(self, nH, Tm):
        """`temperature` of 1D arrays."""
        nH, Tm = np.asarray(nH, dtype=float), np.asarray(Tm, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            ix = (np.log10(np.maximum(nH, 1e-300)) - self.x0) / self.dx
            iy = (np.log10(np.maximum(Tm, 1e-300)) - self.y0) / self.dy
        nx, ny = self.log_T.shape
        coords = np.stack([np.clip(ix, 0, nx - 1), np.clip(iy, 0, ny - 1)])
        return 10.0 ** map_coordinates(self.log_T, coords, order=1, mode="nearest")


def uses_table(params: dict) -> bool:
    """True if the run cools with ``cool_model = uvb_table``."""
    block = params.get("hydro_srcterms") or {}
    return str(block.get("cool_model", "")).strip() == "uvb_table"


def table_path(params: dict) -> Path:
    """The run's cooling table: the athinput's path, else its name under $COOL_TABLE_DIR."""
    given = Path(str(params["hydro_srcterms"]["cool_table_file"]).strip()).expanduser()
    if given.is_file():
        return given
    try:
        local = env_path("COOL_TABLE_DIR") / given.name
    except RuntimeError:
        raise FileNotFoundError(f"cooling table {given} not found; set COOL_TABLE_DIR in .env "
                                "to the folder holding it") from None
    if not local.is_file():
        raise FileNotFoundError(f"cooling table {given.name} is neither at {given} nor in {local.parent}")
    return local


@lru_cache(maxsize=4)
def _load(path: str) -> CoolTable:
    return CoolTable(path)


def load(params: dict) -> CoolTable:
    """The run's table, read once per process."""
    return _load(str(table_path(params)))
