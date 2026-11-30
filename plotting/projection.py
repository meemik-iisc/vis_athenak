"""
Projections of a frame along a slice normal, for the projected combined maps.

`ProjectedPlane` looks like a `plotting.slices.Plane` to the plotting code
(``x``, ``y``, ``in_plane``, ``coordinates``, ``time``, ``number``), but its
maps come from `ProjectedPlane.project`: the quantity is computed on the whole
3D frame (so e.g. T = P/rho cell by cell) and then averaged along the normal:

    "mean"  volume-weighted mean, sum(q dV) / sum(dV)       (e.g. mean density)
    "mass"  mass-weighted mean,   sum(rho q dV) / sum(rho dV)
    "column" column (sum),        sum(q dl)  (densities only: e.g. column density,
            shown in g/cm^2 or cm^-2)

In Cartesian coordinates dV along a line of sight is dl, so "mean" of the
density is the column density / path length.  Cell volumes are separable
(`Frame.cell_volume_factors`), so only the factor along the normal matters;
for an angular normal (e.g. phi in a cylindrical run) the average is over the
ring of cells, weighted by their volume.

    plane = ProjectedPlane(frame, axis="z", weights={"dens": "mean"})
    rho = plane.project("dens", params, units="m_p/cm^3")   # (ny, nx)
    T = plane.project("temp", params, units="K")             # mass-weighted

With ``cache_dir``, the maps (code units) are kept in
``<cache_dir>/proj_<axis>.<NNNNN>.npz``, one entry per quantity and
weighting, so re-plotting (new styles, limits, layouts) reads no 3D data for
maps already there.  ``recompute=True`` ignores and overwrites what is cached.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

if "." in __package__:  # imported as vis_athenak.plotting
    from ..utils.units import Units
    from .quantities import _stored_name, dimension, get
    from .slices import _GEOMETRY, Plane, _check_axis
else:  # run from the repo root
    from plotting.quantities import _stored_name, dimension, get
    from plotting.slices import _GEOMETRY, Plane, _check_axis
    from utils.units import Units

__all__ = ["WEIGHTS", "ProjectedPlane"]

WEIGHTS = ("mean", "mass", "column")


class ProjectedPlane:
    """
    ``frame`` projected along ``axis`` ("x", "y", "z").  ``weights`` maps a
    quantity name to its weighting (`WEIGHTS`); others use ``default``.
    Projected maps (code units) are kept until `unload`, and in
    ``cache_dir`` if given.
    """

    def __init__(self, frame, axis: str = "z", weights: dict | None = None,
                 default: str = "mass", cache_dir: str | Path | None = None,
                 recompute: bool = False):
        _check_axis(axis)
        self.frame, self.axis = frame, axis
        self._cut, self._h, self._v = _GEOMETRY[axis]
        self.weights = dict(weights or {})
        self.default = default
        for w in (*self.weights.values(), default):
            if w not in WEIGHTS:
                raise ValueError(f"weighting must be one of {WEIGHTS}, got {w!r}")
        self._maps: dict[tuple[str, str], np.ndarray] = {}
        self._mass: np.ndarray | None = None  # sum(rho dV) along the normal
        self._grid = Plane(frame, axis=axis)  # coordinates from the file headers
        self.cache = (Path(cache_dir) / f"proj_{axis}.{frame.number:05d}.npz"
                      if cache_dir is not None else None)
        self._cached: dict[str, np.ndarray] | None = None if self.cache else {}
        self.recompute = recompute

    # ── Geometry, as a Plane ─────────────────────────────────────────────

    @property
    def in_plane(self) -> tuple[str, str]:
        return self._h, self._v

    @property
    def x(self) -> np.ndarray:
        return self._grid.x

    @property
    def y(self) -> np.ndarray:
        return self._grid.y

    @property
    def coordinates(self) -> str:
        return self.frame.coordinates

    @property
    def time(self) -> float:
        return self.frame.time

    @property
    def number(self) -> int:
        return self.frame.number

    @property
    def fields(self):
        return self.frame.fields

    def __getitem__(self, name: str):
        if name in self.frame.fields:
            raise KeyError(f"{name!r}: use ProjectedPlane.project for field maps")
        return self._grid[name]  # coordinates and attributes

    def __contains__(self, name: str) -> bool:
        return name in self._grid

    # ── Projections ──────────────────────────────────────────────────────

    def weighting(self, name: str) -> str:
        return self.weights.get(name, self.default)

    def _normal_factor(self) -> np.ndarray:
        """1D cell-volume factor along the normal."""
        v1, v2, v3 = self.frame.cell_volume_factors
        return {0: v3, 1: v2, 2: v1}[self._cut]

    def _sum(self, *data: np.ndarray) -> np.ndarray:
        """sum(product of ``data`` x dV) along the normal (in-plane factors left out),
        without building the 3D products in memory."""
        normal = "kji"[self._cut]
        plane = "kji".replace(normal, "")
        spec = ",".join(["kji"] * len(data)) + f",{normal}->{plane}"
        return np.einsum(spec, *data, self._normal_factor().astype(data[0].dtype),
                         optimize=False)

    def project(self, name: str, params: dict, units: str = "code",
                weighting: str | None = None) -> np.ndarray:
        """
        Projected map of quantity ``name`` in ``units``, shape
        ``(len(y) - 1, len(x) - 1)`` like a slice.  ``weighting`` overrides
        `weighting(name)`; "column" (sum(q dl)) needs a density quantity and
        has dimension "column" (e.g. units "cm^-2").
        """
        weighting = weighting or self.weighting(name)
        if weighting not in WEIGHTS:
            raise ValueError(f"weighting must be one of {WEIGHTS}, got {weighting!r}")
        dim = dimension(name)
        if weighting == "column":
            if dim != "density":
                raise ValueError(f"a column projection needs a density quantity, "
                                 f"{name!r} is a {dim}")
            dim = "column"
        key = (name, weighting)
        if key not in self._maps:
            self._maps[key] = self._from_cache(key)
        if self._maps[key] is None:
            q = get(self.frame, name, params)
            if weighting == "column":
                self._maps[key] = self._sum(q)
            elif weighting == "mean":
                self._maps[key] = self._sum(q) / self._normal_factor().sum()
            else:
                rho = get(self.frame, "dens", params)
                if self._mass is None:
                    self._mass = self._sum(rho)
                self._maps[key] = self._sum(rho, q) / self._mass
            self._to_cache(key)
            self._free_fields()
        data = self._maps[key]
        if units != "code":
            data = data * Units.from_params(params).factor(dim, units)
        return data

    def _free_fields(self) -> None:
        """Drop the 3D fields read so far except the density (the mass weight),
        so a frame holds at most a few 3D arrays at a time."""
        keep = _stored_name(self.frame, "dens")
        for key, field in self.frame.fields.items():
            if key != keep and field.is_loaded:
                field.unload()

    # ── Cache ────────────────────────────────────────────────────────────

    @staticmethod
    def _cache_key(key: tuple[str, str]) -> str:
        return f"{key[0]}__{key[1]}"

    def _read_cache(self) -> dict[str, np.ndarray]:
        if self._cached is None:
            self._cached = {}
            if self.cache.exists():
                try:
                    with np.load(self.cache) as f:
                        self._cached = {k: f[k] for k in f.files}
                except (OSError, ValueError) as err:  # damaged file: compute again
                    print(f"  ignoring unreadable cache {self.cache}: {err}")
        return self._cached

    def _from_cache(self, key) -> np.ndarray | None:
        if self.cache is None or self.recompute:
            return None
        return self._read_cache().get(self._cache_key(key))

    def _to_cache(self, key) -> None:
        if self.cache is None:
            return
        cached = self._read_cache()
        cached[self._cache_key(key)] = self._maps[key]
        self.cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache.with_name(f"{self.cache.stem}.{os.getpid()}.tmp.npz")
        np.savez(tmp, **cached)
        os.replace(tmp, self.cache)  # readers never see a half-written file

    def unload(self) -> None:
        """Drop the projected maps and the frame's 3D fields."""
        self._maps.clear()
        self._mass = None
        self.frame.unload()

    def __repr__(self) -> str:
        return (f"<ProjectedPlane along {self.axis} of frame {self.frame.number}  "
                f"{len(self._maps)} maps>")

