"""In-memory PIV result container with explicit units, masks, and tuple adapters."""

from __future__ import annotations

import copy
import pathlib
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from openpiv import scaling, tools

CoordinateSystem = Literal["physical", "image"]
VectorQuantity = Literal["displacement", "velocity"]
FifthElement = Literal["flags", "s2n", "image_mask", None]

_VALID_COORDINATES = ("physical", "image")
_VALID_QUANTITIES = ("displacement", "velocity")
_VALID_FIFTH = ("flags", "s2n", "image_mask", None)


def _validate_nonzero_real(value: Any, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not np.isfinite(value)
        or value == 0
    ):
        raise ValueError(f"{name} must be finite and nonzero.")
    return float(value)


def _extract_array_mask(arr: Any) -> np.ndarray | None:
    if isinstance(arr, np.ma.MaskedArray) and arr.mask is not np.ma.nomask:
        return np.asarray(np.ma.getmaskarray(arr), dtype=bool)
    return None


@dataclass
class PIVResult:
    """Structured 2D PIV result with explicit units, coordinates, and masks.

    Separates three fields that legacy tuple APIs previously conflated:

    - ``flags``: 2D boolean array marking invalid, outlier, or replaced vectors
      (``True`` = flagged vector).
    - ``image_mask``: optional 2D boolean array marking excluded image regions
      sampled on the vector grid (``True`` = masked-out region from static or
      dynamic masking).
    - ``s2n``: optional 2D floating-point array of signal-to-noise ratio values
      for each interrogation window (may contain NaNs when S/N is disabled).

    Coordinate and unit conventions
    -------------------------------
    - ``coordinates == "physical"``: right-handed axes with ``x`` increasing
      rightward and ``y``/``v`` increasing upward (matching
      :func:`openpiv.tools.transform_coordinates`,
      :class:`openpiv.windef.PIVProcessor`, :func:`openpiv.piv.simple_piv`,
      :func:`openpiv.piv.process_pair`, and :func:`openpiv.tools.save`).
    - ``coordinates == "image"``: image-array axes with ``x`` increasing
      rightward (columns) and ``y``/``v`` increasing downward (rows), matching
      :func:`openpiv.pyprocess.extended_search_area_piv` and
      :func:`openpiv.pyprocess.get_coordinates`.
    - ``quantity == "displacement"``: ``u`` and ``v`` hold per-pair displacement
      in ``length_unit`` (for example ``pixels`` or ``m``).
    - ``quantity == "velocity"``: ``u`` and ``v`` hold velocity in
      ``f"{length_unit}/{time_unit}"`` (for example ``pixels/s`` or ``m/s``),
      already divided by ``dt``.
    - ``scaled``: ``False`` while coordinates and displacements/velocities are
      in pixel length units; ``True`` once ``scaling_factor`` (pixels per
      ``length_unit``) has been applied.
    """

    x: np.ndarray
    y: np.ndarray
    u: np.ndarray
    v: np.ndarray
    flags: np.ndarray | None = None
    image_mask: np.ndarray | None = None
    s2n: np.ndarray | None = None
    coordinates: CoordinateSystem = "physical"
    quantity: VectorQuantity = "displacement"
    dt: float = 1.0
    scaling_factor: float = 1.0
    length_unit: str = "pixels"
    time_unit: str = "s"
    scaled: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.coordinates not in _VALID_COORDINATES:
            raise ValueError(
                f"coordinates must be one of {_VALID_COORDINATES}, got {self.coordinates!r}."
            )
        if self.quantity not in _VALID_QUANTITIES:
            raise ValueError(
                f"quantity must be one of {_VALID_QUANTITIES}, got {self.quantity!r}."
            )
        self.dt = _validate_nonzero_real(self.dt, "dt")
        self.scaling_factor = _validate_nonzero_real(
            self.scaling_factor, "scaling_factor"
        )
        if not isinstance(self.scaled, bool):
            raise ValueError("scaled must be a bool.")
        if not isinstance(self.length_unit, str) or not self.length_unit:
            raise ValueError("length_unit must be a non-empty string.")
        if not isinstance(self.time_unit, str) or not self.time_unit:
            raise ValueError("time_unit must be a non-empty string.")

        u_mask = _extract_array_mask(self.u)
        v_mask = _extract_array_mask(self.v)

        self.x = np.asarray(np.ma.getdata(self.x))
        self.y = np.asarray(np.ma.getdata(self.y))
        self.u = np.asarray(np.ma.getdata(self.u))
        self.v = np.asarray(np.ma.getdata(self.v))

        if self.x.ndim != 2:
            raise ValueError(f"x must be a 2D array, got {self.x.ndim}D.")
        expected_shape = self.x.shape
        for name in ("y", "u", "v"):
            arr = getattr(self, name)
            if arr.ndim != 2 or arr.shape != expected_shape:
                raise ValueError(
                    f"{name} must be a 2D array with shape {expected_shape}, "
                    f"got {arr.shape}."
                )

        if self.flags is not None:
            self.flags = np.asarray(np.ma.getdata(self.flags), dtype=bool)
            if self.flags.shape != expected_shape:
                raise ValueError(
                    f"flags must have shape {expected_shape}, got {self.flags.shape}."
                )

        if self.image_mask is not None:
            self.image_mask = np.asarray(np.ma.getdata(self.image_mask), dtype=bool)
            if self.image_mask.shape != expected_shape:
                raise ValueError(
                    f"image_mask must have shape {expected_shape}, "
                    f"got {self.image_mask.shape}."
                )

        for arr_mask in (u_mask, v_mask):
            if arr_mask is not None:
                self.image_mask = (
                    arr_mask.copy()
                    if self.image_mask is None
                    else np.logical_or(self.image_mask, arr_mask)
                )

        if self.s2n is not None:
            self.s2n = np.asarray(np.ma.getdata(self.s2n), dtype=float)
            if self.s2n.shape != expected_shape:
                raise ValueError(
                    f"s2n must have shape {expected_shape}, got {self.s2n.shape}."
                )

        self.metadata = copy.deepcopy(dict(self.metadata))

    @property
    def shape(self) -> tuple[int, int]:
        """Grid shape ``(n_rows, n_cols)`` shared by all 2D field arrays."""
        return self.x.shape

    @property
    def vector_unit(self) -> str:
        """Unit string for ``u`` and ``v``."""
        if self.quantity == "displacement":
            return self.length_unit
        return f"{self.length_unit}/{self.time_unit}"

    @property
    def valid(self) -> np.ndarray:
        """Boolean mask of vectors that are neither flagged invalid nor masked out."""
        mask = np.ones(self.shape, dtype=bool)
        if self.flags is not None:
            mask &= ~self.flags
        if self.image_mask is not None:
            mask &= ~self.image_mask
        return mask

    @property
    def masked_u(self) -> np.ma.MaskedArray:
        """View of ``u`` masked by ``image_mask`` (all unmasked if ``image_mask`` is None)."""
        mask = (
            np.zeros(self.shape, dtype=bool)
            if self.image_mask is None
            else self.image_mask
        )
        return np.ma.array(self.u, mask=mask, copy=False)

    @property
    def masked_v(self) -> np.ma.MaskedArray:
        """View of ``v`` masked by ``image_mask`` (all unmasked if ``image_mask`` is None)."""
        mask = (
            np.zeros(self.shape, dtype=bool)
            if self.image_mask is None
            else self.image_mask
        )
        return np.ma.array(self.v, mask=mask, copy=False)

    def copy(self) -> PIVResult:
        """Return an independent copy with copied arrays and metadata."""
        return PIVResult(
            x=self.x.copy(),
            y=self.y.copy(),
            u=self.u.copy(),
            v=self.v.copy(),
            flags=None if self.flags is None else self.flags.copy(),
            image_mask=None if self.image_mask is None else self.image_mask.copy(),
            s2n=None if self.s2n is None else self.s2n.copy(),
            coordinates=self.coordinates,
            quantity=self.quantity,
            dt=self.dt,
            scaling_factor=self.scaling_factor,
            length_unit=self.length_unit,
            time_unit=self.time_unit,
            scaled=self.scaled,
            metadata=self.metadata,
        )

    def to_velocity(
        self,
        dt: float | None = None,
        *,
        time_unit: str | None = None,
    ) -> PIVResult:
        """Return a new result with ``u`` and ``v`` expressed as velocity (divided by ``dt``)."""
        if time_unit is not None and (not isinstance(time_unit, str) or not time_unit):
            raise ValueError("time_unit must be a non-empty string.")
        if self.quantity == "velocity":
            if dt is not None:
                requested_dt = _validate_nonzero_real(dt, "dt")
                if requested_dt != self.dt:
                    raise ValueError(
                        "Result is already in velocity units; call to_displacement() "
                        "before applying a different dt."
                    )
            if time_unit is not None and time_unit != self.time_unit:
                raise ValueError(
                    "Result is already in velocity units; call to_displacement() "
                    "before changing time_unit."
                )
            return self.copy()

        effective_dt = self.dt if dt is None else _validate_nonzero_real(dt, "dt")
        effective_time_unit = self.time_unit if time_unit is None else time_unit
        return PIVResult(
            x=self.x.copy(),
            y=self.y.copy(),
            u=np.asarray(self.u, dtype=float) / effective_dt,
            v=np.asarray(self.v, dtype=float) / effective_dt,
            flags=None if self.flags is None else self.flags.copy(),
            image_mask=None if self.image_mask is None else self.image_mask.copy(),
            s2n=None if self.s2n is None else self.s2n.copy(),
            coordinates=self.coordinates,
            quantity="velocity",
            dt=effective_dt,
            scaling_factor=self.scaling_factor,
            length_unit=self.length_unit,
            time_unit=effective_time_unit,
            scaled=self.scaled,
            metadata=self.metadata,
        )

    def to_displacement(self) -> PIVResult:
        """Return a new result with ``u`` and ``v`` expressed as per-pair displacement."""
        if self.quantity == "displacement":
            return self.copy()
        return PIVResult(
            x=self.x.copy(),
            y=self.y.copy(),
            u=np.asarray(self.u, dtype=float) * self.dt,
            v=np.asarray(self.v, dtype=float) * self.dt,
            flags=None if self.flags is None else self.flags.copy(),
            image_mask=None if self.image_mask is None else self.image_mask.copy(),
            s2n=None if self.s2n is None else self.s2n.copy(),
            coordinates=self.coordinates,
            quantity="displacement",
            dt=self.dt,
            scaling_factor=self.scaling_factor,
            length_unit=self.length_unit,
            time_unit=self.time_unit,
            scaled=self.scaled,
            metadata=self.metadata,
        )

    def to_scaled(
        self,
        scaling_factor: float | None = None,
        *,
        length_unit: str | None = None,
    ) -> PIVResult:
        """Return a new result with uniform spatial scaling applied to ``x, y, u, v``."""
        if length_unit is not None and (
            not isinstance(length_unit, str) or not length_unit
        ):
            raise ValueError("length_unit must be a non-empty string.")
        if self.scaled:
            if scaling_factor is not None:
                requested = _validate_nonzero_real(scaling_factor, "scaling_factor")
                if requested != self.scaling_factor:
                    raise ValueError(
                        "Result is already scaled; call to_pixels() before applying "
                        "a different scaling_factor."
                    )
            if length_unit is not None and length_unit != self.length_unit:
                raise ValueError(
                    "Result is already scaled; call to_pixels() before changing "
                    "length_unit."
                )
            return self.copy()

        factor = (
            self.scaling_factor
            if scaling_factor is None
            else _validate_nonzero_real(scaling_factor, "scaling_factor")
        )
        effective_length_unit = "m" if length_unit is None else length_unit
        x, y, u, v = scaling.uniform(
            np.asarray(self.x, dtype=float),
            np.asarray(self.y, dtype=float),
            np.asarray(self.u, dtype=float),
            np.asarray(self.v, dtype=float),
            scaling_factor=factor,
        )
        return PIVResult(
            x=x,
            y=y,
            u=u,
            v=v,
            flags=None if self.flags is None else self.flags.copy(),
            image_mask=None if self.image_mask is None else self.image_mask.copy(),
            s2n=None if self.s2n is None else self.s2n.copy(),
            coordinates=self.coordinates,
            quantity=self.quantity,
            dt=self.dt,
            scaling_factor=factor,
            length_unit=effective_length_unit,
            time_unit=self.time_unit,
            scaled=True,
            metadata=self.metadata,
        )

    def to_pixels(self) -> PIVResult:
        """Return a new result with uniform spatial scaling undone back to pixels."""
        if not self.scaled:
            return self.copy()
        return PIVResult(
            x=np.asarray(self.x, dtype=float) * self.scaling_factor,
            y=np.asarray(self.y, dtype=float) * self.scaling_factor,
            u=np.asarray(self.u, dtype=float) * self.scaling_factor,
            v=np.asarray(self.v, dtype=float) * self.scaling_factor,
            flags=None if self.flags is None else self.flags.copy(),
            image_mask=None if self.image_mask is None else self.image_mask.copy(),
            s2n=None if self.s2n is None else self.s2n.copy(),
            coordinates=self.coordinates,
            quantity=self.quantity,
            dt=self.dt,
            scaling_factor=self.scaling_factor,
            length_unit="pixels",
            time_unit=self.time_unit,
            scaled=False,
            metadata=self.metadata,
        )

    def to_physical_coordinates(self) -> PIVResult:
        """Return a new result in right-handed physical coordinates (``y`` upward)."""
        if self.coordinates == "physical":
            return self.copy()
        # tools.transform_coordinates only reverses y and negates v without
        # reordering array rows, so flags, image_mask, and s2n remain aligned.
        x, y, u, v = tools.transform_coordinates(
            self.x.copy(), self.y.copy(), self.u.copy(), self.v.copy()
        )
        return PIVResult(
            x=x,
            y=y,
            u=u,
            v=v,
            flags=None if self.flags is None else self.flags.copy(),
            image_mask=None if self.image_mask is None else self.image_mask.copy(),
            s2n=None if self.s2n is None else self.s2n.copy(),
            coordinates="physical",
            quantity=self.quantity,
            dt=self.dt,
            scaling_factor=self.scaling_factor,
            length_unit=self.length_unit,
            time_unit=self.time_unit,
            scaled=self.scaled,
            metadata=self.metadata,
        )

    def to_image_coordinates(self) -> PIVResult:
        """Return a new result in image-array coordinates (``y`` downward)."""
        if self.coordinates == "image":
            return self.copy()
        # tools.transform_coordinates only reverses y and negates v without
        # reordering array rows, so flags, image_mask, and s2n remain aligned.
        x, y, u, v = tools.transform_coordinates(
            self.x.copy(), self.y.copy(), self.u.copy(), self.v.copy()
        )
        return PIVResult(
            x=x,
            y=y,
            u=u,
            v=v,
            flags=None if self.flags is None else self.flags.copy(),
            image_mask=None if self.image_mask is None else self.image_mask.copy(),
            s2n=None if self.s2n is None else self.s2n.copy(),
            coordinates="image",
            quantity=self.quantity,
            dt=self.dt,
            scaling_factor=self.scaling_factor,
            length_unit=self.length_unit,
            time_unit=self.time_unit,
            scaled=self.scaled,
            metadata=self.metadata,
        )

    def calibrated(
        self,
        *,
        dt: float | None = None,
        scaling_factor: float | None = None,
        length_unit: str | None = None,
        time_unit: str | None = None,
    ) -> PIVResult:
        """Return a calibrated velocity field in physical coordinates.

        Matches the calibration applied by :func:`openpiv.windef.piv` batch output:
        velocity conversion via ``dt``, uniform spatial scaling via
        ``scaling_factor``, and right-handed physical coordinates (``y`` upward).
        """
        return (
            self.to_velocity(dt=dt, time_unit=time_unit)
            .to_scaled(scaling_factor=scaling_factor, length_unit=length_unit)
            .to_physical_coordinates()
        )

    def to_tuple(
        self,
        fifth: FifthElement = "flags",
        *,
        apply_image_mask: bool = False,
    ) -> tuple[np.ndarray, ...]:
        """Adapt this result to a legacy 4- or 5-element tuple.

        Parameters
        ----------
        fifth : {"flags", "s2n", "image_mask", None}, optional
            Selects the fifth element of the returned tuple, or ``None`` for a
            4-tuple ``(x, y, u, v)``. Default is ``"flags"``.
        apply_image_mask : bool, optional
            When True and ``image_mask`` is present, wrap ``u``, ``v``, and
            (when ``fifth == "flags"``) ``flags`` as
            :class:`numpy.ma.MaskedArray` masked by ``image_mask``, matching
            :meth:`openpiv.windef.PIVProcessor.process`.
        """
        if fifth not in _VALID_FIFTH:
            raise ValueError(
                f"fifth must be one of {_VALID_FIFTH}, got {fifth!r}."
            )
        if apply_image_mask and self.image_mask is not None:
            u: np.ndarray = np.ma.array(self.u, mask=self.image_mask)
            v: np.ndarray = np.ma.array(self.v, mask=self.image_mask)
        else:
            u = self.u
            v = self.v

        if fifth is None:
            return (self.x, self.y, u, v)
        if fifth == "flags":
            flags: np.ndarray = (
                np.zeros(self.shape, dtype=bool)
                if self.flags is None
                else self.flags
            )
            if apply_image_mask and self.image_mask is not None:
                flags = np.ma.array(flags, mask=self.image_mask)
            return (self.x, self.y, u, v, flags)
        if fifth == "s2n":
            if self.s2n is None:
                raise ValueError("s2n is not available on this PIVResult.")
            return (self.x, self.y, u, v, self.s2n)
        image_mask = (
            np.zeros(self.shape, dtype=bool)
            if self.image_mask is None
            else self.image_mask
        )
        return (self.x, self.y, u, v, image_mask)

    def to_processor_tuple(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(x, y, u, v, flags)`` matching :meth:`openpiv.windef.PIVProcessor.process`."""
        return self.to_tuple(fifth="flags", apply_image_mask=True)  # type: ignore[return-value]

    def to_simple_piv_tuple(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(x, y, u, v, s2n)`` matching :func:`openpiv.piv.simple_piv`."""
        return self.to_tuple(fifth="s2n", apply_image_mask=False)  # type: ignore[return-value]

    def to_process_pair_tuple(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(x, y, u, v, flags)`` matching :func:`openpiv.piv.process_pair`."""
        return self.to_tuple(fifth="flags", apply_image_mask=False)  # type: ignore[return-value]

    def save(
        self,
        filename: pathlib.Path | str,
        *,
        fmt: str = "%.4e",
        delimiter: str = "\t",
    ) -> None:
        """Write the vector field to disk in OpenPIV's 6-column ASCII format.

        Delegates to :func:`openpiv.tools.save` with columns
        ``x, y, u, v, flags, mask`` so files remain compatible with
        :func:`openpiv.tools.display_vector_field` and ``numpy.loadtxt``.
        Results in ``"image"`` coordinates are converted to right-handed
        ``"physical"`` coordinates (``y`` upward) before saving without
        mutating ``self``.
        """
        out = self.to_physical_coordinates() if self.coordinates == "image" else self
        u = out.masked_u if out.image_mask is not None else out.u
        v = out.masked_v if out.image_mask is not None else out.v
        tools.save(
            filename,
            out.x,
            out.y,
            u,
            v,
            out.flags,
            out.image_mask,
            fmt=fmt,
            delimiter=delimiter,
        )
