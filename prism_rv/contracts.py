"""Canonical scientific data, ln-lambda grid, Doppler, and physics conditioning contracts.

All modules in ``ncm-rv`` import their canonical instrument metadata, exact
``float64`` relativistic ``ln lambda`` Doppler transforms, spectral scaling,
physics conditioning layout, temporal anti-leakage dataset contracts, and
disk-space guards from this single source of truth.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import shutil
from typing import Sequence

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - allows contract import before torch install
    torch = None  # type: ignore[assignment]


SPEED_OF_LIGHT_M_S: float = 299_792_458.0
SPEED_OF_LIGHT_KM_S: float = SPEED_OF_LIGHT_M_S * 1e-3
GIB: float = float(1024**3)

_FORBIDDEN_STORAGE_DTYPES = {"float16", "fp16", "half", "bfloat16", "bf16"}


def assert_sufficient_disk_space(
    directory: Path | str,
    required_bytes: int,
    *,
    headroom_bytes: int = int(4 * GIB),
    label: str = "cache",
) -> None:
    """Fail fast before staging a large file or memmap onto a nearly full volume."""
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    free_bytes = int(shutil.disk_usage(target).free)
    needed = int(required_bytes) + int(headroom_bytes)
    if free_bytes < needed:
        raise RuntimeError(
            f"insufficient disk space in {target.resolve()} for {label}: "
            f"requires {(needed / GIB):.1f} GiB (including {(headroom_bytes / GIB):.1f} GiB headroom), "
            f"only {(free_bytes / GIB):.1f} GiB free. Pass --data-dir on a larger drive."
        )


def velocity_to_dln_lambda(v_m_s: float | np.ndarray | "torch.Tensor"):
    """Exact special-relativistic Doppler shift in ``ln lambda``.

    Maps radial velocity ``v`` (in m/s, positive = redshift) to:

        d(ln lambda) = 0.5 * ln((1 + beta) / (1 - beta)) = atanh(beta)

    where ``beta = v / c``. Exact inverse is :func:`dln_lambda_to_velocity`.
    """
    if torch is not None and isinstance(v_m_s, torch.Tensor):
        v64 = v_m_s.to(dtype=torch.float64)
        beta = v64 / SPEED_OF_LIGHT_M_S
        if torch.any(beta.abs() >= 1.0):
            raise ValueError("velocity magnitude must be strictly less than c")
        return torch.atanh(beta)
    if isinstance(v_m_s, np.ndarray):
        v64 = np.asarray(v_m_s, dtype=np.float64)
        beta = v64 / SPEED_OF_LIGHT_M_S
        if np.any(np.abs(beta) >= 1.0):
            raise ValueError("velocity magnitude must be strictly less than c")
        return np.arctanh(beta)
    v = float(v_m_s)
    beta = v / SPEED_OF_LIGHT_M_S
    if not math.isfinite(beta) or abs(beta) >= 1.0:
        raise ValueError(f"velocity must be finite and |v| < c, got {v_m_s!r}")
    return math.atanh(beta)


def dln_lambda_to_velocity(dln_lambda: float | np.ndarray | "torch.Tensor"):
    """Exact inverse of :func:`velocity_to_dln_lambda`, returning velocity in m/s."""
    if torch is not None and isinstance(dln_lambda, torch.Tensor):
        return torch.tanh(dln_lambda.to(dtype=torch.float64)) * SPEED_OF_LIGHT_M_S
    if isinstance(dln_lambda, np.ndarray):
        return np.tanh(np.asarray(dln_lambda, dtype=np.float64)) * SPEED_OF_LIGHT_M_S
    d = float(dln_lambda)
    if not math.isfinite(d):
        raise ValueError(f"dln_lambda must be finite, got {dln_lambda!r}")
    return math.tanh(d) * SPEED_OF_LIGHT_M_S


@dataclass(frozen=True)
class InstrumentSpec:
    """Canonical specification for an EPRV high-resolution echelle spectrograph."""

    name: str
    resolving_power: float
    delta_v_km_s: float
    wave_min_angstrom: float
    wave_max_angstrom: float
    num_orders: int

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("instrument name must be non-empty")
        if not math.isfinite(self.resolving_power) or self.resolving_power <= 0.0:
            raise ValueError(f"resolving_power must be positive, got {self.resolving_power!r}")
        if not math.isfinite(self.delta_v_km_s) or self.delta_v_km_s <= 0.0:
            raise ValueError(f"delta_v_km_s must be positive, got {self.delta_v_km_s!r}")
        if (
            not math.isfinite(self.wave_min_angstrom)
            or not math.isfinite(self.wave_max_angstrom)
            or self.wave_min_angstrom <= 0.0
            or self.wave_max_angstrom <= self.wave_min_angstrom
        ):
            raise ValueError("invalid wavelength range")
        if self.num_orders < 1:
            raise ValueError(f"num_orders must be >= 1, got {self.num_orders!r}")

    @property
    def default_lsf_fwhm_km_s(self) -> float:
        return SPEED_OF_LIGHT_KM_S / self.resolving_power

    @property
    def default_lsf_sigma_km_s(self) -> float:
        return self.default_lsf_fwhm_km_s / (2.0 * math.sqrt(2.0 * math.log(2.0)))


HARPS_N_SOLAR = InstrumentSpec(
    name="HARPS_N_SOLAR",
    resolving_power=115_000.0,
    delta_v_km_s=0.82,
    wave_min_angstrom=3870.0,
    wave_max_angstrom=6910.0,
    num_orders=69,
)

HARPS = InstrumentSpec(
    name="HARPS",
    resolving_power=115_000.0,
    delta_v_km_s=0.82,
    wave_min_angstrom=3780.0,
    wave_max_angstrom=6910.0,
    num_orders=72,
)

ESPRESSO = InstrumentSpec(
    name="ESPRESSO",
    resolving_power=140_000.0,
    delta_v_km_s=0.50,
    wave_min_angstrom=3800.0,
    wave_max_angstrom=7880.0,
    num_orders=170,
)

CORALIE = InstrumentSpec(
    name="CORALIE",
    resolving_power=60_000.0,
    delta_v_km_s=1.50,
    wave_min_angstrom=3900.0,
    wave_max_angstrom=6800.0,
    num_orders=70,
)

EXPRES = InstrumentSpec(
    name="EXPRES",
    resolving_power=137_500.0,
    delta_v_km_s=0.50,
    wave_min_angstrom=3900.0,
    wave_max_angstrom=7800.0,
    num_orders=86,
)

NEID = InstrumentSpec(
    name="NEID",
    resolving_power=110_000.0,
    delta_v_km_s=0.60,
    wave_min_angstrom=3800.0,
    wave_max_angstrom=9300.0,
    num_orders=122,
)

SOPHIE_HR = InstrumentSpec(
    name="SOPHIE_HR",
    resolving_power=75_000.0,
    delta_v_km_s=1.30,
    wave_min_angstrom=3872.0,
    wave_max_angstrom=6943.0,
    num_orders=39,
)

SOPHIE_HE = InstrumentSpec(
    name="SOPHIE_HE",
    resolving_power=40_000.0,
    delta_v_km_s=2.50,
    wave_min_angstrom=3872.0,
    wave_max_angstrom=6943.0,
    num_orders=39,
)

ELODIE = InstrumentSpec(
    name="ELODIE",
    resolving_power=42_000.0,
    delta_v_km_s=2.40,
    wave_min_angstrom=3895.0,
    wave_max_angstrom=6815.0,
    num_orders=67,
)

CARMENES_VIS = InstrumentSpec(
    name="CARMENES_VIS",
    resolving_power=94_600.0,
    delta_v_km_s=1.30,
    wave_min_angstrom=5200.0,
    wave_max_angstrom=9600.0,
    num_orders=61,
)

CARMENES_NIR = InstrumentSpec(
    name="CARMENES_NIR",
    resolving_power=80_400.0,
    delta_v_km_s=1.30,
    wave_min_angstrom=9600.0,
    wave_max_angstrom=17100.0,
    num_orders=28,
)

INSTRUMENT_REGISTRY: dict[str, InstrumentSpec] = {
    spec.name: spec
    for spec in (
        HARPS_N_SOLAR,
        HARPS,
        ESPRESSO,
        CORALIE,
        EXPRES,
        NEID,
        SOPHIE_HR,
        SOPHIE_HE,
        ELODIE,
        CARMENES_VIS,
        CARMENES_NIR,
    )
}


@dataclass(frozen=True)
class LogLambdaGridSpec:
    """Uniform ``ln lambda`` velocity grid in ``float64`` precision."""

    ln_lambda_min: float
    ln_lambda_step: float
    num_pixels: int

    def __post_init__(self) -> None:
        if not math.isfinite(self.ln_lambda_min):
            raise ValueError(f"ln_lambda_min must be finite, got {self.ln_lambda_min!r}")
        if not math.isfinite(self.ln_lambda_step) or self.ln_lambda_step <= 0.0:
            raise ValueError(f"ln_lambda_step must be positive, got {self.ln_lambda_step!r}")
        if self.num_pixels < 16:
            raise ValueError(f"num_pixels must be >= 16, got {self.num_pixels!r}")

    @classmethod
    def from_wavelength_range(
        cls,
        wave_min_angstrom: float,
        wave_max_angstrom: float,
        delta_v_km_s: float,
        *,
        num_pixels: int | None = None,
    ) -> "LogLambdaGridSpec":
        if wave_min_angstrom <= 0.0 or wave_max_angstrom <= wave_min_angstrom:
            raise ValueError("invalid wavelength range")
        step = velocity_to_dln_lambda(delta_v_km_s * 1e3)
        ln_min = math.log(wave_min_angstrom)
        if num_pixels is None:
            ln_max = math.log(wave_max_angstrom)
            num_pixels = int(math.floor((ln_max - ln_min) / step)) + 1
        return cls(ln_lambda_min=ln_min, ln_lambda_step=step, num_pixels=num_pixels)

    @classmethod
    def from_instrument(
        cls,
        spec: InstrumentSpec,
        *,
        wave_min_angstrom: float | None = None,
        wave_max_angstrom: float | None = None,
        num_pixels: int | None = None,
    ) -> "LogLambdaGridSpec":
        w_min = spec.wave_min_angstrom if wave_min_angstrom is None else float(wave_min_angstrom)
        w_max = spec.wave_max_angstrom if wave_max_angstrom is None else float(wave_max_angstrom)
        return cls.from_wavelength_range(
            w_min,
            w_max,
            spec.delta_v_km_s,
            num_pixels=num_pixels,
        )

    @property
    def delta_v_m_s(self) -> float:
        return float(dln_lambda_to_velocity(self.ln_lambda_step))

    @property
    def delta_v_km_s(self) -> float:
        return self.delta_v_m_s * 1e-3

    def ln_lambda_grid(self) -> np.ndarray:
        """Return ``float64`` uniform ``ln(lambda / Angstrom)`` coordinate grid."""
        idx = np.arange(self.num_pixels, dtype=np.float64)
        return self.ln_lambda_min + idx * self.ln_lambda_step

    def wavelength_angstrom(self) -> np.ndarray:
        """Return ``float64`` wavelength grid in Angstroms."""
        return np.exp(self.ln_lambda_grid())

    def velocity_to_pixel_shift(self, v_m_s: float | np.ndarray | "torch.Tensor"):
        """Convert radial velocity (m/s) into fractional pixel shift on this grid."""
        return velocity_to_dln_lambda(v_m_s) / self.ln_lambda_step

    def pixel_shift_to_velocity(self, shift_px: float | np.ndarray | "torch.Tensor"):
        """Convert fractional pixel shift on this grid into radial velocity (m/s)."""
        return dln_lambda_to_velocity(shift_px * self.ln_lambda_step)


class SpectralNormTransform:
    """Exact invertible scaling for continuum-normalized 1D/multi-order spectra.

    Maps continuum-normalized flux ``f`` (typically near ``1.0`` in the continuum
    and ``[0, 1]`` in photospheric absorption lines, with occasional cosmic rays
    or emission lines ``> 1``) into centered, variance-stabilized coordinates ``u``:

        u = asinh((f - baseline) / scale)   if use_asinh else (f - baseline) / scale
        f = baseline + scale * sinh(u)      if use_asinh else baseline + scale * u
    """

    def __init__(
        self,
        *,
        baseline: float = 1.0,
        scale: float = 0.25,
        use_asinh: bool = False,
        clip_u: float | None = 20.0,
    ) -> None:
        if not math.isfinite(baseline):
            raise ValueError(f"baseline must be finite, got {baseline!r}")
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"scale must be positive, got {scale!r}")
        if clip_u is not None and (not math.isfinite(clip_u) or clip_u <= 0.0):
            raise ValueError(f"clip_u must be positive or None, got {clip_u!r}")
        self.baseline = float(baseline)
        self.scale = float(scale)
        self.use_asinh = bool(use_asinh)
        self.clip_u = None if clip_u is None else float(clip_u)

    def forward(self, flux: np.ndarray | "torch.Tensor"):
        if torch is not None and isinstance(flux, torch.Tensor):
            z = (flux - self.baseline) / self.scale
            u = torch.asinh(z) if self.use_asinh else z
            if self.clip_u is not None:
                u = torch.clamp(u, -self.clip_u, self.clip_u)
            return u
        arr = np.asarray(flux)
        z = (arr - self.baseline) / self.scale
        u = np.arcsinh(z) if self.use_asinh else z
        if self.clip_u is not None:
            u = np.clip(u, -self.clip_u, self.clip_u)
        return u

    def inverse(self, u: np.ndarray | "torch.Tensor"):
        if torch is not None and isinstance(u, torch.Tensor):
            z = torch.sinh(u) if self.use_asinh else u
            return self.baseline + self.scale * z
        arr = np.asarray(u)
        z = np.sinh(arr) if self.use_asinh else arr
        return self.baseline + self.scale * z


@dataclass(frozen=True)
class PhysicsConditioningSpec:
    """Canonical per-pixel and per-epoch physics conditioning contract."""

    num_orders: int = 1
    pixel_channels: tuple[str, ...] = ("sigma_flux", "dq_mask")
    epoch_scalars: tuple[str, ...] = ("berv_km_s", "lsf_fwhm_km_s", "airmass", "order_snr")

    def __post_init__(self) -> None:
        if self.num_orders < 1:
            raise ValueError(f"num_orders must be >= 1, got {self.num_orders!r}")
        if len(self.pixel_channels) < 1:
            raise ValueError("pixel_channels must be non-empty")
        if len(self.epoch_scalars) < 1:
            raise ValueError("epoch_scalars must be non-empty")

    @property
    def num_pixel_channels(self) -> int:
        return len(self.pixel_channels) * self.num_orders

    @property
    def num_epoch_scalars(self) -> int:
        return len(self.epoch_scalars)

    def validate_pixel_cond(self, cond: np.ndarray | "torch.Tensor") -> None:
        shape = tuple(cond.shape)
        if len(shape) != 3 or shape[1] != self.num_pixel_channels:
            raise ValueError(
                f"expected pixel conditioning shape [B, {self.num_pixel_channels}, L], got {shape}"
            )

    def validate_epoch_cond(self, scalars: np.ndarray | "torch.Tensor") -> None:
        shape = tuple(scalars.shape)
        if len(shape) != 2 or shape[1] != self.num_epoch_scalars:
            raise ValueError(
                f"expected epoch conditioning shape [B, {self.num_epoch_scalars}], got {shape}"
            )


@dataclass(frozen=True)
class DatasetContract:
    """Data hygiene and temporal anti-leakage contract for staged RV archives."""

    flux_dtype: str = "float32"
    coord_dtype: str = "float64"
    min_split_gap_days: float = 30.0
    min_free_disk_gb: float = 5.0

    def __post_init__(self) -> None:
        self.validate_dtypes(self.flux_dtype, self.coord_dtype)
        if not math.isfinite(self.min_split_gap_days) or self.min_split_gap_days < 0.0:
            raise ValueError(f"min_split_gap_days must be >= 0, got {self.min_split_gap_days!r}")
        if not math.isfinite(self.min_free_disk_gb) or self.min_free_disk_gb < 0.0:
            raise ValueError(f"min_free_disk_gb must be >= 0, got {self.min_free_disk_gb!r}")

    @staticmethod
    def _normalize_dtype_name(dtype: str | np.dtype | object) -> str:
        return str(dtype).replace("torch.", "").replace("numpy.", "").strip().lower()

    @classmethod
    def validate_dtypes(
        cls,
        flux_dtype: str | np.dtype | object,
        coord_dtype: str | np.dtype | object = "float64",
    ) -> None:
        f_name = cls._normalize_dtype_name(flux_dtype)
        c_name = cls._normalize_dtype_name(coord_dtype)
        if f_name in _FORBIDDEN_STORAGE_DTYPES:
            raise ValueError(
                f"flux storage dtype {flux_dtype!r} is forbidden; use float32 or float64 "
                "to prevent sub-m/s quantization error"
            )
        if f_name not in {"float32", "float64"}:
            raise ValueError(f"unsupported flux_dtype {flux_dtype!r}; expected float32 or float64")
        if c_name != "float64":
            raise ValueError(
                f"coord_dtype must be float64 for ln_lambda/BJD/BERV precision, got {coord_dtype!r}"
            )

    def validate_time_splits(
        self,
        train_bjd: Sequence[float] | np.ndarray,
        val_bjd: Sequence[float] | np.ndarray,
        test_bjd: Sequence[float] | np.ndarray,
    ) -> float:
        """Verify strict temporal separation (>= min_split_gap_days) across splits.

        Returns the minimum pairwise cross-split time separation in days.
        """
        splits = {
            "train": np.asarray(train_bjd, dtype=np.float64).reshape(-1),
            "val": np.asarray(val_bjd, dtype=np.float64).reshape(-1),
            "test": np.asarray(test_bjd, dtype=np.float64).reshape(-1),
        }
        for name, arr in splits.items():
            if arr.size == 0:
                raise ValueError(f"{name} split is empty")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{name} split contains non-finite BJD timestamps")

        min_gap = float("inf")
        names = ("train", "val", "test")
        for i, n_a in enumerate(names):
            a = splits[n_a]
            for n_b in names[i + 1 :]:
                b = splits[n_b]
                gap = float(np.min(np.abs(a[:, None] - b[None, :])))
                if gap < min_gap:
                    min_gap = gap
                if gap < self.min_split_gap_days:
                    raise ValueError(
                        f"temporal leakage between {n_a} and {n_b}: "
                        f"min separation {gap:.3f} d < required {self.min_split_gap_days:.1f} d"
                    )
        return min_gap


def build_scale_pyramid_1d(
    finest_length: int,
    *,
    min_length: int = 64,
    factor: int = 2,
) -> tuple[int, ...]:
    """Return coarse-to-fine 1D spectrum lengths ending at ``finest_length``."""
    if finest_length < 16:
        raise ValueError(f"finest_length must be >= 16, got {finest_length!r}")
    if min_length < 4 or min_length > finest_length:
        raise ValueError(f"min_length must be in [4, {finest_length}], got {min_length!r}")
    if factor < 2:
        raise ValueError(f"factor must be >= 2, got {factor!r}")

    lengths: list[int] = [int(finest_length)]
    cur = int(finest_length)
    while cur > min_length:
        if cur % factor != 0:
            raise ValueError(
                f"finest_length={finest_length} is not cleanly divisible by factor={factor} "
                f"down to min_length={min_length}"
            )
        nxt = cur // factor
        if nxt < min_length:
            break
        lengths.append(nxt)
        cur = nxt
    lengths.reverse()
    return tuple(lengths)
