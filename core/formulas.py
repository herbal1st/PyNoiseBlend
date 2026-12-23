"""Master mathematical formula catalog and projection specifications."""

from dataclasses import dataclass
from typing import Callable, List
import numpy as np
from numpy.typing import NDArray

MIN_RELIEF_FACTOR: float = 0.05

WaveFunction = Callable[
    [
        NDArray[np.float32],
        NDArray[np.float32],
        NDArray[np.float32],
        float,
        float,
    ],
    NDArray[np.float32],
]


@dataclass(frozen=True, slots=True)
class FormulaPreset:
    """Specification model holding formula metadata, layers, and logic."""

    name: str
    shorthand: str
    uses_relief: bool
    uses_crust: bool
    func: WaveFunction


@dataclass(frozen=True, slots=True)
class Preset2D:
    """2D spatial preset specification binding projection geometry."""

    name: str
    shorthand: str
    uses_base: bool
    uses_relief: bool
    uses_crust: bool
    func: WaveFunction
    composite_index: int


def _solo_base(
    b: NDArray,
    r: NDArray,
    c: NDArray,
    cb: float,
    rb: float,
) -> NDArray:
    """Returns Base Detail layer unmodified."""
    return b


def _solo_relief(
    b: NDArray,
    r: NDArray,
    c: NDArray,
    cb: float,
    rb: float,
) -> NDArray:
    """Returns Relief Multiplier layer unmodified."""
    return r


def _solo_crust(
    b: NDArray,
    r: NDArray,
    c: NDArray,
    cb: float,
    rb: float,
) -> NDArray:
    """Returns Continental Crust layer unmodified."""
    return c


def _master_3_layer(
    b: NDArray,
    r: NDArray,
    c: NDArray,
    cb: float,
    rb: float,
) -> NDArray:
    """Additive crust floor scaled with relief-modulated base peaks."""
    rf = MIN_RELIEF_FACTOR + ((1.0 - MIN_RELIEF_FACTOR) * r)
    return (cb * c) + (rb * b * rf)


def _global_envelope(
    b: NDArray,
    r: NDArray,
    c: NDArray,
    cb: float,
    rb: float,
) -> NDArray:
    """Multiplies full budgeted crust and base sum by macro envelope."""
    return r * ((cb * c) + (rb * b))


def _volcanic_island(
    b: NDArray,
    r: NDArray,
    c: NDArray,
    cb: float,
    rb: float,
) -> NDArray:
    """Heavy tectonic crust dome with dual-stage detail modulation."""
    return (cb * c) + (rb * 0.80 * b * r) + (rb * 0.20 * b)


def _inverse_crust_bypass(
    b: NDArray,
    r: NDArray,
    c: NDArray,
    cb: float,
    rb: float,
) -> NDArray:
    """Shoreline bypass preserving low relief when crust drops."""
    rmix = (c * r) + (1.0 - c)
    return (cb * c) + (rb * b * rmix)


def _dynamic_lerp(
    b: NDArray,
    r: NDArray,
    c: NDArray,
    cb: float,
    rb: float,
) -> NDArray:
    """Smooth linear interpolation between crust and base details."""
    return ((1.0 - r) * c) + (r * b)


def _tectonic_subduction(
    b: NDArray,
    r: NDArray,
    c: NDArray,
    cb: float,
    rb: float,
) -> NDArray:
    """Squared crust basin with clamped ridge detail."""
    return (cb * (c * c)) + (rb * b * (r * c))


def _factored_virtual_crust(
    b: NDArray,
    r: NDArray,
    c: NDArray,
    cb: float,
    rb: float,
) -> NDArray:
    """Continental crust drives virtual floor and base detail peaks."""
    return c * (cb + (rb * b))


def _tibetan_high_plateau(
    b: NDArray,
    r: NDArray,
    c: NDArray,
    cb: float,
    rb: float,
) -> NDArray:
    """High plateau elevation floor carved by sinusoidal valley beds."""
    return (np.power(c, 1.5) * cb) + (b * (rb * np.sin(c * np.pi)))


def _razor_ridge(
    b: NDArray,
    r: NDArray,
    c: NDArray,
    cb: float,
    rb: float,
) -> NDArray:
    """Squared base detail creating acute granite ridge crests."""
    return (c * cb) + (rb * c * (b * b))


def _inverted_canyonlands(
    b: NDArray,
    r: NDArray,
    c: NDArray,
    cb: float,
    rb: float,
) -> NDArray:
    """Inverted crust envelope carving steep river canyons."""
    return (c * cb) + (rb * (1.0 - (c * (1.0 - b))))


def _soft_natural_saturation(
    b: NDArray,
    r: NDArray,
    c: NDArray,
    cb: float,
    rb: float,
) -> NDArray:
    """Hyperbolic tangent non-linear organic saturation curve."""
    return np.tanh(2.5 * c * b) * 0.95


FORMULA_CATALOG: List[FormulaPreset] = [
    FormulaPreset(
        name="Master 3-Layer Budgeting",
        shorthand="(CB * C) + (RB * B * (0.05 + 0.95 * R))",
        uses_relief=True,
        uses_crust=True,
        func=_master_3_layer,
    ),
    FormulaPreset(
        name="Global Envelope Factor",
        shorthand="R * ((CB * C) + (RB * B))",
        uses_relief=True,
        uses_crust=True,
        func=_global_envelope,
    ),
    FormulaPreset(
        name="Volcanic Island Override",
        shorthand="(CB * C) + (RB * 0.8 * B * R) + (RB * 0.2 * B)",
        uses_relief=True,
        uses_crust=True,
        func=_volcanic_island,
    ),
    FormulaPreset(
        name="Inverse Crust Bypass",
        shorthand="(CB * C) + (RB * B * (C * R + (1.0 - C)))",
        uses_relief=True,
        uses_crust=True,
        func=_inverse_crust_bypass,
    ),
    FormulaPreset(
        name="Dynamic Lerp / Morph",
        shorthand="((1.0 - R) * C) + (R * B)",
        uses_relief=True,
        uses_crust=True,
        func=_dynamic_lerp,
    ),
    FormulaPreset(
        name="Tectonic Subduction Belt",
        shorthand="(CB * (C**2)) + (RB * B * (R * C))",
        uses_relief=True,
        uses_crust=True,
        func=_tectonic_subduction,
    ),
    FormulaPreset(
        name="Factored Virtual Crust",
        shorthand="C * (CB + RB * B)",
        uses_relief=False,
        uses_crust=True,
        func=_factored_virtual_crust,
    ),
    FormulaPreset(
        name="Tibetan High Plateau",
        shorthand="(C**1.5 * CB) + (B * (RB * sin(C * pi)))",
        uses_relief=False,
        uses_crust=True,
        func=_tibetan_high_plateau,
    ),
    FormulaPreset(
        name="Razor Ridge / Granite Peaks",
        shorthand="(C * CB) + (RB * C * (B**2))",
        uses_relief=False,
        uses_crust=True,
        func=_razor_ridge,
    ),
    FormulaPreset(
        name="Inverted Canyonlands",
        shorthand="(C * CB) + (RB * (1.0 - C * (1.0 - B)))",
        uses_relief=False,
        uses_crust=True,
        func=_inverted_canyonlands,
    ),
    FormulaPreset(
        name="Soft Natural Saturation",
        shorthand="tanh(2.5 * C * B) * 0.95",
        uses_relief=False,
        uses_crust=True,
        func=_soft_natural_saturation,
    ),
]


PRESETS_2D: List[Preset2D] = [
    Preset2D(
        name="Solo Vertical Base D(x)",
        shorthand="D(x)",
        uses_base=True,
        uses_relief=False,
        uses_crust=False,
        func=_solo_base,
        composite_index=-1,
    ),
    Preset2D(
        name="Solo Horizontal Relief M(y)",
        shorthand="M(y)",
        uses_base=False,
        uses_relief=True,
        uses_crust=False,
        func=_solo_relief,
        composite_index=-1,
    ),
    Preset2D(
        name="Solo Radial Crust C(r)",
        shorthand="C(r)",
        uses_base=False,
        uses_relief=False,
        uses_crust=True,
        func=_solo_crust,
        composite_index=-1,
    ),
    Preset2D(
        name="Master 3-Layer Budgeting",
        shorthand="(CB * C) + (RB * B * (0.05 + 0.95 * R))",
        uses_base=True,
        uses_relief=True,
        uses_crust=True,
        func=_master_3_layer,
        composite_index=0,
    ),
    Preset2D(
        name="Global Envelope Factor",
        shorthand="R * ((CB * C) + (RB * B))",
        uses_base=True,
        uses_relief=True,
        uses_crust=True,
        func=_global_envelope,
        composite_index=1,
    ),
    Preset2D(
        name="Volcanic Island Override",
        shorthand="(CB * C) + (RB * 0.8 * B * R) + (RB * 0.2 * B)",
        uses_base=True,
        uses_relief=True,
        uses_crust=True,
        func=_volcanic_island,
        composite_index=2,
    ),
    Preset2D(
        name="Inverse Crust Bypass",
        shorthand="(CB * C) + (RB * B * (C * R + (1.0 - C)))",
        uses_base=True,
        uses_relief=True,
        uses_crust=True,
        func=_inverse_crust_bypass,
        composite_index=3,
    ),
    Preset2D(
        name="Dynamic Lerp / Morph",
        shorthand="((1.0 - R) * C) + (R * B)",
        uses_base=True,
        uses_relief=True,
        uses_crust=True,
        func=_dynamic_lerp,
        composite_index=4,
    ),
    Preset2D(
        name="Tectonic Subduction Belt",
        shorthand="(CB * (C**2)) + (RB * B * (R * C))",
        uses_base=True,
        uses_relief=True,
        uses_crust=True,
        func=_tectonic_subduction,
        composite_index=5,
    ),
    Preset2D(
        name="Factored Virtual Crust",
        shorthand="C * (CB + RB * B)",
        uses_base=True,
        uses_relief=False,
        uses_crust=True,
        func=_factored_virtual_crust,
        composite_index=6,
    ),
    Preset2D(
        name="Tibetan High Plateau",
        shorthand="(C**1.5 * CB) + (B * (RB * sin(C * pi)))",
        uses_base=True,
        uses_relief=False,
        uses_crust=True,
        func=_tibetan_high_plateau,
        composite_index=7,
    ),
    Preset2D(
        name="Razor Ridge / Granite Peaks",
        shorthand="(C * CB) + (RB * C * (B**2))",
        uses_base=True,
        uses_relief=False,
        uses_crust=True,
        func=_razor_ridge,
        composite_index=8,
    ),
    Preset2D(
        name="Inverted Canyonlands",
        shorthand="(C * CB) + (RB * (1.0 - C * (1.0 - B)))",
        uses_base=True,
        uses_relief=False,
        uses_crust=True,
        func=_inverted_canyonlands,
        composite_index=9,
    ),
    Preset2D(
        name="Soft Natural Saturation",
        shorthand="tanh(2.5 * C * B) * 0.95",
        uses_base=True,
        uses_relief=False,
        uses_crust=True,
        func=_soft_natural_saturation,
        composite_index=10,
    ),
]
