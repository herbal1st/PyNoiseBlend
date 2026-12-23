"""Centralized YAML profile loader, working-copy store, and cycler."""

from dataclasses import dataclass, field
from typing import Dict, List
import config
from utils.noise.noise_generator import NoiseGenerator, NoiseProfile
from world.atmosphere.atmosphere_profile import (
    AtmosphereProfile,
    AtmosphereProfileLoader,
)
from world.chunks.chunk_profile import ChunkProfile, ChunkProfileLoader
from world.chunks.world_profile import WorldProfile, WorldProfileLoader
from world.lighting.lighting_profile import (
    LightingProfile,
    LightingProfileLoader,
)
from world.ocean.ocean_profile import OceanProfile, OceanProfileLoader
from world.strata.strata_loader import StrataLoader
from world.strata.strata_profile import StrataProfile


@dataclass(slots=True)
class ProfileRegistry:
    """Owns loaded YAML presets, sorted keys, active indices, and clones."""

    default_atmosphere: Dict[str, AtmosphereProfile] = field(
        default_factory=AtmosphereProfileLoader.load_profiles
    )
    working_atmosphere: Dict[str, AtmosphereProfile] = field(
        default_factory=dict
    )
    atmosphere_keys: List[str] = field(default_factory=list)
    active_atmosphere_index: int = 0

    default_ocean: Dict[str, OceanProfile] = field(
        default_factory=OceanProfileLoader.load_profiles
    )
    working_ocean: Dict[str, OceanProfile] = field(default_factory=dict)
    ocean_keys: List[str] = field(default_factory=list)
    active_ocean_index: int = 0

    lighting: Dict[str, LightingProfile] = field(
        default_factory=LightingProfileLoader.load_profiles
    )
    lighting_keys: List[str] = field(default_factory=list)
    active_lighting_index: int = 0

    strata: Dict[str, StrataProfile] = field(
        default_factory=StrataLoader.load_profiles
    )
    palette_keys: List[str] = field(default_factory=list)
    active_palette_index: int = 0

    chunk: Dict[str, ChunkProfile] = field(
        default_factory=ChunkProfileLoader.load_profiles
    )

    default_noise: Dict[str, NoiseProfile] = field(
        default_factory=NoiseGenerator.load_profiles
    )
    working_noise: Dict[str, NoiseProfile] = field(default_factory=dict)
    noise_keys: List[str] = field(default_factory=list)
    active_noise_index: int = 0

    world: Dict[str, WorldProfile] = field(
        default_factory=WorldProfileLoader.load_profiles
    )
    world_keys: List[str] = field(default_factory=list)
    active_world_index: int = 0

    def __post_init__(self) -> None:
        """Initializes sorted key lists, working clones, and defaults."""
        self.palette_keys = list(self.strata.keys())
        self.noise_keys = list(self.default_noise.keys())
        self.world_keys = list(self.world.keys())
        self.lighting_keys = list(self.lighting.keys())
        self.atmosphere_keys = list(self.default_atmosphere.keys())
        self.ocean_keys = list(self.default_ocean.keys())

        self.working_noise = {
            k: v.clone() for k, v in self.default_noise.items()
        }
        self.working_atmosphere = {
            k: v.clone() for k, v in self.default_atmosphere.items()
        }
        self.working_ocean = {
            k: v.clone() for k, v in self.default_ocean.items()
        }

        if config.ACTIVE_WORLD_PROFILE in self.world_keys:
            self.active_world_index = self.world_keys.index(
                config.ACTIVE_WORLD_PROFILE
            )
        if config.ACTIVE_LIGHTING_PROFILE in self.lighting_keys:
            self.active_lighting_index = self.lighting_keys.index(
                config.ACTIVE_LIGHTING_PROFILE
            )
        if config.ACTIVE_ATMOSPHERE_PROFILE in self.atmosphere_keys:
            self.active_atmosphere_index = self.atmosphere_keys.index(
                config.ACTIVE_ATMOSPHERE_PROFILE
            )
        if config.ACTIVE_OCEAN_PROFILE in self.ocean_keys:
            self.active_ocean_index = self.ocean_keys.index(
                config.ACTIVE_OCEAN_PROFILE
            )

    @property
    def active_strata(self) -> StrataProfile:
        """Returns the currently active StrataProfile model."""
        return self.strata[self.palette_keys[self.active_palette_index]]

    @property
    def active_noise(self) -> NoiseProfile:
        """Returns working NoiseProfile specification for Mode 3."""
        return self.working_noise[self.noise_keys[self.active_noise_index]]

    @property
    def active_world(self) -> WorldProfile:
        """Returns currently active WorldProfile master recipe."""
        return self.world[self.world_keys[self.active_world_index]]

    @property
    def active_chunk(self) -> ChunkProfile:
        """Returns active ChunkProfile sizing and margin rules."""
        return self.chunk.get(
            config.ACTIVE_CHUNK_PROFILE,
            list(self.chunk.values())[0],
        )

    @property
    def active_lighting(self) -> LightingProfile:
        """Returns currently active LightingProfile preset."""
        return self.lighting[self.lighting_keys[self.active_lighting_index]]

    @property
    def active_atmosphere(self) -> AtmosphereProfile:
        """Returns currently active mutable working AtmosphereProfile."""
        key = self.atmosphere_keys[self.active_atmosphere_index]
        return self.working_atmosphere[key]

    @property
    def active_ocean(self) -> OceanProfile:
        """Returns currently active mutable working OceanProfile."""
        return self.working_ocean[self.ocean_keys[self.active_ocean_index]]

    def cycle_palette(self, direction: int) -> None:
        """Cycles active color palette forward or backward."""
        self.active_palette_index = (
            self.active_palette_index + direction
        ) % len(self.palette_keys)

    def cycle_noise(self, direction: int) -> None:
        """Cycles active noise profile index."""
        self.active_noise_index = (
            self.active_noise_index + direction
        ) % len(self.noise_keys)

    def cycle_world(self, direction: int) -> None:
        """Cycles active world noise build index."""
        self.active_world_index = (
            self.active_world_index + direction
        ) % len(self.world_keys)

    def cycle_lighting(self, direction: int) -> None:
        """Cycles active solar lighting preset index."""
        self.active_lighting_index = (
            self.active_lighting_index + direction
        ) % len(self.lighting_keys)

    def cycle_atmosphere(self, direction: int) -> None:
        """Cycles active atmosphere preset index."""
        self.active_atmosphere_index = (
            self.active_atmosphere_index + direction
        ) % len(self.atmosphere_keys)

    def cycle_ocean(self, direction: int) -> None:
        """Cycles active ocean preset index."""
        self.active_ocean_index = (
            self.active_ocean_index + direction
        ) % len(self.ocean_keys)

    def reset_noise_profile(self, key: str) -> None:
        """Restores a working noise profile from its YAML baseline."""
        if key in self.default_noise:
            self.working_noise[key] = self.default_noise[key].clone()

    def reset_atmosphere_profile(self, reset_all: bool) -> None:
        """Restores active or all atmosphere presets from YAML baseline."""
        if reset_all:
            self.working_atmosphere = {
                k: v.clone() for k, v in self.default_atmosphere.items()
            }
            return
        key = self.atmosphere_keys[self.active_atmosphere_index]
        if key in self.default_atmosphere:
            self.working_atmosphere[key] = (
                self.default_atmosphere[key].clone()
            )

    def reset_ocean_profile(self, reset_all: bool) -> None:
        """Restores active or all ocean presets from YAML baseline."""
        if reset_all:
            self.working_ocean = {
                k: v.clone() for k, v in self.default_ocean.items()
            }
            return
        key = self.ocean_keys[self.active_ocean_index]
        if key in self.default_ocean:
            self.working_ocean[key] = self.default_ocean[key].clone()
