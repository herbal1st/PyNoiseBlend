"""Data model and YAML loader for ocean and coastal surf presets."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional
import yaml

from utils.error_handler import fail_fast

OCEAN_WATER_LEVEL_MIN: float = 0.0
OCEAN_WATER_LEVEL_MAX: float = 0.90
OCEAN_WAVE_SPEED_MIN: float = 0.0
OCEAN_WAVE_SPEED_MAX: float = 10.0
OCEAN_FOAM_STR_MIN: float = 0.0
OCEAN_FOAM_STR_MAX: float = 1.0
OCEAN_FOAM_WIDTH_MIN: float = 0.005
OCEAN_FOAM_WIDTH_MAX: float = 0.120
OCEAN_SURF_FREQ_MIN: float = 60.0
OCEAN_SURF_FREQ_MAX: float = 320.0
OCEAN_SWASH_WIDTH_MIN: float = 0.05
OCEAN_SWASH_WIDTH_MAX: float = 0.85
OCEAN_SWASH_STR_MIN: float = 0.0
OCEAN_SWASH_STR_MAX: float = 1.0
OCEAN_CLOUD_SURF_MIN: float = 0.0
OCEAN_CLOUD_SURF_MAX: float = 1.0


@dataclass(slots=True)
class OceanProfile:
    """Mutable specification holding coastal surf and swash rules."""

    profile_name: str
    water_enabled: bool
    water_sub_sample: int
    water_level: float
    wave_speed: float
    shore_foam_width: float
    shore_foam_strength: float
    shore_wave_freq: float
    shore_swash_width: float
    shore_swash_strength: float
    cloud_surf_boost: float

    def clone(self) -> "OceanProfile":
        """Produces an independent duplicate of this configuration."""
        return OceanProfile(
            profile_name=self.profile_name,
            water_enabled=self.water_enabled,
            water_sub_sample=self.water_sub_sample,
            water_level=self.water_level,
            wave_speed=self.wave_speed,
            shore_foam_width=self.shore_foam_width,
            shore_foam_strength=self.shore_foam_strength,
            shore_wave_freq=self.shore_wave_freq,
            shore_swash_width=self.shore_swash_width,
            shore_swash_strength=self.shore_swash_strength,
            cloud_surf_boost=self.cloud_surf_boost,
        )


class OceanProfileLoader:
    """Loads and validates ocean presets from ocean.yaml."""

    @classmethod
    def load_profiles(
        cls,
        library_path: Optional[Path] = None,
    ) -> Dict[str, OceanProfile]:
        """Parses ocean YAML configuration into profile objects."""
        root_dir = Path(__file__).resolve().parents[2]
        cfg_path = library_path or (root_dir / "profiles" / "ocean.yaml")

        if not cfg_path.exists():
            fail_fast(f"Ocean profile file missing: {cfg_path}")

        with open(cfg_path, "r", encoding="utf-8") as f:
            data: Dict[str, Any] = yaml.safe_load(f) or {}

        raw_profiles: Dict[str, Any] = data.get("profiles", {})
        if not raw_profiles:
            fail_fast(f"No ocean profiles defined in {cfg_path}")

        profiles: Dict[str, OceanProfile] = {}
        for name, p_data in raw_profiles.items():
            profiles[name] = cls._parse_profile(name, p_data)

        return profiles

    @classmethod
    def _parse_profile(
        cls,
        name: str,
        p_data: Dict[str, Any],
    ) -> OceanProfile:
        """Extracts and clamps parameters for a single ocean preset."""
        w_sub_raw = int(p_data.get("water_sub_sample", 2))
        w_sub = max(1, min(8, w_sub_raw))
        w_lvl = max(
            OCEAN_WATER_LEVEL_MIN,
            min(
                OCEAN_WATER_LEVEL_MAX,
                float(p_data.get("water_level", 0.15)),
            ),
        )
        wv_spd = max(
            OCEAN_WAVE_SPEED_MIN,
            min(OCEAN_WAVE_SPEED_MAX, float(p_data.get("wave_speed", 2.2))),
        )
        foam_w = max(
            OCEAN_FOAM_WIDTH_MIN,
            min(
                OCEAN_FOAM_WIDTH_MAX,
                float(p_data.get("shore_foam_width", 0.032)),
            ),
        )
        foam_s = max(
            OCEAN_FOAM_STR_MIN,
            min(
                OCEAN_FOAM_STR_MAX,
                float(p_data.get("shore_foam_strength", 0.70)),
            ),
        )
        wv_freq = max(
            OCEAN_SURF_FREQ_MIN,
            min(
                OCEAN_SURF_FREQ_MAX,
                float(p_data.get("shore_wave_freq", 185.0)),
            ),
        )
        sw_w = max(
            OCEAN_SWASH_WIDTH_MIN,
            min(
                OCEAN_SWASH_WIDTH_MAX,
                float(p_data.get("shore_swash_width", 0.38)),
            ),
        )
        sw_s = max(
            OCEAN_SWASH_STR_MIN,
            min(
                OCEAN_SWASH_STR_MAX,
                float(p_data.get("shore_swash_strength", 0.55)),
            ),
        )
        cld_surf = max(
            OCEAN_CLOUD_SURF_MIN,
            min(
                OCEAN_CLOUD_SURF_MAX,
                float(p_data.get("cloud_surf_boost", 0.45)),
            ),
        )

        return OceanProfile(
            profile_name=name,
            water_enabled=bool(p_data.get("water_enabled", True)),
            water_sub_sample=w_sub,
            water_level=w_lvl,
            wave_speed=wv_spd,
            shore_foam_width=foam_w,
            shore_foam_strength=foam_s,
            shore_wave_freq=wv_freq,
            shore_swash_width=sw_w,
            shore_swash_strength=sw_s,
            cloud_surf_boost=cld_surf,
        )
