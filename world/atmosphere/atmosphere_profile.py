"""Data model and YAML loader for atmosphere and coastal surf presets."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional
import yaml

import config
from utils.error_handler import fail_fast


@dataclass(frozen=True, slots=True)
class AtmosphereProfile:
    """Immutable specification holding cloud, wind, and surf rules."""

    profile_name: str
    clouds_enabled: bool
    cloud_shadows_enabled: bool
    cloud_sub_sample: int
    cloud_scale: float
    cloud_octaves: int
    cloud_coverage: float
    cloud_sharpness: float
    cloud_opacity: float
    cloud_shadow_strength: float
    cloud_altitude: float
    cloud_self_shade: float
    wind_speed: float
    wind_angle_deg: float
    wind_wander_rate: float
    turbulence_speed: float
    moisture_scale: float
    moisture_seed: int
    moisture_weight: float
    uplift_weight: float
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


class AtmosphereProfileLoader:
    """Loads and validates atmosphere presets from atmosphere.yaml."""

    @classmethod
    def load_profiles(
        cls,
        library_path: Optional[Path] = None,
    ) -> Dict[str, AtmosphereProfile]:
        """Parses atmosphere YAML configuration into profile objects."""
        root_dir = Path(__file__).resolve().parents[2]
        cfg_path = library_path or (
            root_dir / "profiles" / "atmosphere.yaml"
        )

        if not cfg_path.exists():
            fail_fast(f"Atmosphere profile file missing: {cfg_path}")

        with open(cfg_path, "r", encoding="utf-8") as f:
            data: Dict[str, Any] = yaml.safe_load(f) or {}

        raw_profiles: Dict[str, Any] = data.get("profiles", {})
        if not raw_profiles:
            fail_fast(f"No atmosphere profiles defined in {cfg_path}")

        profiles: Dict[str, AtmosphereProfile] = {}
        for name, p_data in raw_profiles.items():
            profiles[name] = cls._parse_profile(name, p_data)

        return profiles

    @classmethod
    def _parse_profile(
        cls,
        name: str,
        p_data: Dict[str, Any],
    ) -> AtmosphereProfile:
        """Extracts and clamps parameters for a single atmosphere preset."""
        sub_raw = int(p_data.get("cloud_sub_sample", 4))
        sub_smp = max(2, min(16, sub_raw))
        c_scale = max(40.0, float(p_data.get("cloud_scale", 420.0)))
        c_oct = max(1, min(3, int(p_data.get("cloud_octaves", 2))))

        cov = max(
            config.ATMO_COVERAGE_MIN,
            min(
                config.ATMO_COVERAGE_MAX,
                float(p_data.get("cloud_coverage", 0.45)),
            ),
        )
        sharp = max(0.1, float(p_data.get("cloud_sharpness", 3.0)))
        opac = max(0.0, min(1.0, float(p_data.get("cloud_opacity", 0.85))))
        shd_str = max(
            config.ATMO_SHADOW_STR_MIN,
            min(
                config.ATMO_SHADOW_STR_MAX,
                float(p_data.get("cloud_shadow_strength", 0.55)),
            ),
        )
        alt = max(
            config.ATMO_ALTITUDE_MIN,
            min(
                config.ATMO_ALTITUDE_MAX,
                float(p_data.get("cloud_altitude", 85.0)),
            ),
        )
        self_sh = max(
            0.0, min(1.0, float(p_data.get("cloud_self_shade", 0.65)))
        )

        w_spd = max(
            config.ATMO_WIND_SPEED_MIN,
            min(
                config.ATMO_WIND_SPEED_MAX,
                float(p_data.get("wind_speed", 28.0)),
            ),
        )
        w_ang = float(p_data.get("wind_angle_deg", 35.0)) % 360.0
        w_wand = max(0.0, float(p_data.get("wind_wander_rate", 0.08)))
        turb = max(0.0, float(p_data.get("turbulence_speed", 10.0)))

        m_scale = max(100.0, float(p_data.get("moisture_scale", 2200.0)))
        m_seed = int(p_data.get("moisture_seed", 707)) & 0xFFFFFFFF
        m_wt = max(0.0, min(1.0, float(p_data.get("moisture_weight", 0.25))))
        u_wt = max(0.0, min(1.0, float(p_data.get("uplift_weight", 0.18))))

        w_sub_raw = int(p_data.get("water_sub_sample", 2))
        w_sub = max(1, min(8, w_sub_raw))
        w_lvl = max(
            config.ATMO_WATER_LEVEL_MIN,
            min(
                config.ATMO_WATER_LEVEL_MAX,
                float(p_data.get("water_level", 0.15)),
            ),
        )
        wv_spd = max(0.0, float(p_data.get("wave_speed", 2.2)))
        foam_w = max(
            0.005, min(0.120, float(p_data.get("shore_foam_width", 0.032)))
        )
        foam_s = max(
            0.0, min(1.0, float(p_data.get("shore_foam_strength", 0.70)))
        )
        wv_freq = max(
            60.0, min(320.0, float(p_data.get("shore_wave_freq", 185.0)))
        )
        sw_w = max(
            0.05, min(0.85, float(p_data.get("shore_swash_width", 0.38)))
        )
        sw_s = max(
            0.0, min(1.0, float(p_data.get("shore_swash_strength", 0.55)))
        )
        cld_surf = max(
            0.0, min(1.0, float(p_data.get("cloud_surf_boost", 0.45)))
        )

        return AtmosphereProfile(
            profile_name=name,
            clouds_enabled=bool(p_data.get("clouds_enabled", True)),
            cloud_shadows_enabled=bool(
                p_data.get("cloud_shadows_enabled", True)
            ),
            cloud_sub_sample=sub_smp,
            cloud_scale=c_scale,
            cloud_octaves=c_oct,
            cloud_coverage=cov,
            cloud_sharpness=sharp,
            cloud_opacity=opac,
            cloud_shadow_strength=shd_str,
            cloud_altitude=alt,
            cloud_self_shade=self_sh,
            wind_speed=w_spd,
            wind_angle_deg=w_ang,
            wind_wander_rate=w_wand,
            turbulence_speed=turb,
            moisture_scale=m_scale,
            moisture_seed=m_seed,
            moisture_weight=m_wt,
            uplift_weight=u_wt,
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
