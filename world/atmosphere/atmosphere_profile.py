"""Data model and YAML loader for atmospheric cloud and wind presets."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional
import yaml

from utils.error_handler import fail_fast

ATMO_CLOUD_SCALE_MIN: float = 60.0
ATMO_CLOUD_SCALE_MAX: float = 2000.0
ATMO_COVERAGE_MIN: float = 0.0
ATMO_COVERAGE_MAX: float = 1.0
ATMO_SHARPNESS_MIN: float = 0.5
ATMO_SHARPNESS_MAX: float = 15.0
ATMO_OPACITY_MIN: float = 0.0
ATMO_OPACITY_MAX: float = 1.0
ATMO_SELF_SHADE_MIN: float = 0.0
ATMO_SELF_SHADE_MAX: float = 1.0
ATMO_WIND_SPEED_MIN: float = 0.0
ATMO_WIND_SPEED_MAX: float = 200.0
ATMO_WIND_VEER_MIN: float = -180.0
ATMO_WIND_VEER_MAX: float = 180.0
ATMO_WIND_CHANGE_MIN: float = 0.00
ATMO_WIND_CHANGE_MAX: float = 0.60
ATMO_ALTITUDE_MIN: float = 10.0
ATMO_ALTITUDE_MAX: float = 300.0
ATMO_SHADOW_STR_MIN: float = 0.0
ATMO_SHADOW_STR_MAX: float = 1.0
ATMO_WEIGHT_MIN: float = 0.0
ATMO_WEIGHT_MAX: float = 1.0


@dataclass(slots=True)
class AtmosphereProfile:
    """Mutable specification holding cloud, shadow, and wind rules."""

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
    wind_veer_rate: float
    wind_change_rate: float
    turbulence_speed: float
    moisture_scale: float
    moisture_seed: int
    moisture_weight: float
    uplift_weight: float

    def clone(self) -> "AtmosphereProfile":
        """Produces an independent duplicate of this configuration."""
        return AtmosphereProfile(
            profile_name=self.profile_name,
            clouds_enabled=self.clouds_enabled,
            cloud_shadows_enabled=self.cloud_shadows_enabled,
            cloud_sub_sample=self.cloud_sub_sample,
            cloud_scale=self.cloud_scale,
            cloud_octaves=self.cloud_octaves,
            cloud_coverage=self.cloud_coverage,
            cloud_sharpness=self.cloud_sharpness,
            cloud_opacity=self.cloud_opacity,
            cloud_shadow_strength=self.cloud_shadow_strength,
            cloud_altitude=self.cloud_altitude,
            cloud_self_shade=self.cloud_self_shade,
            wind_speed=self.wind_speed,
            wind_angle_deg=self.wind_angle_deg,
            wind_veer_rate=self.wind_veer_rate,
            wind_change_rate=self.wind_change_rate,
            turbulence_speed=self.turbulence_speed,
            moisture_scale=self.moisture_scale,
            moisture_seed=self.moisture_seed,
            moisture_weight=self.moisture_weight,
            uplift_weight=self.uplift_weight,
        )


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
        sub_smp = max(2, min(8, sub_raw))
        c_scale = max(
            ATMO_CLOUD_SCALE_MIN,
            min(
                ATMO_CLOUD_SCALE_MAX,
                float(p_data.get("cloud_scale", 420.0)),
            ),
        )
        c_oct = max(1, min(3, int(p_data.get("cloud_octaves", 2))))

        cov = max(
            ATMO_COVERAGE_MIN,
            min(ATMO_COVERAGE_MAX, float(p_data.get("cloud_coverage", 0.45))),
        )
        sharp = max(
            ATMO_SHARPNESS_MIN,
            min(ATMO_SHARPNESS_MAX, float(p_data.get("cloud_sharpness", 3.0))),
        )
        opac = max(
            ATMO_OPACITY_MIN,
            min(ATMO_OPACITY_MAX, float(p_data.get("cloud_opacity", 0.85))),
        )
        shd_str = max(
            ATMO_SHADOW_STR_MIN,
            min(
                ATMO_SHADOW_STR_MAX,
                float(p_data.get("cloud_shadow_strength", 0.55)),
            ),
        )
        alt = max(
            ATMO_ALTITUDE_MIN,
            min(ATMO_ALTITUDE_MAX, float(p_data.get("cloud_altitude", 85.0))),
        )
        self_sh = max(
            ATMO_SELF_SHADE_MIN,
            min(
                ATMO_SELF_SHADE_MAX,
                float(p_data.get("cloud_self_shade", 0.65)),
            ),
        )

        w_spd = max(
            ATMO_WIND_SPEED_MIN,
            min(ATMO_WIND_SPEED_MAX, float(p_data.get("wind_speed", 28.0))),
        )
        w_ang = float(p_data.get("wind_angle_deg", 35.0)) % 360.0
        w_veer = max(
            ATMO_WIND_VEER_MIN,
            min(ATMO_WIND_VEER_MAX, float(p_data.get("wind_veer_rate", 12.0))),
        )
        w_chng = max(
            ATMO_WIND_CHANGE_MIN,
            min(
                ATMO_WIND_CHANGE_MAX,
                float(p_data.get("wind_change_rate", 0.08)),
            ),
        )
        turb = max(0.0, float(p_data.get("turbulence_speed", 10.0)))

        m_scale = max(100.0, float(p_data.get("moisture_scale", 2200.0)))
        m_seed = int(p_data.get("moisture_seed", 707)) & 0xFFFFFFFF
        m_wt = max(
            ATMO_WEIGHT_MIN,
            min(ATMO_WEIGHT_MAX, float(p_data.get("moisture_weight", 0.25))),
        )
        u_wt = max(
            ATMO_WEIGHT_MIN,
            min(ATMO_WEIGHT_MAX, float(p_data.get("uplift_weight", 0.18))),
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
            wind_veer_rate=w_veer,
            wind_change_rate=w_chng,
            turbulence_speed=turb,
            moisture_scale=m_scale,
            moisture_seed=m_seed,
            moisture_weight=m_wt,
            uplift_weight=u_wt,
        )
