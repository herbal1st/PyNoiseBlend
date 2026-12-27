"""Self-contained JSON world serializer and loader for PyNoiseBlend."""

import json
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any, Dict, List
from utils.noise.noise_generator import NoiseProfile
from world.atmosphere.atmosphere_profile import AtmosphereProfile
from world.ocean.ocean_profile import OceanProfile

if TYPE_CHECKING:
    from studio.state import StudioState

SAVES_DIR: Path = Path(__file__).resolve().parents[1] / "saves"
SCHEMA_VERSION: int = 1
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_-]+")


def sanitize_save_name(raw_name: str) -> str:
    """Sanitizes user-entered save name into a safe file stem."""
    stem = raw_name.strip()
    if stem.lower().endswith(".json"):
        stem = stem[:-5]
    stem = stem.replace(" ", "_")
    return _SAFE_NAME_RE.sub("", stem)


def list_saves() -> List[str]:
    """Returns saved world stems sorted newest-modified first."""
    if not SAVES_DIR.exists():
        return []
    paths = list(SAVES_DIR.glob("*.json"))
    paths.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return [p.stem for p in paths]


def save_world(raw_name: str, state: "StudioState") -> str:
    """Serializes active studio and world state to saves/<name>.json."""
    clean_name = sanitize_save_name(raw_name)
    if not clean_name:
        raise ValueError("Save name cannot be empty.")

    SAVES_DIR.mkdir(parents=True, exist_ok=True)
    payload = _build_save_payload(state)
    out_path = SAVES_DIR / f"{clean_name}.json"

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return out_path.name


def load_world(raw_name: str, state: "StudioState") -> str:
    """Loads saves/<name>.json and applies it to active StudioState."""
    clean_name = sanitize_save_name(raw_name)
    in_path = SAVES_DIR / f"{clean_name}.json"

    with open(in_path, "r", encoding="utf-8") as f:
        payload: Dict[str, Any] = json.load(f)

    _apply_save_payload(payload, state)
    return in_path.name


def _build_save_payload(state: "StudioState") -> Dict[str, Any]:
    """Constructs self-contained JSON dictionary from StudioState."""
    strata = state.profiles.active_strata
    lp = state.profiles.active_lighting
    ap = state.profiles.active_atmosphere
    op = state.profiles.active_ocean

    base_prof = state.get_layer_profile(0)
    macro_prof = state.get_layer_profile(1)
    crust_prof = state.get_layer_profile(2)

    return {
        "version": SCHEMA_VERSION,
        "viewport": {
            "active_mode": state.active_mode,
            "cam_x": state.cam_x,
            "cam_y": state.cam_y,
            "palette_key": strata.profile_name,
            "is_inverted": state.is_inverted,
            "is_banded": state.is_banded,
            "tile_stepping_enabled": state.tile_stepping_enabled,
            "tile_size": state.tile_size,
            "chamfer_enabled": state.chamfer_enabled,
            "chamfer_ratio": state.chamfer_ratio,
            "net_enabled": state.net_enabled,
            "net_intervals": state.net_intervals,
            "net_line_width": state.net_line_width,
            "is_warped": state.is_warped,
        },
        "strata": {
            "profile_name": strata.profile_name,
            "keyframes": [
                [kf.elevation, kf.speed_multiplier, list(kf.color)]
                for kf in strata.keyframes
            ],
        },
        "formula": {
            "name": state.formula.name,
            "composite_index": state.composite_index,
            "preset_index_2d": state.preset_index_2d,
            "crust_budget": state.crust_budget,
            "relief_budget": state.relief_budget,
        },
        "waves": {
            "base_cycles": state.base_cycles,
            "relief_cycles": state.relief_cycles,
            "crust_cycles": state.crust_cycles,
            "base_offset_x": state.base_offset_x,
            "base_offset_y": state.base_offset_y,
            "relief_offset_x": state.relief_offset_x,
            "relief_offset_y": state.relief_offset_y,
            "crust_offset_x": state.crust_offset_x,
            "crust_offset_y": state.crust_offset_y,
        },
        "noise_mode": {
            "active_noise_key": state.profiles.active_noise.profile_name,
            "noise_offset_x": state.noise_offset_x,
            "noise_offset_y": state.noise_offset_y,
        },
        "world": {
            "world_profile_key": state.profiles.active_world.profile_name,
            "world_seed": state.world_seed,
            "world_base_profile_key": state.world_base_profile_key,
            "world_macro_profile_key": state.world_macro_profile_key,
            "world_crust_profile_key": state.world_crust_profile_key,
            "world_base_offset_x": state.world_base_offset_x,
            "world_base_offset_y": state.world_base_offset_y,
            "world_macro_offset_x": state.world_macro_offset_x,
            "world_macro_offset_y": state.world_macro_offset_y,
            "world_crust_offset_x": state.world_crust_offset_x,
            "world_crust_offset_y": state.world_crust_offset_y,
            "resolved_layers": {
                "base": _serialize_noise(base_prof) if base_prof else None,
                "relief": (
                    _serialize_noise(macro_prof) if macro_prof else None
                ),
                "crust": (
                    _serialize_noise(crust_prof) if crust_prof else None
                ),
            },
        },
        "lighting": {
            "profile_key": lp.profile_name,
            "world_source_index": state.light_world_source_index,
            "azimuth_deg": state.light_azimuth_deg,
            "altitude_deg": state.light_altitude_deg,
            "contrast": state.light_contrast,
            "shadow_intensity": state.light_shadow_intensity,
            "highlight_intensity": state.light_highlight_intensity,
            "ambient_ratio": state.light_ambient_ratio,
            "orbit_scale": state.light_orbit_scale,
            "day_cycle": state.light_day_cycle,
            "time_ratio": state.light_time_ratio,
            "exposure": state.light_exposure,
            "sub_sample": state.light_sub_sample,
            "ambient_keyframes": [list(kf) for kf in lp.ambient_keyframes],
            "preset_transforms": {
                k: list(v) for k, v in state.light_preset_transforms.items()
            },
        },
        "atmosphere": {
            "profile_key": ap.profile_name,
            "clouds_enabled": state.atmo_clouds_enabled,
            "shadows_enabled": state.atmo_shadows_enabled,
            "sub_sample": state.atmo_sub_sample,
            "cloud_scale": state.atmo_cloud_scale,
            "cloud_octaves": state.atmo_cloud_octaves,
            "coverage": state.atmo_coverage,
            "sharpness": state.atmo_sharpness,
            "opacity": state.atmo_opacity,
            "self_shade": state.atmo_self_shade,
            "wind_speed": state.atmo_wind_speed,
            "wind_angle_deg": state.atmo_wind_angle_deg,
            "wind_veer_rate": state.atmo_wind_veer_rate,
            "wind_change_rate": state.atmo_wind_change_rate,
            "altitude": state.atmo_altitude,
            "shadow_strength": state.atmo_shadow_strength,
            "moisture_weight": state.atmo_moisture_weight,
            "uplift_weight": state.atmo_uplift_weight,
            "moisture_scale": ap.moisture_scale,
            "moisture_seed": ap.moisture_seed,
            "turbulence_speed": ap.turbulence_speed,
        },
        "ocean": {
            "profile_key": op.profile_name,
            "clouds_preview": state.ocean_clouds_preview,
            "water_enabled": state.ocean_water_enabled,
            "sea_shade": state.ocean_sea_shade,
            "water_sub_sample": state.ocean_water_sub_sample,
            "water_level": state.ocean_water_level,
            "wave_speed": state.ocean_wave_speed,
            "foam_strength": state.ocean_foam_strength,
            "foam_width": state.ocean_foam_width,
            "surf_freq": state.ocean_surf_freq,
            "swash_width": state.ocean_swash_width,
            "swash_strength": state.ocean_swash_strength,
            "cloud_surf": state.ocean_cloud_surf,
        },
        "studio": {
            "working_noise": {
                k: _serialize_noise(v)
                for k, v in state.profiles.working_noise.items()
            },
            "working_atmosphere": {
                k: _serialize_atmo(v)
                for k, v in state.profiles.working_atmosphere.items()
            },
            "working_ocean": {
                k: _serialize_ocean(v)
                for k, v in state.profiles.working_ocean.items()
            },
        },
    }


def _apply_save_payload(
    payload: Dict[str, Any],
    state: "StudioState",
) -> None:
    """Restores StudioState and working presets from loaded JSON."""
    studio = payload["studio"]
    for key, raw_np in studio["working_noise"].items():
        if key in state.profiles.working_noise:
            state.profiles.working_noise[key] = _deserialize_noise(
                key, raw_np
            )
    for key, raw_ap in studio["working_atmosphere"].items():
        if key in state.profiles.working_atmosphere:
            state.profiles.working_atmosphere[key] = _deserialize_atmo(
                key, raw_ap
            )
    for key, raw_op in studio["working_ocean"].items():
        if key in state.profiles.working_ocean:
            state.profiles.working_ocean[key] = _deserialize_ocean(
                key, raw_op
            )

    vp = payload["viewport"]
    pal_key = vp["palette_key"]
    if pal_key in state.profiles.palette_keys:
        state.profiles.active_palette_index = (
            state.profiles.palette_keys.index(pal_key)
        )

    state.cam_x = float(vp["cam_x"])
    state.cam_y = float(vp["cam_y"])
    state.is_inverted = bool(vp["is_inverted"])
    state.is_banded = bool(vp["is_banded"])
    state.tile_stepping_enabled = bool(vp["tile_stepping_enabled"])
    state.tile_size = int(vp["tile_size"])
    state.chamfer_enabled = bool(vp["chamfer_enabled"])
    state.chamfer_ratio = float(vp["chamfer_ratio"])
    state.net_enabled = bool(vp["net_enabled"])
    state.net_intervals = float(vp["net_intervals"])
    state.net_line_width = float(vp["net_line_width"])
    state.is_warped = bool(vp["is_warped"])

    fm = payload["formula"]
    state.composite_index = int(fm["composite_index"])
    state.preset_index_2d = int(fm["preset_index_2d"])
    state.crust_budget = float(fm["crust_budget"])
    state.relief_budget = float(fm["relief_budget"])

    wv = payload["waves"]
    state.base_cycles = float(wv["base_cycles"])
    state.relief_cycles = float(wv["relief_cycles"])
    state.crust_cycles = float(wv["crust_cycles"])
    state.base_offset_x = float(wv["base_offset_x"])
    state.base_offset_y = float(wv["base_offset_y"])
    state.relief_offset_x = float(wv["relief_offset_x"])
    state.relief_offset_y = float(wv["relief_offset_y"])
    state.crust_offset_x = float(wv["crust_offset_x"])
    state.crust_offset_y = float(wv["crust_offset_y"])

    nm = payload["noise_mode"]
    n_key = nm["active_noise_key"]
    if n_key in state.profiles.noise_keys:
        state.profiles.active_noise_index = state.profiles.noise_keys.index(
            n_key
        )
    state.noise_offset_x = float(nm["noise_offset_x"])
    state.noise_offset_y = float(nm["noise_offset_y"])

    wd = payload["world"]
    w_key = wd["world_profile_key"]
    if w_key in state.profiles.world_keys:
        state.profiles.active_world_index = state.profiles.world_keys.index(
            w_key
        )
    state.world_seed = int(wd["world_seed"])
    state.world_base_profile_key = str(wd["world_base_profile_key"])
    state.world_macro_profile_key = str(wd["world_macro_profile_key"])
    state.world_crust_profile_key = str(wd["world_crust_profile_key"])
    state.world_base_offset_x = float(wd["world_base_offset_x"])
    state.world_base_offset_y = float(wd["world_base_offset_y"])
    state.world_macro_offset_x = float(wd["world_macro_offset_x"])
    state.world_macro_offset_y = float(wd["world_macro_offset_y"])
    state.world_crust_offset_x = float(wd["world_crust_offset_x"])
    state.world_crust_offset_y = float(wd["world_crust_offset_y"])

    lt = payload["lighting"]
    l_key = lt["profile_key"]
    if l_key in state.profiles.lighting_keys:
        state.profiles.active_lighting_index = (
            state.profiles.lighting_keys.index(l_key)
        )
    state.light_world_source_index = int(lt["world_source_index"])
    state.light_azimuth_deg = float(lt["azimuth_deg"])
    state.light_altitude_deg = float(lt["altitude_deg"])
    state.light_contrast = float(lt["contrast"])
    state.light_shadow_intensity = float(lt["shadow_intensity"])
    state.light_highlight_intensity = float(lt["highlight_intensity"])
    state.light_ambient_ratio = float(lt["ambient_ratio"])
    state.light_orbit_scale = float(lt["orbit_scale"])
    state.light_day_cycle = float(lt["day_cycle"])
    state.light_time_ratio = float(lt["time_ratio"])
    state.light_exposure = float(lt["exposure"])
    state.light_sub_sample = int(lt["sub_sample"])
    state.light_preset_transforms = {
        k: (float(v[0]), float(v[1]), float(v[2]))
        for k, v in lt["preset_transforms"].items()
    }

    at = payload["atmosphere"]
    a_key = at["profile_key"]
    if a_key in state.profiles.atmosphere_keys:
        state.profiles.active_atmosphere_index = (
            state.profiles.atmosphere_keys.index(a_key)
        )
    state.atmo_clouds_enabled = bool(at["clouds_enabled"])
    state.atmo_shadows_enabled = bool(at["shadows_enabled"])
    state.atmo_sub_sample = int(at["sub_sample"])
    state.atmo_cloud_scale = float(at["cloud_scale"])
    state.atmo_cloud_octaves = int(at["cloud_octaves"])
    state.atmo_coverage = float(at["coverage"])
    state.atmo_sharpness = float(at["sharpness"])
    state.atmo_opacity = float(at["opacity"])
    state.atmo_self_shade = float(at["self_shade"])
    state.atmo_wind_speed = float(at["wind_speed"])
    state.atmo_wind_angle_deg = float(at["wind_angle_deg"])
    state.atmo_wind_veer_rate = float(at["wind_veer_rate"])
    state.atmo_wind_change_rate = float(at["wind_change_rate"])
    state.atmo_altitude = float(at["altitude"])
    state.atmo_shadow_strength = float(at["shadow_strength"])
    state.atmo_moisture_weight = float(at["moisture_weight"])
    state.atmo_uplift_weight = float(at["uplift_weight"])

    oc = payload["ocean"]
    o_key = oc["profile_key"]
    if o_key in state.profiles.ocean_keys:
        state.profiles.active_ocean_index = state.profiles.ocean_keys.index(
            o_key
        )
    state.ocean_clouds_preview = bool(oc["clouds_preview"])
    state.ocean_water_enabled = bool(oc["water_enabled"])
    state.ocean_sea_shade = bool(oc["sea_shade"])
    state.ocean_water_sub_sample = int(oc["water_sub_sample"])
    state.ocean_water_level = float(oc["water_level"])
    state.ocean_wave_speed = float(oc["wave_speed"])
    state.ocean_foam_strength = float(oc["foam_strength"])
    state.ocean_foam_width = float(oc["foam_width"])
    state.ocean_surf_freq = float(oc["surf_freq"])
    state.ocean_swash_width = float(oc["swash_width"])
    state.ocean_swash_strength = float(oc["swash_strength"])
    state.ocean_cloud_surf = float(oc["cloud_surf"])

    state.sync_to_mode(int(vp["active_mode"]))
    state.light_time_dirty = True


def _serialize_noise(prof: NoiseProfile) -> Dict[str, Any]:
    """Converts a NoiseProfile into a JSON-serializable dictionary."""
    return {
        "noise_type": prof.noise_type,
        "seed": prof.seed,
        "scale": prof.scale,
        "octaves": prof.octaves,
        "decay": prof.decay,
        "lacunarity": prof.lacunarity,
        "sub_sample_factor": prof.sub_sample_factor,
    }


def _deserialize_noise(name: str, data: Dict[str, Any]) -> NoiseProfile:
    """Rebuilds a NoiseProfile from a JSON dictionary."""
    return NoiseProfile(
        profile_name=name,
        noise_type=str(data["noise_type"]),
        seed=int(data["seed"]),
        scale=float(data["scale"]),
        octaves=int(data["octaves"]),
        decay=float(data["decay"]),
        lacunarity=float(data["lacunarity"]),
        sub_sample_factor=int(data["sub_sample_factor"]),
    )


def _serialize_atmo(prof: AtmosphereProfile) -> Dict[str, Any]:
    """Converts an AtmosphereProfile into a JSON-serializable dict."""
    return {
        "clouds_enabled": prof.clouds_enabled,
        "cloud_shadows_enabled": prof.cloud_shadows_enabled,
        "cloud_sub_sample": prof.cloud_sub_sample,
        "cloud_scale": prof.cloud_scale,
        "cloud_octaves": prof.cloud_octaves,
        "cloud_coverage": prof.cloud_coverage,
        "cloud_sharpness": prof.cloud_sharpness,
        "cloud_opacity": prof.cloud_opacity,
        "cloud_shadow_strength": prof.cloud_shadow_strength,
        "cloud_altitude": prof.cloud_altitude,
        "cloud_self_shade": prof.cloud_self_shade,
        "wind_speed": prof.wind_speed,
        "wind_angle_deg": prof.wind_angle_deg,
        "wind_veer_rate": prof.wind_veer_rate,
        "wind_change_rate": prof.wind_change_rate,
        "turbulence_speed": prof.turbulence_speed,
        "moisture_scale": prof.moisture_scale,
        "moisture_seed": prof.moisture_seed,
        "moisture_weight": prof.moisture_weight,
        "uplift_weight": prof.uplift_weight,
    }


def _deserialize_atmo(
    name: str, data: Dict[str, Any]
) -> AtmosphereProfile:
    """Rebuilds an AtmosphereProfile from a JSON dictionary."""
    return AtmosphereProfile(
        profile_name=name,
        clouds_enabled=bool(data["clouds_enabled"]),
        cloud_shadows_enabled=bool(data["cloud_shadows_enabled"]),
        cloud_sub_sample=int(data["cloud_sub_sample"]),
        cloud_scale=float(data["cloud_scale"]),
        cloud_octaves=int(data["cloud_octaves"]),
        cloud_coverage=float(data["cloud_coverage"]),
        cloud_sharpness=float(data["cloud_sharpness"]),
        cloud_opacity=float(data["cloud_opacity"]),
        cloud_shadow_strength=float(data["cloud_shadow_strength"]),
        cloud_altitude=float(data["cloud_altitude"]),
        cloud_self_shade=float(data["cloud_self_shade"]),
        wind_speed=float(data["wind_speed"]),
        wind_angle_deg=float(data["wind_angle_deg"]),
        wind_veer_rate=float(data["wind_veer_rate"]),
        wind_change_rate=float(data["wind_change_rate"]),
        turbulence_speed=float(data["turbulence_speed"]),
        moisture_scale=float(data["moisture_scale"]),
        moisture_seed=int(data["moisture_seed"]),
        moisture_weight=float(data["moisture_weight"]),
        uplift_weight=float(data["uplift_weight"]),
    )


def _serialize_ocean(prof: OceanProfile) -> Dict[str, Any]:
    """Converts an OceanProfile into a JSON-serializable dictionary."""
    return {
        "water_enabled": prof.water_enabled,
        "water_sub_sample": prof.water_sub_sample,
        "water_level": prof.water_level,
        "wave_speed": prof.wave_speed,
        "shore_foam_width": prof.shore_foam_width,
        "shore_foam_strength": prof.shore_foam_strength,
        "shore_wave_freq": prof.shore_wave_freq,
        "shore_swash_width": prof.shore_swash_width,
        "shore_swash_strength": prof.shore_swash_strength,
        "cloud_surf_boost": prof.cloud_surf_boost,
    }


def _deserialize_ocean(name: str, data: Dict[str, Any]) -> OceanProfile:
    """Rebuilds an OceanProfile from a JSON dictionary."""
    return OceanProfile(
        profile_name=name,
        water_enabled=bool(data["water_enabled"]),
        water_sub_sample=int(data["water_sub_sample"]),
        water_level=float(data["water_level"]),
        wave_speed=float(data["wave_speed"]),
        shore_foam_width=float(data["shore_foam_width"]),
        shore_foam_strength=float(data["shore_foam_strength"]),
        shore_wave_freq=float(data["shore_wave_freq"]),
        shore_swash_width=float(data["shore_swash_width"]),
        shore_swash_strength=float(data["shore_swash_strength"]),
        cloud_surf_boost=float(data["cloud_surf_boost"]),
    )
