"""User-facing runtime, display, and profile settings for PyNoiseBlend."""

from typing import Tuple

# ------ Display & Resolution Settings ------
APP_TITLE: str = "PyNoiseBlend - Procedural Terrain Studio"  # title
SCREEN_WIDTH: int = 1440  # pixels
SCREEN_HEIGHT: int = 810  # pixels
FPS: int = 60  # hertz
BACKGROUND_COLOR: Tuple[int, int, int] = (255, 255, 255)  # rgb

# ------ Viewport & Stepping Modes ------
DEFAULT_VIEW_MODE: int = 1  # mode
DEFAULT_TILE_SIZE: int = 4  # pixels
MIN_TILE_SIZE: int = 4  # pixels
MAX_TILE_SIZE: int = 16  # pixels
WARP_FACTOR: float = 0.15  # fraction
DEFAULT_BANDED_PALETTE: bool = False  # toggle
DEFAULT_CHAMFER_ENABLED: bool = False  # toggle
DEFAULT_CHAMFER_RATIO: float = 0.29289  # fraction

# ------ Relief Net (Isoline) Settings ------
DEFAULT_NET_ENABLED: bool = False  # toggle
DEFAULT_NET_INTERVALS: float = 9.0  # intervals
DEFAULT_NET_LINE_WIDTH: float = 1.0  # pixels
COLOR_NET_BACKGROUND: Tuple[int, int, int] = (10, 12, 18)  # rgb

# ------ Initial Elevation & Wave Defaults ------
CRUST_BUDGET: float = 0.40  # fraction
RELIEF_BUDGET: float = 0.60  # fraction
DEFAULT_BASE_CYCLES: float = 6.0  # cycles
DEFAULT_RELIEF_CYCLES: float = 5.0  # cycles
DEFAULT_CRUST_CYCLES: float = 1.5  # cycles

# ------ Performance, Scrubbing & Navigation ------
SCRUB_SUB_SAMPLE_FACTOR: int = 4  # divider
SCRUB_SETTLE_DELAY: float = 0.15  # seconds
CHUNK_REFINE_BUDGET_PER_FRAME: int = 12  # chunks
ENABLE_SLOPE_GRADIENTS: bool = False  # toggle
TEST_PAN_SPEED: float = 400.0  # px/sec
MOUSE_ZOOM_SENSITIVITY: float = 0.005  # rate/px

# ------ Active Profile Selectors ------
ACTIVE_CHUNK_PROFILE: str = "PERFORMANT"  # profile
ACTIVE_WORLD_PROFILE: str = "SIMPLEX"  # profile
ACTIVE_LIGHTING_PROFILE: str = "DEFAULT"  # profile
ACTIVE_ATMOSPHERE_PROFILE: str = "CLEAR_SKIES"  # profile
ACTIVE_OCEAN_PROFILE: str = "CALM_COAST"  # profile
