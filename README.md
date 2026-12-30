```
 ____           __  __                              ____    ___                      __     
/\  _`\        /\ \/\ \          __                /\  _`\ /\_ \                    /\ \    
\ \ \L\ \__  __\ \ `\\ \    ___ /\_\    ____     __\ \ \L\ \//\ \      __    ___    \_\ \   
 \ \ ,__/\ \/\ \\ \ , ` \  / __`\/\ \  /',__\  /'__`\ \  _ <'\ \ \   /'__`\/' _ `\  /'_` \  
  \ \ \/\ \ \_\ \\ \ \`\ \/\ \L\ \ \ \/\__, `\/\  __/\ \ \L\ \\_\ \_/\  __//\ \/\ \/\ \L\ \ 
   \ \_\ \/`____ \\ \_\ \_\ \____/\ \_\/\____/\ \____\\ \____//\____\ \____\ \_\ \_\ \___,_\
    \/_/  `/___/> \\/_/\/_/\/___/  \/_/\/___/  \/____/ \/___/ \/____/\/____/\/_/\/_/\/__,_ /
             /\___/                                                                         
             \/__/                                                                                                                         
===============================================================================
                 PYNOISEBLEND - SYSTEM SPECIFICATIONS & GUIDE
===============================================================================

[!] CROSS-REFERENCE NOTICE:
    - For hardware constants, window settings, and tuning limits, refer
      to MANUAL.txt.
    - Recipes for spatial chunking, procedural noise, world builds, strata,
      solar lighting, atmosphere, and ocean presets contain dedicated legends
      directly inside their respective YAML files in profiles/.


[1.0 SYSTEM OVERVIEW & ARCHITECTURAL PHILOSOPHY]
-------------------------------------------------------------------------------
Core Philosophy: Sovereign Compute, Matrix-Isolated, Zero-Dependency.
Architecture   : PyNoiseBlend is an endless 2D procedural terrain generator
                 and interactive math studio built with vectorized NumPy array
                 math and hardware-accelerated SDL graphics via Pygame-ce.
                 It runs entirely on raw CPU math without heavy game engines
                 or compiled C++ extensions.

The Paradigm Shift: From Tile Grids to Continuous Heightfields
In traditional 2D game development, worlds are usually assembled from square
sprite tiles like plastic toy bricks (such as 16x16 or 32x32 pixel blocks).
Creating natural coastlines or organic winding ridges with bricks requires
complex corner-stamping rules and tedious edge-transition art.

PyNoiseBlend treats terrain as a smooth, continuous elevation landscape where
every single pixel holds an exact height between 0.0 (deep ocean trenches)
and 1.0 (highest mountain peaks):
                 h(x, y) in [0.0, 1.0]

Think of it like moving from a world built of toy blocks to a smooth,
infinitely zoomable topographical hiking map. Every pixel on screen is an exact
evaluation of procedural mathematical waves or fractal noise, painted through
smooth color look-up tables and razor-sharp elevation contour lines.

Key Architectural Pillars:
- Pre-Baked Raster Chunks: Recalculating procedural noise formulas for every
  screen pixel each frame would overwhelm any CPU. Instead, the world is cut
  into square patches called chunks (128x128 pixels). Each chunk computes its
  elevation math once, converts it into a display-ready picture in RAM, and
  stamps it onto the screen. When standing still or panning across loaded
  areas, procedural CPU workload drops to absolute zero.
- Zero-Copy Baking & Surface Pooling: Chunks paint their color pixels
  directly into display-ready SDL surfaces without intermediate byte copies.
  Changing palettes or toggling contour lines updates existing chunk surfaces
  in place, and unloaded chunks recycle their surfaces into a bounded pool for
  instant reuse during camera flight.
- Anchor-Locked Grid Snapping: When a camera moves by fractional amounts,
  neighboring chunks can round to different screen pixels, creating tiny
  1-pixel black cracks. PyNoiseBlend solves this by anchoring visible chunks to
  a single rounded top-left corner and stamping outward in whole pixels.
- Agnostic ChunkProvider Architecture: Memory management (ChunkManager) is
  completely separated from terrain mathematics via the ChunkProvider
  contract and a shared BaseChunkProvider. This makes it effortless to swap
  between raw noise, multi-layer worlds, or custom gameplay layers.
- Clean Controller Separation: Session data (StudioState), input event routing
  (InputHandler), wave math tuning (wave_tuner), matrix/world tuning
  (matrix_tuner), and UI table drawing (parameter_matrix) each live in
  focused, single-responsibility modules.
- Engine-Wide Live Session State Machine: Edits made to presets in Noise
  (Mode 3/4), Atmosphere (Mode 6), and Ocean (Mode 7) modify working copies
  in memory. You can freely cycle between presets without losing your edits,
  and tuning a noise preset in Mode 3 immediately updates any world layer using
  that preset in Mode 4, while your original YAML files on disk stay pristine.
- Interactive 2D Parameter Matrix Deck: Modes 3 and 4 feature an on-screen
  spreadsheet-style control deck exposing all noise settings (Profile, Scale,
  Octaves, Decay, Lacunarity, Sub-sampling, Seeds, and Elevation Budget) for
  live tuning.
- Direct Per-Layer Sub-Sampling Independence: Base Detail, Relief Multiplier,
  and Continental Crust maintain 100% independent control over coarse sampling
  dividers (1x, 2x, 4x, 8x). What you select in the matrix evaluates directly,
  without hidden global clamps or forced resolution floors.
- Unified Explicit Grid Sampling Policy: Noise sampling uses a clean,
  predictable contract. Functions request either a compact downsampled grid
  or a full-resolution upscaled surface directly via an explicit sub_factor
  parameter, eliminating ambiguous bypass flags or hidden overrides.
- Live Dynamic Elevation Budgeting (Zero-Clipping Invariant): The height split
  between broad tectonic foundation (Crust) and local mountain peaks (Relief)
  is live and interactive across Modes 1, 2, 4, and 5. Because Crust and Relief
  shares strictly sum to 1.0, mountain summits never hit a flat ceiling, and
  inland valleys stay naturally elevated above sea level.
- Two-Tier Scrubbing & Progressive Refinement: While dragging sliders or
  zooming scales, viewports switch temporarily to a fast, lightweight preview
  grid for fluid 60 FPS feedback. Once tuning stops, full detail snaps back,
  rebuilding chunks smoothly from the center outward under a frame budget.
- Discrete Single-Tap Input Separation: Step-based settings (Octaves, Profile,
  Sub-sampling, Seeds, Day Cycle, Lightmap Sub-Sample) advance strictly once
  per key tap or click, preventing keyboard auto-repeat floods from bogging
  down the CPU.
- Universal Mousewheel Scrubbing: All seven studio modes support mousewheel
  scrolling on the currently focused parameter or row. Discrete settings step
  by one increment, while continuous settings scale smoothly with live preview
  scrubbing. Holding [SHIFT] isolates the focused layer just like keyboard/drag
  shortcuts.
- Click-to-Type Seed Prompt: Clicking any seed cell (or pressing ENTER on it)
  opens direct numeric entry so you can type exact layer or world seeds on the
  fly.
- Color-Before-Expand Surface Scaling: Coarse preview grids and retro tiles are
  colored while small and stretched up by hardware scaling, avoiding millions
  of redundant per-pixel color lookups.
- Triple-Engine Procedural Suite: Supports Simplex, Perlin, and Value Noise,
  letting you trade organic flowing ridges for raw generation speed.
- 1-Pixel Gradient Halo & Dynamic Tile Halos: Chunks sample a 1-pixel border
  ring around their edges before measuring slopes (and scale border halos
  dynamically for thicker tiled contour lines), guaranteeing smooth lighting
  and unbroken contour lines across chunk borders with zero visible seams.
- Gradient-Normalized Screen-Space Isolines: Smooth Relief Net contour lines
  scale their height tolerance with local terrain slope steepness, keeping
  line thickness locked to exact screen pixels (DEFAULT_NET_LINE_WIDTH) on
  both vertical cliffs and flat plains.
- 1D Strata Color Look-Up Tables (LUTs): Color mapping is decoupled from math.
  Chunks pass heights through precomputed 1,024-slot color strips (like a fast
  paint-by-numbers index) in a single vectorized NumPy lookup (<0.1 ms).
- (N + 1) Fencepost Sub-Sampling: Evaluates coarse grids with one extra shared
  boundary point so neighboring chunks always agree on border heights across
  2x, 4x, and 8x downscaling dividers.
- Elliptical Streaming with Margin Clamping: Streams chunks in a screen-shaped
  ellipse with a safety buffer zone (hysteresis) so chunks do not flicker in
  and out of memory near edges, and widescreen corners never show gaps.
- Proportional Screen-Center Anchored Zoom: Zooming scales all active layers
  together while shifting offsets so terrain stays pinned to the screen
  center. A shared factor clamp stops zooming at the first layer boundary hit,
  preserving exact Base/Relief/Crust scale ratios at both zoom extremes.
- Deferred Slope Gradients: In Mode 4, WorldChunkProvider skips slope math
  (np.gradient) and its 1-pixel border halo unless lighting or tiled contour
  lines actually need them—reclaiming ~25-30% chunk bake speed.
- Strict 32-Bit Float Pipeline & In-Place Lightmaps: All noise engines,
  terrain formulas, cloud evaluation, coastal surf, and contour math stay
  strictly in 32-bit floats (float32) end-to-end without accidental 64-bit
  promotion, doubling SIMD vector throughput and halving memory bandwidth.
  Mode 5 computes 3D sunlight direction (compass azimuth + sun altitude),
  shadow/highlight intensities, adjustable neutral exposure, and sky tinting
  on a tunable lightmap grid (1x-16x) using reusable in-place scratch buffers
  (zero per-frame temporary array allocations), multiplying it over the screen
  in one pygame.BLEND_MULT pass. Unloaded chunk areas blend seamlessly with
  world-anchored slopes from the preview so shadows never slip during panning
  or live sun orbits.
- Living Atmosphere & Wind Dynamics (Mode 6):
  * Volumetric Clouds & Sub-Cell Shadows: Evaluates animated 1-3 octave clouds,
    sun-projected shadows, regional moisture, and smoothed terrain uplift on an
    independent sub-sampled grid (2x-8x). Uses fractional sub-cell bilinear
    interpolation so shadows glide smoothly during solar orbits without
    jumping. Cloud cores dynamically darken into deep slate-grey based on
    optical condensation thickness, keeping outer wisps white and sunlit.
  * Compass Wind Veering & Multi-Harmonic Drift: Supports signed continuous
    compass rotation (WIND VEER in deg/min) alongside a non-repeating
    multi-harmonic wind meander (WIND CHNG) that naturally alternates between
    calm steady periods and active weather shifts without distorting cloud
    shapes.
- Decoupled Ocean & Coastal Hydrology (Mode 7):
  * Dedicated Coastal Surf Engine: Completely decoupled into its own YAML
    presets (profiles/ocean.yaml) and mode, running on an independent divider
    (WATER SUB: 1x, 2x, 4x; default 2x). Surf math evaluates strictly on
    visible coastal pixels via masked index arrays, tapers waterline alpha to
    prevent stair-step edges, and slices/scales strictly within a tight
    coastal bounding box across all water resolutions (skipping empty land
    and deep-sea pixels).
  * Bi-Directional Storm-Surf Coupling: CLD SURF modulates surf width,
    brightness, and swash reach bi-directionally around the cloud field's
    midpoint—swelling breaking rollers under storm cores and calming bays
    under clear skies, remaining active even when visual clouds are toggled
    off in Mode 7.
  * Palette Inversion & Net Awareness: Automatically mirrors the shoreline
    depth band to [1.0 - water_level, 1.0] when color inversion ([I]) is
    active, and silences ocean waves while Relief Net ([N]) is active.


[2.0 PROCEDURAL GENERATION & MATHEMATICAL WAVE SYNTHESIS]
-------------------------------------------------------------------------------
The Continuous Noise Surface:
Mathematical 2D noise engines (utils/noise/) generate smooth, repeatable
pseudo-random patterns—similar to natural rolling clouds, marble grain, or
mountain ridgelines. Given any continuous (x, y) coordinate and an integer
seed, they return smooth values in [-1.0, 1.0] (which the engine normalizes
into [0.0, 1.0] for elevation mapping).

The Triple-Engine Procedural Suite:
PyNoiseBlend provides three distinct noise algorithms so you can trade visual
character for computational speed:

1. Vectorized 2D Simplex Noise (utils/noise/simplex.py):
   - Type    : Gradient Noise (directional slopes on a triangle lattice).
   - Visuals : Extremely organic, flowing, and free of square grid artifacts.
   - Use Case: High-detail base terrain, craggy ridges, and rolling hills where
               natural visual flow matters most.

2. Classical 2D Perlin Noise (utils/noise/perlin.py):
   - Type    : Gradient Noise (directional slopes on a square lattice).
   - Visuals : Classic smooth hills with balanced, gentle curvature.
   - Use Case: Traditional undulating landscapes and soft dune fields.

3. Vectorized 2D Value Noise (utils/noise/value.py):
   - Type    : Scalar Lattice Noise (direct height blending between corners).
   - Visuals : Softer, pillowed landmasses and broad plateaus.
   - Mechanism: Assigns random heights directly to grid corners using fast
               bitwise number scrambling (primes and XOR shifts), then blends
               smoothly.
   - Speed Win: By skipping gradient vector dot products and trigonometric
               tables, Value Noise runs noticeably faster on lower-power CPUs—
               ideal for broad continent foundations, weather, and macro
               relief layers.
   - Smooth Curve (C1 Continuity): Uses a 5th-degree Hermite polynomial curve
               u(t) = 6t^5 - 15t^4 + 10t^3 so slopes transition smoothly across
               grid cells with zero visible creases.

Fractal Brownian Motion (FBM) Coordinator (NoiseGenerator):
Layering multiple passes of noise (like adding fine rocky crags on top of big
hills) is handled in utils/noise/noise_generator.py:
- Profile Isolation  : NoiseGenerator clones its bound NoiseProfile on setup
                       and exposes sync_from_profile() so changes in the UI
                       reliably trigger seed and algorithm updates across both
                       Mode 3 and Mode 4 without cross-contaminating presets.
- Scale (Wavelength) : Width of terrain features in pixels. Updated in place
                       via set_scale() without rebuilding underlying tables.
- Spatial Offsets    : Per-layer (x, y) shifts updated via set_offset(),
                       allowing hills, relief, and continents to slide
                       independently or stay pinned during zooms.
- Octaves            : Number of progressively finer detail passes stacked on
                       top of each other (clamped safely between 1 and 6).
- Decay (Persistence): How quickly each finer detail pass shrinks in height
                       (clamped between 0.05 and 1.00).
- Lacunarity         : How tightly each finer pass shrinks in wavelength
                       (clamped between 1.00 and 4.00).
- Seed & Noise Type  : Updatable live at runtime; automatically rebuilds the
                       underlying permutation tables or hash seeds.
- Sub-Sample Factor  : Coarse sampling divider (1x, 2x, 4x, 8x). Callers can
                       explicitly request raw compact grids (upscale=False) or
                       full-resolution upscaled grids (upscale=True) using an
                       (N + 1) fencepost grid with smooth bilinear upscaling.
                       Tiled grid sampling aligns strictly to world tile
                       multiples and slices by sub-tile offsets for seamless
                       boundaries.

Multi-Layer Terrain Math & Dynamic Elevation Budgeting:
In real geography, mountain ranges rise atop broad tectonic plates, while
oceans and beaches stay flat and low. Simply multiplying noise layers together
causes a classic procedural bug: valleys inside high mountain ranges plunge all
the way down to sea level, punching unnatural holes through continents.

PyNoiseBlend solves this by dividing the [0.0, 1.0] elevation range into a
strict mathematical "Elevation Budget":
  Crust Budget (CB) + Relief Budget (RB) = 1.0   (e.g., 0.40 C / 0.60 R)

The Three-Layer Master Formula:
  Height = (CB * C) + (RB * B * ReliefEnvelope)

In Everyday Terms:
- Base Detail (B): The local topography—individual hills, valleys, and ridges.
- Relief Multiplier (R): A mid-scale envelope deciding where local hills swell
  into tall mountain ranges versus where they flatten into gentle plains.
- Continental Crust (C): The broad tectonic foundation lifting whole
  continents above water or dropping ocean basins.
- Live Interactive Control: You can adjust this split live in Modes 1, 2, 4,
  and 5. Shifting more budget to Crust lifts landmasses out of the sea for broad
  continents; shifting more budget to Relief plunges continents and makes
  towering island spires rise from the ocean.
- Zero-Clipping Guarantee: Because CB + RB always sums to 1.0, mountain summits
  never hit a flat ceiling, while inland valleys stay naturally elevated above
  sea level on high ground.

Two-Layer Formulas (Relief Silenced; Base + Crust Active):
To save ~33% calculation time on low-power hardware—or to craft cleaner terrain
shapes—the five 2-layer formulas silence the middle Relief layer (R) and pair
Base Detail (B) directly with Continental Crust (C). For example, Factored
Virtual Crust uses C to lift both the ground floor and mountain amplitude:
  Height = C * (CB + (RB * B))
When C is low, terrain drops into flat ocean basins. As C rises, both valley
floors and mountain peaks lift together—preventing sea-level cuts using only
two noise layers.

Decoupled Formula & World Build Architecture:
World recipes in profiles/world.yaml (loaded by WorldProfileLoader in
world/chunks/world_profile.py) act purely as initial noise-engine setups.
Mode 4 shares the active formula directly with Modes 1 and 2, so you can swap
any of the 11 formulas live ([F]) or switch noise builds ([TAB]) independently,
and even rebind individual layer presets directly inside the parameter deck.


[3.0 SPATIAL CHUNKING, ANCHOR SNAPPING & STREAMING HYSTERESIS]
-------------------------------------------------------------------------------
The Infinite World Dilemma:
A mathematical noise function extends infinitely in every direction, while RAM
and displays are finite. The engine cannot pre-compute an entire planet at
once, so it streams local patches on demand as the camera moves.

What a Chunk Is (world/chunks/chunk.py):
A chunk is a localized square patch of the continuous elevation surface:
- Stored at integer chunk grid coordinates (cx, cy).
- Default dimension: 128x128 pixels (configured in profiles/chunk.yaml).
- Holds the float32 elevation grid h, slope gradients (gx, gy), and the baked
  SDL image surface ready for instant screen stamping.

Zero-Copy Surface Baking & Recycled Surface Pool:
Creating and destroying SDL surfaces every time chunks scroll off-screen or
change colors wastes memory bandwidth. PyNoiseBlend eliminates that overhead:
- Direct Pixel Blits (BaseChunkProvider): Instead of serializing chunk pixels
  into temporary byte strings and converting surfaces twice, providers write
  color arrays directly into display-matched SDL surfaces via
  pygame.surfarray.blit_array.
- In-Place Palette & Net Rebakes: Pressing [C], [I], or [N] repaints each
  chunk's existing surface directly in RAM with zero new surface allocations.
- Bounded Surface Pool (ChunkManager): When chunks scroll beyond the unload
  boundary or flush after scrubbing, their surfaces return to a bounded pool
  (up to 256 surfaces) and are handed directly to incoming chunks on the same
  frame, dropping runtime panning allocations to near zero.

1-Pixel Halo & Deferred Slope Calculation:
To measure slope steepness accurately at a chunk's edge, pixels need to peek
one pixel across the boundary into the next chunk. When slope gradients
(ENABLE_SLOPE_GRADIENTS) or tiled contour lines are active, the provider
samples a border halo around the chunk (1px for slopes, or dynamically widened
for thick tiled contour lines), calculates slopes or edge crossings across the
padded grid, and trims the halo away—preventing lighting or contour seams.
When flat Mode 4 exploration has gradients deferred, this extra halo and
gradient math are skipped completely for faster chunk baking.

Anchor-Locked Grid Projection:
Floating-point camera positions can cause neighboring chunks to round to
slightly different screen pixels, creating thin 1-pixel black cracks.
ChunkManager avoids this by anchoring the visible grid to one rounded top-left
corner:
  anchor_x = round( center_x + (min_cx - focus_cx) * chunk_size )
  anchor_y = round( center_y + (min_cy - focus_cy) * chunk_size )
Every visible chunk stamps relative to this anchor in exact whole-pixel
strides, completely eliminating sub-pixel seams.

The Agnostic Provider Architecture (world/chunks/):
ChunkManager is purely a spatial memory and coordinate streaming engine:
- It has no knowledge of noise formulas, palettes, or biomes.
- When a chunk coordinate enters the load zone, ChunkManager delegates
  creation to an injected ChunkProvider.
- BaseChunkProvider (world/chunks/providers/base_chunk_provider.py) unifies
  shared LUT storage, visual mode settings, surface baking, and tile-contour
  halo cropping for both WorldChunkProvider (composite worlds) and
  NoiseChunkProvider (raw noise).
- Providers expose set_color_lut(), rebake_chunk_surface(), set_budget(), and
  sample_viewport_field() so color and budget changes instantly repaint cached
  chunks in RAM without recomputing underlying noise permutation tables.

Center-Outward Progressive Chunk Refinement (world/chunks/chunk_manager.py):
After live parameter edits end, rebuilding ~200 chunks in a single frame would
stall CPU caches. ChunkManager supports a per-frame budget (max_new_chunks):
- Missing chunks inside the load ellipse are sorted by distance from the camera
  center so the middle of the screen sharpens first and outer edges fill in
  smoothly over the next few frames.
- are_visible_chunks_loaded() lets the renderer retire the coarse preview
  underneath on the exact frame every visible chunk finishes baking.

Elliptical Streaming with Margin Clamping (world/chunks/chunk_manager.py):
Chunks load inside a screen-shaped ellipse centered on the camera:
- Corner Safety Clamp (load_margin >= 0.75): A square chunk's half-diagonal is
  ~0.7071 chunks. Clamping load_margin >= 0.75 guarantees every chunk touching a
  screen corner stays inside the load ellipse.
- Streaming Hysteresis (Buffer Zone): To keep chunks from flickering in and out
  of RAM when pacing back and forth near a border, the unload boundary is
  pushed farther out:
    eff_unload_margin = max(eff_load_margin + 0.25, unload_margin_chunks)

Additive Layer Seeding:
World builds combine the master world_seed with each noise layer's seed and
fixed layer offset:
  effective_seed = (world_seed + layer_seed + seed_offset) & 0xFFFFFFFF
Changing world_seed generates an entirely new planet while keeping hills,
macro relief, and continents uncorrelated—and preserves any manual spatial
offsets you dragged onto individual layers.


[4.0 SUB-SAMPLING, FENCEPOST RESAMPLING & INTERACTIVE SCRUBBING]
-------------------------------------------------------------------------------
The Computational Dilemma:
Evaluating multi-octave procedural noise for all pixels of a high-resolution
display on an unaccelerated CPU would drop real-time interactivity to a crawl.

Direct Per-Layer Sub-Sampling Independence:
Sub-sampling is controlled completely and independently per noise layer (1x,
2x, 4x, 8x via profiles/noise.yaml or live in the Mode 3/4 matrix deck):
- At 1x (Native): Evaluates all 16,384 points per 128x128 chunk.
- At 2x Downsampled: Evaluates 64x64 points (4,096 samples), cutting noise math
  by 75%.
- At 4x or 8x: Cuts math by 93%–98% before smoothly upscaling back to native
  chunk resolution.
- Smart Layer Transport: Fine local detail (Base) can run at 1x or 2x while
  broad macro layers (Relief at 4x, Crust at 8x) evaluate far fewer points and
  align cleanly onto the Base grid before the formula combines them.
- No Artificial Clamps: Layer sampling is never artificially clamped by hidden
  world floors or automated background latches. When you select 1x in the
  matrix deck, the engine evaluates at true 1x native resolution.

The Unified Explicit Grid Policy:
To ensure maximum code clarity and performance, NoiseGenerator avoids
conflicting parameter flags or hidden internal overrides:
- Clean Parameter Contract: NoiseGenerator.sample_grid accepts an explicit
  sub_factor (defaulting to the profile setting if omitted) and an explicit
  upscale boolean flag.
- Raw Compact Grids: When callers request upscale=False, the generator
  evaluates only the exact (N + 1) points needed and returns the raw compact
  array directly, avoiding redundant intermediate upscaling passes.
- Self-Contained Chunks: When callers request upscale=True, the generator
  computes the coarse points and smoothly upscales them to the target chunk
  dimensions using vectorized bilinear math in NumPy.
- Multi-Layer Coordination: WorldChunkProvider requests compact grids directly
  from each layer at sub_factor=1 for its target fencepost coordinates,
  aligning them seamlessly without needing bypass flags.

The (N + 1) Fencepost Rule:
Dividing a span into N intervals requires N + 1 boundary points (just like a
4-section fence needs 5 posts). If a 128px chunk only sampled 128 // 8 = 16
points, the final sample at x=120 would leave an 8-pixel gap before the next
chunk at x=128. Evaluating (chunk_size // sub_factor) + 1 points places Chunk
0's rightmost sample on the exact same coordinate as Chunk 1's leftmost sample,
sealing seams cleanly.

Zero-Dependency Vectorized Bilinear Resampler (utils/resampler.py):
Smoothly stretches coarse float32 elevation and slope arrays in pure NumPy
using a cached two-step ResamplePlan (blending horizontally first, then
vertically, with zero-allocation bilinear_resample_into() support).

Interactive Scrubbing & Settle-Debounce Pipeline (studio/state.py):
To keep live zooming, budget scrubbing, parameter dragging, and mousewheel
scrolling fluid while preserving crisp static quality:
- Active Scrubbing: Continuous tuning (Scale, Budget, Decay, Lacunarity,
  Azimuth, Altitude, Wind, Water Level, Swash) engages scrubbing mode and resets
  a short settle timer (SCRUB_SETTLE_DELAY). Plain camera panning (WASD or
  unmodified Left-Drag in Modes 3–7) never triggers scrubbing because cached
  chunks already pan at full FPS.
- Separate Animation Time Floor (app.py): Input/panning delta time is capped at
  0.05s (20 FPS) to prevent movement jumps, while simulation animation clocks
  (solar orbit, cloud drift, coastal waves) use a wider 0.10s (10 FPS) cap so
  animations maintain true real-world pacing during heavy 1x/2x resolution
  testing.
- Dampened Mouse Budget Dragging: Scrubbing the Crust/Relief budget uses a
  gentle, frame-safe sensitivity curve, preventing abrupt height jumps when
  frame pacing fluctuates on lower-spec hardware.
- Discrete Single-Tap Decoupling: Discrete settings (Octaves, Profile,
  Sub-sampling, Seeds, Day Cycle, Toggles) advance strictly one step per key tap,
  click, or mousewheel notch, forcing one clean rebuild without flooding CPU
  caches.
- Mode 2 Coarse Mesh Preview: Mode 2 drops temporarily to an endpoint-aligned
  (N + 1) scrub mesh. In color view, it colors the small grid first and lets
  SDL smoothscale stretch it; in Relief Net view, it draws crisp isolines
  using coarse-cell culling.
- Modes 3 through 7 Single-Pass Viewport Preview: Instead of rebuilding ~200
  chunks on every drag pixel or wheel notch, BaseChunkRenderer samples one
  compact screen-sized grid via provider.sample_viewport_field() (skipping
  per-chunk slope math) and records its world origin and sample spacing.
- Instant Mouse Release & Seamless Progressive Settle: Releasing a mouse drag
  settles immediately (and keyboard/wheel tuning settles after
  SCRUB_SETTLE_DELAY). Mode 2 snaps straight back to full detail; Modes 3–7
  flush stale chunks, keep the preview underneath as a camera-synced
  backdrop, and refill chunks from the center outward under the frame budget.

Stable True-Resolution Execution:
The engine operates without unexpected background downscaling latches. When
your computer experiences temporary background CPU load from multitasking,
the engine preserves your loaded chunks rather than purging them, ensuring
rock-solid visual consistency and predictable frame pacing.


[5.0 CONTINUOUS STRATA PALETTES & 1D TRANSFER LUTS]
-------------------------------------------------------------------------------
Decoupled Color Translation (profiles/strata.yaml):
Chunk generators know nothing about biomes or colors. They pass continuous
float32 heights through an injected 1,024-slot Look-Up Table (LUT), keeping
terrain math completely independent from visual styling.

Vectorized C-Speed Color Gathering:
Instead of slow branching if/else chains per pixel, NumPy paints an entire
elevation array in one fast lookup:
  indices = clip(h * 1023.0, 0, 1023).astype(int32)
  rgb_buffer = strata_lut[indices]

Soft Transition Bandwidths:
Between elevation keyframes (such as Shallow Water at 0.145 to Wet Sand at
0.150 and Dry Sand at 0.180), colors blend smoothly across the 1,024 slots.
Repeating a color across two thresholds creates flat plateau color bands.

Continuous Terrain Speed Multipliers:
Each StrataProfile also compiles a 1,024-slot float32 speed_lut alongside its
color ramp so future gameplay movement can smoothly slow down in water or
thick forests without hard tile edges.

Unified Built-In Diagnostic Suite:
StrataLoader bakes four scientific heatmaps before loading YAML biomes:
- GREYSCALE : Linear monochrome mathematical baseline.
- MAGMA     : Perceptually uniform ramp (black through violet to pale yellow).
- TURBO     : High-contrast rainbow palette exposing subtle wave creases.
- VIRIDIS   : Perceptually uniform blue-to-yellow scientific palette.

Dynamic Color Inversion (Key [I]):
Every palette—built-in heatmaps and YAML biomes alike—pre-bakes both its
normal color_lut and its reversed inverted_lut once at load time. Pressing
[I] swaps the active table instantaneously with zero runtime re-baking,
turning Greyscale into a negative view or flipping ocean/mountain polarity.

Stepped Banded Palettes (Key [G]):
Pressing [G] switches between smooth linear color gradients and crisp, flat
elevation bands without changing profiles/strata.yaml. At startup, StrataLoader
pre-bakes band_lut and inverted_band_lut by stretching each keyframe color to
the exact midpoint between neighboring thresholds, merging consecutive
identical colors into a single canonical band ID. This produces sharp
topographical color bands in smooth view and guarantees matching neighbor
colors for Tile Corner Chamfering ([T]).


[6.0 THE UNIFIED TERRAIN STUDIO & INSPECTION SUITE]
-------------------------------------------------------------------------------
PyNoiseBlend includes a seven-mode interactive workbench under studio/:

The Modular Studio Architecture (studio/):
- Session State Store (state.py): Coordinates shared formulas, budgets,
  palettes, camera coordinates, active mode flags, scrub timers, lighting
  overrides, working atmosphere/ocean values, and the seed typing buffer.
- Profile Registry (profile_registry.py): Loads all YAML presets (Chunk,
  Noise, World, Strata, Lighting, Atmosphere, Ocean), maintains working clones
  in memory so disk files stay pristine, and handles preset cycling/resets.
- Save/Load Modal & World Serializer (modal_controller.py,
  renderers/save_load_modal.py, world/world_serializer.py): Provides a
  centered [Ctrl+S] / [Ctrl+L] modal popup, a top-right [ SAVE ] [ LOAD ]
  quick-access dock, and a centered confirmation toast. Saves worlds as
  self-contained JSON files (saves/*.json) containing resolved terrain, strata
  keyframes, lighting, atmosphere, ocean, and studio presets—allowing future
  standalone players to load worlds with zero PyYAML or profiles/ dependency.
  Solar, cloud, and ocean animations pause cleanly while the modal is open.
- Studio Theme (theme.py): Holds internal UI colors for HUD cards, borders,
  selection highlights, and 1D oscilloscope plots.
- Mode Tuners (studio/tuners/):
  * wave_tuner.py isolates Mode 1/2 channel validity, focus cycling (UP/DOWN
    for rows, SHIFT+UP/DOWN for channels), wave offset shifting, and cycle
    frequency scaling with 2D center anchoring.
  * matrix_tuner.py isolates Mode 3/4 row/column navigation, world-layer
    offset shifting, parameter stepping, camera-anchored proportional scale
    math, dynamic budget scrubbing, and noise/world resets.
  * lighting_tuner.py (Mode 5), atmosphere_tuner.py (Mode 6), and
    ocean_tuner.py (Mode 7) own their Control Deck row schemas, discrete
    stepping, continuous scrubbing, and safety bounds, sharing common helpers
    via deck_helpers.py.
- Input Router (input_handler.py): Pure Pygame event polling, mouse drag
  tracking, wheel routing, clickable footer mode tabs, and held-key handling
  delegating to the tuners.

Shared Base & Chunk Renderers (studio/renderers/):
- BaseRenderer (base_renderer.py): Provides shared monospace typography, a
  bounded OrderedDict LRU text-surface cache (render_text_cached), a shared
  translucent SRCALPHA surface cache (get_translucent_surface) reused across
  HUD cards, Control Decks, the Parameter Matrix, and the Save/Load modal
  (eliminating per-frame font rasterization and alpha surface allocations for
  static or unchanged labels), and the adaptive studio footer (2-line shortcut
  bar in Modes 1-2, 3-line navigation/editing dock in Modes 3-7).
- BaseChunkRenderer (base_chunk_renderer.py): Extends BaseRenderer for Modes
  3, 4, 5, 6, and 7, managing coarse live previews, culled isoline previews,
  world-locked tile previews, world-origin tracking for hybrid lighting, and
  progressive center-outward chunk refinement.
- BaseWorldLightingRenderer (base_world_lighting_renderer.py): Extends
  BaseChunkRenderer for Modes 5–7, unifying world-source switching (Mode 4
  live vs. world.yaml builds), solar orbit clock updates, RGBA overlay scaling,
  and Control Deck table rendering.
- Parameter Matrix Deck (parameter_matrix.py): Standalone UI renderer drawing
  the interactive multi-column parameter spreadsheet (also using a cached
  translucent backdrop) and registering cell and tab click hitboxes.

The 7 Studio Viewports (studio/renderers/):

1. Mode 1: 1D Wave Oscilloscope (renderer_1d.py):
   - Four vertically stacked signal plots: Base Detail D(x), Relief Multiplier
     M(x), Continental Crust C(x), and Composite Result (Panel 4).
   - Dirty-Frame Surface Cache: Rebuilds the oscilloscope surface only when
     state changes (needs_rebuild_1d), reducing idle frames to a single blit.
   - Smart Layer Silencing: On 2-layer formulas, Panel 2 (Relief) is silenced
     with a flat zero baseline while Panel 3 (Crust) remains active.
   - Direct Panel Selection & Mousewheel: Click any active Panel 1-4 (or cycle
     with UP/DOWN) to focus its top-left title card. Use Left/Right, RMB drag,
     or Mousewheel to scale cycles proportionally across all layers (or hold
     SHIFT to isolate the focused panel). Selecting Panel 4 tunes the dynamic
     elevation budget: BUDGET: [ 0.40 C / 0.60 R ].
   - In-Place Hypsometric Fill & Vector Trace: Standard mode paints vertical
     LUT color columns directly into the cached surface using reusable scratch
     buffers; Net mode paints a multi-colored curve in one vectorized NumPy
     surfarray pass with zero temporary surface allocations.

2. Mode 2: 2D Spatial Synthesizer (renderer_2d_synth.py):
   - Projects the three mathematical wave roles onto a 16:9 2D canvas:
       * Base Detail (B)      : Vertical stripes along X (screen-centered).
       * Relief Multiplier (R): Horizontal bands along Y (screen-centered;
                                silenced on 2-layer formulas).
       * Continental Crust (C): Concentric radial dome/pond centered at
                                (0.5 + crust_offset_x, 0.5 + crust_offset_y).
   - Config-Driven Tile Meshes: Pre-builds coarse tile meshes dynamically from
     MIN_TILE_SIZE to MAX_TILE_SIZE (4px, 8px, 16px) so retro stepping and
     tile contour nets evaluate only one point per block.
   - Dynamic Spatial Perspective (Key [P], Mode 2 only):
     Toggles how active waves map across 2D coordinates:
       * RADIAL Perspective (Default): Concentric radial island/pond dome.
       * WARPED Perspective: Shears Base coordinates horizontally, bending
         straight stripes into winding mountain ranges.
   - Dual-Row Channel & Budget Deck:
     * UP / DOWN: Switches focus between the top Channel strip and the bottom
       Elevation Budget line: BUDGET : [ 0.40 C / 0.60 R ], framing the active
       B/R/C channel or Budget cell in blue and cyan.
     * SHIFT + UP / DOWN: Cycles horizontal channel focus across Base, Relief,
       and Crust layers.
     * Wheel / Drag / Arrows: Scales cycles across active layers (or focused
       layer with SHIFT), stopping together at the first layer limit hit.

3. Mode 3: Raw Noise Inspector (renderer_noise.py):
   - Streams isolated noise builds from profiles/noise.yaml via ChunkManager.
   - Interactive Parameter Matrix Deck: Displays a streamlined single-column
     table exposing Profile, Scale, Octaves, Persist (Decay), Lacunarity,
     Sub-sampling, and Seed for the active raw noise engine.
   - Mousewheel & Hotkeys: Scroll or click to step discrete settings (Profile,
     Octaves, Sub-Sample), scale continuous settings, or click/type seeds.
   - Live Session Propagation: Edits made to noise profiles in Mode 3 mutate
     working copies in memory and immediately reflect across any Mode 4 layers
     using that profile.

4. Mode 4: Composite World Explorer (renderer_world.py):
   - Streams infinite procedural worlds driven by the active formula ([F]) from
     FORMULA_CATALOG and the active world/noise builds ([TAB]).
   - Interactive 3-Column Parameter Matrix Deck:
     * Columns: BASE (D), RELIEF (M), and CRUST (C).
     * Middle column (RELIEF) automatically dims and shows [ Silenced ] when
       a 2-layer formula is selected.
     * Rows: PROFILE, SCALE, OCTAVES, PERSIST, LACUNARITY, SUB-SAMPLE, SEED,
       WORLD (world.yaml build selector), WORLD SEED, and the master base row
       BUDGET: [ 0.40 C / 0.60 R ].
   - Profile Rebinding: Click or scroll PROFILE in any column to swap which
     noise preset drives that specific layer (e.g. swap Crust from Simplex to
     Value noise).
   - Proportional All-Layer Zoom: Right-dragging, holding Left/Right, or
     scrolling mousewheel on the SCALE row without Shift scales Base, Relief,
     and Crust simultaneously around the camera center, stopping together at
     the first scale limit hit. Holding [SHIFT] scales only the focused column.
   - Master Elevation Budget: Scrubbing or scrolling the bottom BUDGET row
     shifts tectonic crust height versus mountain relief across the planet live.

5. Mode 5: Solar Lighting Studio (renderer_lighting.py):
   - Inherits your live Mode 4 workspace (LIVE, or the active <save_name> when
     a save is loaded) by default—or lets you compare the baseline world.yaml
     builds (SIMPLEX, PERLIN, PERFORMANT) directly via [TAB / SHIFT + TAB]—
     using its own gradient-enabled ChunkManager (compute_gradients=True) so
     Mode 4 continues to skip slope math when not in lighting view.
   - Evaluates hillshading on a tunable screen-relative lightmap divider
     (LM SUB-SMP: 1x, 2x, 4x, 8x, 16x). In Tile Mode ([SPACE]), switches to
     exact 1:1 tile-centroid lighting with nearest-neighbor scaling so every
     tile is cleanly flat-shaded with zero stripes.
   - Hybrid Gradient Sampling During Refinement: While actively scrubbing
     Scale or Budget, slopes are computed straight from the compact scrub
     preview heightfield. Once you stop scaling and chunks progressively rebuild
     from the center outward, ViewportHeightSampler fills loaded regions with
     crisp chunk slopes and seamlessly pulls world-anchored scrub slopes for any
     unloaded outer chunks.
   - Solar Control Deck: 15-row interactive deck exposing Preset, World, Scale,
     Sun Azimuth (0-360 deg), Sun Altitude (0-90 deg), Hillshade Contrast,
     Shadow Intensity (0-255), Highlight Intensity (0-255), Ambient Ratio, Orbit
     Speed (PAUSED to 4.0x), Day Cycle Duration (STATIC 0.0s or 10.0-300.0s),
     Time-of-Day, Exposure, Lightmap Sub-Sample, and master Elevation Budget.
     All rows support discrete stepping, dragging, or mousewheel scrolling.

6. Mode 6: Atmosphere & Weather Studio (renderer_atmosphere.py):
   - Builds on Mode 5's terrain streaming and 3D solar lighting with animated
     volumetric clouds, sub-cell shadows, and dynamic wind physics.
   - Volumetric Clouds & Sub-Cell Shadows (world/atmosphere/cloud_engine.py):
     Evaluates 1-3 octave Value Noise with secondary morphing turbulence. Cloud
     cores darken into deep slate-grey based on optical thickness, keeping
     outer wisps bright and sunlit. Shadows use fractional sub-cell bilinear
     interpolation to glide smoothly across the ground during solar orbits
     without stepping artifacts.
   - Wind Veering & Multi-Harmonic Drift: WIND VEER rotates WIND ANG smoothly
     in real time (degrees per minute, positive or negative), while WIND CHNG
     drives an incommensurate multi-harmonic meander for organic calm/active
     weather cycles.
   - Regional Moisture & Mountain Uplift: Combines a static macro moisture field
     with a block-smoothed terrain halo so clouds naturally gather over humid
     basins and high mountain ranges. Note: Uplift reads the raw heightfield
     directly, so toggling color inversion ([I]) causes clouds to gather
     over inverted basins and valleys.
   - Atmosphere Control Deck: Focused 22-row interactive deck exposing Preset,
     World, Scale, Sub-Sample, Clouds, Shadows, Cloud Scale, Octaves, Coverage,
     Sharpness, Opacity, Self-Shade, Wind Speed, Wind Angle, Wind Veer, Wind
     Change, Altitude, Shadow Strength, Moisture, Uplift, Orbit Speed, and
     Time/Day. All edits persist per preset in memory during the session.

7. Mode 7: Ocean & Coastal Hydrology Studio (renderer_ocean.py):
   - Dedicated coastal surf workbench powered by profiles/ocean.yaml and
     world/ocean/water_engine.py, sharing live terrain, 3D solar lighting, and
     Mode 6's CloudEngine instance.
   - Decoupled Coastal Surf Engine: Renders breaking surf on its own
     independent divider (WATER SUB: 1x, 2x, 4x). Evaluates only coastal
     pixels using masked index arrays, fades waterline alpha smoothly to
     prevent stair-stepping, and uses tight coastal bounding-box slicing
     (with 1-cell padding in smooth mode to keep scaled edges clean) across
     all water resolutions and Tile Mode.
   - Smooth Sea Shading & Cloud Preview: SEA SHADE toggles underwater terrain
     hillshading (OFF by default, smoothly flattening terrain slopes below
     Water Level while keeping day/night ambient tinting and cloud shadows).
     CLOUDS toggles visible cloud/shadow compositing on or off, while CLD SURF
     remains active to amplify surf under storms and calm clear bays.
   - Palette Inversion & Net Awareness: Mirrors water depth evaluation to
     [1.0 - water_level, 1.0] when palette inversion ([I]) is toggled on, and
     silences waves automatically in Relief Net ([N]) mode.
   - Ocean Control Deck: Clean 17-row interactive deck exposing Preset, World,
     Scale, Clouds Preview, Water, Sea Shade, Water Sub-Sample, Water Level,
     Wave Speed, Foam Strength, Foam Width, Surf Frequency, Swash Width, Swash
     Strength, Cloud Surf Boost, Orbit Speed, and Time/Day.


[7.0 GLOBAL TILE STEPPING & COARSE CENTROID EVALUATION]
-------------------------------------------------------------------------------
Pressing [SPACE] and [SHIFT + SPACE] cycles terrain through a power-of-two tile
quantization ring across all seven modes:
    OFF (Smooth) -> 4px -> 8px -> 16px -> OFF

Coarse Centroid Grid Evaluation (Up to 98% Less Math):
Instead of evaluating every pixel and rounding afterward, tile mode evaluates
waves or noise strictly at the center point of each tile block (for example,
64 points per 128x128 chunk at 16px tiles instead of 16,384). In Mode 2 and
Modes 3–7 scrubbing previews, the tiny tile array is colored directly and
stretched in SDL via pygame.transform.scale(), keeping zooming and panning
fluid.

Global World-Space Tile Anchoring & Sub-Tile Halo Alignment:
In streaming Modes 3 through 7, tile coordinates snap strictly to global
multiples of tile_size:
    snapped = (floor(world_coord / tile_size) + 0.5) * tile_size
When chunks request an outer halo (such as wx - halo) for seamless edge
contours, tiled grid evaluation aligns blocks to global tile boundaries and
slices by the exact sub-tile remainder, keeping retro pixel blocks and chunk
seams locked cleanly to world coordinates during panning with zero jitter.

Tile Corner Chamfering (Key [T], Keys [, / .], core/chamfer_engine.py):
When Tile Stepping ([SPACE]), Banded Palette Mode ([G]), and standard non-Net
view are active, pressing [T] rounds sharp tile corners with 45-degree
triangular chamfers (defaulting to a regular-octagon ratio of 0.29289, clamped
between 1px and 0.5x tile_size). Holding [,] or [.] continuously shrinks or
grows the bevel ratio live at runtime within [0.01, 0.50] (always preserving
at least a 1-pixel chamfer), engaging fast live scrubbing and settling back
to crisp chunks on release. To stay fast even at 4px tiles, ChamferEngine
caches 4 tiny (d x d) boolean triangle masks per bevel size and writes
neighbor band colors directly into a zero-copy 5D surfarray tile-block view
in four vectorized NumPy passes—with zero Python loops or individual stamp
blits. Each corner checks its own 2x2 diagonal neighbors using canonical band
IDs so diagonal ridges bridge cleanly without pinwheel artifacts.


[8.0 SHARED TOPOGRAPHICAL RELIEF NET (ISOLINE ENGINE)]
-------------------------------------------------------------------------------
Pressing [N] toggles Topographical Relief Net mode across Modes 1 through 7:
- In 1D: Replaces solid vertical color fills with a multi-colored trace curve.
- In 2D and Modes 3–7: Switches raster terrain to a dark slate blueprint
  contour map drawn with elevation isoline bands (like a hiking map).

The Multi-Kernel Evaluation Engine (core/contour_engine.py):
- Gradient-Normalized Screen-Space Line Width (Settled Smooth Mode):
  Previously, checking a fixed elevation window caused contour bands to swell
  into thick blobs on flat ground and pinch thin on steep cliffs. Now,
  tolerance scales directly with local slope steepness:
    tolerance = (line_width * 0.5) * ||grad(h)|| * intervals
  This produces crisp, uniform lines measured in exact screen pixels
  (DEFAULT_NET_LINE_WIDTH) everywhere, while skipping completely flat plains.
- Coarse-Cell Culled Kernel (Smooth Live Scrubbing Mode): Inspects the 4
  corners of each 4x coarse grid cell first and skips the ~80–90% of cells that
  do not cross a contour line. Only active cells are interpolated at full
  screen resolution, applying the same slope-normalized pixel width during
  live scrubbing.
- Full-Res Discrete Tile Mode: Checks cardinal neighbor elevation crossings
  across a dynamically sized pixel halo so tiled chunks draw seamless step
  outlines widened to DEFAULT_NET_LINE_WIDTH (clamped to tile_size) without
  gaps along chunk borders. Toggling Net or changing palettes while tile
  stepping is active triggers a fast halo-aware chunk refresh.
- Tiled Edge Preview Kernel (draw_tile_contour_edges_to_surface): Computes
  directional vertical and horizontal tile-crossing edges directly from compact
  grids via bake_tile_contour_edges and stamps widened slices through one
  shared helper for instant Mode 2 and Modes 3–7 scrubbing previews.


[9.0 FORMULA CATALOG & 2D PRESETS]
-------------------------------------------------------------------------------
The studio synchronizes mathematical formulas across Modes 1, 2, and 4:

MODE 1 & MODE 4 CATALOG (11 Composite Formulas):
-------------------------------------------------------------------------------
Three-Layer Formulas (Base + Relief + Crust Active):
    - Master 3-Layer Budgeting   : Additive tectonic crust + modulated relief.
    - Global Envelope Factor     : Overall relief scaling of crust and base.
    - Volcanic Island Override   : Heavy crust dome with dual-stage detail.
    - Inverse Crust Bypass       : Shoreline bypass preserving low relief.
    - Dynamic Lerp / Morph       : Smooth linear blend between crust and base.
    - Tectonic Subduction Belt   : Squared crust basin with ridge clamping.

Two-Layer Formulas (Relief Multiplier Silenced; Base + Crust Active):
    - Factored Virtual Crust     : Continental crust drives floor and peaks.
    - Tibetan High Plateau       : High plateau floor with sine-wave valleys.
    - Razor Ridge / Granite Peaks: Squared base ridges sharpened by crust.
    - Inverted Canyonlands       : Inverted crust carving steep ravines.
    - Soft Natural Saturation    : Hyperbolic tangent organic compression.


MODE 2 CATALOG (14 Streamlined Presets):
-------------------------------------------------------------------------------
Mode 2 includes three isolated Solo geometry tracks plus the 11 composites:
    - Presets 1 to 3  : Solo Components (Vertical Base D(x), Horizontal
                        Relief M(y), and Radial Continental Crust C(r)).
    - Presets 4 to 9  : 3-Layer Composite Series (Master Budgeting, Global
                        Envelope, Volcanic Island, Inverse Bypass, Dynamic
                        Lerp, and Tectonic Subduction).
    - Presets 10 to 14: 2-Layer Series (Virtual Crust, Tibetan Plateau, Razor
                        Ridge, Inverted Canyonlands, Soft Saturation; toggled
                        via [P] between Radial and Warped views).


[10.0 CONTROLS & KEYBOARD / MOUSE SHORTCUTS]
-------------------------------------------------------------------------------
Universal Rule: Unmodified drags, arrows, and mousewheel inputs affect ALL
active layers together; holding [SHIFT] isolates ONLY the currently focused
layer or panel. Dragging Right with RMB, holding Right Arrow, or scrolling
Wheel UP zooms IN (larger features / higher values), while dragging Left,
holding Left Arrow, or scrolling Wheel DOWN zooms OUT (denser features / lower
values). Left-drag panning and layer shifting stay unchanged.

VIEWPORT & GENERAL NAVIGATION:
-------------------------------------------------------------------------------
    1 - 7               : Switch Viewport Mode (or Left-Click footer tabs):
                            [1] 1D Wave Oscilloscope
                            [2] 2D Spatial Synthesizer
                            [3] Raw Noise Inspector
                            [4] Endless World Explorer
                            [5] Solar Lighting Studio
                            [6] Atmosphere & Weather Studio
                            [7] Ocean & Coastal Hydrology Studio

    F / SHIFT + F       : Cycle active mathematical formula forward / backward
                          (Modes 1, 2, and 4; automatically dims silenced
                          layers in Mode 4 matrix).

    TAB / SHIFT + TAB   : Cycle active World Build / Source forward / backward
                          across Modes 4, 5, 6, and 7 (Mode 4 workspace /
                          active save vs. world.yaml baseline presets).

    B / SHIFT + B       : Cycle active Noise Profile (Mode 3), Solar Lighting
                          Preset (Mode 5), Atmosphere Preset (Mode 6), or Ocean
                          Preset (Mode 7).

    Ctrl+S / Ctrl+L     : Open Save World / Load World modal popup (also
                          accessible via top-right [ SAVE ] [ LOAD ] buttons).

    WASD                : Pan camera smoothly across terrain (Modes 3 - 7).

    BACKSPACE / HOME    : Instantly snap camera coordinates back to origin
                          (0.0, 0.0) in any mode without resetting parameters.

    UP / DOWN           : Cycle active wave panel/channel focus (Modes 1 & 2)
                          or move parameter deck row (Modes 3 - 7).

    SHIFT + UP / DOWN   : Cycle layer channels (Mode 2) or layer columns (Mode 4).

    MOUSEWHEEL          : Scales or steps the focused parameter or layer across
                          all 7 modes. Automatically engages live scrubbing for
                          continuous parameters and settles when scrolling stops.
                          (With [SHIFT]: isolates only the focused layer in
                          Modes 1, 2, and 4).

    SPACE / SHIFT+SPACE : Step tile size coarser / finer (OFF -> 4 -> 8 -> 16).
    T                   : Toggle Tile Corner Chamfering (active in Tile Mode
                          when Banded Mode [G] is on and Net [N] is off).
    , / .               : Continuously shrink / grow Tile Corner Chamfer bevel
                          ratio while Chamfering ([T]) is active (min 1px).

    C / SHIFT + C       : Cycle active color palette forward / backward.

    G                   : Toggle Stepped Banded Palette mode on/off.
    I                   : Toggle palette color inversion on/off (also mirrors
                          the ocean waterline depth band in Mode 7).
    P                   : Toggle spatial perspective (Mode 2 only: Radial/Warped).
    N                   : Toggle Topographical Relief Net / 1D Vector trace
                          (automatically silences ocean waves in Mode 7).

    R                   : Reset active mode's parameters back to defaults while
                          preserving your current camera coordinates (cam_x,
                          cam_y). Resets in Modes 5, 6, and 7 are strictly
                          isolated from one another and preserve Mode 4 terrain.
    SHIFT + R           : Reset ONLY the focused layer or active preset back
                          to baseline defaults.

    ESCAPE / CLOSE      : Clean application shutdown (or cancels modal/seed).


MATRIX DECK CONTROLS (MODES 3 & 4):
-------------------------------------------------------------------------------
    UP / DOWN           : Move row focus across parameters:
                          Profile -> Scale -> Octaves -> Persist ->
                          Lacunarity -> Sub-Sample -> Seed ->
                          World (Mode 4) -> World Seed (Mode 4) -> Budget (4).

    SHIFT + UP / DOWN   : Move column focus between layers in Mode 4:
                          [ BASE (D) | RELIEF (M) | CRUST (C) ]
                          (Automatically skips silenced column on 2-layer
                          formulas).

    LEFT MOUSE CLICK    : - On Cell: Selects cell. On discrete cells (Profile,
                            Sub-sample, Octaves), steps forward (+1).
                          - On Seed / World Seed: Opens direct typing prompt.
                          - On Layer Tab: Focuses that layer column.

    RIGHT MOUSE CLICK   : - On discrete cells (Profile, Sub-sample, Octaves),
    (or SHIFT + LMB)        steps backward (-1).
                          - On Seed cells: Decrements seed by 1.

    ENTER               : Opens direct numeric typing prompt when focused on
                          a Seed or World Seed row.

    SEED TEXT ENTRY     : Type digits (0-9) when seed prompt is active:
                          [ENTER] commits seed; [BACKSPACE] deletes;
                          [ESCAPE] cancels without changes.

    RIGHT DRAG / WHEEL  : - On Scale: Dragging Right or Wheel UP zooms IN;
                            Left or Wheel DOWN zooms OUT across ALL active
                            layers around camera center. (With [SHIFT]: zooms
                            only the focused layer).
                          - On Budget: Smooth, dampened scrub of Crust/Relief split.
                          - On Persist / Lacunarity: Smooth continuous scrub.

    HOLD LEFT / RIGHT   : Keyboard mirror of Right-Drag / Mousewheel:
                          - On Scale: Right zooms IN; Left zooms OUT.
                          - On Budget: Shifts Crust/Relief elevation budget.
                          - On Persist / Lacunarity: Continuous scrub.
                          - (With [SHIFT] on Scale: zooms focused layer only).

    TAP LEFT / RIGHT    : On discrete rows (Profile, Octaves, Sub-sample, Seed):
                          Steps parameter by exactly 1 single increment per tap.

    LEFT DRAG           : Pan camera at 60 FPS (Modes 3-4) or slide waves (1-2).
    SHIFT + LEFT DRAG   : Translate / slide spatial offset of ONLY the focused
                          layer independently.


SOLAR CONTROL DECK CONTROLS (MODE 5):
-------------------------------------------------------------------------------
    UP / DOWN           : Move row focus across Preset, World, Scale, Azimuth,
                          Altitude, Contrast, Shadow Int, Highlight, Ambient,
                          Orbit Spd, Day Cycle, Time/Day, Exposure, LM Sub-Smp,
                          and Budget.

    LEFT MOUSE CLICK    : - On Discrete Rows (Preset, World, Orbit Spd,
                            Day Cycle, LM Sub-Smp): Steps forward (+1).
                          - On Continuous Rows (Scale, Azimuth, Altitude,
                            Contrast, Shadow Int, Highlight, Ambient, Time/Day,
                            Exposure, Budget): Focuses row for dragging.

    RIGHT MOUSE CLICK   : On Discrete Rows: Steps backward (-1).
    (or SHIFT + LMB)

    RIGHT DRAG / WHEEL /: Smoothly zooms unified world Scale (proportionally
    HOLD LEFT / RIGHT     clamped across all active layers) or scrubs Azimuth,
                          Altitude, Contrast, Shadow Int, Highlight, Ambient
                          Ratio, Time-of-Day, Exposure, or Elevation Budget.

    TAP LEFT / RIGHT    : Steps discrete rows (Preset, World, Orbit Spd,
                          Day Cycle, LM Sub-Smp) by 1.

    LEFT DRAG           : Pan camera across lit terrain at 60 FPS.


ATMOSPHERE CONTROL DECK CONTROLS (MODE 6):
-------------------------------------------------------------------------------
    UP / DOWN           : Move row focus across all 22 Atmosphere Control Deck
                          settings (Preset, World, Scale, Sub-Sample, Clouds,
                          Shadows, Cloud Scale, Octaves, Coverage, Sharpness,
                          Opacity, Self-Shade, Wind Speed, Wind Angle, Wind
                          Veer, Wind Change, Altitude, Shadow Strength,
                          Moisture, Uplift, Orbit Speed, Time/Day).

    LEFT MOUSE CLICK    : - On Discrete Rows (Preset, World, Sub-Sample,
                            Clouds, Shadows, Octaves, Orbit Speed): Steps
                            forward (+1) or toggles.
                          - On Continuous Rows: Focuses row for dragging.

    RIGHT MOUSE CLICK   : On Discrete Rows: Steps backward (-1) or toggles.
    (or SHIFT + LMB)

    RIGHT DRAG / WHEEL /: Smoothly zooms unified world Scale (proportionally
    HOLD LEFT / RIGHT     clamped across all active layers) or scrubs any
                          continuous cloud, wind, or solar parameter.

    TAP LEFT / RIGHT    : Steps discrete rows by 1 or toggles ON/OFF.

    LEFT DRAG           : Pan camera across animated terrain at 60 FPS.


OCEAN CONTROL DECK CONTROLS (MODE 7):
-------------------------------------------------------------------------------
    UP / DOWN           : Move row focus across all 17 Ocean Control Deck
                          settings (Preset, World, Scale, Clouds Preview,
                          Water, Sea Shade, Water Sub, Water Level, Wave Speed,
                          Foam Strength, Foam Width, Surf Frequency, Swash
                          Width, Swash Strength, Cloud Surf Boost, Orbit Speed,
                          Time/Day).

    LEFT MOUSE CLICK    : - On Discrete Rows (Preset, World, Clouds Preview,
                            Water, Sea Shade, Water Sub, Orbit Speed): Steps
                            forward (+1) or toggles.
                          - On Continuous Rows: Focuses row for dragging.

    RIGHT MOUSE CLICK   : On Discrete Rows: Steps backward (-1) or toggles.
    (or SHIFT + LMB)

    RIGHT DRAG / WHEEL /: Smoothly zooms unified world Scale (proportionally
    HOLD LEFT / RIGHT     clamped across all active layers) or scrubs any
                          continuous water, foam, swash, storm-surf, or solar
                          parameter.

    TAP LEFT / RIGHT    : Steps discrete rows by 1 or toggles ON/OFF.

    LEFT DRAG           : Pan camera across animated coastline at 60 FPS.


[11.0 PYBIWIS 2.0 (OBJECT OCCUPANCY & OBSTACLE ROADMAP)]
-------------------------------------------------------------------------------
Repurposing 64-Bit Bitmasks:
In original PyNevo, PyBiwis stored 32x32 discrete tile collision. In PyNoiseBlend,
ground terrain does not collide with entities (it only modifies speed).

However, future world layers will spawn impassable procedural objects:
- Forest trees, boulders, stone ruins, or cliff spires.
- Using PyBiwis, an entire 128x128 chunk's obstacle occupancy grid (16,384
  pixels) is compressed into exactly 256 uint64 words (2 KB of RAM).
- Entity circle collisions query surrounding obstacle pixels at register
  speeds via bitwise shifts, delivering sub-pixel collision precision at
  negligible memory cost.


[12.0 COMPLETE MODULAR CODEBASE STRUCTURE]
-------------------------------------------------------------------------------

pynoiseblend/
│
├── config.py                     # User-facing display, startup & profile cfg
├── main.py                       # Root entry point; boots studio.app.run_app()
├── icon.png                      # Application window & taskbar icon
├── README.md                     # Master architecture & technical specification
├── MANUAL.txt                    # Configuration manual & field guide
│
├── saves/                        # Self-contained JSON world saves (*.json)
│
├── profiles/                     # Data-Driven Recipe Library
│   ├── atmosphere.yaml           # Cloud, wind veer/change, moisture & uplift
│   ├── chunk.yaml                # Spatial chunk presets (PERFORMANT, BALANCED)
│   ├── lighting.yaml             # Solar lighting & day/night presets
│   ├── noise.yaml                # Raw noise presets (Simplex, Perlin, Value)
│   ├── ocean.yaml                # Ocean, coastal surf, swash & storm presets
│   ├── strata.yaml               # Biome color ramps & terrain speed modifiers
│   └── world.yaml                # World builds (seed & noise layer bindings)
│
├── core/                         # Mathematical & Procedural Kernel (Pure NumPy)
│   ├── chamfer_engine.py         # Vectorized 5D surfarray tile chamfer kernel
│   ├── contour_engine.py         # Slope-normalized, culled & tile isoline kernel
│   ├── formulas.py               # Master 11-formula catalog, presets & 2D specs
│   └── wave_synthesizer.py       # 1D/2D wave math, dynamic centers & meshes
│
├── world/                        # Spatial World & Streaming Engine
│   ├── world_serializer.py       # Self-contained JSON world save/load module
│   ├── atmosphere/               # Living Atmosphere & Weather Subsystem
│   │   ├── atmosphere_profile.py # AtmosphereProfile data model & YAML loader
│   │   └── cloud_engine.py       # Padded clouds, sub-cell shadows & dark cores
│   │
│   ├── chunks/                   # Spatial Chunking Sub-Package
│   │   ├── chunk.py              # Chunk container (elevation, gradients, surf)
│   │   ├── chunk_profile.py      # ChunkProfile data model & YAML loader
│   │   ├── chunk_provider.py     # Abstract ChunkProvider contract
│   │   ├── chunk_manager.py      # Agnostic streaming, center-outward queue
│   │   ├── world_profile.py      # WorldProfile data model & YAML loader
│   │   └── providers/            # Concrete Procedural Chunk Factories
│   │       ├── base_chunk_provider.py  # Shared LUT, isolines & SDL baking
│   │       ├── world_chunk_provider.py # Formula world factory & halos
│   │       └── noise_chunk_provider.py # Raw noise factory & tile stepping
│   │
│   ├── lighting/                 # Solar Lighting & Hillshading Subsystem
│   │   ├── ambient_palette.py    # Time-of-day RGB ambient keyframe resolver
│   │   ├── atmosphere_overlay.py # Single-pass lightmap BLEND_MULT manager
│   │   ├── height_shadow_engine.py # 3D solar dot-product & lightmap kernel
│   │   ├── lighting_profile.py   # LightingProfile data model & YAML loader
│   │   ├── time_clock.py         # Normalized orbit clock & pause controller
│   │   └── viewport_height_sampler.py # Hoisted chunk & fallback slope/elev sampler
│   │
│   ├── ocean/                    # Ocean & Coastal Hydrology Subsystem
│   │   ├── ocean_profile.py      # OceanProfile data model & YAML loader
│   │   └── water_engine.py       # Masked surf, storm contrast & sync swash
│   │
│   └── strata/                   # Continuous Strata Color Subsystem
│       ├── strata_keyframe.py    # StrataKeyframe data model
│       ├── strata_profile.py     # StrataProfile container & pre-baked LUTs
│       └── strata_loader.py      # YAML strata compiler, validator & heatmaps
│
├── studio/                       # Developer Inspection & Wave Math Preview Suite
│   ├── app.py                    # Master studio lifecycle manager & main loop
│   ├── input_handler.py          # Unified mouse, wheel & keyboard router
│   ├── modal_controller.py       # Save/Load modal state, events & toast timer
│   ├── profile_registry.py       # YAML profile loader, working clones & cycler
│   ├── state.py                  # Session state store, timers & seed modal
│   ├── theme.py                  # Studio UI, HUD & oscilloscope colors
│   ├── tuners/                   # Mode-Specific Parameter & Navigation Tuners
│   │   ├── atmosphere_tuner.py   # Mode 6 Atmosphere Control Deck tuner
│   │   ├── deck_helpers.py       # Shared stepping, clamping & scale helpers
│   │   ├── lighting_tuner.py     # Mode 5 Solar Control Deck tuner
│   │   ├── matrix_tuner.py       # Modes 3/4 matrix stepping, scaling & resets
│   │   ├── ocean_tuner.py        # Mode 7 Ocean Control Deck tuner
│   │   └── wave_tuner.py         # Modes 1/2 channel focus, shifts & scaling
│   └── renderers/                # Modular Viewport Renderers
│       ├── base_renderer.py      # Typography, HUD cards & 2/3-line footer
│       ├── base_chunk_renderer.py# Chunk preview, scrub & progressive refine
│       ├── base_world_lighting_renderer.py # Shared Modes 5-7 base renderer
│       ├── parameter_matrix.py   # Interactive parameter matrix deck UI widget
│       ├── renderer_1d.py        # Mode 1: 1D Wave Oscilloscope
│       ├── renderer_2d_synth.py  # Mode 2: 2D Spatial Synthesizer & Net
│       ├── renderer_atmosphere.py# Mode 6: Atmosphere & Weather Studio
│       ├── renderer_lighting.py  # Mode 5: Solar Lighting & Hillshading Studio
│       ├── renderer_noise.py     # Mode 3: Raw Noise Explorer
│       ├── renderer_ocean.py     # Mode 7: Ocean & Coastal Hydrology Studio
│       ├── renderer_world.py     # Mode 4: Procedural World Explorer
│       └── save_load_modal.py    # Save/Load modal, top-right dock & toast UI
│
└── utils/                        # Generic Utilities, Resampling & Noise Engines
    ├── error_handler.py          # fail_fast() and global crash pause hook
    ├── resampler.py              # Zero-dependency cached 2D bilinear upsampler
    └── noise/                    # Procedural Noise Package
        ├── simplex.py            # Pure vectorized 2D Simplex noise engine
        ├── perlin.py             # Pure vectorized 2D Perlin noise engine
        ├── value.py              # Vectorized 2D Value noise with quintic ease
        └── noise_generator.py    # FBM coordinator, offsets & profile cloning

===============================================================================
[!] END OF SPECIFICATIONS | MAINTAIN ALIGNMENT WITH ESTABLISHED DATA FLOWS
===============================================================================