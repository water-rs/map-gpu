use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, HashMap, HashSet, VecDeque},
    rc::Rc,
    sync::Arc,
};

// `std::time::Instant` panics on `wasm32-unknown-unknown`; `web_time` routes
// to `performance.now()` there and is API-identical.
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;
#[cfg(target_arch = "wasm32")]
use web_time::Instant;

use cherenkov::{
    Backend, Draw, Engine, Fixed, Font, FontId, FontSource, Glyph, GlyphRun, GlyphStyle, Group,
    Image, ImageData, Layer, Paint, Picture, Recorder, Region as RecordRegion, ResourceError,
    Rgba8, Sampling, ShapeData, Srgb, Surface, Uploads,
};
#[cfg(not(target_arch = "wasm32"))]
use executor_core::spawn_local;
use futures::{StreamExt as _, future::join_all, stream};
use geo::{BooleanOps as _, BoundingRect as _, Simplify as _};
use geo_types::{Coord, Geometry, LineString, MultiLineString, MultiPolygon, Polygon};
use kurbo::{Affine, BezPath, Circle, PathEl, Point, Rect, Shape as _, Stroke};
use lru::LruCache;
use maplibre_expr::{EvaluationContext, Value, evaluate};
use nami::{Binding, Computed, Signal, SignalExt as _, binding, watcher::BoxWatcherGuard};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use waterui_animation::animation::Animation;
use waterui_core::id::Id;
use waterui_graphics::{
    GpuContent, GpuView,
    input::{GesturePhase, ScrollPhase, ScrollUnit, SurfaceInputEvent, SurfacePointerButton},
};
use waterui_map::{
    Coordinate, Location, MapConfig, MapStatus, MapVisibility, Region, ResolvedAnnotation,
};
use waterui_text::font::{FontWeight, ResolvedFont};
use waterui_text::{FontCollection, FontFace, ShapedGlyph};

use crate::{
    MapGestureController, MapGpu, MapLoadError,
    host::{self, Shared},
    network,
    projection::{Camera, TILE_OVERSCAN_PIXELS, TILE_SIZE, TileId, Viewport},
    style::{LayerKind, MapStyle, SourceKind, StyleLayer, TileSource},
    tile::{DemTile, RasterTile, TileFeature, VectorTile},
    unblock,
};

/// Every decoded tile for one prepared viewport, grouped by source name.
///
/// A source serves exactly one payload kind (validated when the style loads),
/// so a source name appears in exactly one of these maps.
#[derive(Debug, Default, Clone)]
struct SourceTiles {
    vector: BTreeMap<String, Vec<Arc<VectorTile>>>,
    raster: BTreeMap<String, Vec<Arc<RasterTile>>>,
    dem: BTreeMap<String, Vec<Arc<DemTile>>>,
}

impl SourceTiles {
    fn insert(&mut self, source: String, tiles: LoadedTiles) {
        match tiles {
            LoadedTiles::Vector(tiles) => {
                self.vector.insert(source, tiles);
            }
            LoadedTiles::Raster(tiles) => {
                self.raster.insert(source, tiles);
            }
            LoadedTiles::Dem(tiles) => {
                self.dem.insert(source, tiles);
            }
        }
    }

    fn tile_count(&self) -> usize {
        self.vector.values().map(Vec::len).sum::<usize>()
            + self.raster.values().map(Vec::len).sum::<usize>()
            + self.dem.values().map(Vec::len).sum::<usize>()
    }
}

/// One source's decoded tiles, before they are filed into [`SourceTiles`].
enum LoadedTiles {
    Vector(Vec<Arc<VectorTile>>),
    Raster(Vec<Arc<RasterTile>>),
    Dem(Vec<Arc<DemTile>>),
}

const MAP_BACKGROUND: [f32; 4] = [0.973, 0.957, 0.941, 1.0];
/// A colour in sRGB: the space every `MapLibre` style property is authored in.
type Color = cherenkov::Color<Srgb>;
/// Inset of the map's own chrome (compass, scale bar) from the viewport edge.
const CHROME_INSET: f64 = 12.0;
const COMPASS_RADIUS: f64 = 17.0;
const SCALE_TICK: f64 = 5.0;
/// The widest a scale bar is allowed to grow before it is rounded down.
const SCALE_MAX_WIDTH: f64 = 120.0;
const CHROME_SURFACE: Color = Color::new([1.0, 1.0, 1.0, 0.88]);
const CHROME_BORDER: Color = Color::new([0.24, 0.26, 0.30, 0.85]);
const CHROME_LABEL: Color = Color::new([0.12, 0.13, 0.16, 1.0]);
const COMPASS_NORTH: Color = Color::new([0.86, 0.22, 0.20, 1.0]);
const COMPASS_SOUTH: Color = Color::new([0.62, 0.64, 0.68, 1.0]);

/// Which of the map's own chrome overlays the configuration asked for.
#[derive(Debug, Clone, Copy)]
struct MapChrome {
    compass: MapVisibility,
    scale: MapVisibility,
}

/// Rounded distances a scale bar is allowed to represent, in metres.
const SCALE_STEPS: &[f64] = &[
    1.0,
    2.0,
    5.0,
    10.0,
    20.0,
    50.0,
    100.0,
    200.0,
    500.0,
    1_000.0,
    2_000.0,
    5_000.0,
    10_000.0,
    20_000.0,
    50_000.0,
    100_000.0,
    200_000.0,
    500_000.0,
    1_000_000.0,
    2_000_000.0,
    5_000_000.0,
];

/// Picks the largest round distance whose bar fits the allowed width.
fn scale_bar_span(camera: Camera, latitude: f64) -> Option<(f64, f64)> {
    SCALE_STEPS
        .iter()
        .rev()
        .map(|meters| (*meters, camera.meters_to_pixels(latitude, *meters)))
        .find(|(_, width)| *width <= SCALE_MAX_WIDTH && *width >= 24.0)
}

fn format_scale_distance(meters: f64) -> String {
    if meters >= 1_000.0 {
        let kilometers = meters / 1_000.0;
        if (kilometers.fract()).abs() < f64::EPSILON {
            format!("{kilometers:.0} km")
        } else {
            format!("{kilometers:.1} km")
        }
    } else {
        format!("{meters:.0} m")
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "viewport and tile extents are represented as f32"
)]
const fn gpu_scalar(value: u32) -> f32 {
    value as f32
}

#[derive(Debug, Clone, PartialEq)]
struct RequestKey {
    region: Region,
    viewport: Viewport,
}

/// An LRU map of decoded tiles that reports its own memory footprint, so the
/// three payload caches can be evicted against one shared byte budget.
#[derive(Debug)]
struct TileMap<T> {
    tiles: LruCache<(String, TileId), Arc<T>>,
    bytes: u64,
}

/// Implemented by every decoded tile payload so [`TileMap`] can size it.
trait CachedTile {
    fn id(&self) -> TileId;
    fn byte_len(&self) -> usize;
}

macro_rules! impl_cached_tile {
    ($($tile:ty),+ $(,)?) => {
        $(
            impl CachedTile for $tile {
                fn id(&self) -> TileId {
                    self.id
                }

                fn byte_len(&self) -> usize {
                    self.byte_len
                }
            }
        )+
    };
}

impl_cached_tile!(VectorTile, RasterTile, DemTile);

impl<T: CachedTile> TileMap<T> {
    fn new() -> Self {
        Self {
            tiles: LruCache::unbounded(),
            bytes: 0,
        }
    }

    fn get(&mut self, source: &str, id: TileId) -> Option<Arc<T>> {
        self.tiles.get(&(source.to_owned(), id)).cloned()
    }

    /// Returns the `(source, tile)` key a replaced entry used to occupy, so
    /// the cache can release pictures recorded from the old payload.
    fn insert(&mut self, source: String, tile: &Arc<T>) -> Option<(String, TileId)> {
        let key = (source, tile.id());
        let replaced = self.tiles.put(key.clone(), Arc::clone(tile));
        if let Some(replaced) = &replaced {
            self.bytes = self.bytes.saturating_sub(tile_bytes(replaced.byte_len()));
        }
        self.bytes = self.bytes.saturating_add(tile_bytes(tile.byte_len()));
        replaced.map(|_| key)
    }

    /// Drops the least recently used tile, returning the bytes it freed and
    /// the key it held, so dependent pictures can be released with it.
    fn evict_lru(&mut self) -> Option<(u64, (String, TileId))> {
        let (key, evicted) = self.tiles.pop_lru()?;
        let freed = tile_bytes(evicted.byte_len());
        self.bytes = self.bytes.saturating_sub(freed);
        Some((freed, key))
    }
}

fn tile_bytes(byte_len: usize) -> u64 {
    u64::try_from(byte_len).unwrap_or(u64::MAX)
}

/// Screen-space margin (logical points) around the viewport used to prioritize
/// eager `wasm32` pre-warming during `PreparedMap` loading.
#[cfg(target_arch = "wasm32")]
const WASM_PREWARM_VIEWPORT_MARGIN: f64 = 64.0;

/// Maximum vector tiles mounted in a single native frame so initial loads and
/// pan-edge arrivals spread GPU rasterization across frames without multi-tile
/// transient memory or frame-time spikes.
#[cfg(not(target_arch = "wasm32"))]
const NATIVE_MAX_VECTOR_TILES_PER_FRAME: usize = 1;

/// Maximum symbol buckets mounted in a single native frame when no vector tile
/// mounted in that frame.
#[cfg(not(target_arch = "wasm32"))]
const NATIVE_MAX_SYMBOL_BUCKETS_PER_FRAME: usize = 2;

/// Computes Cherenkov's half-octave retained picture density bucket exponent
/// for a vector tile at `display_scale` and `camera_zoom`.
#[cfg(target_arch = "wasm32")]
#[expect(
    clippy::cast_possible_truncation,
    reason = "half-octave density bucket exponent fits i32"
)]
fn picture_density_bucket(display_scale: f32, camera_zoom: f64, tile_zoom: u8) -> i32 {
    let scale = f64::from(display_scale) * (camera_zoom - f64::from(tile_zoom)).exp2();
    (f64::from(scale as f32).log2() * 2.0).ceil() as i32
}

/// Identifies a composite picture derived from one vector tile across a
/// contiguous run of active batched style layers (`Fill`, `FillExtrusion`,
/// `Line`, `Circle`) sharing one source.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct TileRunKey {
    fingerprint: u64,
    source: String,
    tile: TileId,
    layers: Box<[usize]>,
}

/// Key for one mounted child layer inside a [`MountedGroup::VectorRun`].
type MountedTileKey = TileRunKey;

/// Identifies layer-granular content derived from one tile — such as a shaded
/// terrain image — by style fingerprint, source, tile and layer. The
/// fingerprint pins the content so a style change never replays what another
/// document produced.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct TilePictureKey {
    fingerprint: u64,
    source: String,
    tile: TileId,
    layer: usize,
}

/// The feature-granular variant of [`TilePictureKey`]: one shaped symbol
/// label per tile feature.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct TileFeatureKey {
    fingerprint: u64,
    source: String,
    tile: TileId,
    layer: usize,
    feature: usize,
}

/// A derived-content key located by `(source, tile)`, so the content can be
/// released with the decoded tile it was derived from.
trait TileLocator {
    /// The `(source, tile)` the keyed content was recorded from.
    fn tile_locator(&self) -> (String, TileId);
}

impl TileLocator for TileRunKey {
    fn tile_locator(&self) -> (String, TileId) {
        (self.source.clone(), self.tile)
    }
}

impl TileLocator for TilePictureKey {
    fn tile_locator(&self) -> (String, TileId) {
        (self.source.clone(), self.tile)
    }
}

impl TileLocator for TileFeatureKey {
    fn tile_locator(&self) -> (String, TileId) {
        (self.source.clone(), self.tile)
    }
}

/// One contiguous run of batched style layers for one vector tile, recorded in
/// the tile's `TILE_SIZE`-square local space and clipped to the tile boundary.
///
/// `max_path_elements` is the largest single batched path in the picture —
/// the number the per-tile batching bound is checked against.
struct TilePicture {
    picture: Picture,
    byte_len: u64,
    max_path_elements: usize,
    empty: bool,
}

impl std::fmt::Debug for TilePicture {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("TilePicture")
            .field("byte_len", &self.byte_len)
            .field("max_path_elements", &self.max_path_elements)
            .finish_non_exhaustive()
    }
}

/// A shaped run's camera-independent payload: the font the frame that emits
/// it must still register, plus its glyph ids and positions in text space.
struct LabelRun {
    font: FontFace,
    font_size: f32,
    coords: Arc<[i16]>,
    glyphs: Arc<[Glyph]>,
}

impl std::fmt::Debug for LabelRun {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("LabelRun")
            .field("font_size", &self.font_size)
            .field("glyphs", &self.glyphs.len())
            .finish_non_exhaustive()
    }
}

/// Everything a symbol feature needs that does not depend on the live
/// camera: the evaluated text's shaped glyph runs and the anchor in tile
/// extent units. One is recorded per (style fingerprint, source, tile,
/// layer, feature); a frame only projects the anchor, runs collision
/// placement and emits the cached runs.
struct CachedLabel {
    /// Anchor in the tile layer's extent units.
    anchor: (f32, f32),
    /// The line-following angle in radians (`symbol-placement: line`).
    angle: f64,
    /// `text-offset`, already scaled by the text size.
    offset: (f64, f64),
    /// `text-anchor` alignment name.
    text_anchor: Box<str>,
    padding: f64,
    color: Color,
    halo_color: Color,
    halo_width: f64,
    /// Laid-out text extent in points.
    width: f64,
    height: f64,
    runs: Box<[LabelRun]>,
    byte_len: u64,
}

impl CachedLabel {
    const fn byte_len(&self) -> u64 {
        self.byte_len
    }
}

impl std::fmt::Debug for CachedLabel {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CachedLabel")
            .field("anchor", &self.anchor)
            .field("runs", &self.runs)
            .field("byte_len", &self.byte_len)
            .finish_non_exhaustive()
    }
}

/// A [`DerivedCache`] entry: the value plus the bytes it is charged for.
#[derive(Debug)]
struct DerivedEntry<V> {
    value: V,
    byte_len: u64,
}

/// LRU map of content derived from decoded tiles — recorded pictures,
/// shaped labels, shaded terrain — byte-accounted against the same budget
/// as the decoded tiles they were drawn from.
///
/// `by_tile` reverses the key order so a decoded tile's eviction releases
/// everything derived from it; `recordings` counts misses so a test can
/// prove a repaint derives nothing again.
#[derive(Debug)]
struct DerivedCache<K: Eq + std::hash::Hash + Clone + TileLocator, V> {
    entries: LruCache<K, DerivedEntry<V>>,
    by_tile: HashMap<(String, TileId), Vec<K>>,
    bytes: u64,
    recordings: u64,
}

impl<K: Eq + std::hash::Hash + Clone + TileLocator, V> DerivedCache<K, V> {
    fn new() -> Self {
        Self {
            entries: LruCache::unbounded(),
            by_tile: HashMap::new(),
            bytes: 0,
            recordings: 0,
        }
    }

    /// The content for `key`, deriving and byte-charging it on a miss.
    #[cfg(target_arch = "wasm32")]
    fn contains(&self, key: &K) -> bool {
        self.entries.contains(key)
    }

    fn get(&mut self, key: &K) -> Option<&V> {
        self.entries.get(key).map(|entry| &entry.value)
    }

    fn get_or_insert(
        &mut self,
        key: &K,
        byte_len: impl FnOnce(&V) -> u64,
        derive: impl FnOnce() -> V,
    ) -> &V {
        if !self.entries.contains(key) {
            let value = derive();
            self.recordings = self.recordings.saturating_add(1);
            let entry = DerivedEntry {
                byte_len: byte_len(&value),
                value,
            };
            self.bytes = self.bytes.saturating_add(entry.byte_len);
            self.by_tile
                .entry(key.tile_locator())
                .or_default()
                .push(key.clone());
            self.entries.put(key.clone(), entry);
        }
        &self
            .entries
            .get(key)
            .expect("content the cache just derived is present")
            .value
    }

    /// Drops the least recently used entry, returning the freed bytes.
    fn evict_lru(&mut self) -> Option<u64> {
        let (key, evicted) = self.entries.pop_lru()?;
        self.bytes = self.bytes.saturating_sub(evicted.byte_len);
        let locator = key.tile_locator();
        if let Some(keys) = self.by_tile.get_mut(&locator) {
            keys.retain(|candidate| *candidate != key);
            if keys.is_empty() {
                self.by_tile.remove(&locator);
            }
        }
        Some(evicted.byte_len)
    }

    /// Drops everything derived from one decoded tile.
    fn release_tile(&mut self, source: &str, tile: TileId) {
        let Some(keys) = self.by_tile.remove(&(source.to_owned(), tile)) else {
            return;
        };
        for key in keys {
            if let Some(entry) = self.entries.pop(&key) {
                self.bytes = self.bytes.saturating_sub(entry.byte_len);
            }
        }
    }

    /// Drops every derived entry. Recorded display lists belong to the
    /// engine that recorded them, so engine replacement clears pictures.
    fn clear(&mut self) {
        self.entries.clear();
        self.by_tile.clear();
        self.bytes = 0;
    }
}

#[derive(Debug)]
struct TileCache {
    vector: TileMap<VectorTile>,
    raster: TileMap<RasterTile>,
    dem: TileMap<DemTile>,
    pictures: DerivedCache<TileRunKey, TilePicture>,
    labels: DerivedCache<TileFeatureKey, Option<CachedLabel>>,
    images: DerivedCache<TilePictureKey, Arc<[u8]>>,
    maximum_bytes: u64,
}

impl TileCache {
    fn new(maximum_bytes: u64) -> Self {
        Self {
            vector: TileMap::new(),
            raster: TileMap::new(),
            dem: TileMap::new(),
            pictures: DerivedCache::new(),
            labels: DerivedCache::new(),
            images: DerivedCache::new(),
            maximum_bytes,
        }
    }

    const fn bytes(&self) -> u64 {
        self.vector
            .bytes
            .saturating_add(self.raster.bytes)
            .saturating_add(self.dem.bytes)
            .saturating_add(self.pictures.bytes)
            .saturating_add(self.labels.bytes)
            .saturating_add(self.images.bytes)
    }

    /// Evicts across the payload caches and the derived-content caches until
    /// the shared budget holds.
    ///
    /// Each round drops the least recently used entry from the currently
    /// largest store, so one payload kind cannot starve the others. A vector
    /// tile leaving the cache releases the pictures and labels recorded from
    /// it; a DEM tile leaving releases its shaded images.
    fn enforce_budget(&mut self) {
        while self.bytes() > self.maximum_bytes {
            let largest = self
                .vector
                .bytes
                .max(self.raster.bytes)
                .max(self.dem.bytes)
                .max(self.pictures.bytes)
                .max(self.labels.bytes)
                .max(self.images.bytes);
            let freed = if largest == self.vector.bytes {
                let outcome = self.vector.evict_lru();
                if let Some((freed, (source, tile))) = outcome {
                    self.pictures.release_tile(&source, tile);
                    self.labels.release_tile(&source, tile);
                    Some(freed)
                } else {
                    None
                }
            } else if largest == self.raster.bytes {
                self.raster.evict_lru().map(|(freed, _)| freed)
            } else if largest == self.dem.bytes {
                let outcome = self.dem.evict_lru();
                if let Some((freed, (source, tile))) = outcome {
                    self.images.release_tile(&source, tile);
                    Some(freed)
                } else {
                    None
                }
            } else if largest == self.pictures.bytes {
                self.pictures.evict_lru()
            } else if largest == self.labels.bytes {
                self.labels.evict_lru()
            } else {
                self.images.evict_lru()
            };
            if freed.is_none() {
                break;
            }
        }
    }
}

/// A `Draw` target that accepts [`Fixed`] values for every operand the map
/// painter emits.
///
/// [`StaticRecorder`][cherenkov::StaticRecorder] (a frozen picture) and
/// [`Recorder`] (the retained recording) both satisfy these `From`s —
/// `Fixed` is the `StaticRecorder`'s operand type itself and converts into
/// the `Recorder`'s `Live` signal — so one painter records into either
/// target.
trait ReplayDraw:
    Draw<
        Value<ShapeData>: From<Fixed<ShapeData>>,
        Value<Paint>: From<Fixed<Paint>>,
        Value<Stroke>: From<Fixed<Stroke>>,
        Value<GlyphRun>: From<Fixed<GlyphRun>>,
        Value<Rect>: From<Fixed<Rect>>,
        Value<Affine>: From<Fixed<Affine>>,
        Value<Group>: From<Fixed<Group>>,
    >
{
}

impl<D> ReplayDraw for D where
    D: Draw<
            Value<ShapeData>: From<Fixed<ShapeData>>,
            Value<Paint>: From<Fixed<Paint>>,
            Value<Stroke>: From<Fixed<Stroke>>,
            Value<GlyphRun>: From<Fixed<GlyphRun>>,
            Value<Rect>: From<Fixed<Rect>>,
            Value<Affine>: From<Fixed<Affine>>,
            Value<Group>: From<Fixed<Group>>,
        >
{
}

/// Dedup key for a font: the font collection's blob id plus the face index.
type FontKey = (usize, u32);

/// Dedup key for an image: the pixel buffer's allocation identity and extents.
type ImageKey = (usize, u32, u32);

/// What a recording registers its fonts and images with: the engine that
/// draws it.
///
/// A handle the engine returns names its resource in recordings, and the
/// engine frees the resource only once no installed recording draws it and
/// every handle has dropped.
pub trait Resources {
    /// Registers a font from its bytes.
    fn font(&self, source: FontSource) -> Result<Font, ResourceError>;

    /// Uploads an `Rgba8` image.
    fn image(&self, data: ImageData<Rgba8>) -> Result<Image<Rgba8>, ResourceError>;
}

impl<B: Backend + Uploads<Rgba8>> Resources for Engine<B> {
    fn font(&self, source: FontSource) -> Result<Font, ResourceError> {
        Self::font(self, source)
    }

    fn image(&self, data: ImageData<Rgba8>) -> Result<Image<Rgba8>, ResourceError> {
        Self::image(self, data)
    }
}

/// Registered handles kept for as long as a recording names them.
///
/// A source the recording first reaches is registered when it is first drawn,
/// and a source the engine rejects is remembered in `failed_*` so it is
/// skipped rather than registered again. Callers decide the lifetime: a
/// [`PreparedMap`] keeps its tile images for as long as it draws them, while
/// labels call [`Registrations::end_frame`] after each placement pass.
#[derive(Debug, Default)]
struct Registrations {
    fonts: HashMap<FontKey, Font>,
    images: HashMap<ImageKey, Image<Rgba8>>,
    used_fonts: HashSet<FontKey>,
    used_images: HashSet<ImageKey>,
    failed_fonts: HashSet<FontKey>,
    failed_images: HashSet<ImageKey>,
}

impl Registrations {
    /// The `FontId` for `font`, registering it with `resources` on first use.
    fn font(&mut self, font: &FontFace, resources: &dyn Resources) -> Option<FontId> {
        let bytes = font.bytes();
        let key = (bytes.id(), font.index());
        if let Some(handle) = self.fonts.get(&key) {
            self.used_fonts.insert(key);
            return Some(handle.id());
        }
        if self.failed_fonts.contains(&key) {
            return None;
        }
        let source = FontSource {
            data: Arc::<[u8]>::from(bytes.as_ref()),
            index: font.index(),
        };
        match resources.font(source) {
            Ok(handle) => {
                let id = handle.id();
                self.fonts.insert(key, handle);
                self.used_fonts.insert(key);
                Some(id)
            }
            Err(error) => {
                tracing::warn!("GPU map font registration failed: {error}");
                self.failed_fonts.insert(key);
                None
            }
        }
    }

    /// The `ImageId` for `pixels`, registering it with `resources` on first use.
    fn image(
        &mut self,
        pixels: &Arc<[u8]>,
        width: u32,
        height: u32,
        resources: &dyn Resources,
    ) -> Option<&Image<Rgba8>> {
        let key = (Arc::as_ptr(pixels).cast::<u8>() as usize, width, height);
        if self.images.contains_key(&key) {
            self.used_images.insert(key);
            return self.images.get(&key);
        }
        if self.failed_images.contains(&key) {
            return None;
        }
        let data = ImageData::<Rgba8>::new(width, height, Arc::clone(pixels))
            .and_then(|data| resources.image(data));
        match data {
            Ok(handle) => {
                self.used_images.insert(key);
                Some(self.images.entry(key).or_insert(handle))
            }
            Err(error) => {
                tracing::warn!("GPU map image registration failed: {error}");
                self.failed_images.insert(key);
                None
            }
        }
    }

    /// Releases every registration the frame that just recorded did not name.
    fn end_frame(&mut self) {
        let used = std::mem::take(&mut self.used_fonts);
        self.fonts.retain(|key, _| used.contains(key));
        let used = std::mem::take(&mut self.used_images);
        self.images.retain(|key, _| used.contains(key));
    }
}

/// A fully loaded map scene ready for recording.
///
/// This is an internal loading product: it is produced by the tile loader and
/// consumed by the painter, and there is no way (nor reason) to build one from
/// outside the crate.
pub struct PreparedMap {
    style: MapStyle,
    camera: Camera,
    tiles: SourceTiles,
    painter: MapPainter,
    /// The tile images (`raster`, `hillshade`, `heatmap`) this map draws.
    registrations: Registrations,
    /// The fonts the labels name; released after each placement pass.
    label_registrations: Registrations,
    /// Viewport-bound layers recorded once for `camera` — `heatmap` — keyed
    /// by style layer index and replayed under [`camera_transform`].
    recorded: BTreeMap<usize, RecordedLayer>,
    /// The shared decoded-tile cache; its [`DerivedCache`]s hold the tile
    /// pictures, shaped labels and shaded images this map replays,
    /// byte-budgeted against decoded tiles.
    cache: Rc<RefCell<TileCache>>,
    /// Cooperatively pre-placed spatial symbol buckets keyed by style layer
    /// range `(start, end)`, ready for `Retained` to mount 1 bucket per frame
    /// without running synchronous placement inside `requestAnimationFrame`.
    #[cfg(target_arch = "wasm32")]
    prewarmed_symbols: BTreeMap<(usize, usize), PrewarmedSymbols>,
}

#[cfg(target_arch = "wasm32")]
struct PrewarmedSymbols {
    camera: Camera,
    bounds: Rect,
    tiles: HashSet<TileId>,
    buckets: VecDeque<Vec<PlacedLabel>>,
}

impl std::fmt::Debug for PreparedMap {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PreparedMap")
            .field("camera", &self.camera)
            .field("tile_count", &self.tiles.tile_count())
            .finish_non_exhaustive()
    }
}

impl PreparedMap {
    /// Loads the style metadata and visible vector tiles for a viewport,
    /// standing up a fresh tile cache. This is the test entry point; the live
    /// scene path drives [`Self::load_with_style`] with a shared cache instead.
    ///
    /// # Errors
    ///
    /// Returns provider, style-expression, or vector-tile decode failures.
    #[cfg(test)]
    #[allow(
        clippy::future_not_send,
        reason = "prepared maps load on WaterUI's main-thread local executor and retain main-thread caches"
    )]
    pub(crate) async fn load(
        options: &MapGpu,
        region: Region,
        width: u32,
        height: u32,
        fonts: FontCollection,
    ) -> Result<Self, MapLoadError> {
        let style = MapStyle::load(options, waterui_map::MapStyle::Standard).await?;
        let cache = Rc::new(RefCell::new(TileCache::new(options.tile_cache_bytes.get())));
        Self::load_with_style(
            options,
            style,
            region,
            Viewport { width, height },
            cache,
            fonts,
        )
        .await
    }

    #[allow(
        clippy::future_not_send,
        reason = "prepared maps load on WaterUI's main-thread local executor and retain main-thread caches"
    )]
    async fn load_with_style(
        options: &MapGpu,
        style: MapStyle,
        region: Region,
        viewport: Viewport,
        cache: Rc<RefCell<TileCache>>,
        fonts: FontCollection,
    ) -> Result<Self, MapLoadError> {
        let (min_zoom, max_zoom) = MapStyle::camera_zoom_range();
        let camera = Camera::new(region, viewport, min_zoom, max_zoom);
        tracing::debug!(
            zoom = camera.zoom,
            preferred_tile_zoom = camera.tile_zoom,
            "preparing GPU map viewport"
        );
        let active_sources = style
            .layers
            .iter()
            .filter(|layer| layer.active(camera.zoom))
            .filter_map(|layer| layer.source.as_ref())
            .collect::<HashSet<_>>();
        let source_requests = active_sources.into_iter().map(|source_name| {
            let source = style.sources.get(source_name);
            let cache = Rc::clone(&cache);
            async move {
                let source = source.ok_or_else(|| {
                    MapLoadError::Unsupported(format!(
                        "active style layer references undefined source {source_name}"
                    ))
                })?;
                let tile_ids = camera.visible_tiles(
                    f64::from(TILE_OVERSCAN_PIXELS),
                    source.min_zoom,
                    source.max_zoom,
                    source.tile_size,
                );
                let source_tiles =
                    load_source_tiles(options, source_name, source, &tile_ids, cache).await?;
                tracing::debug!(
                    source = source_name.as_str(),
                    kind = ?source.kind,
                    tile_zoom = tile_ids.first().map_or(source.min_zoom, |tile| tile.z),
                    requested_tiles = tile_ids.len(),
                    "loaded GPU map source"
                );
                Ok::<_, MapLoadError>((source_name.clone(), source_tiles))
            }
        });
        let tiles = join_all(source_requests).await.into_iter().try_fold(
            SourceTiles::default(),
            |mut tiles, loaded| {
                let (source_name, loaded) = loaded?;
                tiles.insert(source_name, loaded);
                Ok::<_, MapLoadError>(tiles)
            },
        )?;
        #[cfg(target_arch = "wasm32")]
        let (painter, prewarmed_symbols) = {
            let mut painter = MapPainter::new(fonts);
            prewarm_vector_run_pictures(&style, camera, &tiles, &cache).await;
            let prewarmed_symbols =
                prewarm_symbol_buckets(&mut painter, &style, camera, &tiles, &cache).await;
            (painter, prewarmed_symbols)
        };
        #[cfg(not(target_arch = "wasm32"))]
        let painter = MapPainter::new(fonts);
        Ok(Self {
            style,
            camera,
            tiles,
            painter,
            registrations: Registrations::default(),
            label_registrations: Registrations::default(),
            recorded: BTreeMap::new(),
            cache,
            #[cfg(target_arch = "wasm32")]
            prewarmed_symbols,
        })
    }
}

/// Target cooperative main-thread time slice on `wasm32`.
#[cfg(target_arch = "wasm32")]
const WASM_SLICE_BUDGET: core::time::Duration = crate::WASM_SLICE_BUDGET;

/// Yields to the browser macrotask queue (`setTimeout(0)`).
#[cfg(target_arch = "wasm32")]
async fn yield_macrotask() {
    crate::wasm_yield_macrotask().await;
}

/// Whether `tile` overlaps `camera`'s viewport (with `margin` logical points).
#[cfg(target_arch = "wasm32")]
fn tile_overlaps_viewport(camera: Camera, tile: TileId, margin: f64) -> bool {
    let tile_rect = Rect::new(0.0, 0.0, f64::from(TILE_SIZE), f64::from(TILE_SIZE));
    let screen = camera.tile_transform(tile).transform_rect_bbox(tile_rect);
    let viewport = Rect::new(
        -margin,
        -margin,
        f64::from(camera.viewport.width) + margin,
        f64::from(camera.viewport.height) + margin,
    );
    screen.overlaps(viewport)
}

/// Pre-records uncached [`TilePictureSet`]s for viewport-visible tiles of every
/// active [`LayerGroup::VectorRun`], yielding to the browser macrotask queue
/// whenever a time slice exceeds [`WASM_SLICE_BUDGET`].
#[cfg(target_arch = "wasm32")]
#[expect(
    clippy::future_not_send,
    reason = "pre-warming runs on the single-threaded browser main thread"
)]
async fn prewarm_vector_run_pictures(
    style: &MapStyle,
    camera: Camera,
    tiles: &SourceTiles,
    cache: &Rc<RefCell<TileCache>>,
) {
    for group in layer_groups(&style.layers) {
        let LayerGroup::VectorRun { source, layers } = group else {
            continue;
        };
        let active: Box<[usize]> = layers
            .filter(|&index| style.layers[index].active(camera.zoom))
            .collect();
        if active.is_empty() {
            continue;
        }
        let Some(source_tiles) = tiles.vector.get(&source) else {
            continue;
        };
        let mut ordered: Vec<&Arc<VectorTile>> = source_tiles
            .iter()
            .filter(|tile| tile_overlaps_viewport(camera, tile.id, WASM_PREWARM_VIEWPORT_MARGIN))
            .collect();
        ordered.sort_by(|a, b| {
            tile_center_distance_sq(camera, a.id).total_cmp(&tile_center_distance_sq(camera, b.id))
        });
        for tile in ordered {
            let key = TileRunKey {
                fingerprint: style.fingerprint,
                source: source.clone(),
                tile: tile.id,
                layers: active.clone(),
            };
            if cache.borrow().pictures.contains(&key) {
                continue;
            }
            yield_macrotask().await;
            let picture = record_tile_run_cooperative(&style.layers, &active, camera, tile).await;
            let mut cache_guard = cache.borrow_mut();
            let _ = cache_guard
                .pictures
                .get_or_insert(&key, |entry| entry.byte_len, || picture);
            cache_guard.enforce_budget();
        }
    }
}

/// Cooperatively runs collision placement for a single [`LayerGroup::SymbolRun`]
/// on `wasm32`, yielding every [`WASM_SLICE_BUDGET`] and returning placed label
/// buckets ordered closest to `camera`'s viewport center first.
#[cfg(target_arch = "wasm32")]
#[expect(
    clippy::future_not_send,
    clippy::cast_possible_truncation,
    reason = "symbol placement runs on the single-threaded browser main thread; bucket indices fit i32"
)]
async fn place_symbol_buckets_cooperative(
    painter: &mut MapPainter,
    style: &MapStyle,
    layers: std::ops::Range<usize>,
    camera: Camera,
    bounds: Rect,
    tiles: &SourceTiles,
    cache: &Rc<RefCell<TileCache>>,
) -> VecDeque<Vec<PlacedLabel>> {
    let mut buckets: BTreeMap<(i32, i32), Vec<PlacedLabel>> = BTreeMap::new();
    let mut slice_start = Instant::now();
    for index in layers {
        let layer = &style.layers[index];
        if !layer.active(camera.zoom) {
            continue;
        }
        let Some(source_name) = layer.source.as_deref() else {
            continue;
        };
        let Some(source_layer) = layer.source_layer.as_deref() else {
            continue;
        };
        let Some(source_tiles) = tiles.vector.get(source_name) else {
            continue;
        };
        for tile in source_tiles {
            let Some(tile_layer) = tile.layers.get(source_layer) else {
                continue;
            };
            for (feature_index, feature) in tile_layer.features.iter().enumerate() {
                if feature_index.trailing_zeros() >= 5 && slice_start.elapsed() >= WASM_SLICE_BUDGET
                {
                    yield_macrotask().await;
                    slice_start = Instant::now();
                }
                if !feature_visible(
                    camera,
                    tile.id,
                    tile_layer.extent,
                    &feature.geometry,
                    bounds,
                ) {
                    continue;
                }
                let key = TileFeatureKey {
                    fingerprint: style.fingerprint,
                    source: source_name.to_owned(),
                    tile: tile.id,
                    layer: index,
                    feature: feature_index,
                };
                if !cache.borrow().labels.contains(&key) {
                    if slice_start.elapsed() >= WASM_SLICE_BUDGET {
                        yield_macrotask().await;
                        slice_start = Instant::now();
                    }
                    let shaped = painter.shape_label(layer, camera, feature);
                    let mut cache_guard = cache.borrow_mut();
                    let _ = cache_guard.labels.get_or_insert(
                        &key,
                        |label| label.as_ref().map_or(0, CachedLabel::byte_len),
                        || shaped,
                    );
                    cache_guard.enforce_budget();
                }
                let placement = {
                    let mut cache_guard = cache.borrow_mut();
                    cache_guard
                        .labels
                        .get(&key)
                        .and_then(|label| label.as_ref())
                        .and_then(|label| {
                            let (x, y) = camera.tile_point(
                                tile.id,
                                tile_layer.extent,
                                label.anchor.0,
                                label.anchor.1,
                            );
                            if !bounds.contains((x, y)) {
                                return None;
                            }
                            painter
                                .try_place_label(label, (x, y))
                                .map(|transform| (x, y, transform))
                        })
                };
                if let Some((x, y, transform)) = placement {
                    let bx = (x / SYMBOL_BUCKET_SPAN).floor() as i32;
                    let by = (y / SYMBOL_BUCKET_SPAN).floor() as i32;
                    buckets
                        .entry((bx, by))
                        .or_default()
                        .push(PlacedLabel { key, transform });
                }
            }
        }
    }
    order_symbol_buckets(camera, buckets)
}

/// Cooperatively pre-places every [`LayerGroup::SymbolRun`] during
/// `PreparedMap::load_with_style` on `wasm32` so initial mount runs with zero
/// synchronous symbol work inside `requestAnimationFrame`.
#[cfg(target_arch = "wasm32")]
#[expect(
    clippy::future_not_send,
    reason = "symbol pre-placement runs on the single-threaded browser main thread"
)]
async fn prewarm_symbol_buckets(
    painter: &mut MapPainter,
    style: &MapStyle,
    camera: Camera,
    tiles: &SourceTiles,
    cache: &Rc<RefCell<TileCache>>,
) -> BTreeMap<(usize, usize), PrewarmedSymbols> {
    let bounds = symbol_label_bounds(camera);
    painter.occupied_labels.clear();
    let mut prewarmed = BTreeMap::new();
    for group in layer_groups(&style.layers) {
        let LayerGroup::SymbolRun { layers } = group else {
            continue;
        };
        let tile_ids = symbol_run_tile_ids_for(style, tiles, layers.clone(), camera.zoom);
        let buckets = place_symbol_buckets_cooperative(
            painter,
            style,
            layers.clone(),
            camera,
            bounds,
            tiles,
            cache,
        )
        .await;
        prewarmed.insert(
            (layers.start, layers.end),
            PrewarmedSymbols {
                camera,
                bounds,
                tiles: tile_ids,
                buckets,
            },
        );
    }
    prewarmed
}

/// Squared logical distance from `camera`'s viewport center to `tile`'s center,
/// used to order progressive tile and label reveals center-outward.
fn tile_center_distance_sq(camera: Camera, tile: TileId) -> f64 {
    let half = f64::from(TILE_SIZE) * 0.5;
    let center = camera.tile_transform(tile) * Point::new(half, half);
    let dx = f64::mul_add(f64::from(camera.viewport.width), -0.5, center.x);
    let dy = f64::mul_add(f64::from(camera.viewport.height), -0.5, center.y);
    dx.mul_add(dx, dy * dy)
}

/// A viewport-bound layer recorded once for the prepared camera — today
/// `heatmap`, whose CPU density field must not accumulate every frame — and
/// replayed under [`camera_transform`] for the live camera until the next
/// `PreparedMap`.
///
/// The recorded [`Picture`] names its image through `_registrations`, held
/// for exactly the picture's lifetime.
struct RecordedLayer {
    picture: Picture,
    _registrations: Registrations,
}

impl std::fmt::Debug for RecordedLayer {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RecordedLayer")
            .finish_non_exhaustive()
    }
}

/// One paint-order unit in the installed recording: a single style layer, a
/// maximal contiguous run of batched vector layers (`Fill`, `FillExtrusion`,
/// `Line`, `Circle`) sharing one vector source, or a maximal contiguous run of
/// `Symbol` layers recorded into a retained label picture.
enum LayerGroup {
    Single(usize),
    VectorRun {
        source: String,
        layers: std::ops::Range<usize>,
    },
    SymbolRun {
        layers: std::ops::Range<usize>,
    },
}

fn batched_vector_source(layer: &StyleLayer) -> Option<&str> {
    matches!(
        layer.kind,
        LayerKind::Fill | LayerKind::FillExtrusion | LayerKind::Line | LayerKind::Circle
    )
    .then(|| layer.source.as_deref())
    .flatten()
}

/// Groups maximal contiguous runs of batched vector layers sharing one source
/// and maximal contiguous runs of symbol layers while preserving exact style
/// paint order.
fn layer_groups(layers: &[StyleLayer]) -> Vec<LayerGroup> {
    let mut groups = Vec::new();
    let mut index = 0;
    while index < layers.len() {
        if let Some(source) = batched_vector_source(&layers[index]) {
            let mut end = index + 1;
            while end < layers.len() && batched_vector_source(&layers[end]) == Some(source) {
                end += 1;
            }
            groups.push(LayerGroup::VectorRun {
                source: source.to_owned(),
                layers: index..end,
            });
            index = end;
        } else if layers[index].kind == LayerKind::Symbol {
            let mut end = index + 1;
            while end < layers.len() && layers[end].kind == LayerKind::Symbol {
                end += 1;
            }
            groups.push(LayerGroup::SymbolRun { layers: index..end });
            index = end;
        } else {
            groups.push(LayerGroup::Single(index));
            index += 1;
        }
    }
    groups
}

/// Logical bounds around `camera`'s viewport within which symbol labels are
/// placed so short pans translate the retained label picture without
/// re-recording.
fn symbol_label_bounds(camera: Camera) -> Rect {
    let base = camera_render_bounds(camera);
    base.inflate(
        f64::from(camera.viewport.width) * 0.5,
        f64::from(camera.viewport.height) * 0.5,
    )
}

/// Whether `current`'s viewport mapped back into `recorded`'s screen space
/// stays inside `bounds`.
fn symbol_bounds_cover_viewport(recorded: Camera, bounds: Rect, current: Camera) -> bool {
    let viewport = Rect::new(
        0.0,
        0.0,
        f64::from(current.viewport.width),
        f64::from(current.viewport.height),
    );
    let mapped = camera_transform(recorded, current).map_or(viewport, |transform| {
        transform.inverse().transform_rect_bbox(viewport)
    });
    bounds.x0 <= mapped.x0
        && mapped.x1 <= bounds.x1
        && bounds.y0 <= mapped.y0
        && mapped.y1 <= bounds.y1
}

/// Logical tile span (points) of each spatial symbol-label bucket.
const SYMBOL_BUCKET_SPAN: f64 = 256.0;

/// Maximum zoom-level drift before retained symbol buckets re-record at the new
/// camera zoom (~3.5% scale change). Absorbs Web Mercator latitude-pan zoom
/// drift while re-recording promptly on user zoom gestures.
const SYMBOL_ZOOM_TOLERANCE: f64 = 0.05;

/// One placed label queued into a spatial bucket for recording into a
/// retained [`Picture`].
struct PlacedLabel {
    key: TileFeatureKey,
    transform: Affine,
}

#[cfg(target_arch = "wasm32")]
struct MissingVectorTile {
    fingerprint: u64,
    source: String,
    layers: Box<[usize]>,
    tile: Arc<VectorTile>,
}

#[cfg(target_arch = "wasm32")]
#[derive(Default)]
struct CachedVectorTiles {
    desired_tiles: HashSet<TileId>,
    desired_keys: HashSet<MountedTileKey>,
    ready: Vec<(MountedTileKey, TileId, Picture)>,
    missing_tiles: Vec<MissingVectorTile>,
}

fn order_symbol_buckets(
    camera: Camera,
    buckets: BTreeMap<(i32, i32), Vec<PlacedLabel>>,
) -> VecDeque<Vec<PlacedLabel>> {
    let center_x = f64::from(camera.viewport.width) * 0.5;
    let center_y = f64::from(camera.viewport.height) * 0.5;
    let mut ordered: Vec<((i32, i32), Vec<PlacedLabel>)> = buckets.into_iter().collect();
    ordered.sort_by(|(a, _), (b, _)| {
        let dist = |(bx, by): (i32, i32)| {
            let dx = (f64::from(bx) + 0.5).mul_add(SYMBOL_BUCKET_SPAN, -center_x);
            let dy = (f64::from(by) + 0.5).mul_add(SYMBOL_BUCKET_SPAN, -center_y);
            dx.mul_add(dx, dy * dy)
        };
        dist(*a).total_cmp(&dist(*b))
    });
    ordered
        .into_iter()
        .filter_map(|(_, labels)| (!labels.is_empty()).then_some(labels))
        .collect()
}

fn symbol_run_tile_ids_for(
    style: &MapStyle,
    tiles: &SourceTiles,
    layers: std::ops::Range<usize>,
    zoom: f64,
) -> HashSet<TileId> {
    let mut ids = HashSet::new();
    for index in layers {
        let layer = &style.layers[index];
        if !layer.active(zoom) {
            continue;
        }
        if let Some(source) = layer.source.as_deref()
            && let Some(source_tiles) = tiles.vector.get(source)
        {
            for tile in source_tiles {
                ids.insert(tile.id);
            }
        }
    }
    ids
}

fn record_one_symbol_bucket(
    labels: &[PlacedLabel],
    scale: f32,
    cache: &mut TileCache,
    registrations: &mut Registrations,
    resources: &dyn Resources,
) -> Picture {
    let scale_f64 = f64::from(scale.max(1.0));
    Picture::record(|frozen| {
        frozen.transform(Affine::scale(scale_f64), |frozen| {
            for placed in labels {
                if let Some(Some(label)) = cache.labels.get(&placed.key) {
                    MapPainter::paint_placed_label(
                        frozen,
                        label,
                        placed.transform,
                        registrations,
                        resources,
                    );
                }
            }
        });
    })
}

impl PreparedMap {
    /// Collects the clipped [`Picture`]s for every active vector tile in
    /// `source_name` / `layers`, ordered closest to `camera`'s viewport center
    /// first so progressive mounts reveal central tiles ahead of edge tiles.
    #[cfg(not(target_arch = "wasm32"))]
    fn vector_run_tiles(
        &self,
        source_name: &str,
        layers: std::ops::Range<usize>,
        camera: Camera,
    ) -> Vec<(TileRunKey, TileId, Picture)> {
        let active: Box<[usize]> = layers
            .filter(|&index| self.style.layers[index].active(camera.zoom))
            .collect();
        if active.is_empty() {
            return Vec::new();
        }
        let source_tiles = self
            .tiles
            .vector
            .get(source_name)
            .unwrap_or_else(|| panic!("vector source {source_name} was not prepared"));
        let mut ordered: Vec<&Arc<VectorTile>> = source_tiles.iter().collect();
        ordered.sort_by(|a, b| {
            tile_center_distance_sq(camera, a.id).total_cmp(&tile_center_distance_sq(camera, b.id))
        });
        let mut cache = self.cache.borrow_mut();
        let mut out = Vec::with_capacity(ordered.len());
        for tile in ordered {
            let key = TileRunKey {
                fingerprint: self.style.fingerprint,
                source: source_name.to_owned(),
                tile: tile.id,
                layers: active.clone(),
            };
            let picture = cache.pictures.get_or_insert(
                &key,
                |picture| picture.byte_len,
                || record_tile_run(&self.style.layers, &active, camera, tile),
            );
            if !picture.empty {
                out.push((key, tile.id, picture.picture.clone()));
            }
        }
        out
    }

    /// Returns whether `tile`'s screen-space footprint intersects `camera`'s
    /// viewport inflated by `margin` logical pixels.
    #[cfg(target_arch = "wasm32")]
    fn tile_intersects_viewport(camera: Camera, tile: TileId, margin: f64) -> bool {
        let transform = camera.tile_transform(tile);
        let rect = transform.transform_rect_bbox(Rect::new(
            0.0,
            0.0,
            f64::from(TILE_SIZE),
            f64::from(TILE_SIZE),
        ));
        let viewport = Rect::new(
            -margin,
            -margin,
            f64::from(camera.viewport.width) + margin,
            f64::from(camera.viewport.height) + margin,
        );
        rect.x1 >= viewport.x0
            && rect.x0 <= viewport.x1
            && rect.y1 >= viewport.y0
            && rect.y0 <= viewport.y1
    }

    /// Returns whether any non-empty cached tile for `source` intersecting the
    /// viewport is not yet mounted or queued for mounting.
    #[cfg(target_arch = "wasm32")]
    fn has_unmounted_visible_tile(
        &self,
        source_name: &str,
        layers: std::ops::Range<usize>,
        camera: Camera,
        mounted: &HashMap<MountedTileKey, MountedTile>,
        pending: &VecDeque<PendingTile>,
    ) -> bool {
        let active: Box<[usize]> = layers
            .filter(|&index| self.style.layers[index].active(camera.zoom))
            .collect();
        if active.is_empty() {
            return false;
        }
        let Some(source_tiles) = self.tiles.vector.get(source_name) else {
            return false;
        };
        let mut cache = self.cache.borrow_mut();
        source_tiles.iter().any(|tile| {
            if !Self::tile_intersects_viewport(camera, tile.id, 16.0) {
                return false;
            }
            let key = TileRunKey {
                fingerprint: self.style.fingerprint,
                source: source_name.to_owned(),
                tile: tile.id,
                layers: active.clone(),
            };
            if mounted.contains_key(&key) || pending.iter().any(|item| item.key == key) {
                return false;
            }
            cache
                .pictures
                .get(&key)
                .is_none_or(|picture| !picture.empty)
        })
    }

    /// Collects already-cached tile picture chunks on `wasm32` without
    /// synchronously recording uncached tiles inside `requestAnimationFrame`.
    ///
    /// Off-screen prefetch-ring tiles stay cached and pre-recorded in
    /// [`TileCache`], but only tiles intersecting the viewport (plus a small
    /// margin) are queued for mounting so panning never exposes an entire
    /// column of already-mounted off-screen tiles on a single frame.
    #[cfg(target_arch = "wasm32")]
    fn vector_run_tiles_cached(
        &self,
        source_name: &str,
        layers: std::ops::Range<usize>,
        camera: Camera,
    ) -> CachedVectorTiles {
        let active: Box<[usize]> = layers
            .filter(|&index| self.style.layers[index].active(camera.zoom))
            .collect();
        if active.is_empty() {
            return CachedVectorTiles::default();
        }
        let source_tiles = self
            .tiles
            .vector
            .get(source_name)
            .unwrap_or_else(|| panic!("vector source {source_name} was not prepared"));
        let mut ordered: Vec<&Arc<VectorTile>> = source_tiles.iter().collect();
        ordered.sort_by(|a, b| {
            tile_center_distance_sq(camera, a.id).total_cmp(&tile_center_distance_sq(camera, b.id))
        });
        let mut cache = self.cache.borrow_mut();
        let mut desired_tiles = HashSet::with_capacity(ordered.len());
        let mut desired_keys = HashSet::with_capacity(ordered.len());
        let mut ready = Vec::new();
        let mut missing_tiles = Vec::new();
        for tile in ordered {
            desired_tiles.insert(tile.id);
            let key = TileRunKey {
                fingerprint: self.style.fingerprint,
                source: source_name.to_owned(),
                tile: tile.id,
                layers: active.clone(),
            };
            desired_keys.insert(key.clone());
            if let Some(picture) = cache.pictures.get(&key) {
                if !picture.empty && Self::tile_intersects_viewport(camera, tile.id, 16.0) {
                    ready.push((key, tile.id, picture.picture.clone()));
                }
            } else {
                missing_tiles.push(MissingVectorTile {
                    fingerprint: self.style.fingerprint,
                    source: source_name.to_owned(),
                    layers: active.clone(),
                    tile: Arc::clone(tile),
                });
            }
        }
        CachedVectorTiles {
            desired_tiles,
            desired_keys,
            ready,
            missing_tiles,
        }
    }

    /// The tile IDs currently loaded for the vector sources named by `layers`,
    /// used to detect when newly loaded edge tiles supply unseen labels.
    fn symbol_run_tile_ids(&self, layers: std::ops::Range<usize>, zoom: f64) -> HashSet<TileId> {
        symbol_run_tile_ids_for(&self.style, &self.tiles, layers, zoom)
    }

    /// Takes cooperatively pre-placed symbol buckets if they match `camera` and
    /// `tiles` so `Retained` does zero synchronous placement on first mount.
    #[cfg(target_arch = "wasm32")]
    fn take_prewarmed_symbols(
        &mut self,
        layers: &std::ops::Range<usize>,
        camera: Camera,
        tiles: &HashSet<TileId>,
    ) -> Option<PrewarmedSymbols> {
        let key = (layers.start, layers.end);
        let matches = self.prewarmed_symbols.get(&key).is_some_and(|prewarmed| {
            (prewarmed.camera.zoom - camera.zoom).abs() <= SYMBOL_ZOOM_TOLERANCE
                && symbol_bounds_cover_viewport(prewarmed.camera, prewarmed.bounds, camera)
                && tiles.is_subset(&prewarmed.tiles)
        });
        matches
            .then(|| self.prewarmed_symbols.remove(&key))
            .flatten()
    }

    /// Runs global collision placement across `layers` within `bounds` and
    /// partitions placed labels into `256×256`-point spatial [`Picture`]s at
    /// display `scale`, ordered closest to `camera`'s viewport center first.
    #[cfg(not(target_arch = "wasm32"))]
    fn record_symbol_buckets(
        &mut self,
        layers: std::ops::Range<usize>,
        camera: Camera,
        bounds: Rect,
        scale: f32,
        registrations: &mut Registrations,
        resources: &dyn Resources,
    ) -> Vec<Picture> {
        let Self {
            style,
            tiles,
            painter,
            cache,
            ..
        } = self;
        let mut cache = cache.borrow_mut();
        let mut buckets: BTreeMap<(i32, i32), Vec<PlacedLabel>> = BTreeMap::new();
        for index in layers {
            let layer = &style.layers[index];
            if !layer.active(camera.zoom) {
                continue;
            }
            painter.place_symbol_layer(
                style,
                index,
                layer,
                camera,
                tiles,
                bounds,
                &mut cache,
                &mut buckets,
            );
        }
        order_symbol_buckets(camera, buckets)
            .into_iter()
            .map(|labels| {
                record_one_symbol_bucket(&labels, scale, &mut cache, registrations, resources)
            })
            .collect()
    }

    /// Records style layer `index` as it reads at `camera`'s zoom.
    fn record_layer(
        &mut self,
        recorder: &mut Recorder,
        index: usize,
        camera: Camera,
        live: &Binding<Camera>,
        resources: &dyn Resources,
    ) {
        let Self {
            style,
            camera: record_camera,
            tiles,
            painter,
            registrations,
            label_registrations,
            recorded,
            cache,
            ..
        } = self;
        painter.paint_layer(
            recorder,
            style,
            index,
            *record_camera,
            camera,
            live,
            tiles,
            &mut cache.borrow_mut(),
            recorded,
            registrations,
            label_registrations,
            resources,
        );
    }

    /// Forgets what was registered with an engine that is gone.
    fn engine_replaced(&mut self) {
        self.registrations = Registrations::default();
        self.label_registrations = Registrations::default();
        self.recorded.clear();
    }

    /// Whether style layer `index` is drawn at `zoom`.
    fn layer_active(&self, index: usize, zoom: f64) -> bool {
        self.style.layers[index].active(zoom)
    }

    /// Whether style layer `index` reads the zoom beyond switching on and off:
    /// a camera that changes zoom records it again.
    fn layer_reads_zoom(&self, index: usize) -> bool {
        matches!(
            self.style.layers[index].kind,
            LayerKind::Background | LayerKind::Raster | LayerKind::Hillshade
        )
    }
}

/// The affine mapping screen space under `source` to screen space under
/// `target`: scale by the zoom difference around the shared region center.
/// Returns `None` when the cameras coincide (the replay applies the
/// identity).
/// Returns the screen-space transform mapping a retained symbol bucket
/// recorded at `source` onto `target`.
///
/// Within [`SYMBOL_ZOOM_TOLERANCE`], symbol buckets stay at unit scale (`1.0`)
/// and follow the camera by pure translation. Allowing Web Mercator latitude
/// pan drift (`scale ≈ 1.0001`) or tiny zoom animation start steps (`+0.001`)
/// to perturb `scale` above `1.0` would cross Cherenkov's half-octave `Picture`
/// density-bucket boundary (`ceil(log2(scale) * 2)`) across every mounted
/// symbol bucket on a single frame.
fn symbol_camera_transform(source: Camera, target: Camera) -> Affine {
    if source.region == target.region && source.viewport == target.viewport {
        return Affine::IDENTITY;
    }
    if (target.zoom - source.zoom).abs() <= SYMBOL_ZOOM_TOLERANCE {
        let source_center = source.coordinate_point(source.region.center);
        let target_source_center = target.coordinate_point(source.region.center);
        return Affine::translate((
            target_source_center.0 - source_center.0,
            target_source_center.1 - source_center.1,
        ));
    }
    camera_transform(source, target).unwrap_or(Affine::IDENTITY)
}

fn camera_transform(source: Camera, target: Camera) -> Option<Affine> {
    if source.region == target.region && source.viewport == target.viewport {
        return None;
    }
    let scale = (target.zoom - source.zoom).exp2();
    let source_center = source.coordinate_point(source.region.center);
    let target_source_center = target.coordinate_point(source.region.center);
    Some(Affine::new([
        scale,
        0.0,
        0.0,
        scale,
        scale.mul_add(-source_center.0, target_source_center.0),
        scale.mul_add(-source_center.1, target_source_center.1),
    ]))
}

#[allow(
    clippy::future_not_send,
    reason = "tile loading runs on WaterUI's main-thread local executor and uses an Rc tile cache"
)]
async fn load_source_tiles(
    options: &MapGpu,
    source_name: &str,
    source: &TileSource,
    ids: &[TileId],
    cache: Rc<RefCell<TileCache>>,
) -> Result<LoadedTiles, MapLoadError> {
    let encoding = source.encoding;
    match source.kind {
        SourceKind::Vector => {
            #[cfg(not(target_arch = "wasm32"))]
            let result = load_tiles(
                options,
                source_name,
                source,
                ids,
                cache,
                |cache| &mut cache.vector,
                move |id, bytes| VectorTile::decode(id, &bytes),
            )
            .await;
            #[cfg(target_arch = "wasm32")]
            let result =
                load_vector_tiles_cooperative(options, source_name, source, ids, cache).await;
            result.map(LoadedTiles::Vector)
        }
        SourceKind::Raster => load_tiles(
            options,
            source_name,
            source,
            ids,
            cache,
            |cache| &mut cache.raster,
            move |id, bytes| RasterTile::decode(id, &bytes),
        )
        .await
        .map(LoadedTiles::Raster),
        SourceKind::RasterDem => load_tiles(
            options,
            source_name,
            source,
            ids,
            cache,
            |cache| &mut cache.dem,
            move |id, bytes| DemTile::decode(id, &bytes, encoding),
        )
        .await
        .map(LoadedTiles::Dem),
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[allow(
    clippy::future_not_send,
    reason = "tile loading runs on WaterUI's main-thread local executor and uses an Rc tile cache"
)]
async fn load_tiles<T, Decode>(
    options: &MapGpu,
    source_name: &str,
    source: &TileSource,
    ids: &[TileId],
    cache: Rc<RefCell<TileCache>>,
    select: fn(&mut TileCache) -> &mut TileMap<T>,
    decode: Decode,
) -> Result<Vec<Arc<T>>, MapLoadError>
where
    T: CachedTile + Send + 'static,
    Decode: Fn(TileId, zenwave::utils::Bytes) -> Result<T, MapLoadError> + Clone + Send + 'static,
{
    if source.templates.is_empty() {
        return Err(MapLoadError::Unsupported(format!(
            "source {source_name} has no tile templates"
        )));
    }
    let requests = ids.iter().copied().enumerate().map(|(index, id)| {
        let cached = select(&mut cache.borrow_mut()).get(source_name, id);
        let source_name = source_name.to_owned();
        let template_index = (usize::try_from(id.x).unwrap_or(0)
            + usize::try_from(id.y).unwrap_or(0))
            % source.templates.len();
        let url = tile_url(&source.templates[template_index], id);
        let cache = Rc::clone(&cache);
        let decode = decode.clone();
        async move {
            if let Some(tile) = cached {
                return Ok((index, tile));
            }
            let bytes = network::fetch(
                &url,
                options.maximum_tile_bytes.get(),
                options.network_request_timeout(),
            )
            .await?;
            let tile = Arc::new(unblock(move || decode(id, bytes)).await?);
            let mut cache = cache.borrow_mut();
            if let Some((replaced_source, replaced_tile)) =
                select(&mut cache).insert(source_name, &tile)
            {
                cache.pictures.release_tile(&replaced_source, replaced_tile);
            }
            cache.enforce_budget();
            Ok::<_, MapLoadError>((index, tile))
        }
    });
    let mut requests =
        stream::iter(requests).buffer_unordered(options.in_flight_tile_request_limit().get());
    let mut tiles = vec![None; ids.len()];
    while let Some(result) = requests.next().await {
        let (index, tile) = result?;
        tiles[index] = Some(tile);
        futures_lite::future::yield_now().await;
    }
    Ok(tiles
        .into_iter()
        .map(|tile| tile.expect("every requested map tile must complete"))
        .collect())
}

#[cfg(target_arch = "wasm32")]
#[allow(
    clippy::future_not_send,
    reason = "tile loading runs on WaterUI's main-thread local executor and uses an Rc tile cache"
)]
async fn load_vector_tiles_cooperative(
    options: &MapGpu,
    source_name: &str,
    source: &TileSource,
    ids: &[TileId],
    cache: Rc<RefCell<TileCache>>,
) -> Result<Vec<Arc<VectorTile>>, MapLoadError> {
    enum Fetched {
        Cached(Arc<VectorTile>),
        Bytes(TileId, zenwave::utils::Bytes),
    }
    if source.templates.is_empty() {
        return Err(MapLoadError::Unsupported(format!(
            "source {source_name} has no tile templates"
        )));
    }
    let requests = ids.iter().copied().enumerate().map(|(index, id)| {
        let cached = cache.borrow_mut().vector.get(source_name, id);
        let template_index = (usize::try_from(id.x).unwrap_or(0)
            + usize::try_from(id.y).unwrap_or(0))
            % source.templates.len();
        let url = tile_url(&source.templates[template_index], id);
        async move {
            if let Some(tile) = cached {
                return Ok((index, Fetched::Cached(tile)));
            }
            let bytes = network::fetch(
                &url,
                options.maximum_tile_bytes.get(),
                options.network_request_timeout(),
            )
            .await?;
            Ok::<_, MapLoadError>((index, Fetched::Bytes(id, bytes)))
        }
    });
    let mut requests =
        stream::iter(requests).buffer_unordered(options.in_flight_tile_request_limit().get());
    let mut tiles = vec![None; ids.len()];
    while let Some(result) = requests.next().await {
        let (index, fetched) = result?;
        let tile = match fetched {
            Fetched::Cached(tile) => tile,
            Fetched::Bytes(id, bytes) => {
                yield_macrotask().await;
                let tile = Arc::new(
                    VectorTile::decode_cooperative(
                        id,
                        bytes.to_vec(),
                        WASM_SLICE_BUDGET,
                        yield_macrotask,
                    )
                    .await?,
                );
                let mut cache = cache.borrow_mut();
                if let Some((replaced_source, replaced_tile)) =
                    cache.vector.insert(source_name.to_owned(), &tile)
                {
                    cache.pictures.release_tile(&replaced_source, replaced_tile);
                }
                cache.enforce_budget();
                tile
            }
        };
        tiles[index] = Some(tile);
    }
    Ok(tiles
        .into_iter()
        .map(|tile| tile.expect("every requested map tile must complete"))
        .collect())
}

#[cfg(target_arch = "wasm32")]
#[allow(
    clippy::future_not_send,
    reason = "tile loading runs on WaterUI's main-thread local executor and uses an Rc tile cache"
)]
async fn load_tiles<T, Decode>(
    options: &MapGpu,
    source_name: &str,
    source: &TileSource,
    ids: &[TileId],
    cache: Rc<RefCell<TileCache>>,
    select: fn(&mut TileCache) -> &mut TileMap<T>,
    decode: Decode,
) -> Result<Vec<Arc<T>>, MapLoadError>
where
    T: CachedTile + Send + 'static,
    Decode: Fn(TileId, zenwave::utils::Bytes) -> Result<T, MapLoadError> + Clone + Send + 'static,
{
    enum Fetched<T> {
        Cached(Arc<T>),
        Bytes(TileId, zenwave::utils::Bytes),
    }
    if source.templates.is_empty() {
        return Err(MapLoadError::Unsupported(format!(
            "source {source_name} has no tile templates"
        )));
    }
    let requests = ids.iter().copied().enumerate().map(|(index, id)| {
        let cached = select(&mut cache.borrow_mut()).get(source_name, id);
        let template_index = (usize::try_from(id.x).unwrap_or(0)
            + usize::try_from(id.y).unwrap_or(0))
            % source.templates.len();
        let url = tile_url(&source.templates[template_index], id);
        async move {
            if let Some(tile) = cached {
                return Ok((index, Fetched::Cached(tile)));
            }
            let bytes = network::fetch(
                &url,
                options.maximum_tile_bytes.get(),
                options.network_request_timeout(),
            )
            .await?;
            Ok::<_, MapLoadError>((index, Fetched::Bytes(id, bytes)))
        }
    });
    let mut requests =
        stream::iter(requests).buffer_unordered(options.in_flight_tile_request_limit().get());
    let mut tiles = vec![None; ids.len()];
    while let Some(result) = requests.next().await {
        let (index, fetched) = result?;
        let tile = match fetched {
            Fetched::Cached(tile) => tile,
            Fetched::Bytes(id, bytes) => {
                // On single-threaded wasm32, yield a browser macrotask before
                // decoding each tile so concurrent fetch completions never
                // pile up in one microtask checkpoint.
                yield_macrotask().await;
                let decode = decode.clone();
                let tile = Arc::new(unblock(move || decode(id, bytes)).await?);
                let mut cache = cache.borrow_mut();
                if let Some((replaced_source, replaced_tile)) =
                    select(&mut cache).insert(source_name.to_owned(), &tile)
                {
                    cache.pictures.release_tile(&replaced_source, replaced_tile);
                }
                cache.enforce_budget();
                tile
            }
        };
        tiles[index] = Some(tile);
    }
    Ok(tiles
        .into_iter()
        .map(|tile| tile.expect("every requested map tile must complete"))
        .collect())
}

fn tile_url(template: &str, id: TileId) -> String {
    template
        .replace("{z}", &id.z.to_string())
        .replace("{x}", &id.x.to_string())
        .replace("{y}", &id.y.to_string())
}

#[derive(Debug)]
struct MapSceneState {
    style: Option<MapStyle>,
    prepared: Option<PreparedMap>,
    prepared_generation: Option<u64>,
    pending_prepared: Option<(u64, PreparedMap)>,
    request: Option<RequestKey>,
    generation: u64,
    last_error: Option<String>,
}

#[derive(Debug, Clone, Copy)]
struct NetworkRetryState {
    policy: crate::MapNetworkRetryPolicy,
    attempt: u32,
}

impl NetworkRetryState {
    const fn new(policy: crate::MapNetworkRetryPolicy) -> Self {
        Self { policy, attempt: 1 }
    }

    fn retry_after(&mut self, error: &MapLoadError) -> Option<core::time::Duration> {
        if !error.is_retryable() || self.attempt >= self.policy.maximum_attempts().get() {
            return None;
        }
        let delay = self.policy.delay_after_failure(self.attempt);
        self.attempt += 1;
        Some(delay)
    }

    const fn failed_attempt(self) -> u32 {
        self.attempt - 1
    }
}

struct MapRequestTask {
    generation: u64,
    map_style: waterui_map::MapStyle,
    status: Option<Binding<MapStatus>>,
    region: Region,
    viewport: Viewport,
    options: MapGpu,
    fonts: FontCollection,
    state: Rc<RefCell<MapSceneState>>,
    cache: Rc<RefCell<TileCache>>,
    shared: Arc<Shared>,
}

impl MapRequestTask {
    fn is_current(&self) -> bool {
        self.state.borrow().generation == self.generation
    }

    fn trace_cancellation(&self, reason: &'static str) {
        tracing::debug!(
            generation = self.generation,
            current_generation = self.state.borrow().generation,
            state = ?Rc::as_ptr(&self.state),
            reason,
            "stopped superseded GPU map request work"
        );
    }

    #[expect(
        clippy::future_not_send,
        reason = "map request attempts run on WaterUI's main-thread local executor and retain main-thread scene caches"
    )]
    async fn load_attempt(
        &self,
        cached_style: &mut Option<MapStyle>,
    ) -> Option<Result<(MapStyle, PreparedMap), MapLoadError>> {
        let style = match cached_style.clone() {
            Some(style) => Ok(style),
            None => MapStyle::load(&self.options, self.map_style).await,
        };
        if !self.is_current() {
            self.trace_cancellation("cancelled superseded GPU map style load");
            return None;
        }
        let style = match style {
            Ok(style) => style,
            Err(error) => return Some(Err(error)),
        };
        if cached_style.is_none() {
            self.state.borrow_mut().style = Some(style.clone());
            *cached_style = Some(style.clone());
        }
        let result = PreparedMap::load_with_style(
            &self.options,
            style.clone(),
            self.region,
            self.viewport,
            Rc::clone(&self.cache),
            self.fonts.clone(),
        )
        .await
        .map(|prepared| (style, prepared));
        Some(result)
    }

    #[expect(
        clippy::future_not_send,
        reason = "map request retries run on WaterUI's main-thread local executor and retain main-thread scene caches"
    )]
    async fn load_with_retry(&self) -> Option<Result<(MapStyle, PreparedMap), MapLoadError>> {
        let mut cached_style = self.state.borrow().style.clone();
        let mut retry = NetworkRetryState::new(self.options.retry_policy());
        loop {
            if !self.is_current() {
                self.trace_cancellation("cancelled superseded GPU map request");
                return None;
            }
            let attempt_result = self.load_attempt(&mut cached_style).await?;
            if !self.is_current() {
                self.trace_cancellation("cancelled superseded GPU map request");
                return None;
            }
            match attempt_result {
                Ok(result) => return Some(Ok(result)),
                Err(error) => {
                    let Some(delay) = retry.retry_after(&error) else {
                        return Some(Err(error));
                    };
                    tracing::warn!(
                        generation = self.generation,
                        failed_attempt = retry.failed_attempt(),
                        maximum_attempts = retry.policy.maximum_attempts().get(),
                        retry_after_ms = delay.as_secs_f64() * 1_000.0,
                        %error,
                        "retrying transient GPU map network failure"
                    );
                    native_executor::sleep(delay).await;
                }
            }
        }
    }

    fn finish(&self, result: Result<(MapStyle, PreparedMap), MapLoadError>) {
        let mut state = self.state.borrow_mut();
        if state.generation != self.generation {
            drop(state);
            self.trace_cancellation("discarded superseded GPU map request");
            return;
        }
        match result {
            Ok((style, prepared)) => {
                state.style = Some(style);
                state.pending_prepared = Some((self.generation, prepared));
                state.last_error = None;
                if let Some(status) = &self.status {
                    status.set(MapStatus::Ready);
                }
                tracing::debug!(
                    generation = self.generation,
                    state = ?Rc::as_ptr(&self.state),
                    "completed GPU map request"
                );
            }
            Err(error) => {
                tracing::warn!(
                    generation = self.generation,
                    %error,
                    "GPU map request failed without replacing the last prepared frame"
                );
                if let Some(status) = &self.status {
                    status.set(MapStatus::Failed(error.to_string().into()));
                }
                state.last_error = Some(error.to_string());
            }
        }
        drop(state);
        self.shared.wake();
    }

    #[expect(
        clippy::future_not_send,
        reason = "map request tasks run on WaterUI's main-thread local executor and retain main-thread scene caches"
    )]
    async fn run(self) {
        if let Some(result) = self.load_with_retry().await {
            self.finish(result);
        }
    }
}

#[derive(Debug)]
struct ResolvedMapFrame {
    viewport: Viewport,
    camera: Option<Camera>,
    /// The generation a resolved frame was prepared at.
    prepared_generation: Option<u64>,
    annotations: Vec<ResolvedAnnotation>,
    selected_annotation: Option<Id>,
    location: Option<Location>,
    animating: bool,
}

#[derive(Debug, Clone, Copy)]
struct CameraTransition {
    from: Region,
    to: Region,
    started_at: Instant,
}

#[derive(Debug)]
struct CameraMotion {
    displayed: Region,
    target: Region,
    transition: Option<CameraTransition>,
}

impl CameraMotion {
    const fn new(region: Region) -> Self {
        Self {
            displayed: region,
            target: region,
            transition: None,
        }
    }

    fn update(&mut self, target: Region, animate: bool, animation: &Animation) -> (Region, bool) {
        let now = Instant::now();
        let (current, _) = self.sample(animation, now);
        if target != self.target {
            self.target = target;
            if animate {
                self.transition = Some(CameraTransition {
                    from: current,
                    to: target,
                    started_at: now,
                });
            } else {
                self.displayed = target;
                self.transition = None;
            }
        }
        self.sample(animation, now)
    }

    fn sample(&mut self, animation: &Animation, now: Instant) -> (Region, bool) {
        let Some(transition) = self.transition else {
            return (self.displayed, false);
        };
        let elapsed = now.duration_since(transition.started_at);
        if animation.is_complete(elapsed) {
            self.displayed = transition.to;
            self.transition = None;
            return (self.displayed, false);
        }
        self.displayed =
            interpolate_region(transition.from, transition.to, animation.progress(elapsed));
        (self.displayed, true)
    }
}

fn interpolate_region(from: Region, to: Region, progress: f64) -> Region {
    assert!(
        from.latitude_delta.is_finite()
            && from.latitude_delta > 0.0
            && from.longitude_delta.is_finite()
            && from.longitude_delta > 0.0
            && to.latitude_delta.is_finite()
            && to.latitude_delta > 0.0
            && to.longitude_delta.is_finite()
            && to.longitude_delta > 0.0,
        "Map camera animation requires finite positive spans"
    );
    let latitude = (to.center.latitude.get() - from.center.latitude.get())
        .mul_add(progress, from.center.latitude.get());
    let longitude_delta =
        (to.center.longitude.get() - from.center.longitude.get() + 180.0).rem_euclid(360.0) - 180.0;
    let longitude = longitude_delta.mul_add(progress, from.center.longitude.get());
    let latitude_delta = ((to.latitude_delta.ln() - from.latitude_delta.ln())
        .mul_add(progress, from.latitude_delta.ln()))
    .exp();
    let longitude_delta = ((to.longitude_delta.ln() - from.longitude_delta.ln())
        .mul_add(progress, from.longitude_delta.ln()))
    .exp();
    Region::new(
        crate::map_coordinate(latitude, longitude, latitude_delta),
        latitude_delta,
        longitude_delta,
    )
}

/// The live state of one GPU map: its signals, camera, tile loading and
/// gestures. [`map_surface`] turns it into a view that draws it.
pub struct MapScene {
    options: MapGpu,
    region: Computed<Region>,
    request_region: Computed<Region>,
    animate_camera_changes: Computed<bool>,
    annotations: Computed<Vec<ResolvedAnnotation>>,
    selection: Option<Binding<Option<Id>>>,
    location: Computed<Option<Location>>,
    map_style: waterui_map::MapStyle,
    status: Option<Binding<MapStatus>>,
    chrome: MapChrome,
    /// The mailbox with the render-thread half, whose wake this map's
    /// signals and tile loads use.
    shared: Arc<Shared>,
    /// Counts the changes to what the overlays show (pins, the user's
    /// location), so the overlays record again only when one happened.
    overlay_epoch: Rc<Cell<u64>>,
    state: Rc<RefCell<MapSceneState>>,
    cache: Rc<RefCell<TileCache>>,
    viewport_size: Binding<Option<(f32, f32)>>,
    _watchers: Vec<BoxWatcherGuard>,
    painter: MapPainter,
    camera_motion: CameraMotion,
    /// The fonts the overlays name.
    registrations: Registrations,
    /// The gesture controller this surface drives, when the view is
    /// interactive — `None` on a static map.
    interaction: Option<Rc<MapGestureController>>,
    /// Tracks the camera's gesture origin across a continuous scroll.
    surface_camera: SurfaceCameraGesture,
    /// Pixel pan accumulated since the current scroll gesture started.
    scroll_offset: Point,
}

impl std::fmt::Debug for MapScene {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("MapScene").finish_non_exhaustive()
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "validated positive scene dimensions are quantized to the integer GPU viewport domain"
)]
impl MapScene {
    /// Creates live scene content from the semantic map configuration.
    #[must_use]
    pub fn new(config: &MapConfig, options: MapGpu, fonts: FontCollection) -> Self {
        let region = config.camera().computed();
        let request_region = region.clone();
        Self::with_viewport_signal(
            config,
            options,
            fonts,
            binding(None),
            region,
            request_region,
            Computed::constant(false),
        )
    }

    pub(crate) fn with_viewport_signal(
        config: &MapConfig,
        options: MapGpu,
        fonts: FontCollection,
        viewport_size: Binding<Option<(f32, f32)>>,
        region: Computed<Region>,
        request_region: Computed<Region>,
        animate_camera_changes: Computed<bool>,
    ) -> Self {
        let location = config
            .user_location()
            .filter(|_| config.user_location_visibility().is_visible())
            .cloned()
            .unwrap_or_else(|| Computed::constant(None));
        let selection = config.selection().cloned();
        let shared = Arc::new(Shared::default());
        let overlay_epoch = Rc::new(Cell::new(0));
        let initial_region = region.snapshot();
        let mut watchers = Vec::with_capacity(5);
        for signal in [&region as &dyn ErasedWakeSignal, &request_region] {
            watchers.push(signal.wake_guard(Arc::clone(&shared), None));
        }
        // What the overlays show: a change records them again.
        for signal in [
            config.resolved_annotations() as &dyn ErasedWakeSignal,
            &location,
        ] {
            watchers.push(signal.wake_guard(Arc::clone(&shared), Some(Rc::clone(&overlay_epoch))));
        }
        if let Some(selection) = &selection {
            watchers.push(
                selection
                    .computed()
                    .wake_guard(Arc::clone(&shared), Some(Rc::clone(&overlay_epoch))),
            );
        }
        Self {
            cache: Rc::new(RefCell::new(TileCache::new(options.tile_cache_bytes.get()))),
            options,
            viewport_size,
            region,
            request_region,
            animate_camera_changes,
            annotations: config.resolved_annotations().clone(),
            selection,
            location,
            map_style: config.style(),
            status: config.status().cloned(),
            chrome: MapChrome {
                compass: config.compass_visibility(),
                scale: config.scale_visibility(),
            },
            shared,
            overlay_epoch,
            state: Rc::new(RefCell::new(MapSceneState {
                style: None,
                prepared: None,
                prepared_generation: None,
                pending_prepared: None,
                request: None,
                generation: 0,
                last_error: None,
            })),
            _watchers: watchers,
            painter: MapPainter::new(fonts),
            camera_motion: CameraMotion::new(initial_region),
            registrations: Registrations::default(),
            interaction: None,
            surface_camera: SurfaceCameraGesture::default(),
            scroll_offset: Point::ZERO,
        }
    }

    fn request(&self, viewport: Viewport) {
        let region = self.request_region.snapshot();
        let key = RequestKey { region, viewport };
        if self.state.borrow().request.as_ref() == Some(&key) {
            return;
        }
        let generation = {
            let mut state = self.state.borrow_mut();
            state.generation = state
                .generation
                .checked_add(1)
                .expect("Map load generation overflowed");
            state.request = Some(key);
            state.pending_prepared = None;
            state.last_error = None;
            state.generation
        };
        if let Some(status) = &self.status {
            status.set(MapStatus::Loading);
        }
        tracing::debug!(
            generation,
            width = viewport.width,
            height = viewport.height,
            latitude = region.center.latitude.get(),
            longitude = region.center.longitude.get(),
            latitude_delta = region.latitude_delta,
            longitude_delta = region.longitude_delta,
            state = ?Rc::as_ptr(&self.state),
            "started GPU map request"
        );
        let task = MapRequestTask {
            generation,
            map_style: self.map_style,
            status: self.status.clone(),
            region,
            viewport,
            options: self.options.clone(),
            fonts: self.painter.fonts.clone(),
            state: Rc::clone(&self.state),
            cache: Rc::clone(&self.cache),
            shared: Arc::clone(&self.shared),
        }
        .run();
        #[cfg(not(target_arch = "wasm32"))]
        spawn_local(task).detach();
        #[cfg(target_arch = "wasm32")]
        crate::spawn_wasm_background(task);
    }

    fn resolve_frame(&mut self, width: f32, height: f32) -> ResolvedMapFrame {
        let size = (width.max(1.0), height.max(1.0));
        if self.viewport_size.snapshot() != Some(size) {
            self.viewport_size.set(Some(size));
        }
        let viewport = Viewport {
            width: size.0 as u32,
            height: size.1 as u32,
        };
        let (region, animating) = self.camera_motion.update(
            self.region.snapshot(),
            self.animate_camera_changes.snapshot(),
            &self.options.camera_animation,
        );
        if !animating {
            self.request(viewport);
        }

        let mut state = self.state.borrow_mut();
        if !animating && let Some((generation, prepared)) = state.pending_prepared.take() {
            state.prepared = Some(prepared);
            state.prepared_generation = Some(generation);
            tracing::debug!(
                generation,
                state = ?Rc::as_ptr(&self.state),
                "activated prepared GPU map"
            );
        }
        let camera = state
            .style
            .as_ref()
            .map(|_| MapStyle::camera_zoom_range())
            .and_then(|(min_zoom, max_zoom)| {
                state
                    .prepared
                    .as_ref()
                    .map(|_| Camera::new(region, viewport, min_zoom, max_zoom))
            });
        ResolvedMapFrame {
            viewport,
            camera,
            prepared_generation: state.prepared_generation,
            annotations: self.annotations.snapshot(),
            selected_annotation: self.selection.as_ref().and_then(Signal::snapshot),
            location: self.location.snapshot(),
            animating,
        }
    }
}

/// A signal whose changes wake the host for another frame.
trait ErasedWakeSignal {
    /// Wakes `shared`'s host on every change, and counts the change in
    /// `epoch` when asked to.
    fn wake_guard(&self, shared: Arc<Shared>, epoch: Option<Rc<Cell<u64>>>) -> BoxWatcherGuard;
}

impl<T: 'static> ErasedWakeSignal for Computed<T> {
    fn wake_guard(&self, shared: Arc<Shared>, epoch: Option<Rc<Cell<u64>>>) -> BoxWatcherGuard {
        self.watch(move |_| {
            if let Some(epoch) = &epoch {
                epoch.set(epoch.get().wrapping_add(1));
            }
            shared.wake();
        })
    }
}

impl MapScene {
    /// The mailbox this map's signals and tile loads wake the host through.
    pub(crate) fn shared(&self) -> Arc<Shared> {
        Arc::clone(&self.shared)
    }

    /// Forgets everything registered with an engine that is gone: its fonts
    /// and images, and the pictures and replays that name them.
    pub(crate) fn engine_replaced(&mut self) {
        self.registrations = Registrations::default();
        {
            let mut state = self.state.borrow_mut();
            if let Some(prepared) = state.prepared.as_mut() {
                prepared.engine_replaced();
            }
            if let Some((_, prepared)) = state.pending_prepared.as_mut() {
                prepared.engine_replaced();
            }
        }
        self.cache.borrow_mut().pictures.clear();
    }

    /// Whether this map takes input on its surface.
    pub(crate) const fn wants_input_events(&self) -> bool {
        self.interaction.is_some() || self.selection.is_some()
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the scroll offset is a display-space pixel distance and the viewport size is clamped to at least one"
    )]
    pub(crate) fn input(&mut self, event: &SurfaceInputEvent) {
        if let SurfaceInputEvent::PointerButton {
            pressed: true,
            button: SurfacePointerButton::Primary,
            position,
            ..
        } = event
        {
            self.select_annotation_at(*position);
            return;
        }
        let SurfaceInputEvent::Scroll {
            delta_x,
            delta_y,
            unit,
            phase,
            ..
        } = event
        else {
            return;
        };
        // Line deltas are wheel notches; the map's own scrolling is the
        // trackpad's pixel stream.
        if *unit != ScrollUnit::Pixel {
            return;
        }
        let Some(interaction) = self.interaction.clone() else {
            return;
        };
        let Some((width, height)) = self.viewport_size.snapshot() else {
            return;
        };
        let viewport = Viewport {
            width: width.max(1.0) as u32,
            height: height.max(1.0) as u32,
        };
        // A contact sequence and a momentum sequence are each one pan: it
        // goes live on every delta and settles when its sequence ends.
        // Contact ends before any momentum, and the map cannot know whether
        // momentum follows, so contact settles at its own end and momentum
        // pans as a gesture of its own from the settled camera. A discrete
        // delta is complete on its own: it goes live and settles at once.
        let (carries_delta, settles) = match phase {
            ScrollPhase::Discrete => (true, true),
            ScrollPhase::Contact(step) | ScrollPhase::Momentum(step) => match step {
                GesturePhase::Started | GesturePhase::Moved => (true, false),
                GesturePhase::Ended => (true, true),
                // The platform abandoned the gesture: like the map's drag and
                // magnification gestures, keep the camera the user last saw
                // (the abandoned delta is not applied) and settle there.
                GesturePhase::Cancelled => (false, true),
            },
        };
        if carries_delta {
            // Scroll deltas are content-relative: `delta_x` is positive when
            // the content should move left, which is a negative pixel
            // translation.
            self.scroll_offset.x -= delta_x;
            self.scroll_offset.y -= delta_y;
            self.surface_camera.apply(
                &interaction,
                SurfaceGesture::pan(self.scroll_offset, true),
                viewport,
            );
        }
        if settles {
            self.surface_camera.apply(
                &interaction,
                SurfaceGesture::pan(self.scroll_offset, false),
                viewport,
            );
            self.scroll_offset = Point::ZERO;
        }
        self.shared.wake();
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the viewport dimensions are clamped to at least one point"
    )]
    fn select_annotation_at(&self, position: Point) {
        /// Tap hit-test radius around a map annotation pin in logical points.
        const ANNOTATION_HIT_RADIUS_PT: f64 = 18.0;

        let Some(selection) = &self.selection else {
            return;
        };
        let Some((width, height)) = self.viewport_size.snapshot() else {
            return;
        };
        let viewport = Viewport {
            width: width.max(1.0) as u32,
            height: height.max(1.0) as u32,
        };
        let (min_zoom, max_zoom) = MapStyle::camera_zoom_range();
        let camera = Camera::new(self.region.snapshot(), viewport, min_zoom, max_zoom);
        let max_distance_sq = ANNOTATION_HIT_RADIUS_PT * ANNOTATION_HIT_RADIUS_PT;
        let hit = self
            .annotations
            .snapshot()
            .into_iter()
            .filter_map(|annotation| {
                let (x, y) = camera.coordinate_point(annotation.coordinate());
                let dx = position.x - x;
                let dy = position.y - y;
                let distance_sq = dx.mul_add(dx, dy * dy);
                (distance_sq <= max_distance_sq).then_some((distance_sq, annotation.id()))
            })
            .min_by(|(a, _), (b, _)| a.total_cmp(b))
            .map(|(_, id)| id);
        if selection.snapshot() != hit {
            selection.set(hit);
            self.overlay_epoch
                .set(self.overlay_epoch.get().wrapping_add(1));
            self.shared.wake();
        }
    }
}

/// One increment of a surface camera gesture, assembled from
/// [`SurfaceInputEvent::Scroll`] deltas (or by a test driving the gesture
/// math directly): a pixel pan, a pinch scale around an optional focal
/// point, and whether the gesture is still in flight.
#[derive(Clone, Copy)]
struct SurfaceGesture {
    pinch_scale: f32,
    pinch_center: Option<Point>,
    pan_offset: Point,
    active: bool,
}

impl SurfaceGesture {
    /// A pan-only gesture applying `offset` pixels.
    const fn pan(offset: Point, active: bool) -> Self {
        Self {
            pinch_scale: 1.0,
            pinch_center: None,
            pan_offset: offset,
            active,
        }
    }
}

/// Camera gesture driven by the surface's input events — trackpad scrolls on
/// desktop. Pinch-to-zoom reaches the map through the view's
/// `MagnificationGesture` metadata rather than a surface event.
#[derive(Default)]
struct SurfaceCameraGesture {
    origin: Option<Region>,
}

impl SurfaceCameraGesture {
    fn apply(
        &mut self,
        interaction: &MapGestureController,
        gesture: SurfaceGesture,
        viewport: Viewport,
    ) {
        if gesture.active && self.origin.is_none() {
            self.origin = Some(interaction.region.snapshot());
            interaction.animate_camera_changes.set(false);
        }
        let Some(origin) = self.origin else {
            return;
        };
        let width = gpu_scalar(viewport.width);
        let height = gpu_scalar(viewport.height);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "display-space gesture offsets fit the f32 translation domain"
        )]
        let pan_x = gesture.pan_offset.x as f32;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "display-space gesture offsets fit the f32 translation domain"
        )]
        let pan_y = gesture.pan_offset.y as f32;
        let mut region = crate::translated_region(
            origin,
            pan_x,
            pan_y,
            f64::from(viewport.width),
            f64::from(viewport.height),
        );
        // A pinch zooms around its focal point; without one (trackpad pinch
        // that never reported a center) the viewport center anchors the zoom.
        if (gesture.pinch_scale - 1.0).abs() > f32::EPSILON {
            let (center_x, center_y) = gesture.pinch_center.map_or_else(
                || (f64::from(width / 2.0), f64::from(height / 2.0)),
                |center| (center.x, center.y),
            );
            #[expect(
                clippy::cast_possible_truncation,
                reason = "the focal point is a display-space position"
            )]
            {
                region = crate::magnified_region(
                    region,
                    f64::from(gesture.pinch_scale),
                    center_x as f32,
                    center_y as f32,
                    width,
                    height,
                );
            }
        }
        if gesture.active {
            interaction.set_live_region(region);
        } else {
            interaction.settle_region(region);
            self.origin = None;
        }
    }
}

/// Renders a custom [`MapScene`] as a view.
///
/// This is the public path from a hand-built scene to a renderable view: build
/// a [`MapScene`] from a [`MapConfig`](waterui_map::MapConfig), hand it here,
/// and place the returned [`GpuView`] like any other view. The built-in
/// `Map` view goes through the same surface, adding the gesture
/// controller that drives pan and zoom.
#[must_use]
pub fn map_surface(map: MapScene) -> GpuView<impl GpuContent<Params = ()>> {
    map_surface_with_interaction(map, None)
}

/// `map` with a gesture controller attached: scroll events reaching the
/// surface drive the map's camera through it.
pub fn map_surface_with_interaction(
    mut map: MapScene,
    interaction: Option<Rc<MapGestureController>>,
) -> GpuView<impl GpuContent<Params = ()>> {
    map.interaction = interaction;
    host::view(map)
}

/// What fixes the layer-tree structure of the installed recording: a different
/// style, box, or scale rebuilds the container tree, while camera moves and
/// subsequent tile generations reconcile tile and label layers in place.
#[derive(Debug, Clone, Copy, PartialEq)]
struct StructureKey {
    /// Fingerprint of the mounted style, `None` before the first map lands.
    style_fingerprint: Option<u64>,
    /// The box in points.
    viewport: Viewport,
    /// Pixels per point.
    scale: f32,
}

/// One mounted vector tile (or spatial sub-tile on `wasm32`) inside a
/// [`MountedGroup::VectorRun`] container layer.
struct MountedTile {
    layer: Layer,
    #[cfg(target_arch = "wasm32")]
    density_bucket: i32,
}

/// One vector tile (or chunk on `wasm32`) queued to mount into a
/// [`MountedGroup::VectorRun`] layer.
struct PendingTile {
    key: MountedTileKey,
    tile: TileId,
    picture: Picture,
}

/// One spatial symbol bucket waiting to mount into a [`MountedGroup::SymbolRun`].
enum PendingSymbolBucket {
    #[cfg(not(target_arch = "wasm32"))]
    Picture(Picture),
    #[cfg(target_arch = "wasm32")]
    Labels(Vec<PlacedLabel>),
}

#[cfg(target_arch = "wasm32")]
struct CompletedSymbolRefresh {
    camera: Camera,
    bounds: Rect,
    tiles: HashSet<TileId>,
    buckets: VecDeque<Vec<PlacedLabel>>,
}

/// Boxed state for a mounted [`MountedGroup::SymbolRun`] so the enum stays small.
struct SymbolRunState {
    layers: std::ops::Range<usize>,
    container: Layer,
    mounted: Vec<Layer>,
    staged: Vec<Layer>,
    pending: VecDeque<PendingSymbolBucket>,
    pending_camera: Option<Camera>,
    pending_bounds: Rect,
    pending_tiles: HashSet<TileId>,
    symbol_camera: Option<Camera>,
    symbol_bounds: Rect,
    symbol_tiles: HashSet<TileId>,
    /// Persistent font registrations kept alive for the lifetime of this
    /// symbol group so pan/zoom refreshes never drop `FontId` handles and
    /// invalidate Cherenkov's glyph atlas.
    registrations: Registrations,
    #[cfg(target_arch = "wasm32")]
    refresh_epoch: Rc<Cell<u64>>,
    #[cfg(target_arch = "wasm32")]
    async_result: Rc<RefCell<Option<CompletedSymbolRefresh>>>,
    #[cfg(target_arch = "wasm32")]
    in_flight_camera: Option<Camera>,
    #[cfg(target_arch = "wasm32")]
    in_flight_bounds: Rect,
    #[cfg(target_arch = "wasm32")]
    in_flight_tiles: HashSet<TileId>,
}

impl SymbolRunState {
    const fn active_coverage(&self) -> (Option<Camera>, Rect, &HashSet<TileId>) {
        #[cfg(target_arch = "wasm32")]
        if self.in_flight_camera.is_some() {
            return (
                self.in_flight_camera,
                self.in_flight_bounds,
                &self.in_flight_tiles,
            );
        }
        if self.pending_camera.is_some() {
            (
                self.pending_camera,
                self.pending_bounds,
                &self.pending_tiles,
            )
        } else {
            (self.symbol_camera, self.symbol_bounds, &self.symbol_tiles)
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[expect(clippy::too_many_arguments, reason = "explicit refresh inputs")]
    fn stage_refresh(
        &mut self,
        prepared: &mut PreparedMap,
        camera: Camera,
        scale: f32,
        drop_mounted: bool,
        new_tiles: HashSet<TileId>,
        resources: &dyn Resources,
        _shared: &Arc<Shared>,
    ) -> Vec<Layer> {
        let mut removed = std::mem::take(&mut self.staged);
        if drop_mounted {
            removed.append(&mut self.mounted);
            self.symbol_camera = None;
            self.symbol_bounds = Rect::ZERO;
            self.symbol_tiles.clear();
        }
        let bounds = symbol_label_bounds(camera);
        let buckets = prepared.record_symbol_buckets(
            self.layers.clone(),
            camera,
            bounds,
            scale,
            &mut self.registrations,
            resources,
        );
        self.pending = buckets
            .into_iter()
            .map(PendingSymbolBucket::Picture)
            .collect();
        self.pending_camera = Some(camera);
        self.pending_bounds = bounds;
        self.pending_tiles = new_tiles;
        removed
    }

    #[cfg(target_arch = "wasm32")]
    #[expect(clippy::too_many_arguments, reason = "explicit refresh inputs")]
    fn stage_refresh(
        &mut self,
        prepared: &mut PreparedMap,
        camera: Camera,
        _scale: f32,
        drop_mounted: bool,
        new_tiles: HashSet<TileId>,
        _resources: &dyn Resources,
        shared: &Arc<Shared>,
    ) -> Vec<Layer> {
        let mut removed = std::mem::take(&mut self.staged);
        if drop_mounted {
            removed.append(&mut self.mounted);
            self.symbol_camera = None;
            self.symbol_bounds = Rect::ZERO;
            self.symbol_tiles.clear();
        }
        self.pending.clear();
        self.pending_camera = None;
        *self.async_result.borrow_mut() = None;

        if let Some(prewarmed) = prepared.take_prewarmed_symbols(&self.layers, camera, &new_tiles) {
            self.refresh_epoch
                .set(self.refresh_epoch.get().wrapping_add(1));
            self.in_flight_camera = None;
            self.in_flight_bounds = Rect::ZERO;
            self.in_flight_tiles.clear();
            self.pending = prewarmed
                .buckets
                .into_iter()
                .map(PendingSymbolBucket::Labels)
                .collect();
            self.pending_camera = Some(prewarmed.camera);
            self.pending_bounds = prewarmed.bounds;
            self.pending_tiles = prewarmed.tiles;
            return removed;
        }

        let bounds = symbol_label_bounds(camera);
        let epoch = self.refresh_epoch.get().wrapping_add(1);
        self.refresh_epoch.set(epoch);
        self.in_flight_camera = Some(camera);
        self.in_flight_bounds = bounds;
        self.in_flight_tiles.clone_from(&new_tiles);

        let style = prepared.style.clone();
        let layers = self.layers.clone();
        let tiles = prepared.tiles.clone();
        let cache = Rc::clone(&prepared.cache);
        let fonts = prepared.painter.fonts.clone();
        let refresh_epoch = Rc::clone(&self.refresh_epoch);
        let async_result = Rc::clone(&self.async_result);
        let shared = Arc::clone(shared);
        crate::spawn_wasm_background(async move {
            let mut painter = MapPainter::new(fonts);
            let buckets = place_symbol_buckets_cooperative(
                &mut painter,
                &style,
                layers,
                camera,
                bounds,
                &tiles,
                &cache,
            )
            .await;
            if refresh_epoch.get() == epoch {
                *async_result.borrow_mut() = Some(CompletedSymbolRefresh {
                    camera,
                    bounds,
                    tiles: new_tiles,
                    buckets,
                });
                shared.wake();
            }
        });
        removed
    }

    #[cfg(target_arch = "wasm32")]
    fn poll_async_refresh(&mut self) -> Vec<Layer> {
        let Some(completed) = self.async_result.borrow_mut().take() else {
            return Vec::new();
        };
        let removed = std::mem::take(&mut self.staged);
        self.in_flight_camera = None;
        self.in_flight_bounds = Rect::ZERO;
        self.in_flight_tiles.clear();
        self.pending = completed
            .buckets
            .into_iter()
            .map(PendingSymbolBucket::Labels)
            .collect();
        self.pending_camera = Some(completed.camera);
        self.pending_bounds = completed.bounds;
        self.pending_tiles = completed.tiles;
        removed
    }
}

/// One mounted layer-group container under the retained surface root, keeping
/// exact style paint order while allowing per-tile and per-bucket child layers
/// to update without invalidating unrelated retained picture domains.
enum MountedGroup {
    Single {
        index: usize,
        layer: Layer,
        region: RecordRegion,
    },
    VectorRun {
        source: String,
        layers: std::ops::Range<usize>,
        container: Layer,
        mounted: HashMap<MountedTileKey, MountedTile>,
        pending: VecDeque<PendingTile>,
        #[cfg(target_arch = "wasm32")]
        prewarm_epoch: Rc<Cell<u64>>,
        #[cfg(target_arch = "wasm32")]
        prewarm_in_flight: Rc<Cell<bool>>,
        #[cfg(target_arch = "wasm32")]
        needs_reconcile: Rc<Cell<bool>>,
    },
    SymbolRun(Box<SymbolRunState>),
}

impl MountedGroup {
    fn container(&self) -> &Layer {
        match self {
            Self::Single { layer, .. }
            | Self::VectorRun {
                container: layer, ..
            } => layer,
            Self::SymbolRun(state) => &state.container,
        }
    }

    fn has_pending(&self) -> bool {
        match self {
            Self::Single { .. } => false,
            Self::VectorRun { pending, .. } => !pending.is_empty(),
            Self::SymbolRun(state) => !state.pending.is_empty(),
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn reconcile_vector_tiles(
        &mut self,
        prepared: &PreparedMap,
        camera: Camera,
        _shared: &Arc<Shared>,
    ) -> Vec<Layer> {
        let Self::VectorRun {
            source,
            layers,
            mounted,
            pending,
            ..
        } = self
        else {
            return Vec::new();
        };
        let desired = prepared.vector_run_tiles(source, layers.clone(), camera);
        let desired_keys: HashSet<TileRunKey> =
            desired.iter().map(|(key, _, _)| key.clone()).collect();
        let drop_keys: Vec<TileRunKey> = mounted
            .keys()
            .filter(|key| !desired_keys.contains(*key))
            .cloned()
            .collect();
        let mut removed = Vec::with_capacity(drop_keys.len());
        for key in drop_keys {
            if let Some(tile) = mounted.remove(&key) {
                removed.push(tile.layer);
            }
        }
        pending.clear();
        for (key, tile, picture) in desired {
            if !mounted.contains_key(&key) {
                pending.push_back(PendingTile { key, tile, picture });
            }
        }
        removed
    }

    #[cfg(target_arch = "wasm32")]
    #[expect(
        clippy::too_many_lines,
        reason = "vector tile reconciliation updates mounted layers, queues ready sub-tiles, and schedules cooperative prewarm in one pass"
    )]
    fn reconcile_vector_tiles(
        &mut self,
        prepared: &PreparedMap,
        camera: Camera,
        shared: &Arc<Shared>,
    ) -> Vec<Layer> {
        let Self::VectorRun {
            source,
            layers,
            mounted,
            pending,
            prewarm_epoch,
            prewarm_in_flight,
            needs_reconcile,
            ..
        } = self
        else {
            return Vec::new();
        };
        needs_reconcile.set(false);
        let CachedVectorTiles {
            desired_tiles,
            desired_keys,
            ready,
            missing_tiles,
        } = prepared.vector_run_tiles_cached(source, layers.clone(), camera);
        let missing_tile_ids: HashSet<TileId> =
            missing_tiles.iter().map(|entry| entry.tile.id).collect();
        let drop_keys: Vec<MountedTileKey> = mounted
            .keys()
            .filter(|key| {
                !PreparedMap::tile_intersects_viewport(camera, key.tile, 96.0)
                    || (!desired_keys.contains(*key)
                        && !desired_tiles.contains(&key.tile)
                        && !missing_tile_ids.contains(&key.tile))
            })
            .cloned()
            .collect();
        let mut removed = Vec::with_capacity(drop_keys.len());
        for key in drop_keys {
            if let Some(tile) = mounted.remove(&key) {
                removed.push(tile.layer);
            }
        }
        pending.clear();
        for (key, tile, picture) in ready {
            if !mounted.contains_key(&key) {
                pending.push_back(PendingTile { key, tile, picture });
            }
        }
        if !missing_tiles.is_empty() {
            let epoch = prewarm_epoch.get().wrapping_add(1);
            prewarm_epoch.set(epoch);
            prewarm_in_flight.set(true);
            let style_layers = prepared.style.layers.clone();
            let cache = Rc::clone(&prepared.cache);
            let prewarm_epoch = Rc::clone(prewarm_epoch);
            let prewarm_in_flight = Rc::clone(prewarm_in_flight);
            let needs_reconcile = Rc::clone(needs_reconcile);
            let shared = Arc::clone(shared);
            crate::spawn_wasm_background(async move {
                for MissingVectorTile {
                    fingerprint,
                    source,
                    layers: active,
                    tile,
                } in missing_tiles
                {
                    if prewarm_epoch.get() != epoch {
                        return;
                    }
                    let key = TileRunKey {
                        fingerprint,
                        source,
                        tile: tile.id,
                        layers: active.clone(),
                    };
                    if cache.borrow().pictures.contains(&key) {
                        continue;
                    }
                    yield_macrotask().await;
                    if prewarm_epoch.get() != epoch {
                        return;
                    }
                    let picture =
                        record_tile_run_cooperative(&style_layers, &active, camera, &tile).await;
                    if prewarm_epoch.get() != epoch {
                        return;
                    }
                    {
                        let mut cache_guard = cache.borrow_mut();
                        let _ = cache_guard.pictures.get_or_insert(
                            &key,
                            |entry| entry.byte_len,
                            || picture,
                        );
                        cache_guard.enforce_budget();
                    }
                    needs_reconcile.set(true);
                    shared.wake();
                }
                if prewarm_epoch.get() == epoch {
                    prewarm_in_flight.set(false);
                    needs_reconcile.set(true);
                    shared.wake();
                }
            });
        }
        removed
    }

    #[cfg(target_arch = "wasm32")]
    fn detach_stale_density_tiles(&mut self, camera_zoom: f64, display_scale: f32) -> Vec<Layer> {
        match self {
            Self::VectorRun {
                mounted, pending, ..
            } => {
                let stale_keys: Vec<MountedTileKey> = mounted
                    .iter()
                    .filter(|(key, tile)| {
                        tile.density_bucket
                            != picture_density_bucket(display_scale, camera_zoom, key.tile.z)
                    })
                    .map(|(key, _)| key.clone())
                    .collect();
                if stale_keys.is_empty() {
                    return Vec::new();
                }
                pending.clear();
                let mut removed = Vec::with_capacity(stale_keys.len());
                for key in stale_keys {
                    if let Some(tile) = mounted.remove(&key) {
                        removed.push(tile.layer);
                    }
                }
                removed
            }
            Self::SymbolRun(symbol) => {
                let stale = symbol.symbol_camera.is_some_and(|recorded| {
                    (recorded.zoom - camera_zoom).abs() > SYMBOL_ZOOM_TOLERANCE
                });
                if !stale {
                    return Vec::new();
                }
                symbol.pending.clear();
                symbol.pending_camera = None;
                let mut removed = std::mem::take(&mut symbol.staged);
                removed.append(&mut symbol.mounted);
                symbol.symbol_camera = None;
                symbol.symbol_bounds = Rect::ZERO;
                symbol.symbol_tiles.clear();
                removed
            }
            Self::Single { .. } => Vec::new(),
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn has_vector_work_pending(&self) -> bool {
        match self {
            Self::VectorRun {
                pending,
                prewarm_in_flight,
                needs_reconcile,
                ..
            } => !pending.is_empty() || prewarm_in_flight.get() || needs_reconcile.get(),
            Self::Single { .. } | Self::SymbolRun(_) => false,
        }
    }
}

/// One newly created child layer waiting to be pushed onto its container.
enum PendingMount {
    VectorTile {
        group_index: usize,
        key: MountedTileKey,
        tile: TileId,
        content: cherenkov::Content,
    },
    SymbolBucket {
        group_index: usize,
        child_index: usize,
        recorded: Camera,
        inv_scale: f64,
        content: cherenkov::Content,
    },
}

/// Outcome of preparing one `wasm32` frame on [`Retained`].
#[cfg(target_arch = "wasm32")]
pub struct WasmPrepareOutcome {
    pub animating: bool,
    pub camera: Option<Camera>,
    pub underlay_active: bool,
    pub capture_underlay: bool,
    pub background: [f64; 4],
}

/// Converts an sRGB `[r, g, b, a]` colour into premultiplied linear values for
/// WebGPU render-pass clears.
#[cfg(target_arch = "wasm32")]
fn srgb_to_linear_clear(srgb: [f32; 4]) -> [f64; 4] {
    let channel = |c: f32| {
        let c = f64::from(c.clamp(0.0, 1.0));
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    let a = f64::from(srgb[3].clamp(0.0, 1.0));
    [
        channel(srgb[0]) * a,
        channel(srgb[1]) * a,
        channel(srgb[2]) * a,
        a,
    ]
}

/// The installed recording's retained layer tree and moving parts.
struct Drawn {
    /// The camera every placement in the recording follows.
    camera: Binding<Camera>,
    /// The prepared generation last reconciled into this tree.
    generation: Option<u64>,
    /// Solid map-background fill layer at the bottom of the root stack.
    background: Layer,
    /// One container layer per style layer group, in paint order.
    groups: Vec<MountedGroup>,
    /// Overlay layer on top of every style group.
    overlays_layer: Layer,
    overlays: RecordRegion,
    /// The overlay epoch the overlays were recorded at.
    overlay_epoch: u64,
    /// Whether a GPU zoom underlay is currently composited beneath the surface
    /// while stale-bucket sub-tiles progressively re-mount.
    #[cfg(target_arch = "wasm32")]
    underlay_active: bool,
    /// Whether the opaque background layers have been cleared so the underlay
    /// shows through unmounted sub-tile regions.
    #[cfg(target_arch = "wasm32")]
    background_hidden: bool,
    /// Whether progressive vector sub-tile reconciliation must run once the
    /// active zoom animation completes.
    #[cfg(target_arch = "wasm32")]
    deferred_zoom_reconcile: bool,
}

impl Drawn {
    fn detach<B: Backend>(&self, tx: &mut cherenkov::Transaction<'_, B>, root: &Layer) {
        tx[root].remove(&self.background);
        for group in &self.groups {
            tx[root].remove(group.container());
        }
        tx[root].remove(&self.overlays_layer);
    }
}

/// A map retained on a surface: the layer tree installed on its root layer and
/// the handles that keep it up to date.
///
/// [`Self::update`] rebuilds the container tree only when the style, viewport,
/// or scale changes. Subsequent prepared generations reconcile tile and label
/// child layers in place so unchanged tiles keep their Cherenkov picture
/// domains without re-rasterizing.
pub struct Retained<B: Backend> {
    surface: Surface<B>,
    installed: Option<(StructureKey, Option<Drawn>)>,
    /// How many times the surface's container tree was installed whole.
    #[cfg(test)]
    installs: usize,
}

impl<B: Backend> Retained<B> {
    /// A retained map on `surface`, with nothing recorded yet.
    pub(crate) const fn new(surface: Surface<B>) -> Self {
        Self {
            surface,
            installed: None,
            #[cfg(test)]
            installs: 0,
        }
    }

    /// The surface the map is retained on.
    pub(crate) const fn surface(&self) -> &Surface<B> {
        &self.surface
    }

    /// Brings the recording up to date for the map's state at `pixels` and
    /// `scale`, answering whether the camera is still moving or progressive
    /// tile mounts remain queued.
    #[cfg(any(not(target_arch = "wasm32"), test))]
    #[expect(
        clippy::cast_precision_loss,
        reason = "pixel extents of a surface fit f32 exactly"
    )]
    pub(crate) fn update(
        &mut self,
        resources: &dyn Resources,
        scene: &mut MapScene,
        pixels: (u32, u32),
        scale: f32,
    ) -> bool {
        let frame = scene.resolve_frame(pixels.0 as f32 / scale, pixels.1 as f32 / scale);
        let style_fingerprint = scene
            .state
            .borrow()
            .prepared
            .as_ref()
            .map(|prepared| prepared.style.fingerprint);
        let key = StructureKey {
            style_fingerprint,
            viewport: frame.viewport,
            scale,
        };
        let needs_install = self
            .installed
            .as_ref()
            .is_none_or(|(installed, _)| *installed != key);
        if needs_install {
            let previous = self.installed.take().and_then(|(_, drawn)| drawn);
            let drawn = self.install(previous.as_ref(), resources, scene, &frame, scale);
            self.installed = Some((key, drawn));
            #[cfg(test)]
            {
                self.installs += 1;
            }
        } else if let Some((_, Some(drawn))) = &mut self.installed
            && let Some(camera) = frame.camera
        {
            if drawn.generation == frame.prepared_generation {
                Self::follow(
                    &self.surface,
                    drawn,
                    scene,
                    &frame,
                    camera,
                    scale,
                    resources,
                );
            } else {
                Self::reconcile_generation(
                    &self.surface,
                    drawn,
                    scene,
                    &frame,
                    camera,
                    scale,
                    resources,
                );
            }
        }
        let has_pending = if let Some((_, Some(drawn))) = &mut self.installed {
            #[cfg(target_arch = "wasm32")]
            if let Some(camera) = frame.camera {
                Self::poll_async_refreshes(&self.surface, drawn, scene, camera);
            }
            Self::mount_pending(&self.surface, drawn, scene, scale, resources)
        } else {
            false
        };
        frame.animating || has_pending
    }

    /// `wasm32` variant of [`Self::update`] that prevents simultaneous
    /// multi-tile Cherenkov half-octave density-bucket invalidations on zoom
    /// by detaching stale-bucket sub-tiles behind a smoothly transformed GPU
    /// underlay and progressively re-mounting them across frames.
    #[cfg(target_arch = "wasm32")]
    #[expect(
        clippy::cast_precision_loss,
        clippy::too_many_lines,
        reason = "pixel extents fit f32 and wasm32 frame update coordinates stale-bucket detaching, underlay transitions, and progressive mounting"
    )]
    pub(crate) fn update_wasm(
        &mut self,
        resources: &dyn Resources,
        scene: &mut MapScene,
        pixels: (u32, u32),
        scale: f32,
    ) -> WasmPrepareOutcome {
        let frame = scene.resolve_frame(pixels.0 as f32 / scale, pixels.1 as f32 / scale);
        let style_fingerprint = scene
            .state
            .borrow()
            .prepared
            .as_ref()
            .map(|prepared| prepared.style.fingerprint);
        let key = StructureKey {
            style_fingerprint,
            viewport: frame.viewport,
            scale,
        };
        let needs_install = self
            .installed
            .as_ref()
            .is_none_or(|(installed, _)| *installed != key);
        let mut capture_underlay = false;

        if needs_install {
            let previous = self.installed.take().and_then(|(_, drawn)| drawn);
            let drawn = self.install(previous.as_ref(), resources, scene, &frame, scale);
            self.installed = Some((key, drawn));
        } else if let Some((_, Some(drawn))) = &mut self.installed
            && let Some(camera) = frame.camera
        {
            // First check if the new camera crosses any mounted tile's
            // Cherenkov half-octave density bucket. Detach stale-bucket
            // sub-tiles BEFORE `drawn.camera.set(camera)` triggers Cherenkov
            // to invalidate them all in one frame.
            let mut stale_removals: Vec<(usize, Layer)> = Vec::new();
            for (group_index, group) in drawn.groups.iter_mut().enumerate() {
                for layer in group.detach_stale_density_tiles(camera.zoom, scale) {
                    stale_removals.push((group_index, layer));
                }
            }
            if !stale_removals.is_empty() {
                if !drawn.underlay_active {
                    capture_underlay = true;
                    drawn.underlay_active = true;
                }
                drawn.deferred_zoom_reconcile = true;
                self.surface.update(|tx| {
                    for (group_index, child) in &stale_removals {
                        tx[drawn.groups[*group_index].container()].remove(child);
                    }
                });
            }

            if drawn.generation == frame.prepared_generation {
                Self::follow(
                    &self.surface,
                    drawn,
                    scene,
                    &frame,
                    camera,
                    scale,
                    resources,
                );
            } else {
                // Switching to a newly prepared tile generation (e.g., new zoom
                // level) may drop mounted tiles before new sub-tiles mount:
                // snapshot the current frame into the underlay first.
                let zoom_level_switched = drawn.groups.iter().any(|group| {
                    let MountedGroup::VectorRun { mounted, .. } = group else {
                        return false;
                    };
                    mounted
                        .keys()
                        .any(|mounted_key| mounted_key.tile.z != camera.tile_zoom)
                });
                if zoom_level_switched && !drawn.underlay_active {
                    capture_underlay = true;
                    drawn.underlay_active = true;
                }
                Self::reconcile_generation(
                    &self.surface,
                    drawn,
                    scene,
                    &frame,
                    camera,
                    scale,
                    resources,
                );
                drawn.deferred_zoom_reconcile = false;
            }

            if drawn.deferred_zoom_reconcile && !frame.animating {
                drawn.deferred_zoom_reconcile = false;
                let mut removals: Vec<(usize, Layer)> = Vec::new();
                let state = scene.state.borrow();
                if let Some(prepared) = state.prepared.as_ref() {
                    for (group_index, group) in drawn.groups.iter_mut().enumerate() {
                        if matches!(group, MountedGroup::VectorRun { .. }) {
                            for layer in
                                group.reconcile_vector_tiles(prepared, camera, &scene.shared)
                            {
                                removals.push((group_index, layer));
                            }
                        }
                    }
                }
                drop(state);
                if !removals.is_empty() {
                    self.surface.update(|tx| {
                        for (group_index, child) in &removals {
                            tx[drawn.groups[*group_index].container()].remove(child);
                        }
                    });
                }
            }
        }

        let (has_pending, underlay_active) = if let Some((_, Some(drawn))) = &mut self.installed {
            if let Some(camera) = frame.camera {
                Self::poll_async_refreshes(&self.surface, drawn, scene, camera);
            }
            let has_pending = if frame.animating && drawn.underlay_active {
                // Hold off vector/symbol mounting while the smooth zoom
                // animation runs over the GPU underlay; progressive mounting
                // begins as soon as the animation settles.
                true
            } else {
                Self::mount_pending(&self.surface, drawn, scene, scale, resources)
            };
            if drawn.underlay_active
                && !frame.animating
                && !drawn.deferred_zoom_reconcile
                && !drawn
                    .groups
                    .iter()
                    .any(MountedGroup::has_vector_work_pending)
            {
                drawn.underlay_active = false;
            }
            Self::sync_underlay_background(&self.surface, drawn, scene, &frame);
            (has_pending, drawn.underlay_active)
        } else {
            (false, false)
        };

        let background = frame
            .camera
            .and_then(|camera| {
                let state = scene.state.borrow();
                let prepared = state.prepared.as_ref()?;
                for layer in &prepared.style.layers {
                    if layer.kind == LayerKind::Background && layer.active(camera.zoom) {
                        let context = EvaluationContext::new().with_zoom(camera.zoom);
                        if let Some(color) = property_color(layer, "background-color", &context) {
                            let opacity = property_number(layer, "background-opacity", &context)
                                .unwrap_or(1.0);
                            return Some(color_with_opacity(color, opacity).components());
                        }
                    }
                }
                None
            })
            .unwrap_or(MAP_BACKGROUND);

        WasmPrepareOutcome {
            animating: frame.animating || has_pending,
            camera: frame.camera,
            underlay_active,
            capture_underlay,
            background: srgb_to_linear_clear(background),
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn sync_underlay_background(
        surface: &Surface<B>,
        drawn: &mut Drawn,
        scene: &MapScene,
        frame: &ResolvedMapFrame,
    ) {
        if drawn.underlay_active == drawn.background_hidden {
            return;
        }
        let hide = drawn.underlay_active;
        drawn.background_hidden = hide;
        let bg_layers: Vec<usize> = {
            let state = scene.state.borrow();
            let Some(prepared) = state.prepared.as_ref() else {
                return;
            };
            drawn
                .groups
                .iter()
                .enumerate()
                .filter_map(|(group_index, group)| match group {
                    MountedGroup::Single { index, .. }
                        if prepared.style.layers[*index].kind == LayerKind::Background =>
                    {
                        Some(group_index)
                    }
                    _ => None,
                })
                .collect()
        };
        if hide {
            surface.update(|tx| {
                tx[&drawn.background].clear_content();
                for &group_index in &bg_layers {
                    tx[drawn.groups[group_index].container()].opacity(0.0_f32);
                }
            });
        } else {
            let background_content = surface.record(|recorder| {
                fill_viewport(recorder, frame.viewport, Color::new(MAP_BACKGROUND));
            });
            surface.update(|tx| {
                tx[&drawn.background].content(background_content);
                for &group_index in &bg_layers {
                    tx[drawn.groups[group_index].container()].opacity(1.0_f32);
                }
            });
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn poll_async_refreshes(
        surface: &Surface<B>,
        drawn: &mut Drawn,
        scene: &MapScene,
        camera: Camera,
    ) {
        let mut removals: Vec<(usize, Layer)> = Vec::new();
        let state = scene.state.borrow();
        let prepared = state.prepared.as_ref();
        for (group_index, group) in drawn.groups.iter_mut().enumerate() {
            match group {
                MountedGroup::Single { .. } => {}
                MountedGroup::VectorRun {
                    needs_reconcile, ..
                } => {
                    if needs_reconcile.get()
                        && let Some(prepared) = prepared
                    {
                        for layer in group.reconcile_vector_tiles(prepared, camera, &scene.shared) {
                            removals.push((group_index, layer));
                        }
                    }
                }
                MountedGroup::SymbolRun(symbol) => {
                    for layer in symbol.poll_async_refresh() {
                        removals.push((group_index, layer));
                    }
                }
            }
        }
        drop(state);
        if !removals.is_empty() {
            surface.update(|tx| {
                for (group_index, child) in &removals {
                    tx[drawn.groups[*group_index].container()].remove(child);
                }
            });
        }
    }

    /// Builds the mounted container groups for `prepared` at `camera`.
    fn build_groups(
        &self,
        prepared: &mut PreparedMap,
        camera: Camera,
        live: &Binding<Camera>,
        scale: f32,
        resources: &dyn Resources,
        shared: &Arc<Shared>,
    ) -> (Vec<MountedGroup>, Vec<(usize, cherenkov::Content)>) {
        let mut single_contents = Vec::new();
        let mut groups = Vec::new();
        prepared.painter.occupied_labels.clear();
        for group in layer_groups(&prepared.style.layers) {
            match group {
                LayerGroup::Single(index) => {
                    let layer = self.surface.layer();
                    let mut region = None;
                    let content = self.surface.record(|recorder| {
                        region = Some(recorder.region(|recorder| {
                            prepared.record_layer(recorder, index, camera, live, resources);
                        }));
                    });
                    single_contents.push((groups.len(), content));
                    groups.push(MountedGroup::Single {
                        index,
                        layer,
                        region: region.expect("single layer region recorded"),
                    });
                }
                LayerGroup::VectorRun { source, layers } => {
                    let container = self.surface.layer();
                    let mut group = MountedGroup::VectorRun {
                        source,
                        layers,
                        container,
                        mounted: HashMap::new(),
                        pending: VecDeque::new(),
                        #[cfg(target_arch = "wasm32")]
                        prewarm_epoch: Rc::new(Cell::new(0)),
                        #[cfg(target_arch = "wasm32")]
                        prewarm_in_flight: Rc::new(Cell::new(false)),
                        #[cfg(target_arch = "wasm32")]
                        needs_reconcile: Rc::new(Cell::new(false)),
                    };
                    let _ = group.reconcile_vector_tiles(prepared, camera, shared);
                    groups.push(group);
                }
                LayerGroup::SymbolRun { layers } => {
                    let container = self.surface.layer();
                    let tile_ids = prepared.symbol_run_tile_ids(layers.clone(), camera.zoom);
                    let mut state = Box::new(SymbolRunState {
                        layers,
                        container,
                        mounted: Vec::new(),
                        staged: Vec::new(),
                        pending: VecDeque::new(),
                        pending_camera: None,
                        pending_bounds: Rect::ZERO,
                        pending_tiles: HashSet::new(),
                        symbol_camera: None,
                        symbol_bounds: Rect::ZERO,
                        symbol_tiles: HashSet::new(),
                        registrations: Registrations::default(),
                        #[cfg(target_arch = "wasm32")]
                        refresh_epoch: Rc::new(Cell::new(0)),
                        #[cfg(target_arch = "wasm32")]
                        async_result: Rc::new(RefCell::new(None)),
                        #[cfg(target_arch = "wasm32")]
                        in_flight_camera: None,
                        #[cfg(target_arch = "wasm32")]
                        in_flight_bounds: Rect::ZERO,
                        #[cfg(target_arch = "wasm32")]
                        in_flight_tiles: HashSet::new(),
                    });
                    let _ = state
                        .stage_refresh(prepared, camera, scale, false, tile_ids, resources, shared);
                    groups.push(MountedGroup::SymbolRun(state));
                }
            }
        }
        (groups, single_contents)
    }

    /// Installs the container layer tree for a new style, viewport, or scale.
    fn install(
        &self,
        previous: Option<&Drawn>,
        resources: &dyn Resources,
        scene: &mut MapScene,
        frame: &ResolvedMapFrame,
        scale: f32,
    ) -> Option<Drawn> {
        let mut state = scene.state.borrow_mut();
        let (Some(prepared), Some(camera)) = (state.prepared.as_mut(), frame.camera) else {
            drop(state);
            let content = self.surface.record(|recorder| {
                fill_viewport(recorder, frame.viewport, Color::new(MAP_BACKGROUND));
            });
            self.surface.update(|tx| {
                if let Some(old) = previous {
                    old.detach(tx, self.surface.root());
                }
                tx[self.surface.root()].transform(Affine::scale(f64::from(scale)));
                tx[self.surface.root()].content(content);
            });
            return None;
        };

        let live = binding(camera);
        let background = self.surface.layer();
        let background_content = self.surface.record(|recorder| {
            fill_viewport(recorder, frame.viewport, Color::new(MAP_BACKGROUND));
        });
        let (groups, single_contents) =
            self.build_groups(prepared, camera, &live, scale, resources, &scene.shared);
        drop(state);

        let overlays_layer = self.surface.layer();
        let mut overlays = None;
        let overlays_content = self.surface.record(|recorder| {
            overlays = Some(recorder.region(|recorder| {
                scene.painter.paint_overlays(
                    recorder,
                    camera,
                    &frame.annotations,
                    frame.selected_annotation,
                    frame.location.as_ref(),
                    scene.chrome,
                    &mut scene.registrations,
                    resources,
                );
                scene.registrations.end_frame();
            }));
        });

        self.surface.update(|tx| {
            let root = self.surface.root();
            if let Some(old) = previous {
                old.detach(tx, root);
            }
            tx[root].clear_content();
            // The recording is in points; the root layer scales it to pixels.
            tx[root].transform(Affine::scale(f64::from(scale)));
            tx[&background].content(background_content);
            tx[root].push(&background);
            for (group_index, content) in single_contents {
                tx[groups[group_index].container()].content(content);
            }
            for group in &groups {
                tx[root].push(group.container());
            }
            tx[&overlays_layer].content(overlays_content);
            tx[root].push(&overlays_layer);
        });

        Some(Drawn {
            camera: live,
            generation: frame.prepared_generation,
            background,
            groups,
            overlays_layer,
            overlays: overlays.expect("overlay region recorded"),
            overlay_epoch: scene.overlay_epoch.get(),
            #[cfg(target_arch = "wasm32")]
            underlay_active: false,
            #[cfg(target_arch = "wasm32")]
            background_hidden: false,
            #[cfg(target_arch = "wasm32")]
            deferred_zoom_reconcile: false,
        })
    }

    /// Reconciles a new prepared map generation into the existing layer tree
    /// in place, leaving unchanged vector tile layers and still-valid label
    /// layers untouched.
    fn reconcile_generation(
        surface: &Surface<B>,
        drawn: &mut Drawn,
        scene: &mut MapScene,
        frame: &ResolvedMapFrame,
        camera: Camera,
        scale: f32,
        resources: &dyn Resources,
    ) {
        let previous = drawn.camera.snapshot();
        let moved = camera.region != previous.region;
        if moved {
            drawn.camera.set(camera);
        }
        drawn.generation = frame.prepared_generation;

        let mut removals: Vec<(usize, Layer)> = Vec::new();
        {
            let mut state = scene.state.borrow_mut();
            if let Some(prepared) = state.prepared.as_mut() {
                let mut cleared_labels = false;
                for (group_index, group) in drawn.groups.iter_mut().enumerate() {
                    match group {
                        MountedGroup::Single { index, region, .. } => {
                            region.record(|recorder| {
                                prepared.record_layer(
                                    recorder,
                                    *index,
                                    camera,
                                    &drawn.camera,
                                    resources,
                                );
                            });
                        }
                        MountedGroup::VectorRun { .. } => {
                            for layer in
                                group.reconcile_vector_tiles(prepared, camera, &scene.shared)
                            {
                                removals.push((group_index, layer));
                            }
                        }
                        MountedGroup::SymbolRun(symbol) => {
                            let new_tiles =
                                prepared.symbol_run_tile_ids(symbol.layers.clone(), camera.zoom);
                            let (active_camera, active_bounds, known_tiles) =
                                symbol.active_coverage();
                            let symbol_zoomed = active_camera.is_none_or(|recorded| {
                                (recorded.zoom - camera.zoom).abs() > SYMBOL_ZOOM_TOLERANCE
                            });
                            let covered = active_camera.is_some_and(|recorded| {
                                symbol_bounds_cover_viewport(recorded, active_bounds, camera)
                            });
                            let has_new_tiles = !new_tiles.is_subset(known_tiles);
                            if symbol_zoomed || !covered || has_new_tiles {
                                if !cleared_labels {
                                    prepared.painter.occupied_labels.clear();
                                    cleared_labels = true;
                                }
                                for layer in symbol.stage_refresh(
                                    prepared,
                                    camera,
                                    scale,
                                    symbol_zoomed,
                                    new_tiles,
                                    resources,
                                    &scene.shared,
                                ) {
                                    removals.push((group_index, layer));
                                }
                            }
                        }
                    }
                }
            }
        }

        if !removals.is_empty() {
            surface.update(|tx| {
                for (group_index, child) in &removals {
                    tx[drawn.groups[*group_index].container()].remove(child);
                }
            });
        }

        Self::update_overlays(drawn, scene, frame, camera, moved, resources);
    }

    /// Follows a camera move in place without touching unchanged tile layers.
    #[allow(
        clippy::too_many_lines,
        reason = "camera follow reconciles single, vector, and symbol layer groups in one pass; wasm32 adds viewport-gated vector visibility checks"
    )]
    fn follow(
        surface: &Surface<B>,
        drawn: &mut Drawn,
        scene: &mut MapScene,
        frame: &ResolvedMapFrame,
        camera: Camera,
        scale: f32,
        resources: &dyn Resources,
    ) {
        let previous = drawn.camera.snapshot();
        let moved = camera.region != previous.region;
        let mut removals: Vec<(usize, Layer)> = Vec::new();
        if moved {
            drawn.camera.set(camera);
            let zoomed = (previous.zoom - camera.zoom).abs() > f64::EPSILON;
            let mut state = scene.state.borrow_mut();
            if let Some(prepared) = state.prepared.as_mut() {
                let mut cleared_labels = false;
                for (group_index, group) in drawn.groups.iter_mut().enumerate() {
                    match group {
                        MountedGroup::Single { index, region, .. } => {
                            let switched = prepared.layer_active(*index, previous.zoom)
                                != prepared.layer_active(*index, camera.zoom);
                            let reads_zoom = zoomed && prepared.layer_reads_zoom(*index);
                            if switched || reads_zoom {
                                region.record(|recorder| {
                                    prepared.record_layer(
                                        recorder,
                                        *index,
                                        camera,
                                        &drawn.camera,
                                        resources,
                                    );
                                });
                            }
                        }
                        MountedGroup::VectorRun {
                            source,
                            layers,
                            mounted,
                            pending,
                            ..
                        } => {
                            let switched = layers.clone().any(|index| {
                                prepared.layer_active(index, previous.zoom)
                                    != prepared.layer_active(index, camera.zoom)
                            });
                            #[cfg(target_arch = "wasm32")]
                            let should_reconcile = !drawn.underlay_active
                                && (switched
                                    || mounted.keys().any(|key| {
                                        !PreparedMap::tile_intersects_viewport(
                                            camera, key.tile, 96.0,
                                        )
                                    })
                                    || prepared.has_unmounted_visible_tile(
                                        source,
                                        layers.clone(),
                                        camera,
                                        mounted,
                                        pending,
                                    ));
                            #[cfg(not(target_arch = "wasm32"))]
                            let should_reconcile = switched;
                            #[cfg(not(target_arch = "wasm32"))]
                            let _ = (source, mounted, pending);
                            if should_reconcile {
                                removals.extend(
                                    group
                                        .reconcile_vector_tiles(prepared, camera, &scene.shared)
                                        .into_iter()
                                        .map(|layer| (group_index, layer)),
                                );
                            }
                        }
                        MountedGroup::SymbolRun(symbol) => {
                            let switched = symbol.layers.clone().any(|index| {
                                prepared.layer_active(index, previous.zoom)
                                    != prepared.layer_active(index, camera.zoom)
                            });
                            let (active_camera, active_bounds, _) = symbol.active_coverage();
                            let symbol_zoomed = active_camera.is_none_or(|recorded| {
                                (recorded.zoom - camera.zoom).abs() > SYMBOL_ZOOM_TOLERANCE
                            });
                            let out_of_bounds = active_camera.is_none_or(|recorded| {
                                !symbol_bounds_cover_viewport(recorded, active_bounds, camera)
                            });
                            if symbol_zoomed || switched || out_of_bounds {
                                if !cleared_labels {
                                    prepared.painter.occupied_labels.clear();
                                    cleared_labels = true;
                                }
                                let tile_ids = prepared
                                    .symbol_run_tile_ids(symbol.layers.clone(), camera.zoom);
                                for layer in symbol.stage_refresh(
                                    prepared,
                                    camera,
                                    scale,
                                    symbol_zoomed || switched,
                                    tile_ids,
                                    resources,
                                    &scene.shared,
                                ) {
                                    removals.push((group_index, layer));
                                }
                            }
                        }
                    }
                }
            }
        }
        if !removals.is_empty() {
            surface.update(|tx| {
                for (group_index, child) in &removals {
                    tx[drawn.groups[*group_index].container()].remove(child);
                }
            });
        }
        Self::update_overlays(drawn, scene, frame, camera, moved, resources);
    }

    fn update_overlays(
        drawn: &mut Drawn,
        scene: &mut MapScene,
        frame: &ResolvedMapFrame,
        camera: Camera,
        moved: bool,
        resources: &dyn Resources,
    ) {
        let epoch = scene.overlay_epoch.get();
        if moved || epoch != drawn.overlay_epoch {
            drawn.overlay_epoch = epoch;
            drawn.overlays.record(|recorder| {
                scene.painter.paint_overlays(
                    recorder,
                    camera,
                    &frame.annotations,
                    frame.selected_annotation,
                    frame.location.as_ref(),
                    scene.chrome,
                    &mut scene.registrations,
                    resources,
                );
                scene.registrations.end_frame();
            });
        }
    }

    fn commit_layer_mounts(
        surface: &Surface<B>,
        groups: &[MountedGroup],
        live: &Binding<Camera>,
        adds: Vec<PendingMount>,
        removes: &[(usize, Layer)],
    ) {
        if adds.is_empty() && removes.is_empty() {
            return;
        }
        surface.update(|tx| {
            for added in adds {
                match added {
                    PendingMount::VectorTile {
                        group_index,
                        key,
                        tile,
                        content,
                    } => {
                        let MountedGroup::VectorRun {
                            container, mounted, ..
                        } = &groups[group_index]
                        else {
                            unreachable!("vector tile add targets a VectorRun group");
                        };
                        let child = &mounted[&key].layer;
                        // Place the live camera transform on the Layer node so
                        // pan/zoom updates only the layer pose without dirtying
                        // the child's static Picture content or triggering
                        // Cherenkov retained-content re-preparation.
                        tx[child]
                            .transform(live.clone().map(move |camera| camera.tile_transform(tile)));
                        tx[child].content(content);
                        tx[container].push(child);
                    }
                    PendingMount::SymbolBucket {
                        group_index,
                        child_index,
                        recorded,
                        inv_scale,
                        content,
                    } => {
                        let MountedGroup::SymbolRun(symbol) = &groups[group_index] else {
                            unreachable!("symbol bucket add targets a SymbolRun group");
                        };
                        let child = if symbol.staged.is_empty() {
                            &symbol.mounted[child_index]
                        } else {
                            &symbol.staged[child_index]
                        };
                        tx[child].transform(live.clone().map(move |live_camera| {
                            symbol_camera_transform(recorded, live_camera)
                                * Affine::scale(inv_scale)
                        }));
                        tx[child].content(content);
                        tx[&symbol.container].push(child);
                    }
                }
            }
            for (group_index, child) in removes {
                tx[groups[*group_index].container()].remove(child);
            }
        });
    }

    /// Mounts queued tile and symbol-bucket child layers into the surface.
    ///
    /// Both native and `wasm32` pace mounts across frames (1 vector tile/chunk
    /// per frame, or 1–2 symbol buckets when no vector tile mounted) so neither
    /// initial load nor pan-edge tile arrivals cause multi-tile GPU stalls or
    /// transient memory spikes.
    #[expect(
        clippy::too_many_lines,
        reason = "mounts queued vector tiles and symbol buckets in one transaction"
    )]
    fn mount_pending(
        surface: &Surface<B>,
        drawn: &mut Drawn,
        scene: &MapScene,
        scale: f32,
        resources: &dyn Resources,
    ) -> bool {
        let _ = (scene, resources);
        #[cfg(target_arch = "wasm32")]
        let mut vector_budget: usize = 1;
        #[cfg(not(target_arch = "wasm32"))]
        let mut vector_budget: usize = NATIVE_MAX_VECTOR_TILES_PER_FRAME;
        let mut mounted_vector = false;

        let mut adds: Vec<PendingMount> = Vec::new();
        let mut removes: Vec<(usize, Layer)> = Vec::new();
        let live = &drawn.camera;
        #[cfg(target_arch = "wasm32")]
        let live_zoom = live.snapshot().zoom;

        for (group_index, group) in drawn.groups.iter_mut().enumerate() {
            let MountedGroup::VectorRun {
                mounted, pending, ..
            } = group
            else {
                continue;
            };
            while vector_budget > 0 {
                let Some(item) = pending.pop_front() else {
                    break;
                };
                let tile = item.tile;
                let picture = item.picture;
                let content = surface.record(|recorder| {
                    recorder.picture(&picture, Affine::IDENTITY);
                });
                mounted.insert(
                    item.key.clone(),
                    MountedTile {
                        layer: surface.layer(),
                        #[cfg(target_arch = "wasm32")]
                        density_bucket: picture_density_bucket(scale, live_zoom, tile.z),
                    },
                );
                adds.push(PendingMount::VectorTile {
                    group_index,
                    key: item.key,
                    tile,
                    content,
                });
                vector_budget -= 1;
                mounted_vector = true;
            }
        }

        if !mounted_vector {
            #[cfg(target_arch = "wasm32")]
            let mut symbol_budget: usize = 1;
            #[cfg(not(target_arch = "wasm32"))]
            let mut symbol_budget: usize = NATIVE_MAX_SYMBOL_BUCKETS_PER_FRAME;

            let inv_scale = 1.0 / f64::from(scale.max(1.0));
            for (group_index, group) in drawn.groups.iter_mut().enumerate() {
                let MountedGroup::SymbolRun(symbol) = group else {
                    continue;
                };
                let Some(recorded) = symbol.pending_camera else {
                    continue;
                };
                while symbol_budget > 0
                    && let Some(bucket) = symbol.pending.pop_front()
                {
                    #[cfg(not(target_arch = "wasm32"))]
                    let PendingSymbolBucket::Picture(picture) = bucket;
                    #[cfg(target_arch = "wasm32")]
                    let picture = {
                        let PendingSymbolBucket::Labels(labels) = bucket;
                        let mut cache = scene.cache.borrow_mut();
                        record_one_symbol_bucket(
                            &labels,
                            scale,
                            &mut cache,
                            &mut symbol.registrations,
                            resources,
                        )
                    };
                    let content = surface.record(|recorder| {
                        recorder.picture(&picture, Affine::IDENTITY);
                    });
                    let child_index = symbol.staged.len();
                    symbol.staged.push(surface.layer());
                    adds.push(PendingMount::SymbolBucket {
                        group_index,
                        child_index,
                        recorded,
                        inv_scale,
                        content,
                    });
                    symbol_budget -= 1;
                }
                if symbol.pending.is_empty() {
                    for old in symbol.mounted.drain(..) {
                        removes.push((group_index, old));
                    }
                    symbol.mounted = std::mem::take(&mut symbol.staged);
                    symbol.symbol_camera = symbol.pending_camera.take();
                    symbol.symbol_bounds = symbol.pending_bounds;
                    symbol.symbol_tiles = std::mem::take(&mut symbol.pending_tiles);
                }
            }
        }

        Self::commit_layer_mounts(surface, &drawn.groups, live, adds, &removes);
        drawn.groups.iter().any(MountedGroup::has_pending)
    }
}

struct MapPainter {
    fonts: FontCollection,
    occupied_labels: Vec<Rect>,
}

impl MapPainter {
    const fn new(fonts: FontCollection) -> Self {
        Self {
            fonts,
            occupied_labels: Vec::new(),
        }
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::too_many_arguments,
    reason = "style evaluation converts bounded MapLibre numeric values and forwards explicit render-state parameters"
)]
impl MapPainter {
    /// Paints style layer `index` as it reads at `camera`, placed by `live`.
    ///
    /// Paint order is the style's: the caller keeps one region per layer, in
    /// order, so each layer draws fully before the next starts. For the vector
    /// kinds that batch (`fill`, `fill-extrusion`, `line`, `circle`) a layer is
    /// one recorded [`TilePicture`] per tile — the granularity that keeps style
    /// layer L of every tile ahead of layer L+1 of any tile — each placed by a
    /// transform that follows `live`. `symbol` labels place globally against
    /// `camera` so collision detection spans tile boundaries, though their
    /// shaping replays from the tile cache; `heatmap` replays the layer
    /// recorded for `record_camera`; `raster` and `hillshade` tiles follow
    /// `live` like the vector tiles.
    #[expect(clippy::too_many_arguments, reason = "explicit render state")]
    fn paint_layer(
        &mut self,
        scene: &mut Recorder,
        style: &MapStyle,
        index: usize,
        record_camera: Camera,
        camera: Camera,
        live: &Binding<Camera>,
        tiles: &SourceTiles,
        cache: &mut TileCache,
        recorded: &mut BTreeMap<usize, RecordedLayer>,
        registrations: &mut Registrations,
        label_registrations: &mut Registrations,
        resources: &dyn Resources,
    ) {
        let layer = &style.layers[index];
        if !layer.active(camera.zoom) {
            return;
        }
        match layer.kind {
            LayerKind::Background => Self::paint_background(scene, layer, camera),
            LayerKind::Fill | LayerKind::FillExtrusion | LayerKind::Line | LayerKind::Circle => {
                let source_name = layer
                    .source
                    .as_deref()
                    .unwrap_or_else(|| panic!("layer {} requires a vector source", layer.id));
                Self::paint_tile_run(
                    scene,
                    style,
                    source_name,
                    index..index + 1,
                    camera,
                    live,
                    tiles,
                    cache,
                );
            }
            LayerKind::Symbol => {
                self.paint_symbol_layer(
                    scene,
                    style,
                    index,
                    layer,
                    camera,
                    tiles,
                    camera_render_bounds(camera),
                    cache,
                    label_registrations,
                    resources,
                );
            }
            LayerKind::Heatmap => {
                let entry = recorded.entry(index).or_insert_with(|| {
                    let mut registrations = Registrations::default();
                    let picture = Picture::record(|frozen| {
                        Self::paint_heatmap(
                            frozen,
                            layer,
                            record_camera,
                            tiles,
                            camera_render_bounds(record_camera),
                            &mut registrations,
                            resources,
                        );
                    });
                    RecordedLayer {
                        picture,
                        _registrations: registrations,
                    }
                });
                scene.picture(
                    &entry.picture,
                    live.clone().map(move |camera| {
                        camera_transform(record_camera, camera).unwrap_or(Affine::IDENTITY)
                    }),
                );
            }
            LayerKind::Raster => {
                Self::paint_raster(scene, layer, camera, live, tiles, registrations, resources);
            }
            LayerKind::Hillshade => {
                Self::paint_hillshade(
                    scene,
                    style,
                    index,
                    layer,
                    camera,
                    live,
                    tiles,
                    cache,
                    registrations,
                    resources,
                );
            }
            // `sky` only has a visible extent once the camera can pitch away
            // from straight-down. This camera is always top-down, so the
            // layer is accepted, contributes nothing, and says so once.
            LayerKind::Sky => tracing::debug!(
                layer = layer.id,
                "skipped sky layer: the GPU map camera has no pitch"
            ),
        }
    }

    /// Replays a contiguous run of batched vector style layers sharing
    /// `source_name` tile by tile, compositing each tile's active layers into
    /// one clipped [`Picture`] on first use (water-rs/map-gpu#108).
    #[expect(clippy::too_many_arguments, reason = "explicit render state")]
    fn paint_tile_run(
        scene: &mut Recorder,
        style: &MapStyle,
        source_name: &str,
        layers: std::ops::Range<usize>,
        camera: Camera,
        live: &Binding<Camera>,
        tiles: &SourceTiles,
        cache: &mut TileCache,
    ) {
        let active: Box<[usize]> = layers
            .filter(|&index| style.layers[index].active(camera.zoom))
            .collect();
        if active.is_empty() {
            return;
        }
        let source_tiles = tiles
            .vector
            .get(source_name)
            .unwrap_or_else(|| panic!("vector source {source_name} was not prepared"));
        for tile in source_tiles {
            let key = TileRunKey {
                fingerprint: style.fingerprint,
                source: source_name.to_owned(),
                tile: tile.id,
                layers: active.clone(),
            };
            let picture = cache.pictures.get_or_insert(
                &key,
                |picture| picture.byte_len,
                || record_tile_run(&style.layers, &active, camera, tile),
            );
            if !picture.empty {
                let tile = tile.id;
                scene.picture(
                    &picture.picture,
                    live.clone().map(move |camera| camera.tile_transform(tile)),
                );
            }
        }
    }

    /// Paints a `symbol` layer's labels. Collision placement stays global and
    /// per frame — it is a viewport-wide problem — but everything that does
    /// not depend on the live camera (evaluated text, shaped glyph runs, the
    /// anchor in extent units) replays from the tile cache, shaped at most
    /// once per (style fingerprint, source, tile, layer, feature).
    #[expect(clippy::too_many_arguments, reason = "explicit render state")]
    fn paint_symbol_layer(
        &mut self,
        scene: &mut impl ReplayDraw,
        style: &MapStyle,
        index: usize,
        layer: &StyleLayer,
        camera: Camera,
        tiles: &SourceTiles,
        render_bounds: Rect,
        cache: &mut TileCache,
        registrations: &mut Registrations,
        resources: &dyn Resources,
    ) {
        let source_name = layer
            .source
            .as_ref()
            .unwrap_or_else(|| panic!("layer {} requires a vector source", layer.id));
        let source_layer = layer
            .source_layer
            .as_ref()
            .unwrap_or_else(|| panic!("layer {} requires source-layer", layer.id));
        let source_tiles = tiles
            .vector
            .get(source_name)
            .unwrap_or_else(|| panic!("vector source {source_name} was not prepared"));
        for tile in source_tiles {
            let Some(tile_layer) = tile.layers.get(source_layer) else {
                continue;
            };
            for (feature_index, feature) in tile_layer.features.iter().enumerate() {
                if !feature_visible(
                    camera,
                    tile.id,
                    tile_layer.extent,
                    &feature.geometry,
                    render_bounds,
                ) {
                    continue;
                }
                let key = TileFeatureKey {
                    fingerprint: style.fingerprint,
                    source: source_name.clone(),
                    tile: tile.id,
                    layer: index,
                    feature: feature_index,
                };
                let label = cache.labels.get_or_insert(
                    &key,
                    |label| label.as_ref().map_or(0, CachedLabel::byte_len),
                    || self.shape_label(layer, camera, feature),
                );
                let Some(label) = label else {
                    continue;
                };
                let (x, y) =
                    camera.tile_point(tile.id, tile_layer.extent, label.anchor.0, label.anchor.1);
                if !render_bounds.contains((x, y)) {
                    continue;
                }
                self.emit_label(scene, label, (x, y), registrations, resources);
            }
        }
    }

    /// Runs global collision placement for `symbol` layer `index` and files
    /// each placed label into its `256×256`-point spatial bucket.
    #[cfg(not(target_arch = "wasm32"))]
    #[expect(clippy::too_many_arguments, reason = "explicit render state")]
    fn place_symbol_layer(
        &mut self,
        style: &MapStyle,
        index: usize,
        layer: &StyleLayer,
        camera: Camera,
        tiles: &SourceTiles,
        render_bounds: Rect,
        cache: &mut TileCache,
        buckets: &mut BTreeMap<(i32, i32), Vec<PlacedLabel>>,
    ) {
        let source_name = layer
            .source
            .as_ref()
            .unwrap_or_else(|| panic!("layer {} requires a vector source", layer.id));
        let source_layer = layer
            .source_layer
            .as_ref()
            .unwrap_or_else(|| panic!("layer {} requires source-layer", layer.id));
        let source_tiles = tiles
            .vector
            .get(source_name)
            .unwrap_or_else(|| panic!("vector source {source_name} was not prepared"));
        for tile in source_tiles {
            let Some(tile_layer) = tile.layers.get(source_layer) else {
                continue;
            };
            for (feature_index, feature) in tile_layer.features.iter().enumerate() {
                if !feature_visible(
                    camera,
                    tile.id,
                    tile_layer.extent,
                    &feature.geometry,
                    render_bounds,
                ) {
                    continue;
                }
                let key = TileFeatureKey {
                    fingerprint: style.fingerprint,
                    source: source_name.clone(),
                    tile: tile.id,
                    layer: index,
                    feature: feature_index,
                };
                let label = cache.labels.get_or_insert(
                    &key,
                    |label| label.as_ref().map_or(0, CachedLabel::byte_len),
                    || self.shape_label(layer, camera, feature),
                );
                let Some(label) = label else {
                    continue;
                };
                let (x, y) =
                    camera.tile_point(tile.id, tile_layer.extent, label.anchor.0, label.anchor.1);
                if !render_bounds.contains((x, y)) {
                    continue;
                }
                let Some(transform) = self.try_place_label(label, (x, y)) else {
                    continue;
                };
                let bx = (x / SYMBOL_BUCKET_SPAN).floor() as i32;
                let by = (y / SYMBOL_BUCKET_SPAN).floor() as i32;
                buckets
                    .entry((bx, by))
                    .or_default()
                    .push(PlacedLabel { key, transform });
            }
        }
    }

    /// Draws a `heatmap` layer.
    ///
    /// Density is accumulated on the CPU into a viewport-sized field, then run
    /// through the layer's `heatmap-color` ramp. That keeps the result on the
    /// same image path as `raster` and `hillshade` rather than adding a second
    /// GPU accumulation target, and the field is the only allocation.
    fn paint_heatmap(
        scene: &mut impl ReplayDraw,
        layer: &StyleLayer,
        camera: Camera,
        tiles: &SourceTiles,
        render_bounds: Rect,
        registrations: &mut Registrations,
        resources: &dyn Resources,
    ) {
        let zoom_context = EvaluationContext::new().with_zoom(camera.zoom);
        let opacity = property_number(layer, "heatmap-opacity", &zoom_context).unwrap_or(1.0);
        let radius = property_number(layer, "heatmap-radius", &zoom_context).unwrap_or(30.0);
        let intensity = property_number(layer, "heatmap-intensity", &zoom_context).unwrap_or(1.0);
        if opacity <= 0.0 || radius <= 0.0 || intensity <= 0.0 {
            return;
        }
        let source_name = layer
            .source
            .as_ref()
            .expect("heatmap layer source is validated when the style loads");
        let source_layer = layer
            .source_layer
            .as_ref()
            .unwrap_or_else(|| panic!("heatmap layer {} requires source-layer", layer.id));
        let source_tiles = tiles
            .vector
            .get(source_name)
            .unwrap_or_else(|| panic!("vector source {source_name} was not prepared"));

        let mut field = HeatmapField::new(camera.viewport, radius);
        for tile in source_tiles {
            let Some(tile_layer) = tile.layers.get(source_layer) else {
                continue;
            };
            for feature in &tile_layer.features {
                let context = EvaluationContext::new()
                    .with_zoom(camera.zoom)
                    .with_feature(feature.style.clone());
                if !passes_filter(layer, &context) {
                    continue;
                }
                let weight = property_number(layer, "heatmap-weight", &context).unwrap_or(1.0);
                if weight <= 0.0 {
                    continue;
                }
                for point in geometry_points(&feature.geometry) {
                    let (x, y) = camera.tile_point(tile.id, tile_layer.extent, point.x, point.y);
                    if render_bounds.contains(kurbo::Point::new(x, y)) {
                        field.accumulate(x, y, weight * intensity);
                    }
                }
            }
        }
        let Some(pixels) = field.colorize(layer, camera.zoom) else {
            return;
        };
        let Some(image) = registrations.image(
            &Arc::<[u8]>::from(pixels),
            camera.viewport.width,
            camera.viewport.height,
            resources,
        ) else {
            return;
        };
        let bounds = Rect::new(
            0.0,
            0.0,
            f64::from(camera.viewport.width),
            f64::from(camera.viewport.height),
        );
        let alpha = clamped_alpha(opacity);
        if alpha < 1.0 {
            scene.clip(Fixed(ShapeData::of(&render_bounds.to_path(0.1))), |scene| {
                scene.group(Fixed(Group::new().opacity(alpha)), |scene| {
                    scene.image(image.id(), Fixed(bounds), Sampling::Linear);
                });
            });
        } else {
            scene.image(image.id(), Fixed(bounds), Sampling::Linear);
        }
    }

    /// Draws a `raster` layer by placing each decoded image tile at the screen
    /// rect its tile id occupies under the current camera.
    fn paint_raster(
        scene: &mut Recorder,
        layer: &StyleLayer,
        camera: Camera,
        live: &Binding<Camera>,
        tiles: &SourceTiles,
        registrations: &mut Registrations,
        resources: &dyn Resources,
    ) {
        let context = EvaluationContext::new().with_zoom(camera.zoom);
        let opacity = property_number(layer, "raster-opacity", &context).unwrap_or(1.0);
        if opacity <= 0.0 {
            return;
        }
        let source_name = layer
            .source
            .as_ref()
            .expect("raster layer source is validated when the style loads");
        let source_tiles = tiles
            .raster
            .get(source_name)
            .unwrap_or_else(|| panic!("raster source {source_name} was not prepared"));
        let alpha = clamped_alpha(opacity);
        let clip = ShapeData::of(
            &Rect::new(
                0.0,
                0.0,
                f64::from(camera.viewport.width),
                f64::from(camera.viewport.height),
            )
            .to_path(0.1),
        );
        if alpha < 1.0 {
            scene.clip(Fixed(clip), |scene| {
                scene.group(Fixed(Group::new().opacity(alpha)), |scene| {
                    for tile in source_tiles {
                        let Some(image) =
                            registrations.image(&tile.pixels, tile.width, tile.height, resources)
                        else {
                            continue;
                        };
                        scene.image(
                            image.id(),
                            image_rect(live, tile.id, tile.width),
                            Sampling::Linear,
                        );
                    }
                });
            });
            return;
        }
        for tile in source_tiles {
            let Some(image) = registrations.image(&tile.pixels, tile.width, tile.height, resources)
            else {
                continue;
            };
            scene.image(
                image.id(),
                image_rect(live, tile.id, tile.width),
                Sampling::Linear,
            );
        }
    }

    /// Draws a `hillshade` layer by shading each DEM tile on the CPU and
    /// blitting the result, which keeps terrain on the same image path as
    /// `raster` instead of introducing a second sampling mechanism.
    ///
    /// The shaded pixels are CPU work, so they cache per (style fingerprint,
    /// source, tile, layer) like a tile picture; holding one `Arc` per tile
    /// also means [`Registrations::image`] hits its existing registration
    /// instead of re-uploading every frame.
    #[expect(clippy::too_many_arguments, reason = "explicit render state")]
    fn paint_hillshade(
        scene: &mut Recorder,
        style: &MapStyle,
        index: usize,
        layer: &StyleLayer,
        camera: Camera,
        live: &Binding<Camera>,
        tiles: &SourceTiles,
        cache: &mut TileCache,
        registrations: &mut Registrations,
        resources: &dyn Resources,
    ) {
        let context = EvaluationContext::new().with_zoom(camera.zoom);
        let exaggeration =
            property_number(layer, "hillshade-exaggeration", &context).unwrap_or(0.5);
        if exaggeration <= 0.0 {
            return;
        }
        let shadow = property_color(layer, "hillshade-shadow-color", &context)
            .unwrap_or(Color::new([0.0, 0.0, 0.0, 1.0]));
        let highlight = property_color(layer, "hillshade-highlight-color", &context)
            .unwrap_or(Color::new([1.0, 1.0, 1.0, 1.0]));
        let source_name = layer
            .source
            .as_ref()
            .expect("hillshade layer source is validated when the style loads");
        let source_tiles = tiles
            .dem
            .get(source_name)
            .unwrap_or_else(|| panic!("raster-dem source {source_name} was not prepared"));
        for tile in source_tiles {
            let key = TilePictureKey {
                fingerprint: style.fingerprint,
                source: source_name.clone(),
                tile: tile.id,
                layer: index,
            };
            let pixels = cache.images.get_or_insert(
                &key,
                |pixels| tile_bytes(pixels.len()),
                || {
                    Arc::<[u8]>::from(shade_dem_tile(
                        tile,
                        camera,
                        exaggeration,
                        shadow,
                        highlight,
                    ))
                },
            );
            let Some(image) = registrations.image(pixels, tile.width, tile.height, resources)
            else {
                continue;
            };
            scene.image(
                image.id(),
                image_rect(live, tile.id, tile.width),
                Sampling::Linear,
            );
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "overlay pass threads camera, annotations, selection, location, chrome, and engine registries"
    )]
    fn paint_overlays(
        &mut self,
        scene: &mut impl ReplayDraw,
        camera: Camera,
        annotations: &[ResolvedAnnotation],
        selected_annotation: Option<Id>,
        location: Option<&Location>,
        chrome: MapChrome,
        registrations: &mut Registrations,
        resources: &dyn Resources,
    ) {
        self.occupied_labels.clear();
        self.paint_annotations(
            scene,
            camera,
            annotations,
            selected_annotation,
            registrations,
            resources,
        );
        if let Some(location) = location {
            Self::paint_location(scene, camera, location);
        }
        if chrome.compass.is_visible() {
            Self::paint_compass(scene, camera);
        }
        if chrome.scale.is_visible() {
            self.paint_scale_bar(scene, camera, registrations, resources);
        }
    }

    /// Draws the north indicator in the top-trailing corner.
    ///
    /// This camera is always north-up, so the needle is fixed; it is drawn
    /// because the application asked for it, the same way a platform map keeps
    /// a compass affordance visible when configured to.
    fn paint_compass(scene: &mut impl ReplayDraw, camera: Camera) {
        let center = (
            f64::from(camera.viewport.width) - CHROME_INSET - COMPASS_RADIUS,
            CHROME_INSET + COMPASS_RADIUS,
        );
        let dial = ShapeData::of(&Circle::new(center, COMPASS_RADIUS).to_path(0.1));
        scene.fill(Fixed(dial.clone()), Fixed(Paint::from(CHROME_SURFACE)));
        scene.stroke(
            Fixed(dial),
            Fixed(Stroke::new(1.0)),
            Fixed(Paint::from(CHROME_BORDER)),
        );

        // The needle: a north half in the accent colour over a muted south half.
        let tip = COMPASS_RADIUS - 4.0;
        let waist = COMPASS_RADIUS * 0.34;
        let mut north = BezPath::new();
        north.move_to((center.0, center.1 - tip));
        north.line_to((center.0 - waist, center.1));
        north.line_to((center.0 + waist, center.1));
        north.close_path();
        scene.fill(
            Fixed(ShapeData::of(&north)),
            Fixed(Paint::from(COMPASS_NORTH)),
        );
        let mut south = BezPath::new();
        south.move_to((center.0, center.1 + tip));
        south.line_to((center.0 - waist, center.1));
        south.line_to((center.0 + waist, center.1));
        south.close_path();
        scene.fill(
            Fixed(ShapeData::of(&south)),
            Fixed(Paint::from(COMPASS_SOUTH)),
        );
    }

    /// Draws a scale bar whose length is a round distance at this latitude.
    fn paint_scale_bar(
        &mut self,
        scene: &mut impl ReplayDraw,
        camera: Camera,
        registrations: &mut Registrations,
        resources: &dyn Resources,
    ) {
        let latitude = camera.region.center.latitude.get();
        let Some((meters, width)) = scale_bar_span(camera, latitude) else {
            return;
        };
        let bottom = f64::from(camera.viewport.height) - CHROME_INSET;
        let left = CHROME_INSET;
        let mut bar = BezPath::new();
        bar.move_to((left, bottom - SCALE_TICK));
        bar.line_to((left, bottom));
        bar.line_to((left + width, bottom));
        bar.line_to((left + width, bottom - SCALE_TICK));
        scene.stroke(
            Fixed(ShapeData::of(&bar)),
            Fixed(Stroke::new(2.0)),
            Fixed(Paint::from(CHROME_BORDER)),
        );
        self.draw_label(
            scene,
            &format_scale_distance(meters),
            11.0,
            (left + width / 2.0, bottom - SCALE_TICK - 4.0),
            "center",
            (0.0, 0.0),
            0.0,
            2.0,
            CHROME_LABEL,
            CHROME_SURFACE,
            1.0,
            registrations,
            resources,
        );
    }

    fn paint_background(scene: &mut impl ReplayDraw, layer: &StyleLayer, camera: Camera) {
        let context = EvaluationContext::new().with_zoom(camera.zoom);
        let color = property_color(layer, "background-color", &context)
            .unwrap_or(Color::new([1.0, 1.0, 1.0, 1.0]));
        fill_viewport(scene, camera.viewport, color);
    }

    /// The camera-independent half of label painting, run at most once per
    /// feature: evaluate the feature's text properties, anchor it in extent
    /// units and shape the glyph runs. The result caches in the tile cache
    /// and a frame only calls [`Self::emit_label`] on it.
    fn shape_label(
        &self,
        layer: &StyleLayer,
        camera: Camera,
        feature: &TileFeature,
    ) -> Option<CachedLabel> {
        let context = EvaluationContext::new()
            .with_zoom(camera.zoom)
            .with_feature(feature.style.clone());
        if !passes_filter(layer, &context) {
            return None;
        }
        let text = property_string(layer, "text-field", &context)?;
        if text.trim().is_empty() {
            return None;
        }
        let placement =
            property_string(layer, "symbol-placement", &context).unwrap_or_else(|| "point".into());
        let (anchor_x, anchor_y, angle) = feature_label_anchor(&feature.geometry, &placement)?;
        let size = property_number(layer, "text-size", &context).unwrap_or(12.0) as f32;
        let color = property_color(layer, "text-color", &context)
            .unwrap_or(Color::new([0.2, 0.2, 0.2, 1.0]));
        let halo_color = property_color(layer, "text-halo-color", &context)
            .unwrap_or(Color::new([1.0, 1.0, 1.0, 0.85]));
        let halo_width = property_number(layer, "text-halo-width", &context).unwrap_or(0.0);
        let padding = property_number(layer, "text-padding", &context).unwrap_or(2.0);
        let text_anchor =
            property_string(layer, "text-anchor", &context).unwrap_or_else(|| "center".into());
        let offset = property_number_pair(layer, "text-offset", &context).unwrap_or((0.0, 0.0));

        let shaped = self
            .fonts
            .shape(&text, &ResolvedFont::new(size, FontWeight::Normal), None);
        let (width, height) = (f64::from(shaped.width()), f64::from(shaped.height()));
        let runs: Vec<LabelRun> = shaped
            .into_runs()
            .into_iter()
            .map(|run| LabelRun {
                font: run.font().clone(),
                font_size: run.font_size(),
                coords: Arc::clone(run.coords()),
                glyphs: glyphs(run.glyphs()),
            })
            .collect();
        if runs.is_empty() {
            return None;
        }
        let byte_len = tile_bytes(
            text.len()
                + runs
                    .iter()
                    .map(|run| {
                        run.glyphs.len() * size_of::<Glyph>()
                            + run.coords.len() * size_of::<i16>()
                            + 64
                    })
                    .sum::<usize>()
                + 256,
        );
        Some(CachedLabel {
            anchor: (anchor_x, anchor_y),
            angle,
            offset: (offset.0 * f64::from(size), offset.1 * f64::from(size)),
            text_anchor: text_anchor.into(),
            padding,
            color,
            halo_color,
            halo_width,
            width,
            height,
            runs: runs.into(),
            byte_len,
        })
    }

    /// The per-frame half of label painting: run collision against
    /// `occupied_labels` at the already-projected position and emit the
    /// Checks global label collision for `label` at `position`, reserving its
    /// bounding box and returning its drawing transform when it fits.
    fn try_place_label(&mut self, label: &CachedLabel, position: (f64, f64)) -> Option<Affine> {
        let origin = label_origin(
            position,
            label.offset,
            label.width,
            label.height,
            &label.text_anchor,
        );
        let rotated_width = f64::mul_add(
            label.height,
            label.angle.sin().abs(),
            label.width * label.angle.cos().abs(),
        );
        let rotated_height = f64::mul_add(
            label.height,
            label.angle.cos().abs(),
            label.width * label.angle.sin().abs(),
        );
        let center = (
            f64::mul_add(label.width, 0.5, origin.0),
            f64::mul_add(label.height, 0.5, origin.1),
        );
        let bounds = Rect::new(
            rotated_width.mul_add(-0.5, center.0) - label.padding,
            rotated_height.mul_add(-0.5, center.1) - label.padding,
            rotated_width.mul_add(0.5, center.0) + label.padding,
            rotated_height.mul_add(0.5, center.1) + label.padding,
        );
        if self
            .occupied_labels
            .iter()
            .any(|occupied| occupied.overlaps(bounds))
        {
            return None;
        }
        self.occupied_labels.push(bounds);
        Some(
            Affine::translate(center)
                * Affine::rotate(label.angle)
                * Affine::translate((-label.width * 0.5, -label.height * 0.5)),
        )
    }

    /// Emits a label whose collision placement already succeeded at `transform`.
    fn paint_placed_label(
        scene: &mut impl ReplayDraw,
        label: &CachedLabel,
        transform: Affine,
        registrations: &mut Registrations,
        resources: &dyn Resources,
    ) {
        let halo_stroke = Stroke::new(label.halo_width * 2.0);
        for run in &label.runs {
            let Some(font) = registrations.font(&run.font, resources) else {
                continue;
            };
            let run_of = |style: GlyphStyle| GlyphRun {
                font,
                size: run.font_size,
                coords: Arc::clone(&run.coords),
                glyphs: Arc::clone(&run.glyphs),
                style,
            };
            // The halo is the same run painted underneath as a thick
            // stroke, so the fill that follows reads against any basemap.
            scene.transform(Fixed(transform), |scene| {
                if label.halo_width > 0.0 {
                    scene.glyphs(
                        Fixed(run_of(GlyphStyle::Stroke(halo_stroke.clone()))),
                        Fixed(Paint::from(label.halo_color)),
                    );
                }
                scene.glyphs(
                    Fixed(run_of(GlyphStyle::Fill)),
                    Fixed(Paint::from(label.color)),
                );
            });
        }
    }

    /// cached runs under the label transform.
    fn emit_label(
        &mut self,
        scene: &mut impl ReplayDraw,
        label: &CachedLabel,
        position: (f64, f64),
        registrations: &mut Registrations,
        resources: &dyn Resources,
    ) {
        let Some(transform) = self.try_place_label(label, position) else {
            return;
        };
        Self::paint_placed_label(scene, label, transform, registrations, resources);
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "label layout carries the full MapLibre text stack"
    )]
    fn draw_label(
        &mut self,
        scene: &mut impl ReplayDraw,
        text: &str,
        size: f32,
        anchor: (f64, f64),
        text_anchor: &str,
        offset: (f64, f64),
        angle: f64,
        padding: f64,
        color: Color,
        halo_color: Color,
        halo_width: f64,
        registrations: &mut Registrations,
        resources: &dyn Resources,
    ) {
        let shaped = self
            .fonts
            .shape(text, &ResolvedFont::new(size, FontWeight::Normal), None);
        let width = f64::from(shaped.width());
        let height = f64::from(shaped.height());
        let origin = label_origin(anchor, offset, width, height, text_anchor);
        let rotated_width = f64::mul_add(height, angle.sin().abs(), width * angle.cos().abs());
        let rotated_height = f64::mul_add(height, angle.cos().abs(), width * angle.sin().abs());
        let center = (
            f64::mul_add(width, 0.5, origin.0),
            f64::mul_add(height, 0.5, origin.1),
        );
        let bounds = Rect::new(
            rotated_width.mul_add(-0.5, center.0) - padding,
            rotated_height.mul_add(-0.5, center.1) - padding,
            rotated_width.mul_add(0.5, center.0) + padding,
            rotated_height.mul_add(0.5, center.1) + padding,
        );
        if self
            .occupied_labels
            .iter()
            .any(|occupied| occupied.overlaps(bounds))
        {
            return;
        }
        self.occupied_labels.push(bounds);
        let transform = Affine::translate(center)
            * Affine::rotate(angle)
            * Affine::translate((-width * 0.5, -height * 0.5));
        let halo_stroke = Stroke::new(halo_width * 2.0);
        for run in shaped.runs() {
            let Some(font) = registrations.font(run.font(), resources) else {
                continue;
            };
            let run_glyphs = glyphs(run.glyphs());
            let run_of = |style: GlyphStyle| GlyphRun {
                font,
                size: run.font_size(),
                coords: Arc::clone(run.coords()),
                glyphs: Arc::clone(&run_glyphs),
                style,
            };
            // The halo is the same run painted underneath as a thick
            // stroke, so the fill that follows reads against any basemap.
            let fill_run = run_of(GlyphStyle::Fill);
            scene.transform(Fixed(transform), |scene| {
                if halo_width > 0.0 {
                    scene.glyphs(
                        Fixed(run_of(GlyphStyle::Stroke(halo_stroke.clone()))),
                        Fixed(Paint::from(halo_color)),
                    );
                }
                scene.glyphs(Fixed(fill_run), Fixed(Paint::from(color)));
            });
        }
    }

    fn paint_annotations(
        &mut self,
        scene: &mut impl ReplayDraw,
        camera: Camera,
        annotations: &[ResolvedAnnotation],
        selected_annotation: Option<Id>,
        registrations: &mut Registrations,
        resources: &dyn Resources,
    ) {
        for annotation in annotations {
            let (x, y) = camera.coordinate_point(annotation.coordinate());
            let selected = selected_annotation == Some(annotation.id());
            if selected {
                let halo = ShapeData::of(&Circle::new((x, y), 10.0).to_path(0.1));
                scene.fill(
                    Fixed(halo),
                    Fixed(Paint::from(Color::new([1.0, 1.0, 1.0, 1.0]))),
                );
                let marker = ShapeData::of(&Circle::new((x, y), 7.5).to_path(0.1));
                scene.fill(
                    Fixed(marker),
                    Fixed(Paint::from(Color::new([0.08, 0.45, 0.95, 1.0]))),
                );
            } else {
                let marker = ShapeData::of(&Circle::new((x, y), 6.0).to_path(0.1));
                scene.fill(
                    Fixed(marker),
                    Fixed(Paint::from(Color::new([0.86, 0.12, 0.18, 1.0]))),
                );
            }
            self.draw_label(
                scene,
                annotation.title().as_str(),
                13.0,
                (x, y - if selected { 19.0 } else { 15.0 }),
                "center",
                (0.0, 0.0),
                0.0,
                3.0,
                Color::new([0.12, 0.12, 0.14, 1.0]),
                Color::new([1.0, 1.0, 1.0, 0.95]),
                1.5,
                registrations,
                resources,
            );
        }
    }

    fn paint_location(scene: &mut impl ReplayDraw, camera: Camera, location: &Location) {
        let coordinate = Coordinate::from_location(location);
        let (x, y) = camera.coordinate_point(coordinate);
        if let Some(accuracy) = location.horizontal_accuracy() {
            let radius = camera
                .meters_to_pixels(location.latitude().get(), accuracy)
                .max(4.0);
            let accuracy_circle = ShapeData::of(&Circle::new((x, y), radius).to_path(0.2));
            scene.fill(
                Fixed(accuracy_circle.clone()),
                Fixed(Paint::from(Color::new([0.08, 0.45, 0.95, 0.14]))),
            );
            scene.stroke(
                Fixed(accuracy_circle),
                Fixed(Stroke::new(1.0)),
                Fixed(Paint::from(Color::new([0.08, 0.45, 0.95, 0.38]))),
            );
        }
        let outer = ShapeData::of(&Circle::new((x, y), 8.0).to_path(0.1));
        scene.fill(
            Fixed(outer),
            Fixed(Paint::from(Color::new([1.0, 1.0, 1.0, 1.0]))),
        );
        let inner = ShapeData::of(&Circle::new((x, y), 5.5).to_path(0.1));
        scene.fill(
            Fixed(inner),
            Fixed(Paint::from(Color::new([0.05, 0.42, 0.95, 1.0]))),
        );
    }
}

fn glyphs(glyphs: &[ShapedGlyph]) -> Arc<[Glyph]> {
    glyphs
        .iter()
        .map(|glyph| Glyph {
            id: glyph.id,
            x: glyph.x,
            y: glyph.y,
            transform: None,
        })
        .collect()
}

fn fill_viewport(scene: &mut impl ReplayDraw, viewport: Viewport, color: Color) {
    let path = ShapeData::of(
        &Rect::new(
            0.0,
            0.0,
            f64::from(viewport.width),
            f64::from(viewport.height),
        )
        .to_path(0.1),
    );
    scene.fill(Fixed(path), Fixed(Paint::from(color)));
}

fn passes_filter(layer: &StyleLayer, context: &EvaluationContext) -> bool {
    layer.filter.as_ref().is_none_or(|filter| {
        evaluate(filter, context)
            .ok()
            .and_then(|value| value.as_bool())
            .unwrap_or(false)
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ColorKey([u32; 4]);

impl ColorKey {
    fn new(color: Color) -> Self {
        Self(color.components().map(f32::to_bits))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct LineKey {
    color: ColorKey,
    width: u64,
    outline: bool,
}

/// A viewport-sized scalar density field used to rasterize `heatmap` layers.
struct HeatmapField {
    viewport: Viewport,
    radius: f64,
    density: Vec<f32>,
}

impl HeatmapField {
    fn new(viewport: Viewport, radius: f64) -> Self {
        let width = usize::try_from(viewport.width).expect("viewport width must fit usize");
        let height = usize::try_from(viewport.height).expect("viewport height must fit usize");
        Self {
            viewport,
            radius,
            density: vec![0.0; width * height],
        }
    }

    /// Splats one weighted sample with the quartic kernel `MapLibre` uses.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "screen-space splat bounds are clamped to the integer viewport"
    )]
    fn accumulate(&mut self, x: f64, y: f64, weight: f64) {
        let radius = self.radius;
        let width = i64::from(self.viewport.width);
        let height = i64::from(self.viewport.height);
        let min_x = ((x - radius).floor() as i64).max(0);
        let max_x = ((x + radius).ceil() as i64).min(width - 1);
        let min_y = ((y - radius).floor() as i64).max(0);
        let max_y = ((y + radius).ceil() as i64).min(height - 1);
        for row in min_y..=max_y {
            for column in min_x..=max_x {
                let dx = (f64::from(column as i32) - x) / radius;
                let dy = (f64::from(row as i32) - y) / radius;
                let squared = dx.mul_add(dx, dy * dy);
                if squared >= 1.0 {
                    continue;
                }
                // Quartic falloff: (1 - d^2)^2, peaking at the sample.
                let falloff = (1.0 - squared) * (1.0 - squared);
                let index = usize::try_from(row * width + column)
                    .expect("clamped heatmap index must fit usize");
                #[allow(
                    clippy::cast_possible_truncation,
                    reason = "density accumulates in f32 to halve the field's footprint"
                )]
                {
                    self.density[index] += (falloff * weight) as f32;
                }
            }
        }
    }

    /// Applies the layer's `heatmap-color` ramp to the normalized field.
    ///
    /// Returns `None` when nothing accumulated, so an empty heatmap costs no
    /// image upload at all.
    fn colorize(&self, layer: &StyleLayer, zoom: f64) -> Option<Vec<u8>> {
        let peak = self.density.iter().copied().fold(0.0_f32, f32::max);
        if peak <= 0.0 {
            return None;
        }
        let mut pixels = vec![0_u8; self.density.len() * 4];
        for (texel, density) in pixels.as_chunks_mut::<4>().0.iter_mut().zip(&self.density) {
            let normalized = f64::from(density / peak);
            // `heatmap-color` is a ramp over the synthetic `heatmap-density`
            // input rather than over feature properties.
            let mut context = EvaluationContext::new().with_zoom(zoom);
            context.heatmap_density = Some(normalized);
            let Some(color) = property_color(layer, "heatmap-color", &context) else {
                continue;
            };
            let components = color.components();
            for (channel, value) in texel.iter_mut().take(3).enumerate() {
                *value = channel_byte(components[channel]);
            }
            texel[3] = channel_byte(components[3]);
        }
        Some(pixels)
    }
}

/// The screen rect an image tile's pixel grid occupies under `camera`.
///
/// `tile_point` already places tile-local coordinates for an arbitrary extent,
/// so passing the image's pixel size as the extent maps texels straight to
/// device pixels.
fn tile_image_rect(camera: Camera, tile: TileId, size: u32) -> Rect {
    #[allow(
        clippy::cast_precision_loss,
        reason = "raster tile pixel sizes are small powers of two"
    )]
    let extent = size as f32;
    let (x0, y0) = camera.tile_point(tile, size, 0.0, 0.0);
    let (x1, y1) = camera.tile_point(tile, size, extent, extent);
    Rect::new(x0, y0, x1, y1)
}

/// The screen rect of a raster tile's image, following the live camera.
fn image_rect(
    live: &Binding<Camera>,
    tile: TileId,
    size: u32,
) -> impl nami::Signal<Output = Rect> + use<> {
    live.clone()
        .map(move |camera| tile_image_rect(camera, tile, size))
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "style opacities are authored in f64 and encoded as f32 alpha"
)]
const fn clamped_alpha(opacity: f64) -> f32 {
    opacity.clamp(0.0, 1.0) as f32
}

/// Illumination `MapLibre` assumes when a style does not override it: light from
/// the top-left at 45 degrees.
const HILLSHADE_LIGHT_AZIMUTH: f32 = 315.0;
const HILLSHADE_LIGHT_ALTITUDE: f32 = 45.0;

/// Shades one DEM tile into RGBA8 with Horn's surface-normal hillshade.
///
/// Slope is metres of rise over metres of run, so the horizontal spacing comes
/// from the tile's ground resolution at this zoom rather than from texels.
fn shade_dem_tile(
    tile: &DemTile,
    camera: Camera,
    exaggeration: f64,
    shadow: Color,
    highlight: Color,
) -> Vec<u8> {
    #[allow(
        clippy::cast_possible_truncation,
        reason = "shading runs in f32 over bounded camera and style inputs"
    )]
    let (spacing, exaggeration) = (
        camera.tile_ground_resolution(tile.id, tile.width) as f32,
        exaggeration as f32,
    );
    let azimuth = HILLSHADE_LIGHT_AZIMUTH.to_radians();
    let altitude = HILLSHADE_LIGHT_ALTITUDE.to_radians();
    let (light_x, light_y) = (azimuth.sin(), azimuth.cos());
    let (light_z, horizontal) = (altitude.sin(), altitude.cos());

    let width = usize::try_from(tile.width).expect("DEM tile width must fit usize");
    let mut pixels = vec![0_u8; width * usize::try_from(tile.height).unwrap_or(0) * 4];
    #[cfg(not(target_arch = "wasm32"))]
    pixels
        .par_chunks_exact_mut(width * 4)
        .enumerate()
        .for_each(|(row, line)| {
            shade_dem_row(
                tile,
                row,
                line,
                spacing,
                exaggeration,
                light_x,
                light_y,
                light_z,
                horizontal,
                shadow,
                highlight,
            );
        });
    #[cfg(target_arch = "wasm32")]
    pixels
        .chunks_exact_mut(width * 4)
        .enumerate()
        .for_each(|(row, line)| {
            shade_dem_row(
                tile,
                row,
                line,
                spacing,
                exaggeration,
                light_x,
                light_y,
                light_z,
                horizontal,
                shadow,
                highlight,
            );
        });
    pixels
}

#[allow(
    clippy::too_many_arguments,
    reason = "the row shader receives the precomputed light model"
)]
fn shade_dem_row(
    tile: &DemTile,
    row: usize,
    line: &mut [u8],
    spacing: f32,
    exaggeration: f32,
    light_x: f32,
    light_y: f32,
    light_z: f32,
    horizontal: f32,
    shadow: Color,
    highlight: Color,
) {
    let y = i64::try_from(row).expect("DEM row must fit i64");
    for (column, texel) in line.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let x = i64::try_from(column).expect("DEM column must fit i64");
        let slope_x =
            (tile.height_at(x - 1, y) - tile.height_at(x + 1, y)) * exaggeration / (2.0 * spacing);
        let slope_y =
            (tile.height_at(x, y - 1) - tile.height_at(x, y + 1)) * exaggeration / (2.0 * spacing);
        let normal = slope_x
            .mul_add(slope_x, slope_y.mul_add(slope_y, 1.0))
            .sqrt();
        let illumination = (slope_x
            .mul_add(light_x, slope_y * light_y)
            .mul_add(horizontal, light_z)
            / normal)
            .clamp(-1.0, 1.0);
        let (color, weight) = if illumination < 0.0 {
            (shadow, -illumination)
        } else {
            (highlight, illumination)
        };
        let components = color.components();
        for (channel, value) in texel.iter_mut().take(3).enumerate() {
            *value = channel_byte(components[channel]);
        }
        texel[3] = channel_byte(components[3] * weight);
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "normalized colour components are quantized to the 8-bit texture domain"
)]
fn channel_byte(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Returns the points a point-oriented layer (`circle`, `heatmap`) draws from.
///
/// Non-point geometry is represented by its bounding-rect centre, matching how
/// `MapLibre` anchors these layers on non-point features.
fn geometry_points(geometry: &Geometry<f32>) -> Vec<Coord<f32>> {
    match geometry {
        Geometry::Point(point) => vec![point.0],
        Geometry::MultiPoint(points) => points.iter().map(|point| point.0).collect(),
        Geometry::Line(_)
        | Geometry::LineString(_)
        | Geometry::MultiLineString(_)
        | Geometry::Polygon(_)
        | Geometry::MultiPolygon(_)
        | Geometry::Rect(_)
        | Geometry::Triangle(_)
        | Geometry::GeometryCollection(_) => geometry
            .bounding_rect()
            .map_or_default(|bounds| vec![bounds.center()]),
    }
}

/// One colour's collected fill geometries for a style layer.
#[derive(Debug)]
struct FillBatch {
    color: Color,
    path: BezPath,
}

/// One `(color, width, outline)` tuple's collected stroke geometries for a
/// style layer.
#[derive(Debug)]
struct LineBatch {
    color: Color,
    width: f64,
    outline: bool,
    path: BezPath,
}

/// Emits a fill batch as a single draw: merging the whole layer's
/// same-colour geometry into one path covers the same winding region split
/// ops would, and one draw composites a translucent colour's alpha once over
/// every overlap, which split ops would darken.
fn emit_fill_batch(scene: &mut impl ReplayDraw, batch: &FillBatch) {
    scene.fill(
        Fixed(ShapeData::of(&batch.path)),
        Fixed(Paint::from(batch.color)),
    );
}

/// Maximum path elements in a single opaque round-join stroke draw.
///
/// Dense urban stroke batches can expand under round joins/caps into hundreds
/// of thousands of stroke segments, which can exceed Cherenkov's per-draw GPU
/// coverage buffer limit and force the whole stroke onto the single-threaded
/// CPU scanline sweep. Balancing opaque stroke batches into chunks that stay
/// above Cherenkov's `4,096`-element GPU coverage floor and below its per-draw
/// buffer limit keeps every chunk on GPU compute without altering opaque
/// compositing semantics.
const MAX_OPAQUE_STROKE_BATCH_ELEMENTS: usize = 8_192;

/// Maximum path elements in a single opaque hairline `fill-outline-color` draw
/// (stroked with bevel joins and butt caps, which expand ~3× fewer segments
/// than round joins/caps so two balanced chunks fit comfortably within WebGPU's
/// 128 MiB storage-buffer binding limit).
const MAX_OPAQUE_OUTLINE_BATCH_ELEMENTS: usize = 16_384;

/// Minimum tail size when splitting an opaque stroke batch so the final chunk
/// stays on Cherenkov's GPU coverage path (`>= 4,096` elements).
const MIN_OPAQUE_STROKE_CHUNK_ELEMENTS: usize = 4_096;

/// Splits an oversized opaque stroke [`BezPath`] along `MoveTo` subpath
/// boundaries into balanced chunks that stay inside Cherenkov's GPU coverage
/// window.
fn split_opaque_stroke_path(path: &BezPath, max_elements: usize) -> Vec<BezPath> {
    let elements = path.elements();
    let total = elements.len();
    if total <= max_elements {
        return vec![path.clone()];
    }
    let chunk_count = total.div_ceil(max_elements);
    let target = total
        .div_ceil(chunk_count)
        .max(MIN_OPAQUE_STROKE_CHUNK_ELEMENTS);
    let mut chunks = Vec::with_capacity(chunk_count);
    let mut current = BezPath::new();
    for (index, &element) in elements.iter().enumerate() {
        let remaining = total - index;
        if matches!(element, PathEl::MoveTo(_))
            && current.elements().len() >= target
            && remaining >= MIN_OPAQUE_STROKE_CHUNK_ELEMENTS
        {
            chunks.push(std::mem::take(&mut current));
        }
        current.push(element);
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

/// Emits a stroke batch under the same whole-layer merge as
/// [`emit_fill_batch`], balancing oversized opaque batches into GPU-sized
/// chunks so dense outlines never fall back to CPU stroke expansion.
fn emit_line_batch(scene: &mut impl ReplayDraw, batch: &LineBatch) {
    let stroke = if batch.outline {
        Stroke::new(batch.width)
            .with_join(kurbo::Join::Bevel)
            .with_caps(kurbo::Cap::Butt)
    } else {
        Stroke::new(batch.width)
    };
    let limit = if batch.outline {
        MAX_OPAQUE_OUTLINE_BATCH_ELEMENTS
    } else {
        MAX_OPAQUE_STROKE_BATCH_ELEMENTS
    };
    let is_opaque = batch.color.components()[3] >= 1.0 - f32::EPSILON;
    if is_opaque && batch.path.elements().len() > limit {
        for chunk in split_opaque_stroke_path(&batch.path, limit) {
            scene.stroke(
                Fixed(ShapeData::of(&chunk)),
                Fixed(stroke.clone()),
                Fixed(Paint::from(batch.color)),
            );
        }
        return;
    }
    scene.stroke(
        Fixed(ShapeData::of(&batch.path)),
        Fixed(stroke),
        Fixed(Paint::from(batch.color)),
    );
}

/// Geometry conversion between an MVT layer's coordinate system and the
/// recorded tile picture's.
///
/// Tile pictures draw in a tile-local square [`TILE_SIZE`] units on a side:
/// `to_path` scales extent units into that space, `to_local` scales screen
/// pixels (stroke widths, circle radii, clip pads) into it at the record
/// camera's zoom, and `units_per_pixel` is extent units per screen pixel —
/// the simplification tolerance unit. One antialiased pixel is kept outside
/// every clip boundary so strokes centred on it are never shaved.
struct TileSpace {
    extent: u32,
    to_path: f64,
    to_local: f64,
    units_per_pixel: f32,
}

impl TileSpace {
    fn new(camera: Camera, tile: TileId, extent: u32) -> Self {
        let tile_scale = (camera.zoom - f64::from(tile.z)).exp2();
        Self {
            extent,
            to_path: f64::from(TILE_SIZE) / f64::from(extent),
            to_local: 1.0 / tile_scale,
            units_per_pixel: camera.tile_units_per_pixel(tile.z, extent),
        }
    }

    /// Screen pixels to clip pad in extent units.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a clip pad in MVT extent units stays well inside f32 range"
    )]
    fn pad(&self, pixels: f64) -> f32 {
        (pixels * f64::from(self.units_per_pixel)) as f32
    }
}

/// The antialiased pixel kept beyond each clip boundary.
const ANTIALIAS_PIXEL: f64 = 1.0;

type LayerBatches = (BTreeMap<ColorKey, FillBatch>, BTreeMap<LineKey, LineBatch>);

fn collect_tile_layer_batches(
    layer: &StyleLayer,
    camera: Camera,
    tile: &VectorTile,
    matched_features: &mut usize,
) -> Option<LayerBatches> {
    let source_layer = layer
        .source_layer
        .as_deref()
        .unwrap_or_else(|| panic!("layer {} requires source-layer", layer.id));
    let tile_layer = tile.layers.get(source_layer)?;
    let mut fill_batches = BTreeMap::<ColorKey, FillBatch>::new();
    let mut line_batches = BTreeMap::<LineKey, LineBatch>::new();
    let space = TileSpace::new(camera, tile.id, tile_layer.extent);
    for feature in &tile_layer.features {
        let context = EvaluationContext::new()
            .with_zoom(camera.zoom)
            .with_feature(feature.style.clone());
        if !passes_filter(layer, &context) {
            continue;
        }
        *matched_features += 1;
        match layer.kind {
            LayerKind::Fill | LayerKind::FillExtrusion => collect_fill(
                &mut fill_batches,
                &mut line_batches,
                layer,
                &context,
                &space,
                feature,
            ),
            LayerKind::Line => collect_line(&mut line_batches, layer, &context, &space, feature),
            LayerKind::Circle => collect_circle(
                &mut fill_batches,
                &mut line_batches,
                layer,
                &context,
                &space,
                &feature.geometry,
            ),
            _ => unreachable!("only batched vector kinds record tile pictures"),
        }
    }
    (!fill_batches.is_empty() || !line_batches.is_empty()).then_some((fill_batches, line_batches))
}

/// Records a contiguous run of active batched vector style layers for one tile
/// (or spatial sub-tile clip rectangle `clip`) into a single clipped
/// [`TilePicture`] (water-rs/map-gpu#108).
fn finish_tile_run_picture_clipped(
    tile: &VectorTile,
    active_len: usize,
    matched_features: usize,
    layer_batches: &[LayerBatches],
    clip: Rect,
) -> TilePicture {
    let empty = layer_batches.is_empty();
    let picture = Picture::record(|scene| {
        if empty {
            return;
        }
        scene.clip(clip, |scene| {
            for (fill_batches, line_batches) in layer_batches {
                for batch in fill_batches.values() {
                    emit_fill_batch(scene, batch);
                }
                for batch in line_batches.values() {
                    emit_line_batch(scene, batch);
                }
            }
        });
    });
    let (mut path_elements, mut max_path_elements) = (0_usize, 0_usize);
    for (fill_batches, line_batches) in layer_batches {
        for elements in fill_batches
            .values()
            .map(|batch| batch.path.elements().len())
            .chain(
                line_batches
                    .values()
                    .map(|batch| batch.path.elements().len()),
            )
        {
            path_elements += elements;
            max_path_elements = max_path_elements.max(elements);
        }
    }
    tracing::trace!(
        layers = active_len,
        tile = ?tile.id,
        matched_features,
        path_elements,
        empty,
        "recorded composite GPU map tile picture"
    );
    TilePicture {
        picture,
        // The estimate the shared byte budget charges: every batched path
        // element plus a flat display-list overhead.
        byte_len: (path_elements as u64)
            .saturating_mul(size_of::<PathEl>() as u64)
            .saturating_add(512),
        max_path_elements,
        empty,
    }
}

fn record_tile_run(
    style_layers: &[StyleLayer],
    active: &[usize],
    camera: Camera,
    tile: &VectorTile,
) -> TilePicture {
    let mut layer_batches: Vec<LayerBatches> = Vec::with_capacity(active.len());
    let mut matched_features = 0_usize;
    for &index in active {
        if let Some(batches) =
            collect_tile_layer_batches(&style_layers[index], camera, tile, &mut matched_features)
        {
            layer_batches.push(batches);
        }
    }
    let clip = Rect::new(0.0, 0.0, f64::from(TILE_SIZE), f64::from(TILE_SIZE));
    finish_tile_run_picture_clipped(tile, active.len(), matched_features, &layer_batches, clip)
}

#[cfg(target_arch = "wasm32")]
fn bounds_intersects_tile(bounds: Option<[f32; 4]>, extent: u32, pad: f32) -> bool {
    let Some([min_x, min_y, max_x, max_y]) = bounds else {
        return true;
    };
    let edge = gpu_scalar(extent) + pad;
    min_x <= edge && max_x >= -pad && min_y <= edge && max_y >= -pad
}

#[cfg(target_arch = "wasm32")]
fn bounds_inside_tile(bounds: Option<[f32; 4]>, extent: u32, pad: f32) -> bool {
    let Some([min_x, min_y, max_x, max_y]) = bounds else {
        return false;
    };
    let edge = gpu_scalar(extent) + pad;
    min_x >= -pad && max_x <= edge && min_y >= -pad && max_y <= edge
}

#[cfg(target_arch = "wasm32")]
fn ring_bounds(ring: &LineString<f32>) -> Option<[f32; 4]> {
    let mut iter = ring.0.iter();
    let first = iter.next()?;
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (first.x, first.y, first.x, first.y);
    for c in iter {
        min_x = min_x.min(c.x);
        min_y = min_y.min(c.y);
        max_x = max_x.max(c.x);
        max_y = max_y.max(c.y);
    }
    Some([min_x, min_y, max_x, max_y])
}

#[cfg(target_arch = "wasm32")]
async fn append_clipped_polygons_cooperative(
    space: &TileSpace,
    geometry: &Geometry<f32>,
    feature_bounds: Option<[f32; 4]>,
    pad: f32,
    outline: bool,
    slice_start: &mut Instant,
    out: &mut BezPath,
) {
    let tolerance = space.units_per_pixel * 2.0;
    let feature_inside = bounds_inside_tile(feature_bounds, space.extent, pad);
    let mut clip_poly: Option<Polygon<f32>> = None;
    let polygons: &[Polygon<f32>] = match geometry {
        Geometry::Polygon(polygon) => core::slice::from_ref(polygon),
        Geometry::MultiPolygon(polygons) => &polygons.0,
        _ => return,
    };
    for polygon in polygons {
        if slice_start.elapsed() >= WASM_SLICE_BUDGET {
            yield_macrotask().await;
            *slice_start = Instant::now();
        }
        let p_bounds = if polygons.len() == 1 {
            feature_bounds
        } else {
            ring_bounds(polygon.exterior())
        };
        if !bounds_intersects_tile(p_bounds, space.extent, pad) {
            continue;
        }
        let simplified = polygon.simplify(tolerance);
        if feature_inside || bounds_inside_tile(p_bounds, space.extent, pad) {
            if outline {
                add_polygon_outline(out, &simplified, space, pad);
            } else {
                add_polygon(out, &simplified, space.to_path);
            }
        } else {
            if slice_start.elapsed() >= WASM_SLICE_BUDGET {
                yield_macrotask().await;
                *slice_start = Instant::now();
            }
            let clip = clip_poly.get_or_insert_with(|| tile_clip_polygon(space.extent, pad));
            let clipped = MultiPolygon::new(vec![simplified]).intersection(clip);
            for clipped_poly in clipped.0 {
                if outline {
                    add_polygon_outline(out, &clipped_poly, space, pad);
                } else {
                    add_polygon(out, &clipped_poly, space.to_path);
                }
            }
        }
    }
}

#[cfg(target_arch = "wasm32")]
async fn append_clipped_lines_cooperative(
    space: &TileSpace,
    geometry: &Geometry<f32>,
    feature_bounds: Option<[f32; 4]>,
    pad: f32,
    close: bool,
    slice_start: &mut Instant,
    out: &mut BezPath,
) {
    let tolerance = space.units_per_pixel * 2.0;
    let feature_inside = bounds_inside_tile(feature_bounds, space.extent, pad);
    let mut clip_poly: Option<Polygon<f32>> = None;
    let lines: &[LineString<f32>] = match geometry {
        Geometry::LineString(line) => core::slice::from_ref(line),
        Geometry::MultiLineString(lines) => &lines.0,
        _ => return,
    };
    for line in lines {
        if slice_start.elapsed() >= WASM_SLICE_BUDGET {
            yield_macrotask().await;
            *slice_start = Instant::now();
        }
        let l_bounds = if lines.len() == 1 {
            feature_bounds
        } else {
            ring_bounds(line)
        };
        if !bounds_intersects_tile(l_bounds, space.extent, pad) {
            continue;
        }
        let simplified = line.simplify(tolerance);
        if feature_inside || bounds_inside_tile(l_bounds, space.extent, pad) {
            add_line(out, &simplified, space.to_path, close);
        } else {
            let clip = clip_poly.get_or_insert_with(|| tile_clip_polygon(space.extent, pad));
            let clipped = clip.clip(&MultiLineString::new(vec![simplified]), false);
            for clipped_line in clipped.0 {
                add_line(out, &clipped_line, space.to_path, close);
            }
        }
    }
}

/// Cooperatively records one whole-tile [`TilePicture`] on `wasm32`, yielding
/// to the browser macrotask queue every [`WASM_SLICE_BUDGET`] while keeping
/// every dense batched layer intact so Cherenkov routes large layers (`>= 4096`
/// elements) to GPU compute coverage and keeps retained viewport picture memory
/// within budget.
#[cfg(target_arch = "wasm32")]
#[expect(
    clippy::too_many_lines,
    reason = "cooperative whole-tile collection mirrors native layer batching with time-sliced macrotask yields"
)]
async fn record_tile_run_cooperative(
    style_layers: &[StyleLayer],
    active: &[usize],
    camera: Camera,
    tile: &VectorTile,
) -> TilePicture {
    let mut layer_batches: Vec<LayerBatches> = Vec::with_capacity(active.len());
    let mut matched_features = 0_usize;
    let mut slice_start = Instant::now();

    for &layer_index in active {
        if slice_start.elapsed() >= WASM_SLICE_BUDGET {
            yield_macrotask().await;
            slice_start = Instant::now();
        }
        let layer = &style_layers[layer_index];
        let source_layer = layer
            .source_layer
            .as_ref()
            .unwrap_or_else(|| panic!("layer {} requires source-layer", layer.id));
        let Some(tile_layer) = tile.layers.get(source_layer) else {
            continue;
        };
        let space = TileSpace::new(camera, tile.id, tile_layer.extent);
        let mut fills = BTreeMap::<ColorKey, FillBatch>::new();
        let mut lines = BTreeMap::<LineKey, LineBatch>::new();

        for (feature_index, feature) in tile_layer.features.iter().enumerate() {
            if feature_index.trailing_zeros() >= 2 && slice_start.elapsed() >= WASM_SLICE_BUDGET {
                yield_macrotask().await;
                slice_start = Instant::now();
            }
            let context = EvaluationContext::new()
                .with_zoom(camera.zoom)
                .with_feature(feature.style.clone());
            if !passes_filter(layer, &context) {
                continue;
            }
            matched_features += 1;
            match layer.kind {
                LayerKind::Fill | LayerKind::FillExtrusion => {
                    let color_property = if layer.kind == LayerKind::FillExtrusion {
                        "fill-extrusion-color"
                    } else {
                        "fill-color"
                    };
                    let opacity_property = if layer.kind == LayerKind::FillExtrusion {
                        "fill-extrusion-opacity"
                    } else {
                        "fill-opacity"
                    };
                    let Some(mut color) = property_color(layer, color_property, &context) else {
                        continue;
                    };
                    color = color_with_opacity(
                        color,
                        property_number(layer, opacity_property, &context).unwrap_or(1.0),
                    );
                    let outline = property_color(layer, "fill-outline-color", &context);
                    let pad = space.pad(outline.map_or(0.0, |_| 0.5) + ANTIALIAS_PIXEL);
                    if !bounds_intersects_tile(feature.bounds, space.extent, pad) {
                        continue;
                    }
                    let mut path = BezPath::new();
                    append_clipped_polygons_cooperative(
                        &space,
                        &feature.geometry,
                        feature.bounds,
                        pad,
                        false,
                        &mut slice_start,
                        &mut path,
                    )
                    .await;
                    if !path.is_empty() {
                        fills
                            .entry(ColorKey::new(color))
                            .or_insert_with(|| FillBatch {
                                color,
                                path: BezPath::new(),
                            })
                            .path
                            .extend(path.elements().iter().copied());
                    }
                    if let Some(outline_color) = outline {
                        let mut outline_path = BezPath::new();
                        append_clipped_polygons_cooperative(
                            &space,
                            &feature.geometry,
                            feature.bounds,
                            pad,
                            true,
                            &mut slice_start,
                            &mut outline_path,
                        )
                        .await;
                        if !outline_path.is_empty() {
                            let key = LineKey {
                                color: ColorKey::new(outline_color),
                                width: space.to_local.to_bits(),
                                outline: true,
                            };
                            lines
                                .entry(key)
                                .or_insert_with(|| LineBatch {
                                    color: outline_color,
                                    width: space.to_local,
                                    outline: true,
                                    path: BezPath::new(),
                                })
                                .path
                                .extend(outline_path.elements().iter().copied());
                        }
                    }
                }
                LayerKind::Line => {
                    let Some(mut color) = property_color(layer, "line-color", &context) else {
                        continue;
                    };
                    color = color_with_opacity(
                        color,
                        property_number(layer, "line-opacity", &context).unwrap_or(1.0),
                    );
                    let width = property_number(layer, "line-gap-width", &context)
                        .unwrap_or(0.0)
                        .mul_add(
                            2.0,
                            property_number(layer, "line-width", &context).unwrap_or(1.0),
                        )
                        .max(0.0);
                    let pad = space.pad(width.mul_add(0.5, ANTIALIAS_PIXEL));
                    if !bounds_intersects_tile(feature.bounds, space.extent, pad) {
                        continue;
                    }
                    let mut path = BezPath::new();
                    match &feature.geometry {
                        Geometry::LineString(_) | Geometry::MultiLineString(_) => {
                            append_clipped_lines_cooperative(
                                &space,
                                &feature.geometry,
                                feature.bounds,
                                pad,
                                false,
                                &mut slice_start,
                                &mut path,
                            )
                            .await;
                        }
                        Geometry::Polygon(_) | Geometry::MultiPolygon(_) => {
                            append_clipped_polygons_cooperative(
                                &space,
                                &feature.geometry,
                                feature.bounds,
                                pad,
                                false,
                                &mut slice_start,
                                &mut path,
                            )
                            .await;
                        }
                        _ => {}
                    }
                    if !path.is_empty() {
                        let width = width * space.to_local;
                        let key = LineKey {
                            color: ColorKey::new(color),
                            width: width.to_bits(),
                            outline: false,
                        };
                        lines
                            .entry(key)
                            .or_insert_with(|| LineBatch {
                                color,
                                width,
                                outline: false,
                                path: BezPath::new(),
                            })
                            .path
                            .extend(path.elements().iter().copied());
                    }
                }
                LayerKind::Circle => {
                    let radius = property_number(layer, "circle-radius", &context).unwrap_or(5.0);
                    if radius <= 0.0 {
                        continue;
                    }
                    let fill = property_color(layer, "circle-color", &context).map(|color| {
                        color_with_opacity(
                            color,
                            property_number(layer, "circle-opacity", &context).unwrap_or(1.0),
                        )
                    });
                    let stroke_width =
                        property_number(layer, "circle-stroke-width", &context).unwrap_or(0.0);
                    let stroke = (stroke_width > 0.0)
                        .then(|| property_color(layer, "circle-stroke-color", &context))
                        .flatten()
                        .map(|color| {
                            color_with_opacity(
                                color,
                                property_number(layer, "circle-stroke-opacity", &context)
                                    .unwrap_or(1.0),
                            )
                        });
                    if fill.is_none() && stroke.is_none() {
                        continue;
                    }
                    let pad = space.pad(stroke_width.mul_add(0.5, radius + ANTIALIAS_PIXEL));
                    let extent_f32 = gpu_scalar(space.extent);
                    let radius_local = radius * space.to_local;
                    for point in geometry_points(&feature.geometry) {
                        if point.x < -pad
                            || point.y < -pad
                            || point.x > extent_f32 + pad
                            || point.y > extent_f32 + pad
                        {
                            continue;
                        }
                        let disc = Circle::new(
                            (
                                f64::from(point.x) * space.to_path,
                                f64::from(point.y) * space.to_path,
                            ),
                            radius_local,
                        )
                        .to_path(0.1);
                        if let Some(fill) = fill {
                            fills
                                .entry(ColorKey::new(fill))
                                .or_insert_with(|| FillBatch {
                                    color: fill,
                                    path: BezPath::new(),
                                })
                                .path
                                .extend(disc.elements().iter().copied());
                        }
                        if let Some(stroke) = stroke {
                            let width = stroke_width * space.to_local;
                            let key = LineKey {
                                color: ColorKey::new(stroke),
                                width: width.to_bits(),
                                outline: false,
                            };
                            lines
                                .entry(key)
                                .or_insert_with(|| LineBatch {
                                    color: stroke,
                                    width,
                                    outline: false,
                                    path: BezPath::new(),
                                })
                                .path
                                .extend(disc.elements().iter().copied());
                        }
                    }
                }
                _ => unreachable!("only batched vector kinds record tile pictures"),
            }
        }
        if !fills.is_empty() || !lines.is_empty() {
            layer_batches.push((fills, lines));
        }
    }

    if slice_start.elapsed() >= WASM_SLICE_BUDGET {
        yield_macrotask().await;
    }
    let clip = Rect::new(0.0, 0.0, f64::from(TILE_SIZE), f64::from(TILE_SIZE));
    finish_tile_run_picture_clipped(tile, active.len(), matched_features, &layer_batches, clip)
}

fn collect_fill(
    fills: &mut BTreeMap<ColorKey, FillBatch>,
    lines: &mut BTreeMap<LineKey, LineBatch>,
    layer: &StyleLayer,
    context: &EvaluationContext,
    space: &TileSpace,
    feature: &TileFeature,
) {
    let geometry = &feature.geometry;
    let color_property = if layer.kind == LayerKind::FillExtrusion {
        "fill-extrusion-color"
    } else {
        "fill-color"
    };
    let opacity_property = if layer.kind == LayerKind::FillExtrusion {
        "fill-extrusion-opacity"
    } else {
        "fill-opacity"
    };
    let Some(mut color) = property_color(layer, color_property, context) else {
        return;
    };
    color = color_with_opacity(
        color,
        property_number(layer, opacity_property, context).unwrap_or(1.0),
    );
    let outline = property_color(layer, "fill-outline-color", context);
    // The stroke drawing over this geometry is the 1px outline (if any);
    // buffer duplicates may paint half that width plus one antialiased pixel
    // past the tile edge and no further.
    let pad = space.pad(outline.map_or(0.0, |_| 0.5) + ANTIALIAS_PIXEL);
    if !feature_in_bounds(feature.bounds, space.extent, pad) {
        return;
    }
    if let Some(path) = clipped_geometry_path(space, geometry, pad, true) {
        fills
            .entry(ColorKey::new(color))
            .or_insert_with(|| FillBatch {
                color,
                path: BezPath::new(),
            })
            .path
            .extend(path.elements().iter().copied());
    }
    if let Some(outline) = outline
        && let Some(path) = clipped_outline_path(space, geometry, pad)
    {
        let key = LineKey {
            color: ColorKey::new(outline),
            width: space.to_local.to_bits(),
            outline: true,
        };
        lines
            .entry(key)
            .or_insert_with(|| LineBatch {
                color: outline,
                width: space.to_local,
                outline: true,
                path: BezPath::new(),
            })
            .path
            .extend(path.elements().iter().copied());
    }
}

fn collect_line(
    lines: &mut BTreeMap<LineKey, LineBatch>,
    layer: &StyleLayer,
    context: &EvaluationContext,
    space: &TileSpace,
    feature: &TileFeature,
) {
    let geometry = &feature.geometry;
    let Some(mut color) = property_color(layer, "line-color", context) else {
        return;
    };
    color = color_with_opacity(
        color,
        property_number(layer, "line-opacity", context).unwrap_or(1.0),
    );
    let width = property_number(layer, "line-gap-width", context)
        .unwrap_or(0.0)
        .mul_add(
            2.0,
            property_number(layer, "line-width", context).unwrap_or(1.0),
        )
        .max(0.0);
    let pad = space.pad(width.mul_add(0.5, ANTIALIAS_PIXEL));
    if !feature_in_bounds(feature.bounds, space.extent, pad) {
        return;
    }
    let Some(path) = clipped_geometry_path(space, geometry, pad, false) else {
        return;
    };
    // Stroke widths are recorded in tile-local units, so the replayed
    // transform puts them back on screen in pixels.
    let width = width * space.to_local;
    let key = LineKey {
        color: ColorKey::new(color),
        width: width.to_bits(),
        outline: false,
    };
    lines
        .entry(key)
        .or_insert_with(|| LineBatch {
            color,
            width,
            outline: false,
            path: BezPath::new(),
        })
        .path
        .extend(path.elements().iter().copied());
}

/// Collects one `circle` feature into the same colour/width batches as the
/// polygon layers: a disc per geometry point, in tile-local units.
fn collect_circle(
    fills: &mut BTreeMap<ColorKey, FillBatch>,
    lines: &mut BTreeMap<LineKey, LineBatch>,
    layer: &StyleLayer,
    context: &EvaluationContext,
    space: &TileSpace,
    geometry: &Geometry<f32>,
) {
    let radius = property_number(layer, "circle-radius", context).unwrap_or(5.0);
    if radius <= 0.0 {
        return;
    }
    let fill = property_color(layer, "circle-color", context).map(|color| {
        color_with_opacity(
            color,
            property_number(layer, "circle-opacity", context).unwrap_or(1.0),
        )
    });
    let stroke_width = property_number(layer, "circle-stroke-width", context).unwrap_or(0.0);
    let stroke = (stroke_width > 0.0)
        .then(|| property_color(layer, "circle-stroke-color", context))
        .flatten()
        .map(|color| {
            color_with_opacity(
                color,
                property_number(layer, "circle-stroke-opacity", context).unwrap_or(1.0),
            )
        });
    if fill.is_none() && stroke.is_none() {
        return;
    }
    let pad = space.pad(stroke_width.mul_add(0.5, radius + ANTIALIAS_PIXEL));
    let extent = gpu_scalar(space.extent);
    let radius = radius * space.to_local;
    for point in geometry_points(geometry) {
        if point.x < -pad || point.y < -pad || point.x > extent + pad || point.y > extent + pad {
            continue;
        }
        let disc = Circle::new(
            (
                f64::from(point.x) * space.to_path,
                f64::from(point.y) * space.to_path,
            ),
            radius,
        )
        .to_path(0.1);
        if let Some(fill) = fill {
            fills
                .entry(ColorKey::new(fill))
                .or_insert_with(|| FillBatch {
                    color: fill,
                    path: BezPath::new(),
                })
                .path
                .extend(disc.elements().iter().copied());
        }
        if let Some(stroke) = stroke {
            let width = stroke_width * space.to_local;
            let key = LineKey {
                color: ColorKey::new(stroke),
                width: width.to_bits(),
                outline: false,
            };
            lines
                .entry(key)
                .or_insert_with(|| LineBatch {
                    color: stroke,
                    width,
                    outline: false,
                    path: BezPath::new(),
                })
                .path
                .extend(disc.elements().iter().copied());
        }
    }
}

fn property_value(layer: &StyleLayer, name: &str, context: &EvaluationContext) -> Option<Value> {
    layer.property(name).map(|expression| {
        evaluate(expression, context).unwrap_or_else(|error| {
            panic!(
                "layer {} property {name} evaluation failed: {error}",
                layer.id
            )
        })
    })
}

fn property_number(layer: &StyleLayer, name: &str, context: &EvaluationContext) -> Option<f64> {
    property_value(layer, name, context).map(|value| {
        value
            .as_number()
            .expect("type-checked map property must evaluate to number")
    })
}

fn property_string(layer: &StyleLayer, name: &str, context: &EvaluationContext) -> Option<String> {
    let expression = layer.property(name)?;
    match evaluate(expression, context) {
        Ok(Value::Null) | Err(_) => None,
        Ok(value) => Some(value.to_string()),
    }
}

fn property_number_pair(
    layer: &StyleLayer,
    name: &str,
    context: &EvaluationContext,
) -> Option<(f64, f64)> {
    property_value(layer, name, context).map(|value| {
        let values = match value {
            Value::Array(values) => values
                .into_iter()
                .map(|value| {
                    value
                        .as_number()
                        .expect("type-checked map array property must contain numbers")
                })
                .collect::<Vec<_>>(),
            Value::NumberArray(values) => values,
            _ => panic!("type-checked map property {name} must evaluate to a number array"),
        };
        let values: [f64; 2] = values
            .try_into()
            .expect("type-checked map offset must contain exactly two numbers");
        values.into()
    })
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "MapLibre f64 color channels are intentionally converted to f32 channels"
)]
fn property_color(layer: &StyleLayer, name: &str, context: &EvaluationContext) -> Option<Color> {
    property_value(layer, name, context).map(|value| {
        let Value::Color(color) = value else {
            panic!("type-checked map property {name} must evaluate to color");
        };
        Color::new([
            color.r as f32,
            color.g as f32,
            color.b as f32,
            color.a as f32,
        ])
    })
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "MapLibre f64 opacity is clamped before conversion to f32"
)]
fn color_with_opacity(color: Color, opacity: f64) -> Color {
    let [red, green, blue, alpha] = color.components();
    Color::new([red, green, blue, alpha * opacity.clamp(0.0, 1.0) as f32])
}

fn label_origin(
    anchor: (f64, f64),
    offset: (f64, f64),
    width: f64,
    height: f64,
    text_anchor: &str,
) -> (f64, f64) {
    let x = match text_anchor {
        "left" | "top-left" | "bottom-left" => anchor.0 + offset.0,
        "right" | "top-right" | "bottom-right" => anchor.0 + offset.0 - width,
        "center" | "top" | "bottom" => width.mul_add(-0.5, anchor.0 + offset.0),
        other => panic!("unsupported MapLibre text-anchor {other}"),
    };
    let y = match text_anchor {
        "top" | "top-left" | "top-right" => anchor.1 + offset.1,
        "bottom" | "bottom-left" | "bottom-right" => anchor.1 + offset.1 - height,
        "center" | "left" | "right" => height.mul_add(-0.5, anchor.1 + offset.1),
        other => panic!("unsupported MapLibre text-anchor {other}"),
    };
    (x, y)
}

/// `geometry` clipped to the tile extent grown by `pad`, then emitted as a
/// path in tile-local units. Clipping keeps buffer duplicates from
/// overlapping and keeps off-tile segments out of the stroke entirely.
fn clipped_geometry_path(
    space: &TileSpace,
    geometry: &Geometry<f32>,
    pad: f32,
    close: bool,
) -> Option<BezPath> {
    let mut path = BezPath::new();
    match geometry {
        Geometry::LineString(_) | Geometry::MultiLineString(_) => {
            for line in clipped_lines(space, geometry, pad).0 {
                add_line(&mut path, &line, space.to_path, close);
            }
        }
        Geometry::Polygon(_) | Geometry::MultiPolygon(_) => {
            for polygon in clipped_polygons(space, geometry, pad).0 {
                add_polygon(&mut path, &polygon, space.to_path);
            }
        }
        _ => return None,
    }
    (!path.is_empty()).then_some(path)
}

/// The fill-outline variant of [`clipped_geometry_path`]: only polygon
/// geometry contributes, and ring segments running along a clip boundary —
/// the vector-tile encoder's at `0`/`extent` or ours at `±pad` — are skipped
/// so no artificial seam is stroked.
fn clipped_outline_path(space: &TileSpace, geometry: &Geometry<f32>, pad: f32) -> Option<BezPath> {
    let mut path = BezPath::new();
    match geometry {
        Geometry::Polygon(_) | Geometry::MultiPolygon(_) => {
            for polygon in clipped_polygons(space, geometry, pad).0 {
                add_polygon_outline(&mut path, &polygon, space, pad);
            }
        }
        _ => return None,
    }
    (!path.is_empty()).then_some(path)
}

/// The tile's clip rectangle as a `geo` polygon: the extent grown by `pad`
/// on every side.
fn tile_clip_polygon(extent: u32, pad: f32) -> Polygon<f32> {
    let edge = gpu_scalar(extent) + pad;
    Polygon::new(
        LineString::from(vec![
            (-pad, -pad),
            (edge, -pad),
            (edge, edge),
            (-pad, edge),
            (-pad, -pad),
        ]),
        Vec::new(),
    )
}

/// Line geometry simplified and clipped to the expanded tile extent.
fn clipped_lines(space: &TileSpace, geometry: &Geometry<f32>, pad: f32) -> MultiLineString<f32> {
    let tolerance = space.units_per_pixel * 2.0;
    let lines = match geometry {
        Geometry::LineString(line) => vec![line.simplify(tolerance)],
        Geometry::MultiLineString(lines) => lines
            .0
            .iter()
            .map(|line| line.simplify(tolerance))
            .collect(),
        _ => return MultiLineString::new(Vec::new()),
    };
    tile_clip_polygon(space.extent, pad).clip(&MultiLineString::new(lines), false)
}

/// Polygon geometry simplified and intersected with the expanded tile
/// extent.
fn clipped_polygons(space: &TileSpace, geometry: &Geometry<f32>, pad: f32) -> MultiPolygon<f32> {
    let tolerance = space.units_per_pixel * 2.0;
    let subject = match geometry {
        Geometry::Polygon(polygon) => MultiPolygon::new(vec![polygon.simplify(tolerance)]),
        Geometry::MultiPolygon(polygons) => MultiPolygon::new(
            polygons
                .0
                .iter()
                .map(|polygon| polygon.simplify(tolerance))
                .collect(),
        ),
        _ => return MultiPolygon::new(Vec::new()),
    };
    subject.intersection(&tile_clip_polygon(space.extent, pad))
}

/// Whether any part of `geometry` can lie inside the tile extent grown by
/// `pad`, judged by its precomputed extent-space bounding rect.
fn feature_in_bounds(bounds: Option<[f32; 4]>, extent: u32, pad: f32) -> bool {
    let Some([min_x, min_y, max_x, max_y]) = bounds else {
        return true;
    };
    let edge = gpu_scalar(extent) + pad;
    min_x <= edge && max_x >= -pad && min_y <= edge && max_y >= -pad
}

fn camera_render_bounds(camera: Camera) -> Rect {
    Rect::new(
        -f64::from(TILE_OVERSCAN_PIXELS),
        -f64::from(TILE_OVERSCAN_PIXELS),
        f64::from(camera.viewport.width) + f64::from(TILE_OVERSCAN_PIXELS),
        f64::from(camera.viewport.height) + f64::from(TILE_OVERSCAN_PIXELS),
    )
}

fn feature_visible(
    camera: Camera,
    tile: TileId,
    extent: u32,
    geometry: &Geometry<f32>,
    render_bounds: Rect,
) -> bool {
    let Some(bounds) = geometry.bounding_rect() else {
        return true;
    };
    let top_left = camera.tile_point(tile, extent, bounds.min().x, bounds.min().y);
    let bottom_right = camera.tile_point(tile, extent, bounds.max().x, bounds.max().y);
    let feature_bounds = Rect::new(
        top_left.0.min(bottom_right.0),
        top_left.1.min(bottom_right.1),
        top_left.0.max(bottom_right.0),
        top_left.1.max(bottom_right.1),
    );
    feature_bounds.overlaps(render_bounds)
}

fn add_polygon(path: &mut BezPath, polygon: &Polygon<f32>, scale: f64) {
    add_line(path, polygon.exterior(), scale, true);
    for interior in polygon.interiors() {
        add_line(path, interior, scale, true);
    }
}

fn add_polygon_outline(path: &mut BezPath, polygon: &Polygon<f32>, space: &TileSpace, pad: f32) {
    add_ring_outline(path, polygon.exterior(), space, pad);
    for interior in polygon.interiors() {
        add_ring_outline(path, interior, space, pad);
    }
}

fn add_ring_outline(path: &mut BezPath, ring: &LineString<f32>, space: &TileSpace, pad: f32) {
    let mut previous_end = None;
    for segment in ring.0.windows(2) {
        let [start, end] = [segment[0], segment[1]];
        if boundary_segment(start, end, space.extent, pad) {
            previous_end = None;
            continue;
        }
        if previous_end != Some(start) {
            path.move_to((
                f64::from(start.x) * space.to_path,
                f64::from(start.y) * space.to_path,
            ));
        }
        path.line_to((
            f64::from(end.x) * space.to_path,
            f64::from(end.y) * space.to_path,
        ));
        previous_end = Some(end);
    }
}

/// A segment lying on an artificial edge: the vector-tile encoder's clip
/// lines at `0`/`extent`, or this clip's at `-pad`/`extent+pad`.
fn boundary_segment(start: Coord<f32>, end: Coord<f32>, extent: u32, pad: f32) -> bool {
    let edge = gpu_scalar(extent);
    let on_seam = |a: f32, b: f32| {
        a.to_bits() == b.to_bits()
            && (a.to_bits() == 0.0_f32.to_bits()
                || a.to_bits() == edge.to_bits()
                || a.to_bits() == (-pad).to_bits()
                || a.to_bits() == (edge + pad).to_bits())
    };
    on_seam(start.x, end.x) || on_seam(start.y, end.y)
}

fn add_line(path: &mut BezPath, line: &LineString<f32>, scale: f64, close: bool) {
    let mut points = line.points();
    let Some(first) = points.next() else {
        return;
    };
    path.move_to((f64::from(first.x()) * scale, f64::from(first.y()) * scale));
    for point in points {
        path.line_to((f64::from(point.x()) * scale, f64::from(point.y()) * scale));
    }
    if close {
        path.close_path();
    }
}

/// The label anchor in the tile layer's extent units: the feature's point,
/// a line's midpoint (plus its angle for `symbol-placement: line`), or a
/// polygon's centroid. Camera-independent, so it caches with the shaped
/// label and projects once per frame via [`Camera::tile_point`].
fn feature_label_anchor(geometry: &Geometry<f32>, placement: &str) -> Option<(f32, f32, f64)> {
    let line_placement = match placement {
        "point" => false,
        "line" | "line-center" => true,
        other => panic!("unsupported MapLibre symbol-placement {other}"),
    };
    match geometry {
        Geometry::Point(point) => Some((point.x(), point.y(), 0.0)),
        Geometry::MultiPoint(points) => points.0.first().map(|point| (point.x(), point.y(), 0.0)),
        Geometry::LineString(line) => line_label_anchor(line, line_placement),
        Geometry::MultiLineString(lines) => {
            longest_line(&lines.0).and_then(|line| line_label_anchor(line, line_placement))
        }
        Geometry::Polygon(polygon) => polygon_anchor(polygon).map(|(x, y)| (x, y, 0.0)),
        Geometry::MultiPolygon(polygons) => largest_polygon(&polygons.0)
            .and_then(polygon_anchor)
            .map(|(x, y)| (x, y, 0.0)),
        _ => None,
    }
}

/// The midpoint of `line` in extent units, plus the segment's angle when
/// `rotate` asks for line-following text.
#[allow(
    clippy::cast_possible_truncation,
    reason = "the normalized segment fraction is bounded to zero through one before MVT f32 interpolation"
)]
fn line_label_anchor(line: &LineString<f32>, rotate: bool) -> Option<(f32, f32, f64)> {
    let points = &line.0;
    if points.len() < 2 {
        return points.first().map(|point| (point.x, point.y, 0.0));
    }
    let total = points
        .windows(2)
        .map(|pair| segment_length(pair[0], pair[1]))
        .sum::<f64>();
    let target = total * 0.5;
    let mut traversed = 0.0;
    for pair in points.windows(2) {
        let length = segment_length(pair[0], pair[1]);
        if traversed + length >= target {
            let t = ((target - traversed) / length.max(f64::EPSILON)) as f32;
            let anchor = (
                (pair[1].x - pair[0].x).mul_add(t, pair[0].x),
                (pair[1].y - pair[0].y).mul_add(t, pair[0].y),
            );
            // The angle survives extent space unchanged: the projection to
            // the screen is a uniform scale plus translation.
            let mut angle = if rotate {
                f64::from(pair[1].y - pair[0].y).atan2(f64::from(pair[1].x - pair[0].x))
            } else {
                0.0
            };
            if angle > std::f64::consts::FRAC_PI_2 {
                angle -= std::f64::consts::PI;
            } else if angle < -std::f64::consts::FRAC_PI_2 {
                angle += std::f64::consts::PI;
            }
            return Some((anchor.0, anchor.1, angle));
        }
        traversed += length;
    }
    None
}

/// The polygon's centroid in extent units.
#[allow(
    clippy::cast_possible_truncation,
    reason = "MVT polygon coordinates are f32 and the centroid average remains in the same bounded tile extent"
)]
fn polygon_anchor(polygon: &Polygon<f32>) -> Option<(f32, f32)> {
    let points = &polygon.exterior().0;
    if points.is_empty() {
        return None;
    }
    let (sum_x, sum_y) = points.iter().fold((0.0_f64, 0.0_f64), |(x, y), point| {
        (x + f64::from(point.x), y + f64::from(point.y))
    });
    let count = f64::from(
        u32::try_from(points.len()).expect("an MVT polygon point count must fit into u32"),
    );
    Some(((sum_x / count) as f32, (sum_y / count) as f32))
}

fn longest_line(lines: &[LineString<f32>]) -> Option<&LineString<f32>> {
    lines.iter().max_by(|left, right| {
        line_length(left)
            .partial_cmp(&line_length(right))
            .expect("finite vector-tile geometry length")
    })
}

fn largest_polygon(polygons: &[Polygon<f32>]) -> Option<&Polygon<f32>> {
    polygons
        .iter()
        .max_by_key(|polygon| polygon.exterior().0.len())
}

fn line_length(line: &LineString<f32>) -> f64 {
    line.0
        .windows(2)
        .map(|pair| segment_length(pair[0], pair[1]))
        .sum()
}

fn segment_length(left: Coord<f32>, right: Coord<f32>) -> f64 {
    f64::from((right.x - left.x).hypot(right.y - left.y))
}

#[cfg(test)]
mod chrome_tests {
    use super::*;

    fn camera_at(zoom_span: f64) -> Camera {
        Camera::new(
            Region::new(
                Coordinate::from_degrees(40.7580, -73.9855).expect("valid coordinate"),
                zoom_span,
                zoom_span,
            ),
            Viewport {
                width: 800,
                height: 600,
            },
            0,
            crate::projection::MAX_CAMERA_ZOOM,
        )
    }

    /// The bar must represent a round distance and stay inside its budget,
    /// otherwise it reads as a precise measurement it is not.
    #[test]
    fn the_scale_bar_picks_a_round_distance_that_fits() {
        for span in [0.001, 0.01, 0.1, 1.0, 10.0] {
            let camera = camera_at(span);
            let latitude = camera.region.center.latitude.get();
            let (meters, width) = scale_bar_span(camera, latitude)
                .expect("every reasonable zoom must yield a scale bar");

            assert!(
                SCALE_STEPS.contains(&meters),
                "scale bar must use a round distance, got {meters}"
            );
            assert!(
                width <= SCALE_MAX_WIDTH,
                "scale bar must fit its budget, got {width}"
            );
            let expected = camera.meters_to_pixels(latitude, meters);
            assert!(
                (width - expected).abs() < 1e-6,
                "bar width must match the distance it claims"
            );
        }
    }

    #[test]
    fn scale_distances_read_in_metres_or_kilometres() {
        assert_eq!(format_scale_distance(500.0), "500 m");
        assert_eq!(format_scale_distance(1_000.0), "1 km");
        assert_eq!(format_scale_distance(2_000.0), "2 km");
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use crate::test_map_config;
    use cherenkov::{FrameTime, Offscreen, OffscreenFormat, Surface};
    use cherenkov_cpu::{Raster, RasterConfig};
    use cherenkov_gpu::{Gpu, GpuConfig};
    use kurbo::{PathEl, Point};
    use num_traits::ToPrimitive as _;
    use waterui_graphics::{
        OffscreenImage, OffscreenSize,
        backend::GpuContentLeaf,
        gpu::{GpuContentRenderer, GpuRuntime, RedrawHandle},
    };
    use waterui_map::{Annotation, Map, MapStyle as WaterMapStyle};
    use waterui_url::Url;

    use super::*;

    fn manhattan_region(latitude_delta: f64, longitude_delta: f64) -> Region {
        Region::new(
            Coordinate::from_degrees(40.7580, -73.9855)
                .expect("Manhattan coordinate must be valid"),
            latitude_delta,
            longitude_delta,
        )
    }

    /// Tile pictures replay through `Camera::tile_transform`; it must land
    /// tile-local points exactly where `tile_point` puts them on screen, for
    /// the prepared camera and for a panned one alike.
    #[test]
    fn tile_transform_matches_tile_point_projection() {
        let viewport = Viewport {
            width: 1_200,
            height: 800,
        };
        let tile = TileId {
            z: 14,
            x: 4_824,
            y: 6_160,
        };
        for region in [
            manhattan_region(0.030, 0.050),
            Region::new(
                Coordinate::from_degrees(40.7680, -73.9655)
                    .expect("shifted Manhattan coordinate must be valid"),
                0.015,
                0.025,
            ),
        ] {
            let camera = Camera::new(region, viewport, 0, 22);
            let transform = camera.tile_transform(tile);
            for (x, y) in [(0.0_f64, 0.0_f64), (512.0, 384.5), (255.75, 511.9)] {
                let extent = 4_096;
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "tile-local test points are small exact fractions"
                )]
                let expected = camera.tile_point(
                    tile,
                    extent,
                    (x * f64::from(extent) / f64::from(TILE_SIZE)) as f32,
                    (y * f64::from(extent) / f64::from(TILE_SIZE)) as f32,
                );
                let transformed = transform * Point::new(x, y);

                assert!((transformed.x - expected.0).abs() < 1e-4);
                assert!((transformed.y - expected.1).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn camera_animation_interpolates_zoom_in_log_space() {
        let from = manhattan_region(0.040, 0.090);
        let to = Region::new(from.center, 0.010, 0.010);

        let halfway = interpolate_region(from, to, 0.5);

        assert!((halfway.latitude_delta - 0.020).abs() < 1e-12);
        assert!((halfway.longitude_delta - 0.030).abs() < 1e-12);
    }

    #[test]
    fn camera_animation_takes_the_short_path_across_the_antimeridian() {
        let from = Region::new(
            Coordinate::from_degrees(0.0, 179.0).expect("test coordinate must be valid"),
            1.0,
            1.0,
        );
        let to = Region::new(
            Coordinate::from_degrees(0.0, -179.0).expect("test coordinate must be valid"),
            1.0,
            1.0,
        );

        let halfway = interpolate_region(from, to, 0.5);

        assert!((halfway.center.longitude.get() + 180.0).abs() < 1e-12);
    }

    /// The outline must skip artificial edges: the vector-tile encoder's
    /// seams on `0`/`extent` and the clip rectangle's own at `±pad`.
    #[test]
    fn fill_outlines_omit_vector_tile_clip_edges() {
        let camera = Camera::new(
            manhattan_region(0.030, 0.050),
            Viewport {
                width: 1_200,
                height: 800,
            },
            0,
            22,
        );
        let tile = TileId {
            z: 14,
            x: 4_824,
            y: 6_160,
        };
        let space = TileSpace::new(camera, tile, 100);
        let pad = space.pad(1.5);
        let polygon = Polygon::new(
            LineString::from(vec![
                (0.0, 10.0),
                (40.0, 10.0),
                (40.0, 90.0),
                (0.0, 90.0),
                (0.0, 10.0),
            ]),
            Vec::new(),
        );
        let path = clipped_outline_path(&space, &Geometry::Polygon(polygon), pad)
            .expect("non-boundary polygon edges must produce an outline");

        assert_eq!(path.elements().len(), 4);
        assert!(matches!(path.elements()[0], PathEl::MoveTo(_)));
        assert!(
            path.elements()[1..]
                .iter()
                .all(|element| matches!(element, PathEl::LineTo(_)))
        );
    }

    #[test]
    fn surface_pan_updates_and_settles_the_camera_without_rebound() {
        let camera = binding(manhattan_region(0.030, 0.050));
        let controller = MapGestureController::new(&camera);
        let viewport = Viewport {
            width: 1_000,
            height: 500,
        };
        let mut surface_gesture = SurfaceCameraGesture::default();
        let moving = SurfaceGesture::pan(Point::new(100.0, 50.0), true);

        surface_gesture.apply(&controller, moving, viewport);
        let visible = controller.region.snapshot();
        assert!((visible.center.latitude.get() - 40.761).abs() < 1e-9);
        assert!((visible.center.longitude.get() + 73.9905).abs() < 1e-9);
        assert_eq!(camera.snapshot(), visible);
        assert_eq!(
            controller.settled_region.snapshot(),
            manhattan_region(0.030, 0.050)
        );

        surface_gesture.apply(
            &controller,
            SurfaceGesture::pan(Point::new(100.0, 50.0), false),
            viewport,
        );
        assert_eq!(controller.region.snapshot(), visible);
        assert_eq!(controller.settled_region.snapshot(), visible);
        assert_eq!(camera.snapshot(), visible);

        surface_gesture.apply(
            &controller,
            SurfaceGesture::pan(Point::ZERO, false),
            viewport,
        );
        assert_eq!(controller.region.snapshot(), visible);
        assert_eq!(controller.settled_region.snapshot(), visible);
    }

    #[test]
    fn surface_pinch_zooms_around_the_focal_point_and_settles() {
        let camera = binding(manhattan_region(0.030, 0.050));
        let controller = MapGestureController::new(&camera);
        let viewport = Viewport {
            width: 1_000,
            height: 500,
        };
        let mut surface_gesture = SurfaceCameraGesture::default();
        let pinching = SurfaceGesture {
            pinch_scale: 2.0,
            pinch_center: Some(Point::new(500.0, 250.0)),
            pan_offset: Point::ZERO,
            active: true,
        };

        surface_gesture.apply(&controller, pinching, viewport);
        let visible = controller.region.snapshot();
        assert!((visible.latitude_delta - 0.015).abs() < 1e-9);
        assert!((visible.longitude_delta - 0.025).abs() < 1e-9);
        // The pinch focus sits at the viewport center, so the center holds.
        let origin = manhattan_region(0.030, 0.050);
        assert!((visible.center.latitude.get() - origin.center.latitude.get()).abs() < 1e-9);
        assert!((visible.center.longitude.get() - origin.center.longitude.get()).abs() < 1e-9);

        surface_gesture.apply(
            &controller,
            SurfaceGesture {
                active: false,
                ..pinching
            },
            viewport,
        );
        assert_eq!(controller.settled_region.snapshot(), visible);
    }

    fn faceless_fonts() -> FontCollection {
        FontCollection::empty()
    }

    #[test]
    fn network_failure_keeps_map_alive_without_prepared_tiles() {
        let region = manhattan_region(0.030, 0.050);
        let viewport = Viewport {
            width: 1_200,
            height: 800,
        };
        let config = test_map_config(
            Map::new(&binding(region))
                .style(WaterMapStyle::Standard)
                .is_interactive(false)
                .shows_compass(false)
                .shows_scale(false),
        );
        let options = MapGpu::new(Url::new("https://tiles.openfreemap.org/styles/positron"));
        let mut map = MapScene::new(&config, options, faceless_fonts());
        {
            let mut state = map.state.borrow_mut();
            state.request = Some(RequestKey { region, viewport });
            state.last_error = Some(String::from("simulated connection timeout"));
        }

        let frame = map.resolve_frame(
            viewport
                .width
                .to_f32()
                .expect("test viewport width must fit into f32"),
            viewport
                .height
                .to_f32()
                .expect("test viewport height must fit into f32"),
        );

        assert_eq!(frame.viewport, viewport);
        assert!(frame.camera.is_none());
        assert!(map.state.borrow().prepared.is_none());
        assert_eq!(
            map.state.borrow().last_error.as_deref(),
            Some("simulated connection timeout")
        );
    }

    #[test]
    fn network_failure_preserves_the_last_prepared_camera() {
        let region = manhattan_region(0.030, 0.050);
        let viewport = Viewport {
            width: 1_200,
            height: 800,
        };
        let style = MapStyle {
            sources: BTreeMap::new(),
            layers: Vec::new(),
            fingerprint: 0,
        };
        let fonts = faceless_fonts();
        let prepared = PreparedMap {
            style: style.clone(),
            camera: Camera::new(region, viewport, 0, 22),
            tiles: SourceTiles::default(),
            painter: MapPainter::new(fonts.clone()),
            registrations: Registrations::default(),
            label_registrations: Registrations::default(),
            recorded: BTreeMap::new(),
            cache: Rc::new(RefCell::new(TileCache::new(1_000_000))),
        };
        let config = test_map_config(
            Map::new(&binding(region))
                .style(WaterMapStyle::Standard)
                .is_interactive(false)
                .shows_compass(false)
                .shows_scale(false),
        );
        let options = MapGpu::new(Url::new("https://tiles.openfreemap.org/styles/positron"));
        let mut map = MapScene::new(&config, options, fonts);
        {
            let mut state = map.state.borrow_mut();
            state.style = Some(style);
            state.prepared = Some(prepared);
            state.prepared_generation = Some(1);
            state.request = Some(RequestKey { region, viewport });
            state.last_error = Some(String::from("simulated connection timeout"));
        }

        let frame = map.resolve_frame(
            viewport
                .width
                .to_f32()
                .expect("test viewport width must fit into f32"),
            viewport
                .height
                .to_f32()
                .expect("test viewport height must fit into f32"),
        );

        assert!(frame.camera.is_some());
        assert_eq!(frame.prepared_generation, Some(1));
        assert!(map.state.borrow().prepared.is_some());
    }

    #[test]
    fn retry_state_uses_bounded_backoff_only_for_transient_errors() {
        let policy = crate::MapNetworkRetryPolicy::new(
            NonZeroU32::new(3).expect("test retry attempt count must be non-zero"),
            core::time::Duration::from_millis(10),
            core::time::Duration::from_millis(20),
        );
        let transient = MapLoadError::Request {
            url: String::from("https://tiles.openfreemap.org/styles/positron"),
            message: String::from("connection reset"),
        };
        let mut retry = NetworkRetryState::new(policy);

        assert_eq!(
            retry.retry_after(&transient),
            Some(core::time::Duration::from_millis(10))
        );
        assert_eq!(
            retry.retry_after(&transient),
            Some(core::time::Duration::from_millis(20))
        );
        assert_eq!(retry.retry_after(&transient), None);

        let permanent = MapLoadError::Http {
            url: String::from("https://tiles.openfreemap.org/styles/positron"),
            status: 404,
        };
        assert_eq!(NetworkRetryState::new(policy).retry_after(&permanent), None);

        for status in [408, 425, 429, 500, 503, 599] {
            let transient_http = MapLoadError::Http {
                url: String::from("https://tiles.openfreemap.org/styles/positron"),
                status,
            };
            assert_eq!(
                NetworkRetryState::new(policy).retry_after(&transient_http),
                Some(core::time::Duration::from_millis(10))
            );
        }
    }

    /// A fixture style exercising every layer kind the painter knows, in the
    /// mixed order a real style uses: global and per-tile layers interleaved.
    fn fixture_style() -> MapStyle {
        let mut sources = BTreeMap::new();
        sources.insert(
            String::from("basemap"),
            TileSource {
                kind: SourceKind::Vector,
                templates: vec![String::from("https://tiles.example/{z}/{x}/{y}")],
                min_zoom: 0,
                max_zoom: 14,
                tile_size: TILE_SIZE,
                encoding: crate::style::DemEncoding::Mapbox,
            },
        );
        let layer = |id: &str, kind: LayerKind, source_layer: &str| StyleLayer {
            id: String::from(id),
            kind,
            source: Some(String::from("basemap")),
            source_layer: Some(String::from(source_layer)),
            min_zoom: f64::NEG_INFINITY,
            max_zoom: f64::INFINITY,
            filter: None,
            properties: BTreeMap::new(),
            visible: true,
        };
        let mut names = layer("names", LayerKind::Symbol, "place");
        names.properties.insert(
            String::from("text-field"),
            maplibre_expr::Expr::Literal(maplibre_expr::Value::String(String::from("place"))),
        );
        MapStyle {
            sources,
            layers: vec![
                layer("land", LayerKind::Fill, "landcover"),
                layer("roads", LayerKind::Line, "transportation"),
                layer("dots", LayerKind::Circle, "poi"),
                names,
            ],
            fingerprint: 7,
        }
    }

    /// A vector tile whose three source layers each carry `count` features
    /// spread across its extent.
    #[expect(
        clippy::cast_precision_loss,
        clippy::suboptimal_flops,
        reason = "fixture coordinates stay small and exact; plain arithmetic reads better"
    )]
    fn fixture_tile(id: TileId, count: usize) -> Arc<VectorTile> {
        let features = |geometry: Geometry<f32>| {
            TileFeature::from_geometry(geometry, maplibre_expr::Feature::default())
        };
        let line = || {
            MultiLineString::new(
                (0..count)
                    .map(|index| {
                        let base = 100.0 + 300.0 * index as f32;
                        LineString::from(vec![
                            (base, 0.0),
                            (base + 1_000.0, 2_000.0),
                            (base + 2_000.0, 4_096.0),
                        ])
                    })
                    .collect::<Vec<_>>(),
            )
        };
        let polygon = Polygon::new(
            LineString::from(vec![
                (10.0, 10.0),
                (2_000.0, 10.0),
                (2_000.0, 2_000.0),
                (10.0, 2_000.0),
                (10.0, 10.0),
            ]),
            Vec::new(),
        );
        let mut layers = HashMap::new();
        layers.insert(
            String::from("landcover"),
            crate::tile::TileLayer {
                extent: 4_096,
                features: vec![features(Geometry::MultiPolygon(MultiPolygon::new(vec![
                    polygon,
                ])))],
            },
        );
        layers.insert(
            String::from("transportation"),
            crate::tile::TileLayer {
                extent: 4_096,
                features: vec![features(Geometry::MultiLineString(line()))],
            },
        );
        layers.insert(
            String::from("poi"),
            crate::tile::TileLayer {
                extent: 4_096,
                features: vec![features(Geometry::MultiPoint(geo_types::MultiPoint::new(
                    (0..count)
                        .map(|index| {
                            geo_types::Point::new(
                                500.0 + index as f32 * 100.0,
                                500.0 + index as f32 * 100.0,
                            )
                        })
                        .collect(),
                )))],
            },
        );
        // `place` spans the whole tile extent so its bounding box overlaps
        // whatever part of the tile is visible and each feature is shaped.
        layers.insert(
            String::from("place"),
            crate::tile::TileLayer {
                extent: 4_096,
                features: (0..count)
                    .map(|index| {
                        let offset = index as f32 * 200.0;
                        features(Geometry::LineString(LineString::from(vec![
                            (0.0, offset),
                            (4_096.0, offset + 4_096.0),
                        ])))
                    })
                    .collect(),
            },
        );
        Arc::new(VectorTile {
            id,
            layers,
            byte_len: 1_024,
        })
    }

    fn fixture_prepared(
        source: &str,
        region: Region,
        style: &MapStyle,
        tiles: Vec<Arc<VectorTile>>,
        cache: &Rc<RefCell<TileCache>>,
    ) -> PreparedMap {
        let viewport = Viewport {
            width: 800,
            height: 600,
        };
        PreparedMap {
            style: style.clone(),
            camera: Camera::new(region, viewport, 0, 22),
            tiles: SourceTiles {
                vector: BTreeMap::from([(String::from(source), tiles)]),
                raster: BTreeMap::new(),
                dem: BTreeMap::new(),
            },
            painter: MapPainter::new(FontCollection::system()),
            registrations: Registrations::default(),
            label_registrations: Registrations::default(),
            recorded: BTreeMap::new(),
            cache: Rc::clone(cache),
            #[cfg(target_arch = "wasm32")]
            prewarmed_symbols: BTreeMap::new(),
        }
    }

    /// A map scene showing `prepared`, whose camera `region` drives and whose
    /// loads never start: the prepared map is already in place.
    fn fixture_scene(
        region: &Binding<Region>,
        style: &MapStyle,
        prepared: PreparedMap,
        pixels: (u32, u32),
    ) -> MapScene {
        let config = test_map_config(
            Map::new(region)
                .style(WaterMapStyle::Standard)
                .is_interactive(false)
                .shows_compass(false)
                .shows_scale(false),
        );
        let options = MapGpu::new(Url::new("https://tiles.openfreemap.org/styles/positron"));
        let initial = region.snapshot();
        let fonts = prepared.painter.fonts.clone();
        let scene = MapScene::with_viewport_signal(
            &config,
            options,
            fonts,
            binding(None),
            config.camera().computed(),
            Computed::constant(initial),
            Computed::constant(false),
        );
        {
            let mut state = scene.state.borrow_mut();
            state.style = Some(style.clone());
            state.prepared = Some(prepared);
            state.prepared_generation = Some(1);
            state.request = Some(RequestKey {
                region: initial,
                viewport: Viewport {
                    width: pixels.0,
                    height: pixels.1,
                },
            });
        }
        scene
    }

    /// A map retained on an offscreen surface of `engine`.
    struct Harness<B: Backend + Uploads<Rgba8>> {
        engine: Engine<B>,
        retained: Retained<B>,
        scene: MapScene,
        region: Binding<Region>,
        cache: Rc<RefCell<TileCache>>,
        pixels: (u32, u32),
        /// The style source the tiles belong to.
        source: &'static str,
    }

    impl<B: Backend + Uploads<Rgba8>> Harness<B> {
        fn new(
            engine: Engine<B>,
            style: &MapStyle,
            source: &'static str,
            tiles: Vec<Arc<VectorTile>>,
            region: Region,
        ) -> Self {
            let pixels = (800, 600);
            let cache = Rc::new(RefCell::new(TileCache::new(64 * 1024 * 1024)));
            let live = binding(region);
            let prepared = fixture_prepared(source, region, style, tiles, &cache);
            let scene = fixture_scene(&live, style, prepared, pixels);
            let surface: Surface<B> = engine
                .surface(Offscreen::new(pixels, OffscreenFormat::LinearF16), || {})
                .expect("an offscreen surface must open");
            surface
                .display(cherenkov::Display {
                    scale: 1.0,
                    headroom: 1.0,
                })
                .expect("the surface must accept its display scale");
            Self {
                engine,
                retained: Retained::new(surface),
                scene,
                region: live,
                cache,
                pixels,
                source,
            }
        }

        /// One paced frame: brings the recording up to date for one frame budget
        /// and renders it, returning whether more progressive mounts remain.
        fn step_frame(&mut self) -> bool {
            let animating = self
                .retained
                .update(&self.engine, &mut self.scene, self.pixels, 1.0);
            self.engine
                .render(FrameTime::now())
                .expect("the frame must render");
            animating
        }

        /// Drives frames until all paced tile and symbol mounts finish.
        fn frame(&mut self) -> bool {
            for _ in 0..128 {
                if !self.step_frame() {
                    return false;
                }
            }
            true
        }

        /// The last rendered frame.
        fn image(&self) -> OffscreenImage {
            OffscreenImage::from_readback(
                &self
                    .retained
                    .surface()
                    .readback()
                    .expect("the surface must read back"),
            )
        }

        /// Replaces the prepared map, as a settled load does.
        fn prepare(&self, tiles: Vec<Arc<VectorTile>>, region: Region, generation: u64) {
            let style = self.scene.state.borrow().style.clone().expect("a style");
            let mut state = self.scene.state.borrow_mut();
            state.prepared = Some(fixture_prepared(
                self.source,
                region,
                &style,
                tiles,
                &self.cache,
            ));
            state.prepared_generation = Some(generation);
        }
    }

    fn cpu_harness(tiles: Vec<Arc<VectorTile>>, region: Region) -> Harness<Raster> {
        let engine = Engine::<Raster>::new(RasterConfig::default()).expect("a CPU engine");
        Harness::new(engine, &fixture_style(), "basemap", tiles, region)
    }

    /// The synthetic city of [`crate::visual_fixture`] around `region`, on the
    /// GPU backend.
    fn city_harness(region: Region) -> Harness<Gpu> {
        let engine = Engine::<Gpu>::new(GpuConfig::default()).expect("a GPU engine");
        let camera = Camera::new(
            region,
            Viewport {
                width: 800,
                height: 600,
            },
            0,
            22,
        );
        let tiles = camera
            .visible_tiles(f64::from(TILE_OVERSCAN_PIXELS), 0, 14, TILE_SIZE)
            .into_iter()
            .map(crate::visual_fixture::tile)
            .collect();
        Harness::new(
            engine,
            &crate::visual_fixture::style(),
            "city",
            tiles,
            region,
        )
    }

    /// Panning to a partly overlapping tile set must record only the tiles
    /// that were not already recorded — the whole point of per-tile
    /// pictures. Tile pictures live in the shared cache, so a second
    /// `PreparedMap` (what a settled pan produces) pays only for its new
    /// tiles.
    #[test]
    fn panning_records_only_newly_visible_tiles() {
        let tiles_a = vec![
            fixture_tile(
                TileId {
                    z: 14,
                    x: 100,
                    y: 100,
                },
                3,
            ),
            fixture_tile(
                TileId {
                    z: 14,
                    x: 101,
                    y: 100,
                },
                3,
            ),
        ];
        let mut harness = cpu_harness(tiles_a, manhattan_region(0.030, 0.050));
        harness.frame();
        // 2 tiles × 1 composite run of consecutive batched vector layers
        // (fill, line, circle); symbols shape into the label cache, never the
        // picture cache.
        assert_eq!(harness.cache.borrow().pictures.recordings, 2);
        let after_first = harness.cache.borrow().pictures.recordings;

        harness.frame();
        assert_eq!(
            harness.cache.borrow().pictures.recordings,
            after_first,
            "a repaint at the same camera records nothing"
        );

        // A pan that keeps tile z=14,x=101 visible and reveals z=14,x=102.
        let tiles_b = vec![
            fixture_tile(
                TileId {
                    z: 14,
                    x: 101,
                    y: 100,
                },
                3,
            ),
            fixture_tile(
                TileId {
                    z: 14,
                    x: 102,
                    y: 100,
                },
                3,
            ),
        ];
        harness.prepare(tiles_b, manhattan_region(0.040, 0.060), 2);
        harness.frame();
        assert_eq!(
            harness.cache.borrow().pictures.recordings - after_first,
            1,
            "only the new tile's composite picture may record"
        );
    }

    /// Reconciling a settled tile generation with the same style must keep the
    /// container layer tree (`installs == 1`) and preserve unchanged tile child
    /// layers in place so their Cherenkov picture domains survive pan-end.
    #[test]
    fn reconciling_a_new_generation_preserves_retained_tile_layers() {
        let kept = TileId {
            z: 14,
            x: 101,
            y: 100,
        };
        let dropped = TileId {
            z: 14,
            x: 100,
            y: 100,
        };
        let added = TileId {
            z: 14,
            x: 102,
            y: 100,
        };
        let mut style = fixture_style();
        style.layers[0].properties.insert(
            String::from("fill-color"),
            maplibre_expr::Expr::Literal(maplibre_expr::Value::Color(maplibre_expr::Color::new(
                0.13, 0.4, 0.67, 1.0,
            ))),
        );
        let engine = Engine::<Raster>::new(RasterConfig::default()).expect("a CPU engine");
        let mut harness = Harness::new(
            engine,
            &style,
            "basemap",
            vec![fixture_tile(dropped, 3), fixture_tile(kept, 3)],
            manhattan_region(0.030, 0.050),
        );
        harness.frame();
        assert_eq!(harness.retained.installs, 1);

        let initial_mounted_tiles = |retained: &Retained<Raster>| -> HashSet<TileId> {
            let (_, drawn) = retained.installed.as_ref().expect("installed");
            drawn
                .as_ref()
                .expect("drawn")
                .groups
                .iter()
                .find_map(|group| match group {
                    MountedGroup::VectorRun { mounted, .. } => {
                        Some(mounted.keys().map(|key| key.tile).collect())
                    }
                    _ => None,
                })
                .expect("fixture style has a VectorRun group")
        };
        assert_eq!(
            initial_mounted_tiles(&harness.retained),
            HashSet::from([dropped, kept])
        );

        let mounted_layer_id = |retained: &Retained<Raster>, tile: TileId| -> cherenkov::LayerId {
            let (_, drawn) = retained.installed.as_ref().expect("installed");
            drawn
                .as_ref()
                .expect("drawn")
                .groups
                .iter()
                .find_map(|group| match group {
                    MountedGroup::VectorRun { mounted, .. } => mounted
                        .iter()
                        .find(|(key, _)| key.tile == tile)
                        .map(|(_, mounted_tile)| mounted_tile.layer.id()),
                    _ => None,
                })
                .expect("tile must be mounted")
        };

        let kept_layer_before = mounted_layer_id(&harness.retained, kept);

        harness.prepare(
            vec![fixture_tile(kept, 3), fixture_tile(added, 3)],
            manhattan_region(0.030, 0.050),
            2,
        );
        harness.frame();

        assert_eq!(
            harness.retained.installs, 1,
            "new tile generation must reconcile in place without reinstalling root layers"
        );
        assert_eq!(
            initial_mounted_tiles(&harness.retained),
            HashSet::from([kept, added])
        );
        let kept_layer_after = mounted_layer_id(&harness.retained, kept);
        assert_eq!(
            kept_layer_before, kept_layer_after,
            "unchanged tile must keep its exact LayerId across generations"
        );
    }

    /// Symbol layers compile into spatial bucket pictures with padded viewport
    /// bounds so small pans translate existing bucket layers in place without
    /// rebuilding the surface or replacing the bucket layers.
    #[test]
    fn symbol_run_reuses_spatial_buckets_within_padded_bounds() {
        let region = manhattan_region(0.030, 0.050);
        let camera = Camera::new(
            region,
            Viewport {
                width: 800,
                height: 600,
            },
            0,
            22,
        );
        let tile_id = camera.visible_tiles(0.0, 0, 22, TILE_SIZE)[0];
        let mut harness = cpu_harness(vec![fixture_tile(tile_id, 3)], region);
        harness.frame();

        let bucket_ids = |retained: &Retained<Raster>| -> Vec<cherenkov::LayerId> {
            let (_, drawn) = retained.installed.as_ref().expect("installed");
            drawn
                .as_ref()
                .expect("drawn")
                .groups
                .iter()
                .find_map(|group| match group {
                    MountedGroup::SymbolRun(state) => {
                        Some(state.mounted.iter().map(Layer::id).collect())
                    }
                    _ => None,
                })
                .expect("fixture style has a SymbolRun group")
        };
        let before = bucket_ids(&harness.retained);
        assert!(
            !before.is_empty(),
            "visible symbol labels must mount into at least one spatial bucket layer"
        );

        // Pan slightly well inside the 0.5× viewport padded symbol bounds.
        let panned = Region::new(
            Coordinate::from_degrees(40.7590, -73.9840).expect("valid coordinate"),
            0.030,
            0.050,
        );
        harness.region.set(panned);
        harness.frame();

        assert_eq!(harness.retained.installs, 1);
        assert_eq!(
            bucket_ids(&harness.retained),
            before,
            "panning inside padded symbol bounds must reuse mounted bucket layers"
        );
    }

    #[test]
    fn composite_tile_pictures_split_runs_and_update_on_zoom_threshold() {
        let mut style = fixture_style();
        // Restrict `roads` (index 1) to zoom >= 14.0 while `land` (0) and
        // `dots` (2) stay active at all zooms.
        style.layers[1].min_zoom = 14.0;
        let groups = layer_groups(&style.layers);
        assert_eq!(
            groups.len(),
            2,
            "three consecutive batched vector layers on one source form one run before Symbol"
        );

        let region_z13 = manhattan_region(0.060, 0.100);
        let region_z14 = manhattan_region(0.015, 0.025);
        let tile = fixture_tile(
            TileId {
                z: 13,
                x: 2_412,
                y: 3_078,
            },
            3,
        );
        let engine = Engine::<Raster>::new(RasterConfig::default()).expect("a CPU engine");
        let mut harness = Harness::new(engine, &style, "basemap", vec![tile], region_z13);
        harness.frame();
        assert_eq!(
            harness.cache.borrow().pictures.recordings,
            1,
            "initial zoom records one composite tile picture for active layers"
        );

        // Zooming across the `roads` min_zoom threshold (13 -> 14) must
        // re-record the vector run with the updated active layer list.
        harness.region.set(region_z14);
        harness.frame();
        assert_eq!(
            harness.cache.borrow().pictures.recordings,
            2,
            "crossing a layer min_zoom inside a composite run records a new tile picture"
        );
    }

    /// A repaint under a camera moved within the same tiles must only
    /// project the cached anchors and re-run collision placement: no feature
    /// is evaluated or shaped twice.
    #[test]
    fn repainting_within_tiles_does_not_reshape_labels() {
        let region = manhattan_region(0.030, 0.050);
        let camera = Camera::new(
            region,
            Viewport {
                width: 800,
                height: 600,
            },
            0,
            22,
        );
        let tile_id = camera.visible_tiles(0.0, 0, 22, TILE_SIZE)[0];
        let tiles = vec![fixture_tile(tile_id, 3)];
        let mut harness = cpu_harness(tiles, region);
        harness.frame();
        let recordings = harness.cache.borrow().labels.recordings;
        assert!(
            recordings > 0,
            "the first frame shapes each visible symbol feature once"
        );

        harness.region.set(manhattan_region(0.031, 0.051));
        harness.frame();
        assert_eq!(
            harness.cache.borrow().labels.recordings,
            recordings,
            "a repaint within the same tiles projects cached labels and shapes nothing"
        );
    }

    /// A camera move is state of the retained recording: the tiles follow the
    /// camera signal in place, so the surface is neither recorded whole again
    /// nor does any tile picture record again.
    #[test]
    fn a_camera_move_follows_in_place() {
        let region = manhattan_region(0.030, 0.050);
        let camera = Camera::new(
            region,
            Viewport {
                width: 800,
                height: 600,
            },
            0,
            22,
        );
        let tile_id = camera.visible_tiles(0.0, 0, 22, TILE_SIZE)[0];
        let mut harness = cpu_harness(vec![fixture_tile(tile_id, 3)], region);
        harness.frame();
        assert_eq!(harness.retained.installs, 1);
        let pictures = harness.cache.borrow().pictures.recordings;

        let panned = Region::new(
            Coordinate::from_degrees(40.7620, -73.9800).expect("valid coordinate"),
            0.030,
            0.050,
        );
        harness.region.set(panned);
        harness.frame();

        assert_eq!(
            harness.retained.installs, 1,
            "a pan must not record the surface whole again"
        );
        assert_eq!(
            harness.cache.borrow().pictures.recordings,
            pictures,
            "a pan must not record a tile again"
        );
        let (_, drawn) = harness.retained.installed.as_ref().expect("installed");
        assert_eq!(
            drawn.as_ref().expect("drawn").camera.snapshot().region,
            panned,
            "the recording's camera is the live one"
        );
    }

    /// The map renders the synthetic city before and after a pan and a zoom,
    /// each a camera move on the one retained recording. The PNGs go to
    /// `<temp dir>/waterui_map_gpu/` for review.
    #[test]
    fn retained_map_exports_camera_moves() {
        let out = std::env::temp_dir().join("waterui_map_gpu");
        std::fs::create_dir_all(&out).expect("the output directory must be created");
        let region = manhattan_region(0.030, 0.050);
        let mut harness = city_harness(region);
        harness.frame();
        harness
            .image()
            .save_png(out.join("after_initial.png"))
            .expect("the initial frame must be saved");
        let panned = Region::new(
            Coordinate::from_degrees(40.7580 + 0.004, -73.9855 + 0.009).expect("valid"),
            0.030,
            0.050,
        );
        harness.region.set(panned);
        harness.frame();
        harness
            .image()
            .save_png(out.join("after_panned.png"))
            .expect("the panned frame must be saved");
        harness
            .region
            .set(Region::new(panned.center, 0.020, 0.0333));
        harness.frame();
        harness
            .image()
            .save_png(out.join("after_zoomed.png"))
            .expect("the zoomed frame must be saved");
        assert_eq!(
            harness.retained.installs, 1,
            "pan and zoom follow the camera without recording the surface again"
        );
    }

    /// The glue: a host frame runs the UI half, which renders the surface,
    /// and the content presents it into the host's texture.
    #[test]
    fn the_host_presents_the_retained_surface() {
        use waterui_graphics::gpu::wgpu;

        let runtime = pollster::block_on(GpuRuntime::new()).expect("a GPU runtime");
        let region = manhattan_region(0.030, 0.050);
        let tile_id = Camera::new(
            region,
            Viewport {
                width: 64,
                height: 64,
            },
            0,
            22,
        )
        .visible_tiles(0.0, 0, 22, TILE_SIZE)[0];
        let cache = Rc::new(RefCell::new(TileCache::new(64 * 1024 * 1024)));
        let style = fixture_style();
        let prepared = fixture_prepared(
            "basemap",
            region,
            &style,
            vec![fixture_tile(tile_id, 3)],
            &cache,
        );
        let scene = fixture_scene(&binding(region), &style, prepared, (64, 64));
        let shared = scene.shared();
        let mut leaf = GpuContentLeaf::from(host::view(scene));
        let size = OffscreenSize::try_from_pixels(64, 64).expect("non-zero size");
        let mut renderer = pollster::block_on(GpuContentRenderer::new(
            &runtime,
            runtime.context(),
            leaf.take_engine_content(),
            size,
            RedrawHandle::new(|| {}),
        ))
        .expect("the content renderer must open");
        let context = runtime.context();
        let target = context.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("host target"),
            size: wgpu::Extent3d {
                width: 64,
                height: 64,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let display = cherenkov::Display {
            scale: 1.0,
            headroom: 1.0,
        };
        // The first frame sets the content up and tells the UI half the
        // extent; the next ones render the surface it presents.
        for _ in 0..3 {
            leaf.frame();
            pollster::block_on(renderer.present(&target, display, FrameTime::now()))
                .expect("the host frame must present");
        }
        assert_eq!(shared.rendered_pixels(), Some((64, 64)));
    }

    /// No batched path may outgrow a single tile's content: batching stops
    /// at the tile boundary, so the largest path a frame produces is bounded
    /// by the densest tile, not by the viewport.
    #[test]
    fn the_largest_path_is_bounded_by_one_tile() {
        // Two tiles with deliberately different content sizes, so a merged
        // batch would be far larger than either tile's own.
        let tiles = vec![
            fixture_tile(
                TileId {
                    z: 14,
                    x: 100,
                    y: 100,
                },
                8,
            ),
            fixture_tile(
                TileId {
                    z: 14,
                    x: 101,
                    y: 100,
                },
                2,
            ),
        ];
        let mut harness = cpu_harness(tiles, manhattan_region(0.030, 0.050));
        harness.frame();

        let cache = harness.cache.borrow();
        let largest = cache
            .pictures
            .entries
            .iter()
            .map(|(_, entry)| entry.value.max_path_elements)
            .max()
            .expect("the fixture records batched layers");
        // One clipped triangle line string is move+2×line elements; the
        // densest tile holds eight of them plus the circle discs it batches
        // with, and no picture may merge across tiles.
        let one_tile_bound = 8 * 3;
        assert!(
            largest <= one_tile_bound,
            "largest path {largest} exceeds one tile's content {one_tile_bound}"
        );
    }

    /// `prepared` drawn once on `engine` at `pixels`.
    fn render_prepared<B: Backend + Uploads<Rgba8>>(
        engine: &Engine<B>,
        prepared: PreparedMap,
        region: Region,
        pixels: (u32, u32),
    ) -> OffscreenImage {
        let style = prepared.style.clone();
        let mut scene = fixture_scene(&binding(region), &style, prepared, pixels);
        let surface: Surface<B> = engine
            .surface(Offscreen::new(pixels, OffscreenFormat::LinearF16), || {})
            .expect("an offscreen surface must open");
        surface
            .display(cherenkov::Display {
                scale: 1.0,
                headroom: 1.0,
            })
            .expect("the surface must accept its display scale");
        let mut retained = Retained::new(surface);
        for _ in 0..128 {
            let more = retained.update(engine, &mut scene, pixels, 1.0);
            engine
                .render(FrameTime::now())
                .expect("the frame must render");
            if !more {
                break;
            }
        }
        OffscreenImage::from_readback(
            &retained
                .surface()
                .readback()
                .expect("the surface must read back"),
        )
    }

    /// The loaded Manhattan map renders on the CPU and the GPU backend from
    /// the same recording. The PNGs go to `/tmp/waterui_map_gpu/`.
    #[test]
    #[ignore = "requires network access and a real tile provider"]
    fn cached_camera_pipeline_exports_manhattan() {
        let _ = executor_core::try_init_global_executor(native_executor::NativeExecutor::new());
        let (width, height) = (1_600, 1_200);
        let region = manhattan_region(0.030, 0.050);
        let options = MapGpu::new(Url::new("https://tiles.openfreemap.org/styles/positron"));
        let output_dir = std::path::Path::new("/tmp/waterui_map_gpu");
        std::fs::create_dir_all(output_dir).expect("cached map output directory must be created");

        let fonts = FontCollection::system();
        let prepared = pollster::block_on(PreparedMap::load(
            &options,
            region,
            width,
            height,
            fonts.clone(),
        ))
        .expect("OpenFreeMap Manhattan scene must load");
        let cpu = Engine::<Raster>::new(RasterConfig::default()).expect("a CPU engine");
        render_prepared(&cpu, prepared, region, (width, height))
            .save_png(output_dir.join("cached_camera_cpu.png"))
            .expect("cached map CPU output must be saved");

        let prepared =
            pollster::block_on(PreparedMap::load(&options, region, width, height, fonts))
                .expect("OpenFreeMap Manhattan scene must load");
        let gpu = Engine::<Gpu>::new(GpuConfig::default()).expect("a GPU engine");
        render_prepared(&gpu, prepared, region, (width, height))
            .save_png(output_dir.join("cached_camera.png"))
            .expect("cached map GPU output must be saved");
    }

    /// Every map in an application shares the one [`FontCollection`] the host
    /// installed into the environment rather than enumerating system fonts per
    /// instance.
    #[test]
    fn two_maps_in_one_environment_share_one_font_collection() {
        let mut env = waterui_core::Environment::new();
        let installed = faceless_fonts();
        let identity = installed.identity();
        installed.install(&mut env);

        let region = manhattan_region(0.030, 0.050);
        let config = test_map_config(
            Map::new(&binding(region))
                .style(WaterMapStyle::Standard)
                .is_interactive(false),
        );
        let options = MapGpu::new(Url::new("https://tiles.openfreemap.org/styles/positron"));
        let first = MapScene::new(&config, options.clone(), FontCollection::from_env(&env));
        let second = MapScene::new(&config, options, FontCollection::from_env(&env));

        assert_eq!(first.painter.fonts.identity(), identity);
        assert_eq!(second.painter.fonts.identity(), identity);
    }

    /// Symbol label shaping consults the passed [`FontCollection`] rather than
    /// discovering system fonts behind its back: a faceless collection produces
    /// no glyph runs, whereas the system collection shapes the same label.
    #[test]
    fn the_installed_font_collection_shapes_map_labels() {
        let style = crate::visual_fixture::style();
        let symbol_layer = style
            .layers
            .iter()
            .find(|layer| layer.kind == LayerKind::Symbol)
            .expect("city fixture style includes a symbol layer");
        let camera = Camera::new(
            manhattan_region(0.030, 0.050),
            Viewport {
                width: 800,
                height: 600,
            },
            0,
            22,
        );
        let tile = crate::visual_fixture::tile(TileId { z: 12, x: 1, y: 1 });
        let feature = &tile.layers["place"].features[0];

        let empty_painter = MapPainter::new(faceless_fonts());
        assert!(
            empty_painter
                .shape_label(symbol_layer, camera, feature)
                .is_none(),
            "a faceless FontCollection must yield no glyph runs"
        );

        let system_painter = MapPainter::new(FontCollection::system());
        assert!(
            system_painter
                .shape_label(symbol_layer, camera, feature)
                .is_some(),
            "the system FontCollection must shape the symbol label"
        );
    }

    #[test]
    fn tapping_an_annotation_updates_and_clears_selection() {
        let region = manhattan_region(0.030, 0.050);
        let center = region.center;
        let offset = Coordinate::from_degrees(
            center.latitude.get() + 0.008,
            center.longitude.get() + 0.012,
        )
        .expect("valid offset coordinate");
        let annotations: Binding<Vec<Annotation<u64>>> = binding(vec![
            Annotation::new(1_u64, center, "Center"),
            Annotation::new(2_u64, offset, "Northeast"),
        ]);
        let selected: Binding<Option<u64>> = binding(None);
        let config = test_map_config(
            Map::new(&binding(region))
                .annotations(annotations)
                .selection(&selected),
        );
        let options = MapGpu::new(Url::new("https://tiles.openfreemap.org/styles/positron"));
        let mut scene = MapScene::new(&config, options, faceless_fonts());
        assert!(scene.wants_input_events());
        scene.viewport_size.set(Some((400.0, 400.0)));

        let (min_zoom, max_zoom) = MapStyle::camera_zoom_range();
        let camera = Camera::new(
            region,
            Viewport {
                width: 400,
                height: 400,
            },
            min_zoom,
            max_zoom,
        );
        let (cx, cy) = camera.coordinate_point(center);
        scene.input(&SurfaceInputEvent::PointerButton {
            pressed: true,
            button: SurfacePointerButton::Primary,
            position: Point::new(cx, cy),
            click_count: NonZeroU32::MIN,
        });
        assert_eq!(selected.snapshot(), Some(1));

        let (nx, ny) = camera.coordinate_point(offset);
        scene.input(&SurfaceInputEvent::PointerButton {
            pressed: true,
            button: SurfacePointerButton::Primary,
            position: Point::new(nx + 4.0, ny - 3.0),
            click_count: NonZeroU32::MIN,
        });
        assert_eq!(selected.snapshot(), Some(2));

        scene.input(&SurfaceInputEvent::PointerButton {
            pressed: true,
            button: SurfacePointerButton::Primary,
            position: Point::new(10.0, 10.0),
            click_count: NonZeroU32::MIN,
        });
        assert_eq!(selected.snapshot(), None);
    }

    /// Native `mount_pending` paces vector tiles (1 per frame) ahead of symbol
    /// buckets (up to 2 per frame) so multi-tile loads and pan-edge arrivals do
    /// not mount every tile in a single frame.
    #[test]
    fn native_mount_pending_paces_vector_tiles_and_symbol_buckets() {
        let region = manhattan_region(0.030, 0.050);
        let camera = Camera::new(
            region,
            Viewport {
                width: 800,
                height: 600,
            },
            0,
            22,
        );
        let tile_ids = camera.visible_tiles(f64::from(TILE_OVERSCAN_PIXELS), 0, 22, TILE_SIZE);
        assert!(
            tile_ids.len() >= 3,
            "viewport with overscan must include at least 3 visible tiles"
        );
        let tiles: Vec<_> = tile_ids
            .iter()
            .take(3)
            .map(|&id| fixture_tile(id, 3))
            .collect();
        let mut style = fixture_style();
        style.layers[0].properties.insert(
            String::from("fill-color"),
            maplibre_expr::Expr::Literal(maplibre_expr::Value::Color(maplibre_expr::Color::new(
                0.13, 0.4, 0.67, 1.0,
            ))),
        );
        let engine = Engine::<Raster>::new(RasterConfig::default()).expect("a CPU engine");
        let mut harness = Harness::new(engine, &style, "basemap", tiles, region);

        let mounted_vector_count = |retained: &Retained<Raster>| -> usize {
            let (_, drawn) = retained.installed.as_ref().expect("installed");
            drawn
                .as_ref()
                .expect("drawn")
                .groups
                .iter()
                .find_map(|group| match group {
                    MountedGroup::VectorRun { mounted, .. } => Some(mounted.len()),
                    _ => None,
                })
                .expect("fixture style has a VectorRun group")
        };

        assert!(
            harness.step_frame(),
            "first paced frame must report pending tiles remaining"
        );
        assert_eq!(
            mounted_vector_count(&harness.retained),
            NATIVE_MAX_VECTOR_TILES_PER_FRAME,
            "first frame must mount at most one vector tile"
        );
        assert!(
            harness.step_frame(),
            "second paced frame must still have remaining tiles/symbols"
        );
        assert_eq!(
            mounted_vector_count(&harness.retained),
            NATIVE_MAX_VECTOR_TILES_PER_FRAME * 2,
            "second frame must mount one additional vector tile"
        );
        assert!(!harness.frame(), "all remaining mounts must settle cleanly");
        assert_eq!(mounted_vector_count(&harness.retained), 3);
    }

    /// Pan-edge symbol refreshes must keep existing `FontId` registrations alive
    /// in `SymbolRunState::registrations` instead of dropping and re-registering
    /// font handles (which would wipe Cherenkov's glyph cache).
    #[test]
    fn symbol_run_refresh_preserves_font_registrations() {
        let region = manhattan_region(0.030, 0.050);
        let camera = Camera::new(
            region,
            Viewport {
                width: 800,
                height: 600,
            },
            0,
            22,
        );
        let visible = camera.visible_tiles(f64::from(TILE_OVERSCAN_PIXELS), 0, 22, TILE_SIZE);
        let first_tile = visible[0];
        let second_tile = visible[1];
        let mut harness = cpu_harness(vec![fixture_tile(first_tile, 3)], region);
        harness.frame();

        let registered_font_ids = |retained: &Retained<Raster>| -> BTreeMap<FontKey, FontId> {
            let (_, drawn) = retained.installed.as_ref().expect("installed");
            drawn
                .as_ref()
                .expect("drawn")
                .groups
                .iter()
                .find_map(|group| match group {
                    MountedGroup::SymbolRun(state) => Some(
                        state
                            .registrations
                            .fonts
                            .iter()
                            .map(|(&key, font)| (key, font.id()))
                            .collect(),
                    ),
                    _ => None,
                })
                .expect("fixture style has a SymbolRun group")
        };

        let fonts_before = registered_font_ids(&harness.retained);
        assert!(
            !fonts_before.is_empty(),
            "initial symbol render must register at least one font"
        );

        // Deliver a new prepared generation with an additional pan-edge tile so
        // `SymbolRunState::stage_refresh` runs and mounts fresh symbol buckets.
        harness.prepare(
            vec![fixture_tile(first_tile, 3), fixture_tile(second_tile, 3)],
            region,
            2,
        );
        harness.frame();

        let fonts_after = registered_font_ids(&harness.retained);
        for (key, id_before) in &fonts_before {
            assert_eq!(
                fonts_after.get(key),
                Some(id_before),
                "symbol refresh must keep the exact FontId for font key {key:?}"
            );
        }
    }

    /// Oversized opaque stroke batches split along `MoveTo` boundaries into
    /// balanced chunks that each stay inside Cherenkov's GPU coverage window,
    /// while translucent batches stay unsplit to preserve single-pass alpha.
    #[test]
    fn opaque_stroke_batches_balance_above_gpu_threshold() {
        let mut path = BezPath::new();
        for i in 0..7_000 {
            let x = f64::from(i % 100) * 4.0;
            let y = f64::from(i / 100) * 4.0;
            path.move_to((x, y));
            path.line_to((x + 2.0, y));
            path.line_to((x + 2.0, y + 2.0));
            path.line_to((x, y + 2.0));
            path.line_to((x, y));
        }
        assert_eq!(path.elements().len(), 35_000);

        let chunks = split_opaque_stroke_path(&path, MAX_OPAQUE_STROKE_BATCH_ELEMENTS);
        assert_eq!(chunks.len(), 5);
        assert_eq!(
            chunks.iter().map(|c| c.elements().len()).sum::<usize>(),
            35_000
        );
        for chunk in &chunks {
            let len = chunk.elements().len();
            assert!(
                len >= MIN_OPAQUE_STROKE_CHUNK_ELEMENTS,
                "chunk fell below GPU coverage floor: {len}"
            );
            assert!(
                len <= MAX_OPAQUE_STROKE_BATCH_ELEMENTS + 16,
                "chunk exceeded balanced ceiling: {len}"
            );
            assert!(
                matches!(chunk.elements().first(), Some(PathEl::MoveTo(_))),
                "every chunk must begin on a MoveTo subpath boundary"
            );
        }

        let outline_chunks = split_opaque_stroke_path(&path, MAX_OPAQUE_OUTLINE_BATCH_ELEMENTS);
        assert_eq!(outline_chunks.len(), 3);
        assert_eq!(
            outline_chunks
                .iter()
                .map(|c| c.elements().len())
                .sum::<usize>(),
            35_000
        );
    }

    /// Panning across latitudes drifts Web Mercator zoom slightly; symbol
    /// buckets must hold exact unit scale within `SYMBOL_ZOOM_TOLERANCE` so
    /// Cherenkov never flips every retained label bucket across a half-octave
    /// density boundary on a pan frame.
    #[test]
    fn symbol_camera_transform_holds_unit_scale_during_latitude_pan() {
        let viewport = Viewport {
            width: 1280,
            height: 800,
        };
        let recorded = Camera::new(
            Region::new(
                Coordinate::from_degrees(40.7580, -73.9855).unwrap(),
                0.030,
                0.050,
            ),
            viewport,
            0,
            22,
        );
        // Move north by 0.01 degrees (slight positive Web Mercator zoom drift).
        let panned = Camera::new(
            Region::new(
                Coordinate::from_degrees(40.7680, -73.9855).unwrap(),
                0.030,
                0.050,
            ),
            viewport,
            0,
            22,
        );
        assert!(
            (panned.zoom - recorded.zoom).abs() <= SYMBOL_ZOOM_TOLERANCE,
            "latitude pan stays inside symbol zoom tolerance"
        );
        let [a, b, c, d, _, dy] = symbol_camera_transform(recorded, panned).as_coeffs();
        assert_eq!([a, b, c, d], [1.0, 0.0, 0.0, 1.0]);
        assert!(dy.abs() > 1.0, "pan must still translate the label layer");
    }
}
