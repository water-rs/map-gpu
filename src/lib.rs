//! GPU-drawn vector map realization for platforms without a native map primitive.
//!
//! The semantic [`waterui_map::Map`] API stays platform-neutral. A self-drawn
//! backend that bridges no platform map draws `Map` with [`map`] when the
//! application links this crate, and the application installs the [`MapGpu`]
//! plugin (for example via `env.install(MapGpu::new(...))` or `.install(MapGpu::new(...))`).
//!
//! This realization fetches its style and vector tiles over the network, so an
//! application using it must declare network access. On Android in particular,
//! an app without `android.permission.INTERNET` is refused DNS resolution
//! outright, and every tile request fails with `EAI_NODATA` after exhausting
//! the retry policy — the map draws its background and nothing else.

mod host;
pub(crate) mod network;
pub(crate) mod projection;
mod render;
pub(crate) mod style;
pub(crate) mod tile;
#[cfg(test)]
mod visual_fixture;

use std::{
    cell::Cell,
    num::{NonZeroU32, NonZeroU64, NonZeroUsize},
    rc::Rc,
    time::Duration,
};

use nami::{Binding, Computed, Signal as _, SignalExt as _, binding, watcher::BoxWatcherGuard};
use waterui_accessibility::{AccessibilityLabel, AccessibilityRole};
use waterui_animation::animation::Animation;
use waterui_core::{AnyView, Environment, Metadata, Str, contract_violation, plugin::Plugin};
use waterui_interaction::gesture::{
    DragEvent, DragGesture, GestureObserver, GesturePhase, MagnificationEvent, MagnificationGesture,
};
use waterui_map::{Coordinate, MapConfig, MapStyle, Region, ResolvedAnnotation};
use waterui_text::FontCollection;
use waterui_url::Url;

pub use render::{MapScene, map_surface};

/// Runs `f` off the async executor on native targets via `blocking::unblock`.
/// `blocking` cannot spawn on wasm32 — there is no thread to offload to — so
/// the work runs inline on the current task instead.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn unblock<T, F>(f: F) -> blocking::Task<T>
where
    T: Send + 'static,
    F: FnOnce() -> T + Send + 'static,
{
    blocking::unblock(f)
}

/// Runs `f` off the async executor on native targets via `blocking::unblock`.
/// `blocking` cannot spawn on wasm32 — there is no thread to offload to — so
/// the work runs inline on the current task instead.
#[cfg(target_arch = "wasm32")]
pub(crate) fn unblock<T, F>(f: F) -> impl core::future::Future<Output = T>
where
    F: FnOnce() -> T,
{
    core::future::ready(f())
}

/// Target cooperative main-thread time slice on `wasm32`, keeping every
/// background macrotask well below Chrome's 50 ms long-task threshold.
#[cfg(target_arch = "wasm32")]
pub(crate) const WASM_SLICE_BUDGET: Duration = Duration::from_millis(4);

/// Yields to the browser macrotask queue (`setTimeout(0)`) so single-threaded
/// wasm32 style compilation, MVT decoding, sub-tile recording, and symbol
/// placement run in bounded macrotasks separate from `requestAnimationFrame`.
#[cfg(target_arch = "wasm32")]
pub(crate) async fn wasm_yield_macrotask() {
    native_executor::sleep(Duration::ZERO).await;
}

/// Spawns a cooperative background future on `wasm32` starting in its own
/// `setTimeout(0)` macrotask so it never stacks onto the calling
/// `requestAnimationFrame` callback or Hydrolysis's frame executor drain.
#[cfg(target_arch = "wasm32")]
pub(crate) fn spawn_wasm_background<F>(fut: F)
where
    F: core::future::Future<Output = ()> + 'static,
{
    wasm_bindgen_futures::spawn_local(async move {
        wasm_yield_macrotask().await;
        fut.await;
    });
}

/// Retry policy for transient style, source, and vector-tile request failures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MapNetworkRetryPolicy {
    maximum_attempts: NonZeroU32,
    initial_delay: Duration,
    maximum_delay: Duration,
}

impl MapNetworkRetryPolicy {
    const DEFAULT: Self = Self {
        maximum_attempts: NonZeroU32::new(4)
            .expect("static map retry attempt count must be non-zero"),
        initial_delay: Duration::from_millis(250),
        maximum_delay: Duration::from_secs(4),
    };

    /// Creates a bounded exponential-backoff retry policy.
    ///
    /// `maximum_attempts` includes the initial request.
    ///
    /// # Panics
    ///
    /// Panics if either delay is zero or `maximum_delay` is shorter than
    /// `initial_delay`.
    #[must_use]
    pub const fn new(
        maximum_attempts: NonZeroU32,
        initial_delay: Duration,
        maximum_delay: Duration,
    ) -> Self {
        assert!(
            !initial_delay.is_zero(),
            "GPU Map retry initial delay must be non-zero"
        );
        assert!(
            !maximum_delay.is_zero(),
            "GPU Map retry maximum delay must be non-zero"
        );
        assert!(
            maximum_delay.as_nanos() >= initial_delay.as_nanos(),
            "GPU Map retry maximum delay must not be shorter than the initial delay"
        );
        Self {
            maximum_attempts,
            initial_delay,
            maximum_delay,
        }
    }

    /// Returns the maximum number of request attempts, including the first.
    #[must_use]
    pub const fn maximum_attempts(self) -> NonZeroU32 {
        self.maximum_attempts
    }

    fn delay_after_failure(self, failed_attempt: u32) -> Duration {
        let exponent = failed_attempt.saturating_sub(1).min(31);
        self.initial_delay
            .saturating_mul(1_u32 << exponent)
            .min(self.maximum_delay)
    }
}

impl Default for MapNetworkRetryPolicy {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Plugin and provider configuration for the GPU map realization.
#[derive(Debug, Clone)]
pub struct MapGpu {
    style_url: Url,
    satellite_style_url: Option<Url>,
    hybrid_style_url: Option<Url>,
    maximum_style_bytes: NonZeroUsize,
    maximum_tilejson_bytes: NonZeroUsize,
    maximum_tile_bytes: NonZeroUsize,
    tile_cache_bytes: NonZeroU64,
    maximum_in_flight_tile_requests: NonZeroUsize,
    request_timeout: Duration,
    network_retry_policy: MapNetworkRetryPolicy,
    camera_animation: Animation,
}

impl Plugin for MapGpu {}

impl MapGpu {
    /// Creates options for the `MapLibre` style used by [`MapStyle::Standard`].
    ///
    /// Supply [`Self::satellite_style_url`] and [`Self::hybrid_style_url`] as
    /// well if the application uses those semantic styles.
    ///
    /// # Panics
    ///
    /// Panics if a compile-time response-size or cache-size constant is zero.
    #[must_use]
    pub const fn new(style_url: Url) -> Self {
        Self {
            style_url,
            satellite_style_url: None,
            hybrid_style_url: None,
            maximum_style_bytes: NonZeroUsize::new(8 * 1024 * 1024)
                .expect("static style limit must be non-zero"),
            maximum_tilejson_bytes: NonZeroUsize::new(2 * 1024 * 1024)
                .expect("static TileJSON limit must be non-zero"),
            maximum_tile_bytes: NonZeroUsize::new(16 * 1024 * 1024)
                .expect("static vector tile limit must be non-zero"),
            tile_cache_bytes: NonZeroU64::new(128 * 1024 * 1024)
                .expect("static tile cache budget must be non-zero"),
            maximum_in_flight_tile_requests: NonZeroUsize::new(6)
                .expect("static tile request concurrency must be non-zero"),
            request_timeout: Duration::from_secs(20),
            network_retry_policy: MapNetworkRetryPolicy::DEFAULT,
            camera_animation: Animation::ease_in_out(core::time::Duration::from_millis(240)),
        }
    }

    /// Sets the style served for [`MapStyle::Satellite`].
    #[must_use]
    pub fn satellite_style_url(mut self, value: Url) -> Self {
        self.satellite_style_url = Some(value);
        self
    }

    /// Sets the style served for [`MapStyle::Hybrid`].
    #[must_use]
    pub fn hybrid_style_url(mut self, value: Url) -> Self {
        self.hybrid_style_url = Some(value);
        self
    }

    /// Sets the maximum accepted `MapLibre` style response size.
    #[must_use]
    pub const fn maximum_style_bytes(mut self, value: NonZeroUsize) -> Self {
        self.maximum_style_bytes = value;
        self
    }

    /// Sets the maximum accepted `TileJSON` response size.
    #[must_use]
    pub const fn maximum_tilejson_bytes(mut self, value: NonZeroUsize) -> Self {
        self.maximum_tilejson_bytes = value;
        self
    }

    /// Sets the maximum accepted vector-tile response size.
    #[must_use]
    pub const fn maximum_tile_bytes(mut self, value: NonZeroUsize) -> Self {
        self.maximum_tile_bytes = value;
        self
    }

    /// Sets the in-memory decoded-tile cache budget.
    #[must_use]
    pub const fn tile_cache_bytes(mut self, value: NonZeroU64) -> Self {
        self.tile_cache_bytes = value;
        self
    }

    /// Sets the maximum number of vector-tile requests allowed in flight.
    #[must_use]
    pub const fn maximum_in_flight_tile_requests(mut self, value: NonZeroUsize) -> Self {
        self.maximum_in_flight_tile_requests = value;
        self
    }

    /// Sets the timeout applied to each style, `TileJSON`, and tile request.
    ///
    /// # Panics
    ///
    /// Panics if `value` is zero.
    #[must_use]
    pub const fn request_timeout(mut self, value: Duration) -> Self {
        assert!(!value.is_zero(), "GPU Map request timeout must be non-zero");
        self.request_timeout = value;
        self
    }

    /// Sets the bounded retry policy for transient network failures.
    #[must_use]
    pub const fn network_retry_policy(mut self, value: MapNetworkRetryPolicy) -> Self {
        self.network_retry_policy = value;
        self
    }

    /// Sets the transition used for programmatic camera changes.
    #[must_use]
    pub const fn camera_animation(mut self, value: Animation) -> Self {
        self.camera_animation = value;
        self
    }

    /// Returns the style URL configured for one semantic map style.
    ///
    /// # Errors
    ///
    /// Returns [`MapLoadError::Unsupported`] when the application asked for a
    /// style it never supplied a provider URL for.
    pub(crate) fn style_url(&self, style: MapStyle) -> Result<&Url, MapLoadError> {
        match style {
            MapStyle::Standard => Ok(&self.style_url),
            MapStyle::Satellite => self.satellite_style_url.as_ref().ok_or_else(|| {
                MapLoadError::Unsupported(String::from(
                    "MapStyle::Satellite needs MapGpu::satellite_style_url",
                ))
            }),
            MapStyle::Hybrid => self.hybrid_style_url.as_ref().ok_or_else(|| {
                MapLoadError::Unsupported(String::from(
                    "MapStyle::Hybrid needs MapGpu::hybrid_style_url",
                ))
            }),
        }
    }

    pub(crate) const fn in_flight_tile_request_limit(&self) -> NonZeroUsize {
        self.maximum_in_flight_tile_requests
    }

    pub(crate) const fn network_request_timeout(&self) -> Duration {
        self.request_timeout
    }

    pub(crate) const fn retry_policy(&self) -> MapNetworkRetryPolicy {
        self.network_retry_policy
    }
}

/// The GPU map drawing `config`: how a backend with no platform map to
/// bridge realizes a `Map`.
///
/// The environment must contain the [`MapGpu`] plugin and the host's
/// [`FontCollection`]. Keeping provider configuration in the application
/// prevents `WaterUI` from hard-coding a tile service, and sharing the host's
/// font collection avoids enumerating fonts per map instance.
#[expect(
    clippy::needless_pass_by_value,
    reason = "public entrypoint signature consumed by Hydrolysis's map renderer"
)]
pub fn map(env: &Environment, config: MapConfig) -> AnyView {
    let Some(options) = env.get::<MapGpu>().cloned() else {
        contract_violation!(
            "GPU Map requires the `MapGpu` plugin (`env.install(MapGpu::new(...))` or `.install(MapGpu::new(...))`)"
        );
        return AnyView::new(());
    };
    let fonts = FontCollection::from_env(env);
    let semantics = map_semantics(env, &config);
    if !config.interactivity().is_interactive() {
        return semantics.apply(AnyView::new(render::map_surface(MapScene::new(
            &config, options, fonts,
        ))));
    }

    let controller = Rc::new(MapGestureController::new(config.camera()));
    let scene = render::map_surface_with_interaction(
        MapScene::with_viewport_signal(
            &config,
            options,
            fonts,
            controller.viewport.clone(),
            Computed::new(controller.region.clone()),
            Computed::new(controller.settled_region.clone()),
            Computed::new(controller.animate_camera_changes.clone()),
        ),
        Some(Rc::clone(&controller)),
    );
    let drag_controller = Rc::clone(&controller);
    let magnification_controller = controller;
    let scene = Metadata::new(
        scene,
        GestureObserver::new(
            DragGesture::new(MAP_DRAG_MINIMUM_DISTANCE),
            move |drag: DragEvent| {
                drag_controller.handle_drag(&drag);
            },
        ),
    );
    semantics.apply(AnyView::new(Metadata::new(
        scene,
        GestureObserver::new(
            MagnificationGesture::new(1.0),
            move |magnification: MagnificationEvent| {
                magnification_controller.handle_magnification(&magnification);
            },
        ),
    )))
}

/// The accessibility identity the GPU map surface publishes.
///
/// The surface draws its whole world into one GPU texture, so assistive
/// technology sees nothing unless the view itself carries semantics. The label
/// is reactive, so panning and adding pins update the announcement without
/// rebuilding the map.
struct MapSemantics {
    label: Option<AccessibilityLabel>,
    role: Option<AccessibilityRole>,
}

impl MapSemantics {
    /// Attaches the semantics as accessibility metadata, which every
    /// backend realizes.
    fn apply(self, view: AnyView) -> AnyView {
        let view = match self.role {
            Some(role) => AnyView::new(Metadata::new(view, role)),
            None => view,
        };
        match self.label {
            Some(label) => AnyView::new(Metadata::new(view, label)),
            None => view,
        }
    }
}

/// Builds the map's semantics, deferring to anything the application already
/// set with `.a11y_label(...)` / `.a11y_role(...)` rather than overriding it.
fn map_semantics(env: &Environment, config: &MapConfig) -> MapSemantics {
    let role = env
        .get::<AccessibilityRole>()
        .is_none()
        .then_some(AccessibilityRole::Image);
    let label = env.get::<AccessibilityLabel>().is_none().then(|| {
        AccessibilityLabel::new(
            config
                .camera()
                .computed()
                .zip(config.resolved_annotations())
                .map(|(region, annotations)| describe_map(region, &annotations))
                .computed(),
        )
    });
    MapSemantics { label, role }
}

/// Describes what the map currently shows, for assistive technology.
fn describe_map(region: Region, annotations: &[ResolvedAnnotation]) -> Str {
    let center = format!(
        "Map centered at {:.4}, {:.4}",
        region.center.latitude.get(),
        region.center.longitude.get()
    );
    if annotations.is_empty() {
        return Str::from(center);
    }
    let titles = annotations
        .iter()
        .map(|annotation| annotation.title().as_str())
        .collect::<Vec<_>>()
        .join(", ");
    Str::from(format!(
        "{center}, {} {}: {titles}",
        annotations.len(),
        if annotations.len() == 1 {
            "pin"
        } else {
            "pins"
        }
    ))
}

const MAX_MERCATOR_LATITUDE: f64 = 85.051_128_779_806_6;
const MAX_LATITUDE_DELTA: f64 = MAX_MERCATOR_LATITUDE * 2.0;
const MAX_LONGITUDE_DELTA: f64 = 360.0;
const MAP_ZOOM_LEVELS: u32 = 22;
const MAP_ZOOM_SCALE: f64 = (1_u32 << MAP_ZOOM_LEVELS) as f64;
const MIN_LATITUDE_DELTA: f64 = MAX_LATITUDE_DELTA / MAP_ZOOM_SCALE;
const MIN_LONGITUDE_DELTA: f64 = MAX_LONGITUDE_DELTA / MAP_ZOOM_SCALE;
const MAP_DRAG_MINIMUM_DISTANCE: f32 = 4.0;

pub(crate) struct MapGestureController {
    camera: Binding<Region>,
    region: Binding<Region>,
    viewport: Binding<Option<(f32, f32)>>,
    gesture_origin: Binding<Region>,
    settled_region: Binding<Region>,
    animate_camera_changes: Binding<bool>,
    suppress_camera_echo: Rc<Cell<bool>>,
    _source_guard: BoxWatcherGuard,
}

impl MapGestureController {
    fn new(source: &Binding<Region>) -> Self {
        let initial = source.snapshot();
        let region = binding(initial);
        let settled_region = binding(initial);
        let animate_camera_changes = binding(false);
        let suppress_camera_echo = Rc::new(Cell::new(false));
        let source_guard = source.watch({
            let region = region.clone();
            let settled_region = settled_region.clone();
            let animate_camera_changes = animate_camera_changes.clone();
            let suppress_camera_echo = Rc::clone(&suppress_camera_echo);
            move |context| {
                if suppress_camera_echo.get() {
                    return;
                }
                let value = context.into_value();
                tracing::debug!(
                    latitude = value.center.latitude.get(),
                    longitude = value.center.longitude.get(),
                    latitude_delta = value.latitude_delta,
                    longitude_delta = value.longitude_delta,
                    "GPU Map received a programmatic camera update"
                );
                animate_camera_changes.set(true);
                region.set(value);
                settled_region.set(value);
            }
        });
        Self {
            camera: source.clone(),
            region,
            viewport: binding(None),
            gesture_origin: binding(initial),
            settled_region,
            animate_camera_changes,
            suppress_camera_echo,
            _source_guard: source_guard,
        }
    }

    fn set_live_region(&self, region: Region) {
        self.animate_camera_changes.set(false);
        self.region.set(region);
        self.suppress_camera_echo.set(true);
        self.camera.set(region);
        self.suppress_camera_echo.set(false);
    }

    fn settle_region(&self, region: Region) {
        self.set_live_region(region);
        self.settled_region.set(region);
    }

    fn handle_drag(&self, event: &DragEvent) {
        match event.phase() {
            GesturePhase::Started => {
                self.animate_camera_changes.set(false);
                self.gesture_origin.set(self.region.snapshot());
            }
            GesturePhase::Updated | GesturePhase::Ended => {
                let Some((width, height)) = self.viewport.snapshot() else {
                    return;
                };
                let origin = self.gesture_origin.snapshot();
                let region = translated_region(
                    origin,
                    event.translation().x,
                    event.translation().y,
                    f64::from(width),
                    f64::from(height),
                );
                match event.phase() {
                    GesturePhase::Updated => self.set_live_region(region),
                    GesturePhase::Ended => self.settle_region(region),
                    _ => unreachable!("drag region is produced only while updating or ending"),
                }
            }
            GesturePhase::Cancelled => self.settle_region(self.region.snapshot()),
        }
    }

    fn handle_magnification(&self, event: &MagnificationEvent) {
        match event.phase() {
            GesturePhase::Started => {
                self.animate_camera_changes.set(false);
                self.gesture_origin.set(self.region.snapshot());
            }
            GesturePhase::Updated | GesturePhase::Ended => {
                let Some((width, height)) = self.viewport.snapshot() else {
                    return;
                };
                let origin = self.gesture_origin.snapshot();
                let region = magnified_region(
                    origin,
                    f64::from(event.scale()),
                    event.center().x,
                    event.center().y,
                    width,
                    height,
                );
                match event.phase() {
                    GesturePhase::Updated => self.set_live_region(region),
                    GesturePhase::Ended => self.settle_region(region),
                    _ => {
                        unreachable!(
                            "magnification region is produced only while updating or ending"
                        )
                    }
                }
            }
            GesturePhase::Cancelled => self.settle_region(self.region.snapshot()),
        }
    }
}

/// Zooms `origin` by `scale` while keeping the geographic point under the
/// focal position (surface-local pixels) fixed on screen.
pub(crate) fn magnified_region(
    origin: Region,
    scale: f64,
    center_x: f32,
    center_y: f32,
    width: f32,
    height: f32,
) -> Region {
    let scale = scale.max(f64::EPSILON);
    let latitude_delta =
        (origin.latitude_delta / scale).clamp(MIN_LATITUDE_DELTA, MAX_LATITUDE_DELTA);
    let longitude_delta =
        (origin.longitude_delta / scale).clamp(MIN_LONGITUDE_DELTA, MAX_LONGITUDE_DELTA);
    let focal_x = f64::from(center_x / width) - 0.5;
    let focal_y = f64::from(center_y / height) - 0.5;
    let longitude = focal_x.mul_add(
        origin.longitude_delta - longitude_delta,
        origin.center.longitude.get(),
    );
    let latitude = (-focal_y).mul_add(
        origin.latitude_delta - latitude_delta,
        origin.center.latitude.get(),
    );
    Region::new(
        map_coordinate(latitude, longitude, latitude_delta),
        latitude_delta,
        longitude_delta,
    )
}

fn translated_region(
    origin: Region,
    translation_x: f32,
    translation_y: f32,
    width: f64,
    height: f64,
) -> Region {
    let longitude = (f64::from(translation_x) / width)
        .mul_add(-origin.longitude_delta, origin.center.longitude.get());
    let latitude = (f64::from(translation_y) / height)
        .mul_add(origin.latitude_delta, origin.center.latitude.get());
    Region::new(
        map_coordinate(latitude, longitude, origin.latitude_delta),
        origin.latitude_delta,
        origin.longitude_delta,
    )
}

fn map_coordinate(latitude: f64, longitude: f64, latitude_delta: f64) -> Coordinate {
    let latitude_limit = latitude_delta.mul_add(-0.5, MAX_MERCATOR_LATITUDE).max(0.0);
    let latitude = latitude.clamp(-latitude_limit, latitude_limit);
    let longitude = (longitude + 180.0).rem_euclid(360.0) - 180.0;
    Coordinate::from_degrees(latitude, longitude)
        .expect("clamped map interaction coordinate must be valid")
}

/// Error returned while resolving styles, sources, or vector tiles.
#[derive(Debug, thiserror::Error)]
pub enum MapLoadError {
    /// A provider URL was invalid.
    #[error("invalid map URL {url}: {source}")]
    InvalidUrl {
        /// URL that failed to parse or resolve.
        url: String,
        /// URL parser error.
        source: url::ParseError,
    },
    /// An HTTP request failed.
    #[error("map request failed for {url}: {message}")]
    Request {
        /// Requested URL.
        url: String,
        /// Transport or HTTP failure.
        message: String,
    },
    /// A map provider returned an unsuccessful HTTP status.
    #[error("map request failed for {url}: HTTP {status}")]
    Http {
        /// Requested URL.
        url: String,
        /// HTTP response status.
        status: u16,
    },
    /// A response exceeded its configured bound.
    #[error("map response exceeded its configured limit for {url}: {message}")]
    ResponseLimit {
        /// Requested URL.
        url: String,
        /// Size-limit failure.
        message: String,
    },
    /// JSON was invalid.
    #[error("invalid map JSON from {url}: {source}")]
    Json {
        /// Requested URL.
        url: String,
        /// JSON parser error.
        source: serde_json::Error,
    },
    /// A `MapLibre` style expression was invalid.
    #[error("invalid expression for layer {layer} property {property}: {message}")]
    Expression {
        /// Style layer id.
        layer: String,
        /// Style property name.
        property: String,
        /// Parser or type-check failure.
        message: String,
    },
    /// A style or source violates the supported vector-map contract.
    #[error("unsupported map style construct: {0}")]
    Unsupported(String),
    /// A vector tile could not be decoded.
    #[error("invalid vector tile {z}/{x}/{y}: {message}")]
    VectorTile {
        /// Tile zoom.
        z: u8,
        /// Tile column.
        x: u32,
        /// Tile row.
        y: u32,
        /// Decoder failure.
        message: String,
    },
    /// A raster or raster-dem tile image could not be decoded.
    #[error("invalid image tile {z}/{x}/{y}: {message}")]
    ImageTile {
        /// Tile zoom.
        z: u8,
        /// Tile column.
        x: u32,
        /// Tile row.
        y: u32,
        /// Decoder failure.
        message: String,
    },
}

impl MapLoadError {
    const fn is_retryable(&self) -> bool {
        match self {
            Self::Request { .. } => true,
            Self::Http { status, .. } => {
                matches!(*status, 408 | 425 | 429) || (*status >= 500 && *status <= 599)
            }
            Self::InvalidUrl { .. }
            | Self::ResponseLimit { .. }
            | Self::Json { .. }
            | Self::Expression { .. }
            | Self::Unsupported(_)
            | Self::VectorTile { .. }
            | Self::ImageTile { .. } => false,
        }
    }
}

#[cfg(test)]
use waterui_map::{Map, MapAnnotations};

#[cfg(test)]
pub(crate) fn test_map_config<T: MapAnnotations>(map: Map<T>) -> MapConfig {
    use core::any::Any;
    use waterui_core::{
        NativeView, View,
        backend::Backend,
        metadata::MetadataKey,
        view::hook::{HookList, HookableView},
    };

    struct Capture(Option<MapConfig>);

    impl Backend for Capture {
        type Output = ();
        type Ctx = ();
        type Slot = AnyView;

        fn native<N: NativeView + 'static>(&mut self, native: N, _env: &Environment, (): ()) {
            self.0 = (Box::new(native) as Box<dyn Any>)
                .downcast::<MapConfig>()
                .ok()
                .map(|boxed| *boxed);
        }

        fn metadata<K: MetadataKey>(
            &mut self,
            _metadata: Metadata<K, Self::Slot>,
            _env: &Environment,
            (): (),
        ) {
            unreachable!("Map::new dispatches Native<MapConfig> without Metadata");
        }

        fn erased(&mut self, _view: AnyView, _env: &Environment, (): ()) {
            unreachable!("Map::new dispatches Native<MapConfig> without AnyView");
        }

        fn scoped<H: HookList, V: View>(&mut self, _hooks: H, view: V, env: &Environment, (): ()) {
            view.dispatch(self, env, ());
        }

        fn hookable<V: HookableView>(&mut self, _view: V, _env: &Environment, (): ()) {
            unreachable!("Map::new dispatches Native<MapConfig> without HookableView");
        }
    }

    let mut capture = Capture(None);
    map.dispatch(&mut capture, &Environment::new(), ());
    capture.0.expect("Map must dispatch Native<MapConfig>")
}

#[cfg(test)]
mod tests {
    use core::num::NonZeroI32;

    use waterui_core::id::Id;

    use super::*;

    /// The surface draws into one GPU texture, so this label is the only thing
    /// assistive technology can read off the map.
    #[test]
    fn the_map_describes_its_centre_and_pins() {
        let region = Region::new(
            Coordinate::from_degrees(40.7580, -73.9855).expect("valid coordinate"),
            0.03,
            0.05,
        );
        let first_id = Id::from(NonZeroI32::new(1).expect("1 is non-zero"));
        let second_id = Id::from(NonZeroI32::new(2).expect("2 is non-zero"));

        assert_eq!(
            describe_map(region, &[]).as_str(),
            "Map centered at 40.7580, -73.9855"
        );
        assert_eq!(
            describe_map(
                region,
                &[ResolvedAnnotation::new(
                    first_id,
                    region.center,
                    Str::from("Times Square"),
                    None,
                )]
            )
            .as_str(),
            "Map centered at 40.7580, -73.9855, 1 pin: Times Square"
        );
        assert_eq!(
            describe_map(
                region,
                &[
                    ResolvedAnnotation::new(
                        first_id,
                        region.center,
                        Str::from("Times Square"),
                        None,
                    ),
                    ResolvedAnnotation::new(
                        second_id,
                        region.center,
                        Str::from("Bryant Park"),
                        None,
                    ),
                ]
            )
            .as_str(),
            "Map centered at 40.7580, -73.9855, 2 pins: Times Square, Bryant Park"
        );
    }

    /// An application that already described the map keeps its own wording.
    #[test]
    fn application_supplied_semantics_win() {
        let mut env = Environment::new();
        env.insert(AccessibilityLabel::new("City map"));
        env.insert(AccessibilityRole::Image);
        let region = binding(manhattan_region());
        let config = test_map_config(
            Map::new(&region)
                .style(MapStyle::Standard)
                .is_interactive(false)
                .shows_compass(false)
                .shows_scale(false),
        );

        let semantics = map_semantics(&env, &config);

        assert!(semantics.label.is_none());
        assert!(semantics.role.is_none());
    }

    use waterui_core::layout::Point;
    use waterui_interaction::gesture::PointerButton;

    fn manhattan_region() -> Region {
        Region::new(
            Coordinate::from_degrees(40.7580, -73.9855)
                .expect("Manhattan coordinate must be valid"),
            0.030,
            0.050,
        )
    }

    #[test]
    fn drag_updates_the_internal_camera_without_replacing_the_map() {
        let camera = binding(manhattan_region());
        let controller = MapGestureController::new(&camera);
        controller.viewport.set(Some((1_000.0, 500.0)));
        controller.handle_drag(&DragEvent::new(
            GesturePhase::Started,
            Point::new(500.0, 250.0),
            Point::new(0.0, 0.0),
            Point::new(0.0, 0.0),
            PointerButton::Primary,
        ));
        controller.handle_drag(&DragEvent::new(
            GesturePhase::Updated,
            Point::new(600.0, 300.0),
            Point::new(100.0, 50.0),
            Point::new(0.0, 0.0),
            PointerButton::Primary,
        ));

        let region = controller.region.snapshot();
        assert!((region.center.latitude.get() - 40.761).abs() < 1e-9);
        assert!((region.center.longitude.get() + 73.9905).abs() < 1e-9);
        assert_eq!(camera.snapshot(), region);
        assert_eq!(controller.settled_region.snapshot(), manhattan_region());

        controller.handle_drag(&DragEvent::new(
            GesturePhase::Ended,
            Point::new(600.0, 300.0),
            Point::new(100.0, 50.0),
            Point::new(0.0, 0.0),
            PointerButton::Primary,
        ));
        assert_eq!(
            controller.settled_region.snapshot(),
            controller.region.snapshot()
        );
        assert_eq!(camera.snapshot(), controller.region.snapshot());
        assert!(!controller.animate_camera_changes.snapshot());
    }

    #[test]
    fn focal_zoom_preserves_the_center_and_halves_the_span() {
        let camera = binding(manhattan_region());
        let controller = MapGestureController::new(&camera);
        controller.viewport.set(Some((1_000.0, 500.0)));
        controller.handle_magnification(&MagnificationEvent::new(
            GesturePhase::Started,
            Point::new(500.0, 250.0),
            1.0,
            0.0,
        ));
        controller.handle_magnification(&MagnificationEvent::new(
            GesturePhase::Updated,
            Point::new(500.0, 250.0),
            2.0,
            0.0,
        ));

        let region = controller.region.snapshot();
        assert_eq!(region.center, manhattan_region().center);
        assert!((region.latitude_delta - 0.015).abs() < 1e-12);
        assert!((region.longitude_delta - 0.025).abs() < 1e-12);
        assert_eq!(camera.snapshot(), region);
        assert!(!controller.animate_camera_changes.snapshot());
    }

    #[test]
    fn cancelled_magnification_keeps_the_last_visible_camera() {
        let camera = binding(manhattan_region());
        let controller = MapGestureController::new(&camera);
        controller.viewport.set(Some((1_000.0, 500.0)));
        controller.handle_magnification(&MagnificationEvent::new(
            GesturePhase::Started,
            Point::new(500.0, 250.0),
            1.0,
            0.0,
        ));
        controller.handle_magnification(&MagnificationEvent::new(
            GesturePhase::Updated,
            Point::new(500.0, 250.0),
            2.0,
            0.0,
        ));
        let visible = controller.region.snapshot();

        controller.handle_magnification(&MagnificationEvent::new(
            GesturePhase::Cancelled,
            Point::new(500.0, 250.0),
            2.0,
            0.0,
        ));

        assert_eq!(controller.region.snapshot(), visible);
        assert_eq!(controller.settled_region.snapshot(), visible);
        assert_eq!(camera.snapshot(), visible);
    }

    #[test]
    fn source_camera_changes_animate_and_settle_immediately() {
        let source = binding(manhattan_region());
        let controller = MapGestureController::new(&source);
        let target = Region::new(manhattan_region().center, 0.015, 0.025);

        source.set(target);

        assert_eq!(controller.region.snapshot(), target);
        assert_eq!(controller.settled_region.snapshot(), target);
        assert!(controller.animate_camera_changes.snapshot());
    }
}
