//! GPU vector map example demonstrating `Map` with the `MapGpu` realization.

use waterui::app::{App, Windows};
use waterui::map::{Annotation, Coordinate, Map, MapStyle, Region};
use waterui::prelude::*;
use waterui::preview;
use waterui::reactive::{Binding, binding};
use waterui::shape::CornerRadius;
use waterui::theme::color::Surface;
use waterui_map_gpu::MapGpu;
use waterui_url::Url;

const POSITRON_STYLE_URL: &str = "https://tiles.openfreemap.org/styles/positron";

fn coordinate(latitude: f64, longitude: f64) -> Coordinate {
    Coordinate::from_degrees(latitude, longitude).expect("example coordinates should be valid")
}

fn with_tiles(view: impl View) -> impl View {
    view.install(MapGpu::new(Url::new(POSITRON_STYLE_URL)))
}

fn zoom_region(region: &Binding<Region>, scale: f64) {
    let current = region.snapshot();
    region.set(Region::new(
        current.center,
        current.latitude_delta * scale,
        current.longitude_delta * scale,
    ));
}

fn demo_content(region: &Binding<Region>) -> impl View + use<> {
    let annotations = vec![
        Annotation::new(1_u64, coordinate(40.7580, -73.9855), "Times Square").subtitle("Midtown"),
        Annotation::new(2_u64, coordinate(40.7484, -73.9857), "Empire State"),
        Annotation::new(3_u64, coordinate(40.7794, -73.9632), "Central Park"),
    ];

    let map = Map::new(region)
        .annotations(annotations)
        .style(MapStyle::Standard)
        .shows_compass(true)
        .shows_scale(true);

    let zoom_in = button("+")
        .plain()
        .action(|State(region): State<Binding<Region>>| zoom_region(&region, 0.5))
        .state(region);
    let zoom_out = button("-")
        .plain()
        .action(|State(region): State<Binding<Region>>| zoom_region(&region, 2.0))
        .state(region);

    let header = vstack((
        text("Manhattan").title(),
        text("GPU vector tile map").caption(),
    ))
    .spacing(4.0)
    .padding_with(EdgeInsets::vertical(10.0).with_horizontal(14.0))
    .background(RoundedRectangle::new(CornerRadius::fraction(0.18)).fill(Surface))
    .position_in(UnitPoint::TOP_LEADING)
    .anchor(UnitPoint::TOP_LEADING)
    .offset(16.0, 16.0);

    let controls = vstack((zoom_in, Divider, zoom_out))
        .width(44.0)
        .floating()
        .position_in(UnitPoint::BOTTOM_TRAILING)
        .anchor(UnitPoint::BOTTOM_TRAILING)
        .offset(-18.0, -18.0);

    absolute((map.pin(PinConstraints::all(0.0)), header, controls))
}

/// Interactive demo centered on Manhattan with zoom controls and landmarks.
#[preview]
pub fn demo() -> impl View {
    let region = binding(Region::new(coordinate(40.7580, -73.9855), 0.030, 0.050));
    with_tiles(demo_content(&region))
}

/// Standard city-level view of Manhattan with compass, scale, and landmark pins.
#[preview]
fn standard_manhattan() -> impl View {
    let region = binding(Region::new(coordinate(40.7580, -73.9855), 0.030, 0.050));
    let annotations = vec![
        Annotation::new(1_u64, coordinate(40.7580, -73.9855), "Times Square"),
        Annotation::new(2_u64, coordinate(40.7484, -73.9857), "Empire State").subtitle("34th St"),
        Annotation::new(3_u64, coordinate(40.7128, -74.0060), "Lower Manhattan"),
    ];
    with_tiles(
        Map::new(&region)
            .annotations(annotations)
            .style(MapStyle::Standard)
            .shows_compass(true)
            .shows_scale(true),
    )
}

/// San Francisco Bay view with landmark annotations.
#[preview]
fn san_francisco_landmarks() -> impl View {
    let region = binding(Region::new(coordinate(37.7749, -122.4194), 0.080, 0.080));
    let annotations = vec![
        Annotation::new(1_u64, coordinate(37.8199, -122.4783), "Golden Gate Bridge")
            .subtitle("Marin Strait"),
        Annotation::new(2_u64, coordinate(37.7955, -122.3937), "Ferry Building"),
        Annotation::new(3_u64, coordinate(37.7544, -122.4477), "Twin Peaks"),
    ];
    with_tiles(
        Map::new(&region)
            .annotations(annotations)
            .style(MapStyle::Standard)
            .shows_compass(true)
            .shows_scale(true),
    )
}

/// Neighborhood-scale zoom centered on Tokyo transit hubs.
#[preview]
fn tokyo_transit_zoom() -> impl View {
    let region = binding(Region::new(coordinate(35.6812, 139.7671), 0.025, 0.035));
    let annotations = vec![
        Annotation::new(1_u64, coordinate(35.6812, 139.7671), "Tokyo Station")
            .subtitle("Transit Hub"),
        Annotation::new(2_u64, coordinate(35.6895, 139.6917), "Shinjuku"),
        Annotation::new(3_u64, coordinate(35.6580, 139.7016), "Shibuya"),
    ];
    with_tiles(
        Map::new(&region)
            .annotations(annotations)
            .style(MapStyle::Standard)
            .shows_compass(true)
            .shows_scale(true),
    )
}

/// Regional overview centered on Paris.
#[preview]
fn paris_regional_overview() -> impl View {
    let region = binding(Region::new(coordinate(48.8566, 2.3522), 0.25, 0.35));
    let annotations = vec![
        Annotation::new(1_u64, coordinate(48.8584, 2.2945), "Eiffel Tower"),
        Annotation::new(2_u64, coordinate(48.8606, 2.3376), "Louvre"),
    ];
    with_tiles(
        Map::new(&region)
            .annotations(annotations)
            .style(MapStyle::Standard)
            .shows_scale(true),
    )
}

/// Builds the example application.
#[must_use]
pub fn app(env: Environment) -> App<impl Windows> {
    let region = binding(Region::new(coordinate(40.7580, -73.9855), 0.030, 0.050));
    App::new(env).window(Window::new("", move || with_tiles(demo_content(&region))))
}
