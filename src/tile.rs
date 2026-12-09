use std::{
    collections::{BTreeMap, HashMap},
    ops::Range,
    sync::Arc,
};

#[cfg(test)]
use geo::BoundingRect as _;
use geo_types::{
    Coord, Geometry, LineString, MultiLineString, MultiPoint, MultiPolygon, Point, Polygon,
};
use maplibre_expr::{Feature as StyleFeature, Value as StyleValue};

use crate::{MapLoadError, projection::TileId, style::DemEncoding};

#[derive(Debug, Clone)]
pub struct TileFeature {
    pub geometry: Geometry<f32>,
    pub style: StyleFeature,
    /// Extent-space bounding box `[min_x, min_y, max_x, max_y]`, precomputed
    /// during MVT decoding so spatial culling avoids walking geometry rings.
    pub bounds: Option<[f32; 4]>,
}

impl TileFeature {
    #[cfg(test)]
    pub fn from_geometry(geometry: Geometry<f32>, style: StyleFeature) -> Self {
        let bounds = geometry
            .bounding_rect()
            .map(|rect| [rect.min().x, rect.min().y, rect.max().x, rect.max().y]);
        Self {
            geometry,
            style,
            bounds,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TileLayer {
    pub extent: u32,
    pub features: Vec<TileFeature>,
}

#[derive(Debug, Clone)]
pub struct VectorTile {
    pub id: TileId,
    pub layers: HashMap<String, TileLayer>,
    pub byte_len: usize,
}

/// A decoded `raster` tile held as RGBA8.
///
/// The pixels live behind `Arc` so registering the tile with the engine is a
/// handle clone, never a copy.
#[derive(Debug, Clone)]
pub struct RasterTile {
    pub id: TileId,
    pub width: u32,
    pub height: u32,
    pub pixels: Arc<[u8]>,
    pub byte_len: usize,
}

impl RasterTile {
    pub fn decode(id: TileId, bytes: &[u8]) -> Result<Self, MapLoadError> {
        let image = decode_image(id, bytes)?.into_rgba8();
        let (width, height) = image.dimensions();
        let pixels = image.into_raw();
        Ok(Self {
            id,
            width,
            height,
            byte_len: pixels.len(),
            pixels: pixels.into(),
        })
    }
}

/// A decoded `raster-dem` tile resolved to metres above sea level.
#[derive(Debug, Clone)]
pub struct DemTile {
    pub id: TileId,
    pub width: u32,
    pub height: u32,
    pub heights: Arc<[f32]>,
    pub byte_len: usize,
}

impl DemTile {
    pub fn decode(id: TileId, bytes: &[u8], encoding: DemEncoding) -> Result<Self, MapLoadError> {
        let image = decode_image(id, bytes)?.into_rgb8();
        let (width, height) = image.dimensions();
        let heights: Arc<[f32]> = image
            .pixels()
            .map(|pixel| encoding.height(pixel.0[0], pixel.0[1], pixel.0[2]))
            .collect();
        Ok(Self {
            id,
            width,
            height,
            byte_len: heights.len() * size_of::<f32>(),
            heights,
        })
    }

    /// Returns the elevation at a clamped texel coordinate.
    pub fn height_at(&self, x: i64, y: i64) -> f32 {
        let x = x.clamp(0, i64::from(self.width) - 1);
        let y = y.clamp(0, i64::from(self.height) - 1);
        let index = y * i64::from(self.width) + x;
        self.heights[usize::try_from(index).expect("clamped DEM index must be in range")]
    }
}

fn decode_image(id: TileId, bytes: &[u8]) -> Result<image::DynamicImage, MapLoadError> {
    image::load_from_memory(bytes).map_err(|error| MapLoadError::ImageTile {
        z: id.z,
        x: id.x,
        y: id.y,
        message: error.to_string(),
    })
}

impl VectorTile {
    #[cfg(any(not(target_arch = "wasm32"), test))]
    pub fn decode(id: TileId, bytes: &[u8]) -> Result<Self, MapLoadError> {
        let byte_len = bytes.len();
        let layer_ranges = scan_tile_layers(bytes).map_err(|message| tile_err(id, message))?;
        let mut layers = HashMap::with_capacity(layer_ranges.len());
        for range in layer_ranges {
            let parsed =
                scan_layer(&bytes[range.clone()]).map_err(|message| tile_err(id, message))?;
            let mut features = Vec::with_capacity(parsed.feature_ranges.len());
            let layer_bytes = &bytes[range];
            for feature_range in parsed.feature_ranges {
                if let Some(feature) =
                    decode_feature(&layer_bytes[feature_range], &parsed.keys, &parsed.values)
                        .map_err(|message| tile_err(id, message))?
                {
                    features.push(feature);
                }
            }
            layers.insert(
                parsed.name,
                TileLayer {
                    extent: parsed.extent,
                    features,
                },
            );
        }
        Ok(Self {
            id,
            layers,
            byte_len,
        })
    }

    /// Decodes a vector tile cooperatively on single-threaded `wasm32`,
    /// yielding to the browser macrotask queue whenever a time slice reaches
    /// `slice_budget` so large urban tiles never trigger a >50 ms long task.
    #[cfg(any(target_arch = "wasm32", test))]
    #[allow(
        clippy::future_not_send,
        reason = "cooperative decoding runs on single-threaded wasm32 (and local unit tests)"
    )]
    pub async fn decode_cooperative<F, Fut>(
        id: TileId,
        bytes: Vec<u8>,
        slice_budget: core::time::Duration,
        mut yield_slice: F,
    ) -> Result<Self, MapLoadError>
    where
        F: FnMut() -> Fut,
        Fut: core::future::Future<Output = ()>,
    {
        #[cfg(not(target_arch = "wasm32"))]
        use std::time::Instant;
        #[cfg(target_arch = "wasm32")]
        use web_time::Instant;

        let byte_len = bytes.len();
        let mut slice_start = Instant::now();
        let layer_ranges = scan_tile_layers(&bytes).map_err(|message| tile_err(id, message))?;
        let mut layers = HashMap::with_capacity(layer_ranges.len());
        for range in layer_ranges {
            if slice_start.elapsed() >= slice_budget {
                yield_slice().await;
                slice_start = Instant::now();
            }
            let layer_bytes = &bytes[range];
            let parsed = scan_layer_cooperative(
                layer_bytes,
                slice_budget,
                &mut slice_start,
                &mut yield_slice,
            )
            .await
            .map_err(|message| tile_err(id, message))?;
            let mut features = Vec::with_capacity(parsed.feature_ranges.len());
            for (index, feature_range) in parsed.feature_ranges.into_iter().enumerate() {
                if index.trailing_zeros() >= 4 && slice_start.elapsed() >= slice_budget {
                    yield_slice().await;
                    slice_start = Instant::now();
                }
                if let Some(feature) =
                    decode_feature(&layer_bytes[feature_range], &parsed.keys, &parsed.values)
                        .map_err(|message| tile_err(id, message))?
                {
                    features.push(feature);
                }
            }
            layers.insert(
                parsed.name,
                TileLayer {
                    extent: parsed.extent,
                    features,
                },
            );
        }
        Ok(Self {
            id,
            layers,
            byte_len,
        })
    }
}

const fn tile_err(id: TileId, message: String) -> MapLoadError {
    MapLoadError::VectorTile {
        z: id.z,
        x: id.x,
        y: id.y,
        message,
    }
}

/// Default tile coordinate extent per the Mapbox Vector Tile 2.1 specification.
const DEFAULT_MVT_EXTENT: u32 = 4096;

/// Protobuf wire types.
const WIRE_VARINT: u64 = 0;
const WIRE_64BIT: u64 = 1;
const WIRE_LEN: u64 = 2;
const WIRE_32BIT: u64 = 5;

struct ProtoReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ProtoReader<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    const fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn read_varint(&mut self) -> Result<u64, String> {
        let mut value = 0_u64;
        let mut shift = 0_u32;
        loop {
            let byte = *self
                .bytes
                .get(self.pos)
                .ok_or_else(|| String::from("truncated protobuf varint"))?;
            self.pos += 1;
            if shift == 63 && byte > 1 {
                return Err(String::from("protobuf varint overflow"));
            }
            value |= u64::from(byte & 0x7f) << shift;
            if (byte & 0x80) == 0 {
                return Ok(value);
            }
            shift += 7;
            if shift >= 64 {
                return Err(String::from("protobuf varint too long"));
            }
        }
    }

    fn read_varint_u32(&mut self) -> Result<u32, String> {
        let raw = self.read_varint()?;
        u32::try_from(raw).map_err(|_| String::from("protobuf u32 varint overflow"))
    }

    fn read_tag(&mut self) -> Result<(u32, u64), String> {
        let key = self.read_varint()?;
        let field = u32::try_from(key >> 3).map_err(|_| String::from("protobuf field overflow"))?;
        if field == 0 {
            return Err(String::from("invalid protobuf field number 0"));
        }
        Ok((field, key & 0x7))
    }

    fn read_len_range(&mut self) -> Result<Range<usize>, String> {
        let len = usize::try_from(self.read_varint()?)
            .map_err(|_| String::from("protobuf length overflow"))?;
        let end = self
            .pos
            .checked_add(len)
            .filter(|&end| end <= self.bytes.len())
            .ok_or_else(|| String::from("truncated length-delimited protobuf field"))?;
        let start = self.pos;
        self.pos = end;
        Ok(start..end)
    }

    fn read_bytes(&mut self) -> Result<&'a [u8], String> {
        let range = self.read_len_range()?;
        Ok(&self.bytes[range])
    }

    fn read_string(&mut self) -> Result<String, String> {
        let slice = self.read_bytes()?;
        core::str::from_utf8(slice)
            .map(ToOwned::to_owned)
            .map_err(|_| String::from("invalid UTF-8 string in MVT tile"))
    }

    fn read_f32(&mut self) -> Result<f32, String> {
        let end = self
            .pos
            .checked_add(4)
            .filter(|&end| end <= self.bytes.len())
            .ok_or_else(|| String::from("truncated protobuf fixed32"))?;
        let bytes: [u8; 4] = self.bytes[self.pos..end].try_into().expect("4-byte slice");
        self.pos = end;
        Ok(f32::from_le_bytes(bytes))
    }

    fn read_f64(&mut self) -> Result<f64, String> {
        let end = self
            .pos
            .checked_add(8)
            .filter(|&end| end <= self.bytes.len())
            .ok_or_else(|| String::from("truncated protobuf fixed64"))?;
        let bytes: [u8; 8] = self.bytes[self.pos..end].try_into().expect("8-byte slice");
        self.pos = end;
        Ok(f64::from_le_bytes(bytes))
    }

    fn skip_field(&mut self, wire_type: u64) -> Result<(), String> {
        match wire_type {
            WIRE_VARINT => {
                let _ = self.read_varint()?;
                Ok(())
            }
            WIRE_64BIT => {
                let end = self
                    .pos
                    .checked_add(8)
                    .filter(|&end| end <= self.bytes.len())
                    .ok_or_else(|| String::from("truncated protobuf 64-bit field"))?;
                self.pos = end;
                Ok(())
            }
            WIRE_LEN => {
                let _ = self.read_len_range()?;
                Ok(())
            }
            WIRE_32BIT => {
                let end = self
                    .pos
                    .checked_add(4)
                    .filter(|&end| end <= self.bytes.len())
                    .ok_or_else(|| String::from("truncated protobuf 32-bit field"))?;
                self.pos = end;
                Ok(())
            }
            other => Err(format!("unsupported protobuf wire type {other}")),
        }
    }
}

fn scan_tile_layers(bytes: &[u8]) -> Result<Vec<Range<usize>>, String> {
    let mut reader = ProtoReader::new(bytes);
    let mut layers = Vec::new();
    while !reader.is_eof() {
        let (field, wire) = reader.read_tag()?;
        if field == 3 && wire == WIRE_LEN {
            layers.push(reader.read_len_range()?);
        } else {
            reader.skip_field(wire)?;
        }
    }
    Ok(layers)
}

struct ScannedLayer {
    name: String,
    extent: u32,
    keys: Vec<String>,
    values: Vec<StyleValue>,
    feature_ranges: Vec<Range<usize>>,
}

struct LayerBuilder {
    version: Option<u32>,
    name: Option<String>,
    extent: u32,
    keys: Vec<String>,
    values: Vec<StyleValue>,
    feature_ranges: Vec<Range<usize>>,
}

impl LayerBuilder {
    const fn new() -> Self {
        Self {
            version: None,
            name: None,
            extent: DEFAULT_MVT_EXTENT,
            keys: Vec::new(),
            values: Vec::new(),
            feature_ranges: Vec::new(),
        }
    }

    fn consume_field(&mut self, reader: &mut ProtoReader<'_>) -> Result<(), String> {
        let (field, wire) = reader.read_tag()?;
        match (field, wire) {
            (1, WIRE_LEN) => self.name = Some(reader.read_string()?),
            (2, WIRE_LEN) => self.feature_ranges.push(reader.read_len_range()?),
            (3, WIRE_LEN) => self.keys.push(reader.read_string()?),
            (4, WIRE_LEN) => {
                let val_bytes = reader.read_bytes()?;
                self.values.push(decode_value(val_bytes)?);
            }
            (5, WIRE_VARINT) => self.extent = reader.read_varint_u32()?,
            (15, WIRE_VARINT) => self.version = Some(reader.read_varint_u32()?),
            _ => reader.skip_field(wire)?,
        }
        Ok(())
    }

    fn finish(self) -> Result<ScannedLayer, String> {
        let name = self
            .name
            .ok_or_else(|| String::from("MVT layer missing required name field"))?;
        let version = self
            .version
            .ok_or_else(|| format!("MVT layer {name} missing required version field"))?;
        if !matches!(version, 1 | 2) {
            return Err(format!(
                "unsupported MVT layer version {version} in layer {name}"
            ));
        }
        Ok(ScannedLayer {
            name,
            extent: self.extent,
            keys: self.keys,
            values: self.values,
            feature_ranges: self.feature_ranges,
        })
    }
}

#[cfg(any(not(target_arch = "wasm32"), test))]
fn scan_layer(bytes: &[u8]) -> Result<ScannedLayer, String> {
    let mut reader = ProtoReader::new(bytes);
    let mut builder = LayerBuilder::new();
    while !reader.is_eof() {
        builder.consume_field(&mut reader)?;
    }
    builder.finish()
}

#[cfg(any(target_arch = "wasm32", test))]
#[allow(
    clippy::future_not_send,
    reason = "cooperative scanning runs on single-threaded wasm32 (and local unit tests)"
)]
async fn scan_layer_cooperative<F, Fut>(
    bytes: &[u8],
    slice_budget: core::time::Duration,
    slice_start: &mut impl ElapsedTimer,
    yield_slice: &mut F,
) -> Result<ScannedLayer, String>
where
    F: FnMut() -> Fut,
    Fut: core::future::Future<Output = ()>,
{
    let mut reader = ProtoReader::new(bytes);
    let mut builder = LayerBuilder::new();
    let mut fields_seen = 0_usize;
    while !reader.is_eof() {
        if fields_seen.trailing_zeros() >= 7 && slice_start.elapsed() >= slice_budget {
            yield_slice().await;
            slice_start.reset();
        }
        builder.consume_field(&mut reader)?;
        fields_seen += 1;
    }
    builder.finish()
}

#[cfg(any(target_arch = "wasm32", test))]
trait ElapsedTimer {
    fn elapsed(&self) -> core::time::Duration;
    fn reset(&mut self);
}

#[cfg(target_arch = "wasm32")]
impl ElapsedTimer for web_time::Instant {
    fn elapsed(&self) -> core::time::Duration {
        Self::elapsed(self)
    }

    fn reset(&mut self) {
        *self = Self::now();
    }
}

#[cfg(all(not(target_arch = "wasm32"), test))]
impl ElapsedTimer for std::time::Instant {
    fn elapsed(&self) -> core::time::Duration {
        Self::elapsed(self)
    }

    fn reset(&mut self) {
        *self = Self::now();
    }
}

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    reason = "MapLibre expressions use f64 numbers, matching JavaScript number semantics for MVT integer properties"
)]
fn decode_value(bytes: &[u8]) -> Result<StyleValue, String> {
    let mut reader = ProtoReader::new(bytes);
    let mut value = StyleValue::Null;
    while !reader.is_eof() {
        let (field, wire) = reader.read_tag()?;
        match (field, wire) {
            (1, WIRE_LEN) => value = StyleValue::String(reader.read_string()?),
            (2, WIRE_32BIT) => value = StyleValue::Number(f64::from(reader.read_f32()?)),
            (3, WIRE_64BIT) => value = StyleValue::Number(reader.read_f64()?),
            (4, WIRE_VARINT) => value = StyleValue::Number((reader.read_varint()? as i64) as f64),
            (5, WIRE_VARINT) => value = StyleValue::Number(reader.read_varint()? as f64),
            (6, WIRE_VARINT) => {
                let raw = reader.read_varint()?;
                let decoded = ((raw >> 1) as i64) ^ -((raw & 1) as i64);
                value = StyleValue::Number(decoded as f64);
            }
            (7, WIRE_VARINT) => value = StyleValue::Bool(reader.read_varint()? != 0),
            _ => reader.skip_field(wire)?,
        }
    }
    Ok(value)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GeomKind {
    Point,
    LineString,
    Polygon,
}

#[allow(
    clippy::cast_precision_loss,
    reason = "MapLibre expressions use f64 numbers, matching JavaScript number semantics for MVT feature IDs"
)]
fn decode_feature(
    bytes: &[u8],
    keys: &[String],
    values: &[StyleValue],
) -> Result<Option<TileFeature>, String> {
    let mut reader = ProtoReader::new(bytes);
    let mut id: Option<u64> = None;
    let mut geom_kind: Option<GeomKind> = None;
    let mut packed_tags: Option<&[u8]> = None;
    let mut unpacked_tags: Vec<u32> = Vec::new();
    let mut packed_geometry: Option<&[u8]> = None;
    let mut unpacked_geometry: Vec<u32> = Vec::new();

    while !reader.is_eof() {
        let (field, wire) = reader.read_tag()?;
        match (field, wire) {
            (1, WIRE_VARINT) => id = Some(reader.read_varint()?),
            (2, WIRE_LEN) => {
                let slice = reader.read_bytes()?;
                if packed_tags.is_none() && unpacked_tags.is_empty() {
                    packed_tags = Some(slice);
                } else {
                    if let Some(prev) = packed_tags.take() {
                        read_packed_u32s(prev, &mut unpacked_tags)?;
                    }
                    read_packed_u32s(slice, &mut unpacked_tags)?;
                }
            }
            (2, WIRE_VARINT) => {
                if let Some(prev) = packed_tags.take() {
                    read_packed_u32s(prev, &mut unpacked_tags)?;
                }
                unpacked_tags.push(reader.read_varint_u32()?);
            }
            (3, WIRE_VARINT) => {
                geom_kind = Some(match reader.read_varint()? {
                    1 => GeomKind::Point,
                    2 => GeomKind::LineString,
                    3 => GeomKind::Polygon,
                    _ => return Err(String::from("invalid MVT geometry type")),
                });
            }
            (4, WIRE_LEN) => {
                let slice = reader.read_bytes()?;
                if packed_geometry.is_none() && unpacked_geometry.is_empty() {
                    packed_geometry = Some(slice);
                } else {
                    if let Some(prev) = packed_geometry.take() {
                        read_packed_u32s(prev, &mut unpacked_geometry)?;
                    }
                    read_packed_u32s(slice, &mut unpacked_geometry)?;
                }
            }
            (4, WIRE_VARINT) => {
                if let Some(prev) = packed_geometry.take() {
                    read_packed_u32s(prev, &mut unpacked_geometry)?;
                }
                unpacked_geometry.push(reader.read_varint_u32()?);
            }
            _ => reader.skip_field(wire)?,
        }
    }

    let Some(kind) = geom_kind else {
        return Ok(None);
    };

    let (geometry, bounds) = if let Some(slice) = packed_geometry {
        decode_geometry(PackedU32Iter::new(slice), kind)?
    } else {
        decode_geometry(SliceU32Iter::new(&unpacked_geometry), kind)?
    };

    let properties = if let Some(slice) = packed_tags {
        decode_tags(PackedU32Iter::new(slice), keys, values)?
    } else if !unpacked_tags.is_empty() {
        decode_tags(SliceU32Iter::new(&unpacked_tags), keys, values)?
    } else {
        BTreeMap::new()
    };

    let style = StyleFeature {
        id: id.map(|value| StyleValue::Number(value as f64)),
        properties,
        geometry_type: Some(geometry_type(&geometry).to_owned()),
        state: BTreeMap::new(),
        geometry: Vec::new(),
    };

    Ok(Some(TileFeature {
        geometry,
        style,
        bounds,
    }))
}

fn read_packed_u32s(bytes: &[u8], out: &mut Vec<u32>) -> Result<(), String> {
    let mut reader = ProtoReader::new(bytes);
    while !reader.is_eof() {
        out.push(reader.read_varint_u32()?);
    }
    Ok(())
}

trait U32Source {
    fn next_u32(&mut self) -> Result<Option<u32>, String>;
}

struct PackedU32Iter<'a> {
    reader: ProtoReader<'a>,
}

impl<'a> PackedU32Iter<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self {
            reader: ProtoReader::new(bytes),
        }
    }
}

impl U32Source for PackedU32Iter<'_> {
    fn next_u32(&mut self) -> Result<Option<u32>, String> {
        if self.reader.is_eof() {
            Ok(None)
        } else {
            self.reader.read_varint_u32().map(Some)
        }
    }
}

struct SliceU32Iter<'a> {
    slice: &'a [u32],
    pos: usize,
}

impl<'a> SliceU32Iter<'a> {
    const fn new(slice: &'a [u32]) -> Self {
        Self { slice, pos: 0 }
    }
}

impl U32Source for SliceU32Iter<'_> {
    fn next_u32(&mut self) -> Result<Option<u32>, String> {
        if self.pos >= self.slice.len() {
            Ok(None)
        } else {
            let value = self.slice[self.pos];
            self.pos += 1;
            Ok(Some(value))
        }
    }
}

fn decode_tags(
    mut src: impl U32Source,
    keys: &[String],
    values: &[StyleValue],
) -> Result<BTreeMap<String, StyleValue>, String> {
    let mut properties = BTreeMap::new();
    while let Some(key_index) = src.next_u32()? {
        let Some(value_index) = src.next_u32()? else {
            return Err(String::from("odd number of MVT feature tag indices"));
        };
        let key = keys
            .get(key_index as usize)
            .ok_or_else(|| String::from("MVT feature tag key index out of range"))?;
        let value = values
            .get(value_index as usize)
            .ok_or_else(|| String::from("MVT feature tag value index out of range"))?;
        properties.insert(key.clone(), value.clone());
    }
    Ok(properties)
}

#[allow(
    clippy::cast_possible_wrap,
    reason = "MVT zigzag decoding intentionally reinterprets u32 bit patterns as signed i32"
)]
const fn zigzag_i32(raw: u32) -> i32 {
    ((raw >> 1) as i32) ^ -((raw & 1) as i32)
}

struct BoundsAcc {
    bounds: Option<[f32; 4]>,
}

impl BoundsAcc {
    const fn new() -> Self {
        Self { bounds: None }
    }

    const fn include(&mut self, x: f32, y: f32) {
        self.bounds = Some(match self.bounds {
            Some([min_x, min_y, max_x, max_y]) => {
                [min_x.min(x), min_y.min(y), max_x.max(x), max_y.max(y)]
            }
            None => [x, y, x, y],
        });
    }
}

fn ring_signed_area(coords: &[Coord<f32>]) -> f32 {
    let n = coords.len();
    if n < 3 {
        return 0.0;
    }
    let mut area = 0.0_f32;
    let mut v1 = coords[n - 1];
    for &v2 in coords {
        area = (v2.y - v1.y).mul_add(v2.x + v1.x, area);
        v1 = v2;
    }
    area * 0.5
}

#[allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "MVT tile integer coordinates convert to f32 and all three geometry kinds share one streaming state machine"
)]
fn decode_geometry(
    mut src: impl U32Source,
    kind: GeomKind,
) -> Result<(Geometry<f32>, Option<[f32; 4]>), String> {
    let mut cursor_x = 0_i32;
    let mut cursor_y = 0_i32;
    let mut bounds = BoundsAcc::new();

    let mut coords: Vec<Coord<f32>> = Vec::new();
    let mut points: Vec<Point<f32>> = Vec::new();
    let mut linestrings: Vec<LineString<f32>> = Vec::new();
    let mut polygons: Vec<Polygon<f32>> = Vec::new();
    let mut current_exterior: Option<LineString<f32>> = None;
    let mut current_interiors: Vec<LineString<f32>> = Vec::new();

    while let Some(command_integer) = src.next_u32()? {
        let id = command_integer & 0x7;
        let count = (command_integer >> 3) as usize;
        match id {
            1 => {
                // MoveTo
                if kind == GeomKind::LineString && !coords.is_empty() {
                    linestrings.push(LineString::new(std::mem::take(&mut coords)));
                }
                if kind == GeomKind::Point {
                    points.reserve(count.min(1024));
                } else {
                    coords.reserve(count.min(1024));
                }
                for _ in 0..count {
                    let dx = src
                        .next_u32()?
                        .ok_or_else(|| String::from("truncated MoveTo dx parameter"))?;
                    let dy = src
                        .next_u32()?
                        .ok_or_else(|| String::from("truncated MoveTo dy parameter"))?;
                    cursor_x = cursor_x.saturating_add(zigzag_i32(dx));
                    cursor_y = cursor_y.saturating_add(zigzag_i32(dy));
                    let (x, y) = (cursor_x as f32, cursor_y as f32);
                    bounds.include(x, y);
                    if kind == GeomKind::Point {
                        points.push(Point::new(x, y));
                    } else {
                        coords.push(Coord { x, y });
                    }
                }
            }
            2 => {
                // LineTo
                coords.reserve(count.min(1024));
                for _ in 0..count {
                    let dx = src
                        .next_u32()?
                        .ok_or_else(|| String::from("truncated LineTo dx parameter"))?;
                    let dy = src
                        .next_u32()?
                        .ok_or_else(|| String::from("truncated LineTo dy parameter"))?;
                    cursor_x = cursor_x.saturating_add(zigzag_i32(dx));
                    cursor_y = cursor_y.saturating_add(zigzag_i32(dy));
                    let (x, y) = (cursor_x as f32, cursor_y as f32);
                    bounds.include(x, y);
                    coords.push(Coord { x, y });
                }
            }
            7 => {
                // ClosePath
                let first = *coords
                    .first()
                    .ok_or_else(|| String::from("ClosePath on empty ring"))?;
                coords.push(first);
                let area = ring_signed_area(&coords);
                let ring = LineString::new(std::mem::take(&mut coords));
                if area > 0.0 {
                    if let Some(exterior) = current_exterior.take() {
                        polygons.push(Polygon::new(
                            exterior,
                            std::mem::take(&mut current_interiors),
                        ));
                    }
                    current_exterior = Some(ring);
                } else if current_exterior.is_some() {
                    current_interiors.push(ring);
                } else {
                    current_exterior = Some(ring);
                }
            }
            _ => {}
        }
    }

    let geometry = match kind {
        GeomKind::Point => Geometry::MultiPoint(MultiPoint(points)),
        GeomKind::LineString => {
            if linestrings.is_empty() {
                Geometry::LineString(LineString::new(coords))
            } else {
                if !coords.is_empty() {
                    linestrings.push(LineString::new(coords));
                }
                Geometry::MultiLineString(MultiLineString::new(linestrings))
            }
        }
        GeomKind::Polygon => {
            if let Some(exterior) = current_exterior.take() {
                polygons.push(Polygon::new(exterior, current_interiors));
            }
            if polygons.is_empty() {
                return Err(String::from("MVT polygon feature has no closed rings"));
            }
            if polygons.len() == 1 {
                Geometry::Polygon(polygons.pop().expect("len checked"))
            } else {
                Geometry::MultiPolygon(MultiPolygon::new(polygons))
            }
        }
    };

    Ok((geometry, bounds.bounds))
}

const fn geometry_type(geometry: &Geometry<f32>) -> &'static str {
    match geometry {
        Geometry::Point(_) | Geometry::MultiPoint(_) => "Point",
        Geometry::Line(_) | Geometry::LineString(_) | Geometry::MultiLineString(_) => "LineString",
        Geometry::Polygon(_)
        | Geometry::MultiPolygon(_)
        | Geometry::Rect(_)
        | Geometry::Triangle(_) => "Polygon",
        Geometry::GeometryCollection(_) => "Unknown",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_varint(buf: &mut Vec<u8>, mut value: u64) {
        loop {
            let mut byte = (value & 0x7f) as u8;
            value >>= 7;
            if value != 0 {
                byte |= 0x80;
            }
            buf.push(byte);
            if value == 0 {
                break;
            }
        }
    }

    fn push_tag(buf: &mut Vec<u8>, field: u32, wire: u64) {
        push_varint(buf, (u64::from(field) << 3) | wire);
    }

    fn push_len(buf: &mut Vec<u8>, field: u32, payload: &[u8]) {
        push_tag(buf, field, WIRE_LEN);
        push_varint(buf, payload.len() as u64);
        buf.extend_from_slice(payload);
    }

    fn encode_zigzag_i32(v: i32) -> u32 {
        ((v << 1) ^ (v >> 31)).cast_unsigned()
    }

    fn encode_packed_u32(vals: &[u32]) -> Vec<u8> {
        let mut out = Vec::new();
        for &v in vals {
            push_varint(&mut out, u64::from(v));
        }
        out
    }

    fn build_sample_mvt() -> Vec<u8> {
        let mut layer = Vec::new();
        // version = 2
        push_tag(&mut layer, 15, WIRE_VARINT);
        push_varint(&mut layer, 2);
        // name = "buildings"
        push_len(&mut layer, 1, b"buildings");
        // extent = 4096
        push_tag(&mut layer, 5, WIRE_VARINT);
        push_varint(&mut layer, 4096);
        // keys
        push_len(&mut layer, 3, b"name");
        push_len(&mut layer, 3, b"height");
        push_len(&mut layer, 3, b"underground");
        // values
        let mut v0 = Vec::new();
        push_len(&mut v0, 1, b"Tower");
        push_len(&mut layer, 4, &v0);
        let mut v1 = Vec::new();
        push_tag(&mut v1, 6, WIRE_VARINT); // sint64 = -42
        let zz = ((-42_i64 << 1) ^ (-42_i64 >> 63)) as u64;
        push_varint(&mut v1, zz);
        push_len(&mut layer, 4, &v1);
        let mut v2 = Vec::new();
        push_tag(&mut v2, 7, WIRE_VARINT); // bool = true
        push_varint(&mut v2, 1);
        push_len(&mut layer, 4, &v2);

        // Feature 1: Polygon with hole (outer CW (10,10)-(110,10)-(110,110)-(10,110), hole CCW (30,30)-(30,60)-(60,60)-(60,30))
        let mut f1 = Vec::new();
        push_tag(&mut f1, 1, WIRE_VARINT);
        push_varint(&mut f1, 99);
        push_len(&mut f1, 2, &encode_packed_u32(&[0, 0, 1, 1, 2, 2]));
        push_tag(&mut f1, 3, WIRE_VARINT);
        push_varint(&mut f1, 3); // Polygon
        let geom_poly = encode_packed_u32(&[
            (1 << 3) | 1, // MoveTo(1)
            encode_zigzag_i32(10),
            encode_zigzag_i32(10),
            (3 << 3) | 2, // LineTo(3)
            encode_zigzag_i32(100),
            encode_zigzag_i32(0),
            encode_zigzag_i32(0),
            encode_zigzag_i32(100),
            encode_zigzag_i32(-100),
            encode_zigzag_i32(0),
            (1 << 3) | 7, // ClosePath
            (1 << 3) | 1, // MoveTo(1) from (10, 110) to (30, 30) => (+20, -80)
            encode_zigzag_i32(20),
            encode_zigzag_i32(-80),
            (3 << 3) | 2, // LineTo(3) CCW: (30,60), (60,60), (60,30)
            encode_zigzag_i32(0),
            encode_zigzag_i32(30),
            encode_zigzag_i32(30),
            encode_zigzag_i32(0),
            encode_zigzag_i32(0),
            encode_zigzag_i32(-30),
            (1 << 3) | 7, // ClosePath
        ]);
        push_len(&mut f1, 4, &geom_poly);
        push_len(&mut layer, 2, &f1);

        // Feature 2: MultiLineString
        let mut f2 = Vec::new();
        push_tag(&mut f2, 3, WIRE_VARINT);
        push_varint(&mut f2, 2); // LineString
        let geom_line = encode_packed_u32(&[
            (1 << 3) | 1,
            encode_zigzag_i32(5),
            encode_zigzag_i32(5),
            (1 << 3) | 2,
            encode_zigzag_i32(10),
            encode_zigzag_i32(15),
            (1 << 3) | 1,
            encode_zigzag_i32(5),
            encode_zigzag_i32(5),
            (1 << 3) | 2,
            encode_zigzag_i32(20),
            encode_zigzag_i32(0),
        ]);
        push_len(&mut f2, 4, &geom_line);
        push_len(&mut layer, 2, &f2);

        // Feature 3: MultiPoint
        let mut f3 = Vec::new();
        push_tag(&mut f3, 3, WIRE_VARINT);
        push_varint(&mut f3, 1); // Point
        let geom_pt = encode_packed_u32(&[
            (2 << 3) | 1,
            encode_zigzag_i32(100),
            encode_zigzag_i32(200),
            encode_zigzag_i32(-50),
            encode_zigzag_i32(50),
        ]);
        push_len(&mut f3, 4, &geom_pt);
        push_len(&mut layer, 2, &f3);

        let mut tile = Vec::new();
        push_len(&mut tile, 3, &layer);
        tile
    }

    #[test]
    fn decodes_mvt_v2_polygon_with_hole_lines_points_and_properties() {
        let bytes = build_sample_mvt();
        let id = TileId {
            z: 14,
            x: 4826,
            y: 6156,
        };
        let tile = VectorTile::decode(id, &bytes).expect("valid MVT must decode");
        let layer = tile.layers.get("buildings").expect("layer must exist");
        assert_eq!(layer.extent, 4096);
        assert_eq!(layer.features.len(), 3);

        let poly_feat = &layer.features[0];
        assert_eq!(poly_feat.style.id, Some(StyleValue::Number(99.0)));
        assert_eq!(
            poly_feat.style.properties.get("name"),
            Some(&StyleValue::String(String::from("Tower")))
        );
        assert_eq!(
            poly_feat.style.properties.get("height"),
            Some(&StyleValue::Number(-42.0))
        );
        assert_eq!(
            poly_feat.style.properties.get("underground"),
            Some(&StyleValue::Bool(true))
        );
        assert_eq!(poly_feat.bounds, Some([10.0, 10.0, 110.0, 110.0]));
        let Geometry::Polygon(poly) = &poly_feat.geometry else {
            panic!("expected Polygon, got {:?}", poly_feat.geometry);
        };
        assert_eq!(poly.exterior().0.len(), 5);
        assert_eq!(poly.interiors().len(), 1);
        assert_eq!(poly.interiors()[0].0.len(), 5);

        let Geometry::MultiLineString(mls) = &layer.features[1].geometry else {
            panic!("expected MultiLineString");
        };
        assert_eq!(mls.0.len(), 2);
        assert_eq!(layer.features[1].bounds, Some([5.0, 5.0, 40.0, 25.0]));

        let Geometry::MultiPoint(mp) = &layer.features[2].geometry else {
            panic!("expected MultiPoint");
        };
        assert_eq!(mp.0.len(), 2);
        assert_eq!(mp.0[0], Point::new(100.0, 200.0));
        assert_eq!(mp.0[1], Point::new(50.0, 250.0));

        // Verify cooperative decode yields identical result
        let mut yields = 0_usize;
        let coop = pollster::block_on(VectorTile::decode_cooperative(
            id,
            bytes,
            core::time::Duration::ZERO,
            || {
                yields += 1;
                core::future::ready(())
            },
        ))
        .expect("cooperative decode must match sync decode");
        assert!(yields > 0, "zero slice budget must yield cooperatively");
        assert_eq!(coop.layers["buildings"].features.len(), 3);
        assert_eq!(
            coop.layers["buildings"].features[0].bounds,
            poly_feat.bounds
        );
    }

    #[test]
    fn rejects_unsupported_mvt_version_and_truncated_input() {
        let mut bad_ver = Vec::new();
        let mut layer = Vec::new();
        push_tag(&mut layer, 15, WIRE_VARINT);
        push_varint(&mut layer, 99);
        push_len(&mut layer, 1, b"bad");
        push_len(&mut bad_ver, 3, &layer);
        let id = TileId { z: 1, x: 0, y: 0 };
        assert!(VectorTile::decode(id, &bad_ver).is_err());
        assert!(VectorTile::decode(id, &[0x1a, 0xff, 0xff]).is_err());
    }
}
