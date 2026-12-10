//! The map as [`GpuContent`]: a retained Cherenkov surface of its own, drawn
//! into the host's content texture.
//!
//! The content has two halves. The UI-thread half ([`Host`]) owns everything
//! the map already owned — style, tiles, caches, label placement, the camera
//! and its gestures — plus an engine and a retained surface on the host's
//! device. Each frame, before the content renders, it brings that surface up
//! to date and renders it. The render-thread half ([`MapContent`]) only
//! presents: it copies the surface's texture into the frame the host hands it.
//! The halves meet in [`Shared`], a mailbox of latest values; nothing blocks
//! on it.
//!
//! The camera is state of the retained recording, not a reason to record
//! again: tiles, rasters and the heatmap are placed by transforms that follow
//! the camera signal, so a pan or zoom moves them in place. Only what a
//! camera move changes the *choice* of — label placement, the pins and chrome,
//! and layers crossing a zoom threshold — records again, each in its own
//! region.

#[cfg(target_arch = "wasm32")]
use std::cell::Cell;
use std::{
    cell::RefCell,
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
};

use arc_swap::{ArcSwap, ArcSwapOption};
use cherenkov::{Display, Engine, FrameTime, Surface};
use cherenkov_gpu::{
    Gpu, GpuConfig,
    interop::{SharedDevice, TextureTarget, shader_module},
};
use waterui_graphics::{
    GpuContent, GpuView,
    gpu::{Context, Frame, RedrawHandle, wgpu},
    input::SurfaceInputEvent,
};

#[cfg(target_arch = "wasm32")]
use crate::projection::Camera;
#[cfg(target_arch = "wasm32")]
use crate::render::WasmPrepareOutcome;
use crate::render::{MapScene, Retained};

/// The host's device handles, as `setup` received them.
#[derive(Debug)]
struct Handles {
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
}

/// The content texture's extent and scale, as the last frame saw it.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
struct View {
    pixels: (u32, u32),
    scale: f32,
}

/// The surface's texture and the extent it was rendered at.
#[derive(Debug)]
struct Output {
    texture: wgpu::Texture,
    pixels: (u32, u32),
}

/// Snapshot of the last settled map texture kept behind progressive zoom
/// density-bucket rebuilds on `wasm32` so zooming never flashes or triggers
/// simultaneous multi-tile re-rasterization.
#[cfg(target_arch = "wasm32")]
#[derive(Debug)]
struct Underlay {
    texture: wgpu::Texture,
    pixels: (u32, u32),
    camera: Camera,
    background: [f64; 4],
}

/// The mailbox between the UI-thread half and the render-thread half.
///
/// Every field is the latest value of one fact, written by one side and read
/// by the other.
#[derive(Debug, Default)]
pub struct Shared {
    /// The host's wake, known once the content is set up.
    redraw: ArcSwapOption<RedrawHandle>,
    /// The host's device, replaced when the host rebuilds it.
    device: ArcSwapOption<Handles>,
    /// What the render side last drew into.
    view: ArcSwap<View>,
    /// What the UI side last rendered.
    output: ArcSwapOption<Output>,
    /// Last settled snapshot composited beneath progressive zoom rebuilds.
    #[cfg(target_arch = "wasm32")]
    underlay: ArcSwapOption<Underlay>,
    /// Live camera for transforming the zoom underlay during present.
    #[cfg(target_arch = "wasm32")]
    live_camera: ArcSwapOption<Camera>,
    /// Whether the camera is moving and the next frame is wanted.
    animating: AtomicBool,
    /// Whether map state or the Cherenkov surface changed since the last
    /// render began, so unrelated host frames do not re-render an idle map.
    dirty: AtomicBool,
}

impl Shared {
    /// Wakes an idle host for another frame.
    pub(crate) fn wake(&self) {
        self.dirty.store(true, Ordering::Release);
        self.request_present();
    }

    /// Asks the host to present the latest output without marking the map dirty
    /// for another async render pass.
    fn request_present(&self) {
        if let Some(redraw) = &*self.redraw.load() {
            redraw.request_redraw();
        }
    }

    /// The extent of the surface the UI half last rendered.
    #[cfg(test)]
    pub(crate) fn rendered_pixels(&self) -> Option<(u32, u32)> {
        self.output.load().as_ref().map(|output| output.pixels)
    }
}

/// Lazy pipelines used only when a `wasm32` zoom underlay is active.
#[cfg(target_arch = "wasm32")]
struct UnderlayBlit {
    blend_pipeline: wgpu::RenderPipeline,
    underlay_pipeline: wgpu::RenderPipeline,
    underlay_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    uniform: wgpu::Buffer,
}

#[cfg(target_arch = "wasm32")]
impl UnderlayBlit {
    #[expect(
        clippy::too_many_lines,
        reason = "pipeline descriptor construction is a flat enumeration of WebGPU layout and render state"
    )]
    fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        blit_module: &wgpu::ShaderModule,
        blit_layout: &wgpu::BindGroupLayout,
    ) -> Self {
        let blit_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("map present blend"),
            bind_group_layouts: &[Some(blit_layout)],
            immediate_size: 0,
        });
        let blend_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("map present blend"),
            layout: Some(&blit_pipeline_layout),
            vertex: wgpu::VertexState {
                module: blit_module,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: blit_module,
                entry_point: Some("main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let underlay_module =
            shader_module(device, "map underlay", include_str!("blit_underlay.wgsl"));
        let underlay_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("map underlay"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let underlay_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("map underlay"),
                bind_group_layouts: &[Some(&underlay_layout)],
                immediate_size: 0,
            });
        let underlay_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("map underlay"),
            layout: Some(&underlay_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &underlay_module,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &underlay_module,
                entry_point: Some("main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("map underlay"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("map underlay params"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            blend_pipeline,
            underlay_pipeline,
            underlay_layout,
            sampler,
            uniform,
        }
    }
}

/// The pipeline that draws the surface's texture into the host's.
struct Blit {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    #[cfg(target_arch = "wasm32")]
    module: wgpu::ShaderModule,
    #[cfg(target_arch = "wasm32")]
    format: wgpu::TextureFormat,
    #[cfg(target_arch = "wasm32")]
    underlay: Option<UnderlayBlit>,
}

impl Blit {
    fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let module = shader_module(device, "map present", include_str!("blit.wgsl"));
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("map present"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("map present"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("map present"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        Self {
            pipeline,
            layout,
            #[cfg(target_arch = "wasm32")]
            module,
            #[cfg(target_arch = "wasm32")]
            format,
            #[cfg(target_arch = "wasm32")]
            underlay: None,
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn ensure_underlay(&mut self, device: &wgpu::Device) -> &UnderlayBlit {
        self.underlay.get_or_insert_with(|| {
            UnderlayBlit::new(device, self.format, &self.module, &self.layout)
        })
    }
}

/// Computes `[inv_scale, inv_tx_px, inv_ty_px, 0.0]` mapping live physical
/// pixel coordinates back into `underlay_camera`'s physical pixel space.
#[cfg(target_arch = "wasm32")]
#[expect(
    clippy::cast_possible_truncation,
    reason = "GPU uniform parameters are 32-bit floats"
)]
fn underlay_inverse_params(underlay: Camera, live: Camera, display_scale: f32) -> [f32; 4] {
    let scale = (live.zoom - underlay.zoom).exp2();
    let inv_scale = 1.0 / scale.max(f64::EPSILON);
    let source_center = underlay.coordinate_point(underlay.region.center);
    let target_source_center = live.coordinate_point(underlay.region.center);
    let tx = scale.mul_add(-source_center.0, target_source_center.0);
    let ty = scale.mul_add(-source_center.1, target_source_center.1);
    let scale_px = f64::from(display_scale);
    [
        inv_scale as f32,
        (-tx * inv_scale * scale_px) as f32,
        (-ty * inv_scale * scale_px) as f32,
        0.0,
    ]
}

/// The render-thread half: presents the surface's texture.
struct MapContent {
    shared: Arc<Shared>,
    blit: Option<Blit>,
}

impl GpuContent for MapContent {
    type Params = ();

    fn setup(&mut self, gpu: &Context<'_>) {
        // Defer `Blit` shader/pipeline compilation until the first rendered
        // map texture is ready so the host's initial animation frame pays
        // zero synchronous WebGPU pipeline setup cost.
        self.blit = None;
        self.shared
            .redraw
            .store(Some(Arc::new(gpu.redraw().clone())));
        self.shared.device.store(Some(Arc::new(Handles {
            instance: gpu.instance().clone(),
            adapter: gpu.adapter().clone(),
            device: gpu.device().clone(),
            queue: gpu.queue().clone(),
        })));
    }

    #[expect(
        clippy::too_many_lines,
        reason = "present pass handles optional wasm32 underlay composition alongside the main surface blit"
    )]
    fn render(&mut self, frame: &mut Frame<'_>) {
        let view = View {
            pixels: (frame.width(), frame.height()),
            scale: frame.scale(),
        };
        if **self.shared.view.load() != view {
            // The UI half sizes its surface from this, so it needs another
            // frame to catch up.
            self.shared.view.store(Arc::new(view));
            frame.request_redraw();
        }
        let output = self.shared.output.load();
        let output = output.as_deref().filter(|o| o.pixels == view.pixels);
        if let Some(output) = output {
            assert_eq!(
                output.texture.format(),
                frame.format(),
                "the map surface and the content texture must share the working format"
            );
        }

        #[cfg(target_arch = "wasm32")]
        let underlay = self.shared.underlay.load();
        #[cfg(target_arch = "wasm32")]
        let live_camera = self.shared.live_camera.load();
        #[cfg(target_arch = "wasm32")]
        let active_underlay = underlay
            .as_deref()
            .filter(|u| u.pixels == view.pixels && u.texture.format() == frame.format())
            .zip(live_camera.as_deref());

        #[cfg(target_arch = "wasm32")]
        let needs_blit = output.is_some() || active_underlay.is_some();
        #[cfg(not(target_arch = "wasm32"))]
        let needs_blit = output.is_some();

        if needs_blit {
            self.blit
                .get_or_insert_with(|| Blit::new(frame.device(), frame.format()));
        }

        #[cfg(target_arch = "wasm32")]
        let clear_color = active_underlay.map_or(wgpu::Color::TRANSPARENT, |(u, _)| wgpu::Color {
            r: u.background[0],
            g: u.background[1],
            b: u.background[2],
            a: u.background[3],
        });
        #[cfg(not(target_arch = "wasm32"))]
        let clear_color = wgpu::Color::TRANSPARENT;

        #[cfg(target_arch = "wasm32")]
        if let Some((u, live)) = active_underlay {
            let params = underlay_inverse_params(u.camera, *live, view.scale);
            let ub = self
                .blit
                .as_mut()
                .expect("blit initialized when underlay active")
                .ensure_underlay(frame.device());
            let mut bytes = [0_u8; 16];
            for (slot, value) in params.iter().enumerate() {
                bytes[slot * 4..(slot + 1) * 4].copy_from_slice(&value.to_le_bytes());
            }
            frame.queue().write_buffer(&ub.uniform, 0, &bytes);
        }

        let mut encoder = frame
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("map present"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("map present"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: frame.view(),
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_color),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });

            #[cfg(target_arch = "wasm32")]
            let has_underlay = if let Some((u, _)) = active_underlay {
                let ub = self
                    .blit
                    .as_ref()
                    .and_then(|b| b.underlay.as_ref())
                    .expect("underlay blit initialized above");
                let u_view = u
                    .texture
                    .create_view(&wgpu::TextureViewDescriptor::default());
                let u_bind = frame
                    .device()
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("map underlay"),
                        layout: &ub.underlay_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::TextureView(&u_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::Sampler(&ub.sampler),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: ub.uniform.as_entire_binding(),
                            },
                        ],
                    });
                pass.set_pipeline(&ub.underlay_pipeline);
                pass.set_bind_group(0, &u_bind, &[]);
                pass.draw(0..3, 0..1);
                true
            } else {
                false
            };

            // Until the UI half has rendered at this extent the frame is clear.
            if let Some(output) = output {
                let blit = self
                    .blit
                    .as_ref()
                    .expect("blit initialized when output present");
                let source = output
                    .texture
                    .create_view(&wgpu::TextureViewDescriptor::default());
                let bind_group = frame
                    .device()
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("map present"),
                        layout: &blit.layout,
                        entries: &[wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&source),
                        }],
                    });
                #[cfg(target_arch = "wasm32")]
                let pipeline = if has_underlay {
                    &blit
                        .underlay
                        .as_ref()
                        .expect("underlay blit initialized above")
                        .blend_pipeline
                } else {
                    &blit.pipeline
                };
                #[cfg(not(target_arch = "wasm32"))]
                let pipeline = &blit.pipeline;
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.draw(0..3, 0..1);
            }
        }
        frame.queue().submit([encoder.finish()]);
        if self.shared.animating.load(Ordering::Relaxed) {
            frame.request_redraw();
        }
    }
}

/// The engine and retained surface on the host's current device.
struct Drawing {
    device: Arc<Handles>,
    engine: Engine<Gpu>,
    retained: Retained<Gpu>,
    textures: mpsc::Receiver<wgpu::Texture>,
    texture: Option<wgpu::Texture>,
    view: View,
    #[cfg(target_arch = "wasm32")]
    last_rendered_camera: Option<Camera>,
    #[cfg(target_arch = "wasm32")]
    copy_blit: Option<Blit>,
    #[cfg(target_arch = "wasm32")]
    underlay_texture: Option<(wgpu::Texture, (u32, u32), wgpu::TextureFormat)>,
}

impl Drawing {
    fn gpu_config(device: &Handles) -> GpuConfig {
        GpuConfig {
            device: Some(SharedDevice {
                instance: device.instance.clone(),
                adapter: device.adapter.clone(),
                device: device.device.clone(),
                queue: device.queue.clone(),
            }),
            ..GpuConfig::default()
        }
    }

    fn finish(
        device: Arc<Handles>,
        engine: Engine<Gpu>,
        surface: Surface<Gpu>,
        textures: mpsc::Receiver<wgpu::Texture>,
        view: View,
    ) -> Self {
        let texture = textures
            .try_recv()
            .expect("a texture target publishes its texture when its surface opens");
        Self {
            device,
            engine,
            retained: Retained::new(surface),
            textures,
            texture: Some(texture),
            view,
            #[cfg(target_arch = "wasm32")]
            last_rendered_camera: None,
            #[cfg(target_arch = "wasm32")]
            copy_blit: None,
            #[cfg(target_arch = "wasm32")]
            underlay_texture: None,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn new(device: Arc<Handles>, view: View, shared: Arc<Shared>) -> Self {
        let engine = Engine::<Gpu>::new(Self::gpu_config(&device))
            .expect("the map engine must start on the host's device");
        let (target, textures) = TextureTarget::new(view.pixels);
        let surface: Surface<Gpu> = engine
            .surface(target, move || shared.wake())
            .expect("the map surface must open on the host's device");
        Self::finish(device, engine, surface, textures, view)
    }

    #[cfg(target_arch = "wasm32")]
    #[expect(
        clippy::future_not_send,
        reason = "wasm32 is single-threaded and the browser engine's futures run on the page's event loop"
    )]
    async fn new_async(device: Arc<Handles>, view: View, shared: Arc<Shared>) -> Self {
        let engine = Engine::<Gpu>::new(Self::gpu_config(&device))
            .await
            .expect("the map engine must start on the host's device");
        let (target, textures) = TextureTarget::new(view.pixels);
        let surface: Surface<Gpu> = engine
            .surface(target, move || shared.wake())
            .await
            .expect("the map surface must open on the host's device");
        Self::finish(device, engine, surface, textures, view)
    }

    /// Resizes and updates the retained surface for `view`, returning whether
    /// the camera is still moving.
    #[cfg(not(target_arch = "wasm32"))]
    fn prepare(&mut self, scene: &mut MapScene, view: View) -> bool {
        if self.view != view {
            if self.view.pixels != view.pixels {
                self.retained
                    .surface()
                    .resize(view.pixels)
                    .expect("the map surface must resize with its content");
            }
            self.view = view;
        }
        self.retained
            .surface()
            .display(Display {
                scale: f64::from(view.scale),
                headroom: 1.0,
            })
            .expect("the map surface must accept its display scale");
        self.retained
            .update(&self.engine, scene, view.pixels, view.scale)
    }

    #[cfg(target_arch = "wasm32")]
    fn prepare_wasm(&mut self, scene: &mut MapScene, view: View) -> WasmPrepareOutcome {
        if self.view != view {
            if self.view.pixels != view.pixels {
                self.retained
                    .surface()
                    .resize(view.pixels)
                    .expect("the map surface must resize with its content");
                self.last_rendered_camera = None;
            }
            self.view = view;
        }
        self.retained
            .surface()
            .display(Display {
                scale: f64::from(view.scale),
                headroom: 1.0,
            })
            .expect("the map surface must accept its display scale");
        self.retained
            .update_wasm(&self.engine, scene, view.pixels, view.scale)
    }

    /// Snapshots the last rendered surface texture into an underlay texture on
    /// the GPU so zoom density-bucket rebuilds composite smoothly over it.
    #[cfg(target_arch = "wasm32")]
    fn capture_underlay(&mut self, shared: &Shared, background: [f64; 4]) {
        let Some(prev_camera) = self.last_rendered_camera else {
            return;
        };
        let Some(source_tex) = self.texture.as_ref() else {
            return;
        };
        let pixels = self.view.pixels;
        let format = source_tex.format();
        if source_tex.width() != pixels.0 || source_tex.height() != pixels.1 {
            return;
        }
        let needs_alloc = self
            .underlay_texture
            .as_ref()
            .is_none_or(|(_, size, fmt)| *size != pixels || *fmt != format);
        if needs_alloc {
            let tex = self.device.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("map zoom underlay"),
                size: wgpu::Extent3d {
                    width: pixels.0,
                    height: pixels.1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            self.underlay_texture = Some((tex, pixels, format));
        }
        let (dest_tex, _, _) = self
            .underlay_texture
            .as_ref()
            .expect("underlay texture allocated above");
        let mut encoder =
            self.device
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("map underlay capture"),
                });
        if source_tex.usage().contains(wgpu::TextureUsages::COPY_SRC) {
            encoder.copy_texture_to_texture(
                source_tex.as_image_copy(),
                dest_tex.as_image_copy(),
                wgpu::Extent3d {
                    width: pixels.0,
                    height: pixels.1,
                    depth_or_array_layers: 1,
                },
            );
        } else {
            let blit = self
                .copy_blit
                .get_or_insert_with(|| Blit::new(&self.device.device, format));
            let src_view = source_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let dst_view = dest_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let bind_group = self
                .device
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("map underlay capture"),
                    layout: &blit.layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&src_view),
                    }],
                });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("map underlay capture"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &dst_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&blit.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        self.device.queue.submit([encoder.finish()]);
        shared.underlay.store(Some(Arc::new(Underlay {
            texture: dest_tex.clone(),
            pixels,
            camera: prev_camera,
            background,
        })));
    }

    /// Publishes the latest rendered surface texture and animation state into
    /// `shared`.
    fn publish(&mut self, shared: &Shared, pixels: (u32, u32), animating: bool) {
        while let Ok(texture) = self.textures.try_recv() {
            self.texture = Some(texture);
        }
        let texture = self
            .texture
            .clone()
            .expect("a rendered surface has a texture");
        shared
            .output
            .store(Some(Arc::new(Output { texture, pixels })));
        shared.animating.store(animating, Ordering::Relaxed);
    }
}

/// The UI-thread half: the map's state and, once the host's device is known,
/// its drawing.
#[cfg(not(target_arch = "wasm32"))]
struct Host {
    shared: Arc<Shared>,
    scene: Rc<RefCell<MapScene>>,
    drawing: Option<Drawing>,
}

#[cfg(not(target_arch = "wasm32"))]
impl Host {
    fn needs_render(&self, device: &Arc<Handles>, view: View) -> bool {
        self.shared.dirty.load(Ordering::Acquire)
            || self.shared.animating.load(Ordering::Relaxed)
            || self
                .drawing
                .as_ref()
                .is_none_or(|drawing| !Arc::ptr_eq(&drawing.device, device) || drawing.view != view)
    }

    /// Brings the surface up to date for this frame and renders it when map
    /// state, camera motion, device handles, or viewport changed.
    fn drive(&mut self) {
        let Some(device) = self.shared.device.load_full() else {
            return;
        };
        let view = **self.shared.view.load();
        if view.pixels.0 == 0 || view.pixels.1 == 0 {
            return;
        }
        if !self.needs_render(&device, view) {
            return;
        }
        let drawing = match self.drawing.take() {
            Some(drawing) if Arc::ptr_eq(&drawing.device, &device) => drawing,
            // A device the host replaced took the old engine's resources with
            // it: forget them, and draw again on the new one.
            previous => {
                if previous.is_some() {
                    self.scene.borrow_mut().engine_replaced();
                }
                Drawing::new(device, view, Arc::clone(&self.shared))
            }
        };
        let drawing = self.drawing.insert(drawing);
        self.shared.dirty.store(false, Ordering::Release);
        let animating = drawing.prepare(&mut self.scene.borrow_mut(), view);
        let next = drawing
            .engine
            .render(FrameTime::now())
            .expect("the map surface must render");
        drawing.publish(
            &self.shared,
            view.pixels,
            animating || !matches!(next, cherenkov::Next::Idle),
        );
    }
}

/// The UI-thread half on `wasm32`, where Cherenkov's engine initialization,
/// surface creation and frame render return futures driven on the browser event
/// loop.
#[cfg(target_arch = "wasm32")]
struct Host {
    shared: Arc<Shared>,
    scene: Rc<RefCell<MapScene>>,
    drawing: RefCell<Option<Drawing>>,
    in_flight: Cell<bool>,
    pending: Cell<bool>,
}

#[cfg(target_arch = "wasm32")]
impl Host {
    fn needs_render(&self, device: &Arc<Handles>, view: View) -> bool {
        self.shared.dirty.load(Ordering::Acquire)
            || self.shared.animating.load(Ordering::Relaxed)
            || self
                .drawing
                .borrow()
                .as_ref()
                .is_none_or(|drawing| !Arc::ptr_eq(&drawing.device, device) || drawing.view != view)
    }

    /// Brings the surface up to date for this frame and renders it asynchronously
    /// without overlapping browser engine operations.
    fn drive(self: &Rc<Self>) {
        if self.in_flight.get() {
            self.pending.set(true);
            return;
        }
        let Some(device) = self.shared.device.load_full() else {
            return;
        };
        let view = **self.shared.view.load();
        if view.pixels.0 == 0 || view.pixels.1 == 0 {
            return;
        }
        if !self.needs_render(&device, view) {
            return;
        }
        self.in_flight.set(true);
        let drawing = self.drawing.borrow_mut().take();
        let weak = Rc::downgrade(self);
        wasm_bindgen_futures::spawn_local(async move {
            // Yield a macrotask so the map's Cherenkov engine setup, retained
            // surface preparation, and GPU render never stack onto outer
            // Hydrolysis's requestAnimationFrame macrotask.
            crate::wasm_yield_macrotask().await;
            Self::run_async(weak, drawing).await;
        });
    }

    #[expect(
        clippy::future_not_send,
        reason = "wasm32 is single-threaded and the browser engine's futures run on the page's event loop"
    )]
    async fn run_async(weak: std::rc::Weak<Self>, mut drawing: Option<Drawing>) {
        loop {
            let Some(host) = weak.upgrade() else {
                return;
            };
            host.pending.set(false);
            let device = host.shared.device.load_full();
            let view = **host.shared.view.load();
            let shared = Arc::clone(&host.shared);
            let scene = Rc::clone(&host.scene);
            drop(host);

            if let Some(device) = device
                && view.pixels.0 > 0
                && view.pixels.1 > 0
            {
                let mut current = match drawing.take() {
                    Some(existing) if Arc::ptr_eq(&existing.device, &device) => existing,
                    // A device the host replaced took the old engine's
                    // resources with it: forget them, and draw again on the new
                    // one.
                    previous => {
                        if previous.is_some() {
                            scene.borrow_mut().engine_replaced();
                        }
                        shared.underlay.store(None);
                        drop(previous);
                        Drawing::new_async(device, view, Arc::clone(&shared)).await
                    }
                };
                if weak.strong_count() == 0 {
                    return;
                }
                if shared
                    .device
                    .load_full()
                    .is_some_and(|latest| !Arc::ptr_eq(&current.device, &latest))
                {
                    drawing = Some(current);
                    continue;
                }
                let latest_view = **shared.view.load();
                let view = if latest_view.pixels.0 > 0 && latest_view.pixels.1 > 0 {
                    latest_view
                } else {
                    view
                };
                // Clear before preparing/rendering so any wake arriving during
                // `render().await` triggers a follow-up pass.
                shared.dirty.store(false, Ordering::Release);
                let outcome = current.prepare_wasm(&mut scene.borrow_mut(), view);
                shared.live_camera.store(outcome.camera.map(Arc::new));
                if outcome.capture_underlay {
                    current.capture_underlay(&shared, outcome.background);
                } else if !outcome.underlay_active {
                    shared.underlay.store(None);
                }
                let next = current
                    .engine
                    .render(FrameTime::now())
                    .await
                    .expect("the map surface must render");
                if weak.strong_count() == 0 {
                    return;
                }
                if !outcome.underlay_active {
                    current.last_rendered_camera = outcome.camera;
                }
                current.publish(
                    &shared,
                    view.pixels,
                    outcome.animating || !matches!(next, cherenkov::Next::Idle),
                );
                shared.request_present();
                drawing = Some(current);
            }

            let Some(host) = weak.upgrade() else {
                return;
            };
            let device_or_view_changed = drawing.as_ref().is_some_and(|current| {
                let latest_view = **host.shared.view.load();
                let view_changed = latest_view.pixels.0 > 0
                    && latest_view.pixels.1 > 0
                    && latest_view != current.view;
                let device_changed = host
                    .shared
                    .device
                    .load_full()
                    .is_some_and(|latest| !Arc::ptr_eq(&current.device, &latest));
                view_changed || device_changed
            });
            let rerun = host.shared.dirty.load(Ordering::Acquire)
                || device_or_view_changed
                || (host.pending.replace(false) && host.shared.animating.load(Ordering::Relaxed));
            *host.drawing.borrow_mut() = drawing;
            host.in_flight.set(false);
            if rerun {
                // Defer the follow-up render to the next browser animation
                // frame rather than chaining multiple renders in one microtask
                // checkpoint.
                host.shared.request_present();
            }
            return;
        }
    }
}

/// `scene` as a view drawn by [`GpuContent`].
pub fn view(scene: MapScene) -> GpuView<impl GpuContent<Params = ()>> {
    let shared = scene.shared();
    let interactive = scene.wants_input_events();
    let scene = Rc::new(RefCell::new(scene));
    #[cfg(not(target_arch = "wasm32"))]
    let on_frame = {
        let host = RefCell::new(Host {
            shared: Arc::clone(&shared),
            scene: Rc::clone(&scene),
            drawing: None,
        });
        move || host.borrow_mut().drive()
    };
    #[cfg(target_arch = "wasm32")]
    let on_frame = {
        let host = Rc::new(Host {
            shared: Arc::clone(&shared),
            scene: Rc::clone(&scene),
            drawing: RefCell::new(None),
            in_flight: Cell::new(false),
            pending: Cell::new(false),
        });
        move || host.drive()
    };
    let view = GpuView::new(MapContent { shared, blit: None }).on_frame(on_frame);
    if interactive {
        view.on_input(move |event: &SurfaceInputEvent| scene.borrow_mut().input(event))
    } else {
        view
    }
}
