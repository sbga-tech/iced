use crate::core::alignment;
use crate::core::text::Alignment;
use crate::core::{Rectangle, Size, Transformation, Vector};
use crate::graphics::cache;
use crate::graphics::color;
use crate::graphics::text::cache::{self as text_cache, Cache as BufferCache};
use crate::graphics::text::{Editor, Paragraph, font_system, to_color};
use crate::nudge;

use rustc_hash::FxHashMap;
use std::collections::hash_map;
use std::sync::atomic::{self, AtomicBool, AtomicU64};
use std::sync::{self, Arc, RwLock};

pub use crate::graphics::Text;

pub(crate) static CENTER_TEXT_INK: AtomicBool = AtomicBool::new(false);

const COLOR_MODE: cryoglyph::ColorMode = if color::GAMMA_CORRECTION {
    cryoglyph::ColorMode::Accurate
} else {
    cryoglyph::ColorMode::Web
};

pub type Batch = Vec<Item>;

#[derive(Debug)]
pub enum Item {
    Group {
        transformation: Transformation,
        text: Vec<Text>,
    },
    Cached {
        transformation: Transformation,
        cache: Cache,
    },
}

#[derive(Debug, Clone)]
pub struct Cache {
    id: Id,
    group: cache::Group,
    text: Arc<[Text]>,
    version: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Id(u64);

impl Cache {
    pub fn new(group: cache::Group, text: Vec<Text>) -> Option<Self> {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);

        if text.is_empty() {
            return None;
        }

        Some(Self {
            id: Id(NEXT_ID.fetch_add(1, atomic::Ordering::Relaxed)),
            group,
            text: Arc::from(text),
            version: 0,
        })
    }

    pub fn update(&mut self, text: Vec<Text>) {
        if self.text.is_empty() && text.is_empty() {
            return;
        }

        self.text = Arc::from(text);
        self.version += 1;
    }
}

struct Upload {
    renderer: cryoglyph::TextRenderer,
    buffer_cache: BufferCache,
    transformation: Transformation,
    version: usize,
    group_version: usize,
    text: sync::Weak<[Text]>,
    _atlas: sync::Weak<()>,
}

#[derive(Default)]
pub struct Storage {
    groups: FxHashMap<cache::Group, Group>,
    uploads: FxHashMap<Id, Upload>,
}

struct Group {
    atlas: cryoglyph::TextAtlas,
    version: usize,
    should_trim: bool,
    handle: Arc<()>, // Keeps track of active uploads
}

impl Storage {
    fn get(&self, cache: &Cache) -> Option<(&cryoglyph::TextAtlas, &Upload)> {
        if cache.text.is_empty() {
            return None;
        }

        self.groups
            .get(&cache.group)
            .map(|group| &group.atlas)
            .zip(self.uploads.get(&cache.id))
    }

    fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        viewport: &cryoglyph::Viewport,
        encoder: &mut wgpu::CommandEncoder,
        format: wgpu::TextureFormat,
        state: &cryoglyph::Cache,
        cache: &Cache,
        new_transformation: Transformation,
        bounds: Rectangle,
    ) {
        let group_count = self.groups.len();

        let group = self.groups.entry(cache.group).or_insert_with(|| {
            log::debug!(
                "New text atlas: {:?} (total: {})",
                cache.group,
                group_count + 1
            );

            Group {
                atlas: cryoglyph::TextAtlas::with_color_mode(
                    device, queue, state, format, COLOR_MODE,
                ),
                version: 0,
                should_trim: false,
                handle: Arc::new(()),
            }
        });

        match self.uploads.entry(cache.id) {
            hash_map::Entry::Occupied(entry) => {
                let upload = entry.into_mut();

                if upload.version != cache.version
                    || upload.group_version != group.version
                    || upload.transformation != new_transformation
                {
                    if !cache.text.is_empty() {
                        let _ = prepare(
                            device,
                            queue,
                            viewport,
                            encoder,
                            &mut upload.renderer,
                            &mut group.atlas,
                            &mut upload.buffer_cache,
                            &cache.text,
                            bounds,
                            new_transformation,
                            None,
                        );
                    }

                    // Only trim if glyphs have changed
                    group.should_trim = group.should_trim || upload.version != cache.version;

                    upload.text = Arc::downgrade(&cache.text);
                    upload.version = cache.version;
                    upload.group_version = group.version;
                    upload.transformation = new_transformation;

                    upload.buffer_cache.trim();
                }
            }
            hash_map::Entry::Vacant(entry) => {
                let mut renderer = cryoglyph::TextRenderer::new(
                    &mut group.atlas,
                    device,
                    wgpu::MultisampleState::default(),
                    None,
                );

                let mut buffer_cache = BufferCache::new();

                if !cache.text.is_empty() {
                    let _ = prepare(
                        device,
                        queue,
                        viewport,
                        encoder,
                        &mut renderer,
                        &mut group.atlas,
                        &mut buffer_cache,
                        &cache.text,
                        bounds,
                        new_transformation,
                        None,
                    );
                }

                let _ = entry.insert(Upload {
                    renderer,
                    buffer_cache,
                    transformation: new_transformation,
                    version: 0,
                    group_version: group.version,
                    text: Arc::downgrade(&cache.text),
                    _atlas: Arc::downgrade(&group.handle),
                });

                group.should_trim = cache.group.is_singleton();

                log::debug!(
                    "New text upload: {} (total: {})",
                    cache.id.0,
                    self.uploads.len()
                );
            }
        }
    }

    pub fn trim(&mut self) {
        self.uploads
            .retain(|_id, upload| upload.text.strong_count() > 0);

        self.groups.retain(|id, group| {
            let active_uploads = Arc::weak_count(&group.handle);

            if active_uploads == 0 {
                log::debug!("Dropping text atlas: {id:?}");

                return false;
            }

            if group.should_trim {
                log::trace!("Trimming text atlas: {id:?}");

                group.atlas.trim();
                group.should_trim = false;

                // We only need to worry about glyph fighting
                // when the atlas may be shared by multiple
                // uploads.
                if !id.is_singleton() {
                    log::debug!(
                        "Invalidating text atlas: {id:?} \
                        (uploads: {active_uploads})"
                    );

                    group.version += 1;
                }
            }

            true
        });
    }
}

pub struct Viewport(cryoglyph::Viewport);

impl Viewport {
    pub fn update(&mut self, queue: &wgpu::Queue, resolution: Size<u32>) {
        self.0.update(
            queue,
            cryoglyph::Resolution {
                width: resolution.width,
                height: resolution.height,
            },
        );
    }
}

#[derive(Clone)]
pub struct Pipeline {
    format: wgpu::TextureFormat,
    cache: cryoglyph::Cache,
    atlas: Arc<RwLock<cryoglyph::TextAtlas>>,
}

impl Pipeline {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        let cache = cryoglyph::Cache::new(device);
        let atlas =
            cryoglyph::TextAtlas::with_color_mode(device, queue, &cache, format, COLOR_MODE);

        Pipeline {
            format,
            cache,
            atlas: Arc::new(RwLock::new(atlas)),
        }
    }

    pub fn create_viewport(&self, device: &wgpu::Device) -> Viewport {
        Viewport(cryoglyph::Viewport::new(device, &self.cache))
    }

    pub fn trim(&self) {
        self.atlas.write().expect("Write text atlas").trim();
    }
}

#[derive(Default)]
pub struct State {
    renderers: Vec<cryoglyph::TextRenderer>,
    prepare_layer: usize,
    cache: BufferCache,
    ink_metrics: InkMetrics,
    storage: Storage,
}

impl State {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn prepare(
        &mut self,
        pipeline: &Pipeline,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        viewport: &Viewport,
        encoder: &mut wgpu::CommandEncoder,
        batch: &Batch,
        layer_bounds: Rectangle,
        layer_transformation: Transformation,
    ) {
        let mut atlas = pipeline.atlas.write().expect("Write to text atlas");

        for item in batch {
            match item {
                Item::Group {
                    transformation,
                    text,
                } => {
                    if self.renderers.len() <= self.prepare_layer {
                        self.renderers.push(cryoglyph::TextRenderer::new(
                            &mut atlas,
                            device,
                            wgpu::MultisampleState::default(),
                            None,
                        ));
                    }

                    let renderer = &mut self.renderers[self.prepare_layer];
                    let result = prepare(
                        device,
                        queue,
                        &viewport.0,
                        encoder,
                        renderer,
                        &mut atlas,
                        &mut self.cache,
                        text,
                        layer_bounds * layer_transformation,
                        layer_transformation * *transformation,
                        CENTER_TEXT_INK
                            .load(atomic::Ordering::Relaxed)
                            .then_some(&mut self.ink_metrics),
                    );

                    match result {
                        Ok(()) => {
                            self.prepare_layer += 1;
                        }
                        Err(cryoglyph::PrepareError::AtlasFull) => {
                            // If the atlas cannot grow, then all bets are off.
                            // Instead of panicking, we will just pray that the result
                            // will be somewhat readable...
                        }
                    }
                }
                Item::Cached {
                    transformation,
                    cache,
                } => {
                    self.storage.prepare(
                        device,
                        queue,
                        &viewport.0,
                        encoder,
                        pipeline.format,
                        &pipeline.cache,
                        cache,
                        layer_transformation * *transformation,
                        layer_bounds * layer_transformation,
                    );
                }
            }
        }
    }

    pub fn render<'a>(
        &'a self,
        pipeline: &'a Pipeline,
        viewport: &'a Viewport,
        start: usize,
        batch: &'a Batch,
        bounds: Rectangle<u32>,
        render_pass: &mut wgpu::RenderPass<'a>,
    ) -> usize {
        let atlas = pipeline.atlas.read().expect("Read text atlas");
        let mut layer_count = 0;

        render_pass.set_scissor_rect(bounds.x, bounds.y, bounds.width, bounds.height);

        for item in batch {
            match item {
                Item::Group { .. } => {
                    let renderer = &self.renderers[start + layer_count];

                    renderer
                        .render(&atlas, &viewport.0, render_pass)
                        .expect("Render text");

                    layer_count += 1;
                }
                Item::Cached { cache, .. } => {
                    if let Some((atlas, upload)) = self.storage.get(cache) {
                        upload
                            .renderer
                            .render(atlas, &viewport.0, render_pass)
                            .expect("Render cached text");
                    }
                }
            }
        }

        layer_count
    }

    pub fn trim(&mut self) {
        self.cache.trim();
        self.storage.trim();

        self.prepare_layer = 0;
    }
}

#[derive(Default)]
struct InkMetrics {
    glyphs: FxHashMap<cryoglyph::CacheKey, Option<(i32, i32)>>,
    cap_glyphs: FxHashMap<(cryoglyph::fontdb::ID, cryoglyph::Weight), Option<u16>>,
}

fn is_cjk_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{1100}'..='\u{11FF}'
            | '\u{2E80}'..='\u{2FFF}'
            | '\u{3040}'..='\u{30FF}'
            | '\u{3100}'..='\u{318F}'
            | '\u{31A0}'..='\u{31BF}'
            | '\u{31F0}'..='\u{31FF}'
            | '\u{3400}'..='\u{4DBF}'
            | '\u{4E00}'..='\u{9FFF}'
            | '\u{AC00}'..='\u{D7AF}'
            | '\u{F900}'..='\u{FAFF}'
            | '\u{20000}'..='\u{323AF}'
    )
}

impl InkMetrics {
    fn glyph_ink(
        &mut self,
        fonts: &mut cryoglyph::FontSystem,
        rasterizer: &mut cryoglyph::SwashCache,
        cache_key: cryoglyph::CacheKey,
    ) -> Option<(i32, i32)> {
        *self.glyphs.entry(cache_key).or_insert_with(|| {
            let image = rasterizer.get_image_uncached(fonts, cache_key)?;
            let placement = image.placement;
            (placement.height > 0).then_some((-placement.top, placement.height as i32))
        })
    }

    fn cap_glyph_id(
        &mut self,
        fonts: &mut cryoglyph::FontSystem,
        font_id: cryoglyph::fontdb::ID,
        weight: cryoglyph::Weight,
    ) -> Option<u16> {
        *self.cap_glyphs.entry((font_id, weight)).or_insert_with(|| {
            let font = fonts.get_font(font_id, weight)?;
            let id = font.as_swash().charmap().map('H');
            (id != 0).then_some(id)
        })
    }

    fn center_y(
        &mut self,
        buffer: &cryoglyph::Buffer,
        fonts: &mut cryoglyph::FontSystem,
        rasterizer: &mut cryoglyph::SwashCache,
        x: f32,
        scale: f32,
    ) -> Option<f32> {
        let mut runs = buffer.layout_runs();
        let line = runs.next()?;
        if runs.next().is_some() {
            return None;
        }

        let baseline = (line.line_y * scale).round() as i32;
        let mut optical_top = i32::MAX;
        let mut optical_bottom = i32::MIN;
        let mut ink_top = i32::MAX;
        let mut ink_bottom = i32::MIN;

        for glyph in line.glyphs {
            let glyph_offset = (glyph.y - glyph.y_offset * glyph.font_size) * scale;
            let glyph_baseline = baseline + (glyph_offset + 0.5).floor() as i32;
            let physical = glyph.physical((x, 0.0), scale);
            let slice = line.text.get(glyph.start..glyph.end).unwrap_or("");
            let has_cjk = slice.chars().any(is_cjk_char);
            let has_alnum = !has_cjk && slice.chars().any(char::is_alphanumeric);

            if has_alnum
                && let Some(cap_id) = self.cap_glyph_id(fonts, glyph.font_id, glyph.font_weight)
            {
                let mut cap_key = physical.cache_key;
                cap_key.glyph_id = cap_id;
                cap_key.x_bin = cryoglyph::SubpixelBin::Zero;
                cap_key.y_bin = cryoglyph::SubpixelBin::Zero;
                if let Some((offset, height)) = self.glyph_ink(fonts, rasterizer, cap_key) {
                    let y = glyph_baseline + offset;
                    optical_top = optical_top.min(y);
                    optical_bottom = optical_bottom.max(y + height);
                    continue;
                }
            }

            if let Some((offset, height)) = self.glyph_ink(fonts, rasterizer, physical.cache_key) {
                let y = glyph_baseline + offset;
                if has_cjk || has_alnum {
                    optical_top = optical_top.min(y);
                    optical_bottom = optical_bottom.max(y + height);
                } else {
                    ink_top = ink_top.min(y);
                    ink_bottom = ink_bottom.max(y + height);
                }
            }
        }

        if optical_top < optical_bottom {
            Some((optical_top + optical_bottom) as f32 * 0.5)
        } else if ink_top < ink_bottom {
            Some((ink_top + ink_bottom) as f32 * 0.5)
        } else {
            None
        }
    }
}

fn prepare(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    viewport: &cryoglyph::Viewport,
    encoder: &mut wgpu::CommandEncoder,
    renderer: &mut cryoglyph::TextRenderer,
    atlas: &mut cryoglyph::TextAtlas,
    buffer_cache: &mut BufferCache,
    sections: &[Text],
    layer_bounds: Rectangle,
    layer_transformation: Transformation,
    mut ink_metrics: Option<&mut InkMetrics>,
) -> Result<(), cryoglyph::PrepareError> {
    let mut font_system = font_system().write().expect("Write font system");
    let font_system = font_system.raw();

    enum Allocation {
        Paragraph(Paragraph),
        Editor(Editor),
        Cache(text_cache::KeyHash),
        Raw(Arc<cryoglyph::Buffer>),
    }

    let allocations: Vec<_> = sections
        .iter()
        .map(|section| match section {
            Text::Paragraph { paragraph, .. } => paragraph.upgrade().map(Allocation::Paragraph),
            Text::Editor { editor, .. } => editor.upgrade().map(Allocation::Editor),
            Text::Cached {
                content,
                bounds,
                size,
                line_height,
                font,
                shaping,
                wrapping,
                ellipsis,
                align_x,
                ..
            } => {
                let (key, _) = buffer_cache.allocate(
                    font_system,
                    text_cache::Key {
                        content,
                        size: f32::from(*size),
                        line_height: f32::from(*line_height),
                        font: *font,
                        align_x: *align_x,
                        bounds: Size {
                            width: bounds.width,
                            height: bounds.height,
                        },
                        shaping: *shaping,
                        wrapping: *wrapping,
                        ellipsis: *ellipsis,
                    },
                );

                Some(Allocation::Cache(key))
            }
            Text::Raw { raw, .. } => raw.buffer.upgrade().map(Allocation::Raw),
        })
        .collect();

    let mut rasterizer = cryoglyph::SwashCache::new();
    if let Some(metrics) = &mut ink_metrics
        && metrics.glyphs.len() > 4096
    {
        metrics.glyphs.clear();
    }

    let text_areas = sections
        .iter()
        .zip(allocations.iter())
        .filter_map(|(section, allocation)| {
            let mut center_offset = None;
            let (buffer, hint_factor, position, color, clip_bounds, transformation) = match section
            {
                Text::Paragraph {
                    paragraph: weak,
                    position,
                    color,
                    clip_bounds,
                    transformation,
                    ..
                } => {
                    use crate::core::text::Paragraph as _;

                    let Some(Allocation::Paragraph(paragraph)) = allocation else {
                        return None;
                    };

                    if weak.align_y == alignment::Vertical::Center {
                        center_offset = Some(weak.min_bounds.height / 2.0);
                    }

                    (
                        paragraph.buffer(),
                        paragraph.hint_factor(),
                        *position,
                        *color,
                        *clip_bounds,
                        *transformation,
                    )
                }
                Text::Editor {
                    position,
                    color,
                    clip_bounds,
                    transformation,
                    ..
                } => {
                    use crate::core::text::Editor as _;

                    let Some(Allocation::Editor(editor)) = allocation else {
                        return None;
                    };

                    (
                        editor.buffer(),
                        editor.hint_factor(),
                        *position,
                        *color,
                        *clip_bounds,
                        *transformation,
                    )
                }
                Text::Cached {
                    bounds,
                    align_x,
                    align_y,
                    color,
                    clip_bounds,
                    ..
                } => {
                    let Some(Allocation::Cache(key)) = allocation else {
                        return None;
                    };

                    let entry = buffer_cache.get(key).expect("Get cached buffer");

                    let mut position = bounds.position();

                    position.x = match align_x {
                        Alignment::Default | Alignment::Left | Alignment::Justified => position.x,
                        Alignment::Center => position.x - entry.min_bounds.width / 2.0,
                        Alignment::Right => position.x - entry.min_bounds.width,
                    };

                    position.y = match align_y {
                        alignment::Vertical::Top => position.y,
                        alignment::Vertical::Center => {
                            let offset = entry.min_bounds.height / 2.0;
                            center_offset = Some(offset);
                            position.y - offset
                        }
                        alignment::Vertical::Bottom => position.y - entry.min_bounds.height,
                    };

                    (
                        &entry.buffer,
                        None,
                        position,
                        *color,
                        *clip_bounds,
                        Transformation::IDENTITY,
                    )
                }
                Text::Raw {
                    raw,
                    transformation,
                } => {
                    let Some(Allocation::Raw(buffer)) = allocation else {
                        return None;
                    };

                    (
                        buffer.as_ref(),
                        None,
                        raw.position,
                        raw.color,
                        raw.clip_bounds,
                        *transformation,
                    )
                }
            };

            let clip_bounds = layer_bounds
                .intersection(&(clip_bounds * transformation * layer_transformation))
                .and_then(nudge::snap)?;

            let translation = Vector::new(-buffer.scroll().horizontal, 0.0);

            let mut position = (position + translation) * transformation * layer_transformation;
            let mut scale = transformation.scale_factor() * layer_transformation.scale_factor();

            if let Some(hint_factor) = hint_factor {
                let font_size = (buffer.metrics().font_size / hint_factor).round() as u32;

                position.x = position.x.round()
                    // This is a hack! Empirically and cluelessly derived
                    // It tries to nudge hinted text to improve rasterization
                    + if font_size.is_multiple_of(2) {
                        0.25
                    } else if font_size.is_multiple_of(5) {
                        -0.45 // Deliberately avoid 0.5 to circumvent erratic rounding due to floating precision errors
                    } else {
                        -0.25
                    };

                scale /= hint_factor;
            }

            if let (Some(offset), Some(metrics)) = (center_offset, ink_metrics.as_deref_mut())
                && let Some(center) =
                    metrics.center_y(buffer, font_system, &mut rasterizer, position.x, scale)
            {
                // Cryoglyph truncates the glyph origin separately from the rounded baseline.
                let logical_to_pixels =
                    transformation.scale_factor() * layer_transformation.scale_factor();
                let origin = (position.y + offset * logical_to_pixels - center).round();
                position.y = origin + 0.5_f32.copysign(origin);
            }

            Some(cryoglyph::TextArea {
                text: buffer.layout_runs(),
                left: position.x,
                top: position.y,
                scale,
                bounds: cryoglyph::TextBounds {
                    left: clip_bounds.x as i32,
                    top: clip_bounds.y as i32,
                    right: (clip_bounds.x + clip_bounds.width) as i32,
                    bottom: (clip_bounds.y + clip_bounds.height) as i32,
                },
                default_color: to_color(color),
            })
        })
        .collect::<Vec<_>>();

    renderer.prepare(
        device,
        queue,
        encoder,
        font_system,
        atlas,
        viewport,
        text_areas,
        &mut rasterizer,
    )
}
