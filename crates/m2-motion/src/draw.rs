//! GPU-independent 2D draw list with zero per-frame allocations in steady state.
//!
//! [`DrawList`] stores all geometry in two flat contiguous buffers (`vertices` and `indices`)
//! referenced by range inside each [`DrawCommand`]. Calling [`DrawList::clear`] resets the lengths
//! to zero while preserving allocated capacities so subsequent frames perform zero heap
//! allocations once warmed up.

/// Axis-aligned 2D rectangle in motion world/screen space (also used for clip rects and UI
/// hit-test bounds).
///
/// `Copy` because it consists of four `f32` coordinates.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct Rect2D {
    /// Minimum X coordinate.
    pub left: f32,
    /// Minimum Y coordinate.
    pub top: f32,
    /// Maximum X coordinate.
    pub right: f32,
    /// Maximum Y coordinate.
    pub bottom: f32,
}

impl Rect2D {
    /// Constructs a rectangle from its four edges.
    #[inline]
    pub const fn new(left: f32, top: f32, right: f32, bottom: f32) -> Self {
        Self {
            left,
            top,
            right,
            bottom,
        }
    }

    /// Returns rectangle width (`right - left`).
    #[inline]
    pub fn width(self) -> f32 {
        self.right - self.left
    }

    /// Returns rectangle height (`bottom - top`).
    #[inline]
    pub fn height(self) -> f32 {
        self.bottom - self.top
    }

    /// Returns `true` if `(x, y)` lies inside `[left, right] x [top, bottom]`.
    #[inline]
    pub fn contains_point(self, x: f32, y: f32) -> bool {
        x >= self.left && x <= self.right && y >= self.top && y <= self.bottom
    }

    /// Computes the intersection of two rectangles, returning `None` if disjoint.
    #[inline]
    pub fn intersect(self, other: Self) -> Option<Self> {
        let left = self.left.max(other.left);
        let top = self.top.max(other.top);
        let right = self.right.min(other.right);
        let bottom = self.bottom.min(other.bottom);
        if left <= right && top <= bottom {
            Some(Self {
                left,
                top,
                right,
                bottom,
            })
        } else {
            None
        }
    }
}

/// GPU-agnostic 2D vertex emitted into [`DrawList::vertices`].
///
/// `Copy` because it is a compact 32-byte POD vertex ready for direct upload to any GPU backend.
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct Vertex2D {
    /// Position in motion coordinate space (`[x, y]`).
    pub pos: [f32; 2],
    /// Normalized texture atlas coordinates (`[u, v]`, clamped to `[0.0, 1.0]`).
    pub uv: [f32; 2],
    /// Multiplicative RGBA color in `[0.0, 2.0]` (M2LIB 2x color modulation, where `1.0` is neutral).
    pub color: [f32; 4],
}

/// Blend mode decoded from M2LIB `content.bm` (`sub_1405140a0`).
///
/// In M2LIB PSB v4, `bm` encodes:
/// - `bm & 0x0f`: blend operation (`0` = normal, `1` = add, `2` = subtract/extended, `3` = multiply,
///   `4` = screen).
/// - `bm & 0x10`: 2x color-modulation flag (`0x808080ff` neutral white vs `0xffffffff`).
/// - `bm & 0x100`: E-mote extended/premultiplied composite flag (e.g. `272 = 0x110`, `274 = 0x112`,
///   `280 = 0x118`).
///
/// `Copy` because it is a small tagged value.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum BlendMode {
    /// Standard alpha blending (`bm & 0x0f == 0`, including `0`, `16`, `272`).
    Normal,
    /// Additive blending (`bm & 0x0f == 1`, including `1`, `17`).
    Add,
    /// Multiplicative blending (`bm & 0x0f == 3`, including `3`, `19`, and E-mote `274`).
    Multiply,
    /// Screen blending (`bm & 0x0f == 4`, including `4`, `20`, and E-mote `280`).
    Screen,
    /// Subtractive blending (`bm & 0x0f == 2` without `0x100`).
    Subtract,
    /// Mask/clip draw pass (stencil or alpha mask write).
    Mask,
    /// Unrecognised raw M2LIB `bm` value, preserved so callers can inspect or log it.
    Unknown(u16),
}

impl BlendMode {
    /// Decodes a raw M2LIB `content.bm` integer into a [`BlendMode`].
    #[inline]
    pub const fn from_raw(raw: u16) -> Self {
        let is_extended = (raw & 0x100) != 0;
        match (is_extended, raw & 0x0f) {
            (false, 0) => Self::Normal,
            (false, 1) => Self::Add,
            (false, 2) => Self::Subtract,
            (false, 3) => Self::Multiply,
            (false, 4) => Self::Screen,
            // E-mote extended composite blend modes (`0x110` normal, `0x112` multiply, `0x118` screen).
            (true, 0) => Self::Normal,
            (true, 2) => Self::Multiply,
            (true, 8) => Self::Screen,
            _ => Self::Unknown(raw),
        }
    }

    /// Returns `true` if raw `bm` uses M2LIB's 2x color modulation scale (`0x80` = 1.0).
    #[inline]
    pub const fn raw_uses_2x_color(raw: u16) -> bool {
        (raw & 0xf0) != 0
    }
}

/// Stencil / alpha masking operation attached to a [`DrawCommand`].
///
/// `Copy` because it is a fieldless enum.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum MaskOp {
    /// Ordinary unmasked draw call (or inherits the active stencil scope when inside one).
    None,
    /// Draws geometry into the active mask buffer only (stencil write, color writes disabled).
    PushMask,
    /// Opens a color+stencil mask scope: geometry draws visible color AND writes the stencil
    /// reference where `alpha >= threshold` (used by E-mote `Obj(WriteMask)` and parents of
    /// `StencilComposite(UseMask)` layers such as `all_parts/タイムライン構造`).
    PushColorMask,
    /// Switches the active mask scope to stencil-test mode (`reference <= stencil_buffer`) so
    /// subsequent geometry is clipped strictly inside the pushed mask silhouette.
    UseMask,
    /// Pops the most recently pushed mask scope (emits no geometry when `index_count == 0`).
    PopMask,
}

/// Distinguishes a simple 4-vertex quad from an arbitrary triangulated mesh.
///
/// `Copy` because it is a fieldless enum.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum DrawPrimitive {
    /// Two-triangle quad (`4` vertices, `6` indices).
    Quad,
    /// Pre-triangulated E-mote/icon mesh or subdivided Bezier FFD grid.
    Mesh,
    /// Mask state transition command without geometry (such as [`MaskOp::PopMask`]).
    StateOnly,
}

/// One Z-ordered draw call referencing slices inside [`DrawList::vertices`] and
/// [`DrawList::indices`].
///
/// `Copy` because all fields are compact scalars and indices (zero heap allocations per command).
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct DrawCommand {
    /// Primitive kind (`Quad`, `Mesh`, or `StateOnly`).
    pub primitive: DrawPrimitive,
    /// Start index into [`DrawList::vertices`].
    pub vertex_start: u32,
    /// Number of vertices in [`DrawList::vertices`].
    pub vertex_count: u32,
    /// Start index into [`DrawList::indices`].
    pub index_start: u32,
    /// Number of triangle-list indices in [`DrawList::indices`] (always a multiple of 3).
    pub index_count: u32,
    /// Index into [`crate::MotionData::atlases`] (matches `m2-media` atlas order).
    pub atlas_index: usize,
    /// GPU blend mode for this draw call.
    pub blend: BlendMode,
    /// Additive RGBA color offset (`[r, g, b, a]`, `[0.0; 4]` when unused).
    pub color_add: [f32; 4],
    /// Stencil/alpha mask operation for this draw call.
    pub mask_op: MaskOp,
    /// Optional stencil wipe alpha remap `[scale, offset]` for `LayerType::StencilComposite`
    /// (`sgre_steam.exe` `sub_14050cea0` / `sub_14050bf90`), evaluated as
    /// `clamp(tex.a * scale + offset, 0.0, 1.0)`.
    pub mask_wipe: Option<[f32; 2]>,
    /// Optional active scissor/clip rectangle from an ancestor `LayerType::Clip` layer.
    pub clip_rect: Option<Rect2D>,
    /// Evaluated world Z depth (`world_pos[2]`, `sgre_steam.exe` `sub_14050bf90` `field_28`).
    pub z: f32,
}

/// Reusable, GPU-independent 2D draw list populated by [`crate::MotionPlayer::evaluate`].
///
/// All vertex and index storage lives in flat `Vec`s so emitting commands performs zero
/// per-command allocations and zero per-frame allocations after the first frame once capacity
/// stabilizes.
#[derive(Debug, Default)]
pub struct DrawList {
    // Flat vertex buffer reused across frames via `clear()`.
    vertices: Vec<Vertex2D>,
    // Flat triangle-list index buffer (indices are local to `DrawList::vertices`) reused via `clear()`.
    indices: Vec<u32>,
    // Ordered list of Z-sorted draw commands reused via `clear()`.
    commands: Vec<DrawCommand>,
}

impl DrawList {
    /// Creates an empty [`DrawList`].
    #[inline]
    pub const fn new() -> Self {
        Self {
            vertices: Vec::new(),
            indices: Vec::new(),
            commands: Vec::new(),
        }
    }

    /// Creates an empty [`DrawList`] with preallocated capacities to avoid early reallocations.
    pub fn with_capacity(vertices: usize, indices: usize, commands: usize) -> Self {
        Self {
            // Preallocated once by caller to avoid initial growth reallocations on hot frames.
            vertices: Vec::with_capacity(vertices),
            indices: Vec::with_capacity(indices),
            commands: Vec::with_capacity(commands),
        }
    }

    /// Clears all vertices, indices, and commands while retaining allocated capacities.
    #[inline]
    pub fn clear(&mut self) {
        self.vertices.clear();
        self.indices.clear();
        self.commands.clear();
    }

    /// Returns all emitted vertices in flat layout.
    #[inline]
    pub fn vertices(&self) -> &[Vertex2D] {
        &self.vertices
    }

    /// Returns all emitted triangle-list indices (indexing directly into [`Self::vertices`]).
    #[inline]
    pub fn indices(&self) -> &[u32] {
        &self.indices
    }

    /// Returns all Z-ordered draw commands.
    #[inline]
    pub fn commands(&self) -> &[DrawCommand] {
        &self.commands
    }

    /// Returns the total number of triangles across all commands (`indices().len() / 3`).
    #[inline]
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Returns `true` if no draw commands have been emitted.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.commands.is_empty()
    }

    /// Returns the currently allocated capacities `(vertices, indices, commands)`.
    #[inline]
    pub fn capacities(&self) -> (usize, usize, usize) {
        (
            self.vertices.capacity(),
            self.indices.capacity(),
            self.commands.capacity(),
        )
    }

    /// Appends a 4-vertex quad (top-left, top-right, bottom-right, bottom-left) as two triangles.
    #[allow(clippy::too_many_arguments)]
    pub fn push_quad(
        &mut self,
        quad: [Vertex2D; 4],
        atlas_index: usize,
        blend: BlendMode,
        color_add: [f32; 4],
        mask_op: MaskOp,
        clip_rect: Option<Rect2D>,
    ) {
        let vertex_start = self.vertices.len() as u32;
        let index_start = self.indices.len() as u32;
        self.vertices.extend_from_slice(&quad);
        self.indices.extend_from_slice(&[
            vertex_start,
            vertex_start + 1,
            vertex_start + 2,
            vertex_start,
            vertex_start + 2,
            vertex_start + 3,
        ]);
        self.commands.push(DrawCommand {
            primitive: DrawPrimitive::Quad,
            vertex_start,
            vertex_count: 4,
            index_start,
            index_count: 6,
            atlas_index,
            blend,
            color_add,
            mask_op,
            mask_wipe: None,
            clip_rect,
            z: 0.0,
        });
    }

    /// Appends an arbitrary indexed triangle-list mesh. `local_indices` are relative to `0..verts.len()`.
    #[allow(clippy::too_many_arguments)]
    pub fn push_mesh(
        &mut self,
        verts: &[Vertex2D],
        local_indices: &[u32],
        atlas_index: usize,
        blend: BlendMode,
        color_add: [f32; 4],
        mask_op: MaskOp,
        clip_rect: Option<Rect2D>,
    ) {
        if verts.is_empty() || local_indices.is_empty() {
            return;
        }
        let vertex_start = self.vertices.len() as u32;
        let index_start = self.indices.len() as u32;
        self.vertices.extend_from_slice(verts);
        self.indices.reserve(local_indices.len());
        for &idx in local_indices {
            self.indices.push(vertex_start + idx);
        }
        self.commands.push(DrawCommand {
            primitive: DrawPrimitive::Mesh,
            vertex_start,
            vertex_count: verts.len() as u32,
            index_start,
            index_count: local_indices.len() as u32,
            atlas_index,
            blend,
            color_add,
            mask_op,
            mask_wipe: None,
            clip_rect,
            z: 0.0,
        });
    }

    /// Appends a geometry-free mask state command (such as [`MaskOp::PopMask`]).
    #[inline]
    pub fn push_mask_op(&mut self, mask_op: MaskOp) {
        self.commands.push(DrawCommand {
            primitive: DrawPrimitive::StateOnly,
            vertex_start: self.vertices.len() as u32,
            vertex_count: 0,
            index_start: self.indices.len() as u32,
            index_count: 0,
            atlas_index: 0,
            blend: BlendMode::Normal,
            color_add: [0.0; 4],
            mask_op,
            mask_wipe: None,
            clip_rect: None,
            z: 0.0,
        });
    }

    /// Removes the `StateOnly` command at `idx` (used to unwrap a `PushColorMask` scope whose
    /// `UseMask` section emitted zero commands so outer Z-sorting can freely interleave its
    /// contents with sibling submotions).
    #[inline]
    pub(crate) fn remove_state_only_at(&mut self, idx: usize) {
        if idx < self.commands.len() && self.commands[idx].primitive == DrawPrimitive::StateOnly {
            self.commands.remove(idx);
        }
    }

    /// Sets the world Z depth on the most recently pushed [`DrawCommand`].
    #[inline]
    pub(crate) fn set_last_z(&mut self, z: f32) {
        if let Some(cmd) = self.commands.last_mut() {
            cmd.z = z;
        }
    }

    /// Sets the stencil wipe `[scale, offset]` remap on the most recently pushed [`DrawCommand`].
    #[inline]
    pub(crate) fn set_last_mask_wipe(&mut self, mask_wipe: Option<[f32; 2]>) {
        if let Some(cmd) = self.commands.last_mut() {
            cmd.mask_wipe = mask_wipe;
        }
    }

    /// Stable-sorts draw commands back-to-front by [`DrawCommand::z`] (ascending `z`, matching
    /// M2LIB/E-mote where larger `z` is closer to the camera, e.g. `追加パーツプレーン_le0..4`
    /// at `176..172`), keeping `[PushMask|PushColorMask .. PopMask]` stencil scopes intact as
    /// atomic groups.
    ///
    /// Fast-paths in O(N) with zero allocations when all commands share the same `z`.
    pub(crate) fn sort_by_z_back_to_front(&mut self) {
        self.sort_subslice_by_z_back_to_front(0, self.commands.len());
    }

    /// Stable-sorts `self.commands[start_idx..end_idx]` back-to-front by [`DrawCommand::z`],
    /// keeping balanced `[PushMask|PushColorMask .. PopMask]` stencil scopes intact as atomic
    /// groups.
    pub(crate) fn sort_subslice_by_z_back_to_front(&mut self, start_idx: usize, end_idx: usize) {
        let len = end_idx.min(self.commands.len());
        if start_idx + 1 >= len {
            return;
        }
        let slice = &self.commands[start_idx..len];
        let first_z = slice[0].z;
        if slice.iter().all(|c| c.z == first_z) {
            return;
        }

        // Group commands into atomic spans so balanced stencil scopes stay contiguous.
        // Built only when a span uses non-uniform Z depths (e.g. E-mote rigs).
        let mut groups: Vec<(f32, usize, usize)> = Vec::with_capacity(slice.len());
        let mut i = start_idx;
        while i < len {
            let start = i;
            let mut z = self.commands[i].z;
            let mut has_geom_z = self.commands[i].primitive != DrawPrimitive::StateOnly;
            if matches!(
                self.commands[i].mask_op,
                MaskOp::PushMask | MaskOp::PushColorMask
            ) {
                // Find matching `PopMask`; only group atomically if balanced.
                let mut depth = 1usize;
                let mut j = i + 1;
                while j < len && depth > 0 {
                    match self.commands[j].mask_op {
                        MaskOp::PushMask | MaskOp::PushColorMask => depth += 1,
                        MaskOp::PopMask => depth -= 1,
                        MaskOp::UseMask | MaskOp::None => {}
                    }
                    if !has_geom_z && self.commands[j].primitive != DrawPrimitive::StateOnly {
                        z = self.commands[j].z;
                        has_geom_z = true;
                    }
                    j += 1;
                }
                if depth == 0 {
                    i = j;
                } else {
                    i += 1;
                }
            } else {
                i += 1;
            }
            groups.push((z, start, i));
        }

        if groups.windows(2).all(|w| w[0].0.total_cmp(&w[1].0).is_le()) {
            return;
        }

        groups.sort_by(|a, b| a.0.total_cmp(&b.0));

        // Reorder only `self.commands[start_idx..len]` according to the sorted groups.
        let mut sorted: Vec<DrawCommand> = Vec::with_capacity(len - start_idx);
        for &(_, s, e) in &groups {
            sorted.extend_from_slice(&self.commands[s..e]);
        }
        self.commands[start_idx..len].copy_from_slice(&sorted);
    }

    /// Begins a direct mesh write returning `(vertex_start, index_start)` for zero-copy vertex
    /// writing into [`Self::vertices_mut`] and [`Self::indices_mut`].
    #[inline]
    pub(crate) fn begin_mesh(&self) -> (u32, u32) {
        (self.vertices.len() as u32, self.indices.len() as u32)
    }

    /// Provides mutable access to the flat vertex buffer for direct in-place mesh emission.
    #[inline]
    pub(crate) fn vertices_mut(&mut self) -> &mut Vec<Vertex2D> {
        &mut self.vertices
    }

    /// Provides mutable access to the flat index buffer for direct in-place mesh emission.
    #[inline]
    pub(crate) fn indices_mut(&mut self) -> &mut Vec<u32> {
        &mut self.indices
    }

    /// Finishes a direct mesh write started by [`Self::begin_mesh`].
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(crate) fn finish_mesh(
        &mut self,
        vertex_start: u32,
        index_start: u32,
        atlas_index: usize,
        blend: BlendMode,
        color_add: [f32; 4],
        mask_op: MaskOp,
        clip_rect: Option<Rect2D>,
    ) {
        let vertex_count = (self.vertices.len() as u32).saturating_sub(vertex_start);
        let index_count = (self.indices.len() as u32).saturating_sub(index_start);
        if vertex_count == 0 || index_count == 0 {
            return;
        }
        self.commands.push(DrawCommand {
            primitive: DrawPrimitive::Mesh,
            vertex_start,
            vertex_count,
            index_start,
            index_count,
            atlas_index,
            blend,
            color_add,
            mask_op,
            mask_wipe: None,
            clip_rect,
            z: 0.0,
        });
    }
}
