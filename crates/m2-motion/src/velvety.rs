//! E-mote 3.03 Velvety physics solvers (`String`, `Jelly`, `Bloom`, `Catenary`, `Stretch`,
//! `Synchronize`) and traveling wind simulation (`startWind` / `stopWind`).
//!
//! Verified against `sgre_steam.exe`:
//! - `sub_1402e6e30`: `velvetyCommonParams` (`ppm`, `velvetyPartsMaxDepth`,
//!   `velvetyReferenceLayerName`) and `velvetyPartsTree`
//! - `sub_1402f0ef0` & `sub_1402f2970`: per-frame Velvety update loop writing 4x4 Bezier FFD
//!   patches via `sub_14051c810` -> `sub_140528050`
//! - `sub_1402f3c60` (`String`), `sub_1402f3510` (`Jelly`), `sub_1402f2cc0` (`Bloom`),
//!   `sub_1402f30f0` (`Catenary`), `sub_1402f3930` (`Stretch`), `sub_1402f4090` & `sub_140319040`
//!   (`Synchronize`: column/row reversal + `1.0 - coord` flip + weighted interpolation)
//! - `sub_1402d23e0`, `sub_1402d90e0`, `sub_1402d9820`, `sub_1402d9830`: 128-slot traveling wind
//!   gust generator
//! - `sub_1402d1890` -> `sub_1402d1d10`: `skip` physics reset to zero-velocity rest pose
//!
//! All solver states, layer anchor tables, and output 4x4 Bezier FFD patches live in flat
//! pre-allocated `Vec` arrays indexed by `u16` slots so steady-state `step()` performs **zero heap
//! allocations** and uses unconditionally stable exponential damping (zero `NaN`/`Inf`).

use core::f32::consts::PI;
use std::collections::HashMap;

use crate::emote::{EmoteRuntime, Pcg32, VarId};
use crate::model::{EmoteMetadata, MotionData};

/// Identity 4x4 bicubic Bezier FFD patch in normalized `[0, 1] x [0, 1]` space.
pub(crate) const IDENTITY_PATCH: [[f32; 2]; 16] = [
    [0.0, 0.0],
    [1.0 / 3.0, 0.0],
    [2.0 / 3.0, 0.0],
    [1.0, 0.0],
    [0.0, 1.0 / 3.0],
    [1.0 / 3.0, 1.0 / 3.0],
    [2.0 / 3.0, 1.0 / 3.0],
    [1.0, 1.0 / 3.0],
    [0.0, 2.0 / 3.0],
    [1.0 / 3.0, 2.0 / 3.0],
    [2.0 / 3.0, 2.0 / 3.0],
    [1.0, 2.0 / 3.0],
    [0.0, 1.0],
    [1.0 / 3.0, 1.0],
    [2.0 / 3.0, 1.0],
    [1.0, 1.0],
];

/// Fixed 60 Hz simulation step duration in seconds.
const FRAME_DT_SEC: f32 = 1.0 / 60.0;

/// Maximum inertial acceleration magnitude in m/s^2 to keep instant pose jumps physically crisp
/// without numerical blow-up.
const MAX_INERTIAL_ACC: f32 = 45.0;

/// Maximum angular acceleration magnitude in rad/s^2.
const MAX_ANGULAR_VEL: f32 = 18.0;

/// Maximum traveling wind gusts active simultaneously (`0x1402d9820` uses a 128-entry ring).
const MAX_WIND_GUSTS: usize = 128;

/// One traveling wind gust (`sub_1402d9820`, `sub_1402d9830`).
#[derive(Debug, Copy, Clone, Default)]
struct WindGust {
    active: bool,
    pos: f32,
    goal: f32,
    vel: f32,
    power: f32,
    phase: f32,
}

/// Traveling wind field matching `startWind(start, goal, speed, powMin, powMax)` (`0x1402d23e0`).
#[derive(Debug)]
struct WindField {
    enabled: bool,
    start: f32,
    goal: f32,
    speed: f32,
    pow_min: f32,
    pow_max: f32,
    spawn_timer: f32,
    spawn_interval: f32,
    gusts: [WindGust; MAX_WIND_GUSTS],
    rng: Pcg32,
}

impl WindField {
    fn new(seed: u64) -> Self {
        Self {
            enabled: false,
            start: 0.0,
            goal: 0.0,
            speed: 0.0,
            pow_min: 0.0,
            pow_max: 0.0,
            spawn_timer: 0.0,
            spawn_interval: 12.0,
            gusts: [WindGust::default(); MAX_WIND_GUSTS],
            rng: Pcg32::new(seed),
        }
    }

    fn set_seed(&mut self, seed: u64) {
        self.rng = Pcg32::new(seed ^ 0xA5A5_5A5A_1234_5678);
    }

    fn start_wind(&mut self, start: f32, goal: f32, speed: f32, pow_min: f32, pow_max: f32) {
        if !start.is_finite()
            || !goal.is_finite()
            || !speed.is_finite()
            || !pow_min.is_finite()
            || !pow_max.is_finite()
        {
            return;
        }
        self.enabled = true;
        self.start = start;
        self.goal = goal;
        self.speed = speed.abs().max(0.01);
        self.pow_min = pow_min.min(pow_max);
        self.pow_max = pow_min.max(pow_max);
        // Spawn first gust immediately so wind responds on the very next step.
        self.spawn_timer = self.spawn_interval;
        self.spawn_gust();
    }

    fn stop_wind(&mut self) {
        self.enabled = false;
        self.spawn_timer = 0.0;
    }

    fn clear_all(&mut self) {
        self.spawn_timer = 0.0;
        for g in &mut self.gusts {
            g.active = false;
        }
    }

    fn spawn_gust(&mut self) {
        if !self.enabled {
            return;
        }
        let Some(slot) = self.gusts.iter_mut().find(|g| !g.active) else {
            return;
        };
        let dir = if self.goal >= self.start { 1.0 } else { -1.0 };
        slot.active = true;
        slot.pos = self.start;
        slot.goal = self.goal;
        slot.vel = dir * self.speed;
        slot.power = self.rng.range_f32(self.pow_min, self.pow_max);
        slot.phase = self.rng.next_f32() * 2.0 * PI;
    }

    fn step(&mut self, dt_frames: f32) {
        if self.enabled {
            self.spawn_timer += dt_frames;
            if self.spawn_timer >= self.spawn_interval {
                self.spawn_timer -= self.spawn_interval;
                self.spawn_gust();
            }
        }
        let dt_sec = dt_frames * FRAME_DT_SEC;
        for g in &mut self.gusts {
            if !g.active {
                continue;
            }
            g.pos += g.vel * dt_sec;
            g.phase += dt_sec * 6.5;
            if (g.vel >= 0.0 && g.pos >= g.goal) || (g.vel < 0.0 && g.pos <= g.goal) {
                g.active = false;
            }
        }
    }

    /// Samples the wind acceleration vector `[ax, ay]` (in m/s^2) at world horizontal coordinate
    /// `world_x_px`.
    fn sample(&self, world_x_px: f32, ppm: f32) -> [f32; 2] {
        let mut wx = 0.0f32;
        let mut wy = 0.0f32;
        let x_m = world_x_px / ppm.max(1.0);
        // Wind coordinates in E-mote scripts can be either normalized/meters (e.g. -1..1) or
        // screen pixels (e.g. -1000..1000); pick the matching spatial scale automatically.
        let span = (self.goal - self.start).abs();
        let (query_x, half_width) = if span > 20.0 {
            (world_x_px, (span * 0.5).max(160.0))
        } else {
            (x_m, (span * 0.5).max(0.6))
        };

        for g in &self.gusts {
            if !g.active {
                continue;
            }
            let dist = (query_x - g.pos).abs();
            if dist < half_width {
                let t = 1.0 - dist / half_width;
                let falloff = t * t * (3.0 - 2.0 * t);
                let dir = if g.vel >= 0.0 { 1.0 } else { -1.0 };
                let flutter = 0.85 + 0.15 * g.phase.sin();
                wx += dir * g.power * falloff * flutter * 8.0;
                wy += g.power * falloff * (g.phase * 1.3).cos() * 1.6;
            }
        }
        [wx.clamp(-35.0, 35.0), wy.clamp(-15.0, 15.0)]
    }
}

/// Kinematic world-space anchor recorded for one Velvety-driven layer.
///
/// `Copy` because all fields are compact scalars.
#[derive(Debug, Copy, Clone, Default)]
pub(crate) struct LayerAnchor {
    pub valid: bool,
    pub pos: [f32; 2],
    pub rot_rad: f32,
    pub scale: [f32; 2],
}

/// Inertial motion tracker shared by every dynamic Velvety controller.
#[derive(Debug, Copy, Clone, Default)]
struct AnchorKinematics {
    initialized: bool,
    prev_pos: [f32; 2],
    prev_vel: [f32; 2],
    prev_rot: f32,
    prev_scale: [f32; 2],
}

impl AnchorKinematics {
    fn reset(&mut self) {
        self.initialized = false;
        self.prev_pos = [0.0; 2];
        self.prev_vel = [0.0; 2];
        self.prev_rot = 0.0;
        self.prev_scale = [1.0, 1.0];
    }

    /// Computes local-frame linear acceleration `[ax, ay]` (m/s^2) and angular velocity (rad/s)
    /// from the latest [`LayerAnchor`]. Returns `None` on the very first frame (initialization).
    fn sample_impulse(
        &mut self,
        anchor: LayerAnchor,
        ppm: f32,
        dt_sec: f32,
    ) -> Option<([f32; 2], f32, [f32; 2])> {
        if !anchor.valid || !anchor.pos[0].is_finite() || !anchor.pos[1].is_finite() {
            return None;
        }
        if !self.initialized || dt_sec <= 1e-6 {
            self.initialized = true;
            self.prev_pos = anchor.pos;
            self.prev_vel = [0.0, 0.0];
            self.prev_rot = anchor.rot_rad;
            self.prev_scale = anchor.scale;
            return None;
        }

        let inv_ppm = 1.0 / ppm.max(1.0);
        let vx_world = (anchor.pos[0] - self.prev_pos[0]) * inv_ppm / dt_sec;
        let vy_world = (anchor.pos[1] - self.prev_pos[1]) * inv_ppm / dt_sec;
        let ax_world =
            ((vx_world - self.prev_vel[0]) / dt_sec).clamp(-MAX_INERTIAL_ACC, MAX_INERTIAL_ACC);
        let ay_world =
            ((vy_world - self.prev_vel[1]) / dt_sec).clamp(-MAX_INERTIAL_ACC, MAX_INERTIAL_ACC);

        let mut d_rot = anchor.rot_rad - self.prev_rot;
        while d_rot > PI {
            d_rot -= 2.0 * PI;
        }
        while d_rot < -PI {
            d_rot += 2.0 * PI;
        }
        let ang_vel = (d_rot / dt_sec).clamp(-MAX_ANGULAR_VEL, MAX_ANGULAR_VEL);

        let dsx = ((anchor.scale[0] - self.prev_scale[0]) / dt_sec).clamp(-8.0, 8.0);
        let dsy = ((anchor.scale[1] - self.prev_scale[1]) / dt_sec).clamp(-8.0, 8.0);

        self.prev_pos = anchor.pos;
        self.prev_vel = [vx_world.clamp(-20.0, 20.0), vy_world.clamp(-20.0, 20.0)];
        self.prev_rot = anchor.rot_rad;
        self.prev_scale = anchor.scale;

        // Rotate world acceleration into layer-local space by `-rot_rad`.
        let c = anchor.rot_rad.cos();
        let s = anchor.rot_rad.sin();
        let ax_local = c * ax_world + s * ay_world;
        let ay_local = -s * ax_world + c * ay_world;
        Some(([ax_local, ay_local], ang_vel, [dsx, dsy]))
    }
}

/// 2-node dynamic chain state for one strand inside [`StringSolver`].
#[derive(Debug, Copy, Clone, Default)]
struct StringStrandState {
    /// Rest normalized anchor `(top_x, top_y)` and tip `(bottom_x, bottom_y)`.
    top: [f32; 2],
    bottom: [f32; 2],
    /// Mid-node displacement in normalized patch coordinates.
    mid_disp: [f32; 2],
    mid_vel: [f32; 2],
    /// Tip-node displacement in normalized patch coordinates.
    tip_disp: [f32; 2],
    tip_vel: [f32; 2],
}

#[derive(Debug)]
struct StringSolver {
    def_idx: usize,
    anchor_slot: u16,
    patch_slot: u16,
    kin: AnchorKinematics,
    speed_vars: Vec<VarId>,
    strands: Vec<StringStrandState>,
}

#[derive(Debug, Copy, Clone, Default)]
struct JellyBobState {
    center: [f32; 2],
    radius: f32,
    disp: [f32; 2],
    vel: [f32; 2],
}

#[derive(Debug)]
struct JellySolver {
    def_idx: usize,
    anchor_slot: u16,
    patch_slot: u16,
    kin: AnchorKinematics,
    speed_vars: Vec<VarId>,
    bobs: Vec<JellyBobState>,
}

#[derive(Debug)]
struct BloomSolver {
    def_idx: usize,
    anchor_slot: u16,
    patch_slot: u16,
    kin: AnchorKinematics,
    speed_vars: Vec<VarId>,
    disp: [f32; 2],
    vel: [f32; 2],
    flare: f32,
    flare_vel: f32,
}

#[derive(Debug)]
struct CatenarySolver {
    def_idx: usize,
    anchor_slot: u16,
    patch_slot: u16,
    kin: AnchorKinematics,
    speed_vars: Vec<VarId>,
    /// Three interior sag nodes at `u = 0.25, 0.50, 0.75`.
    node_disp: [[f32; 2]; 3],
    node_vel: [[f32; 2]; 3],
}

#[derive(Debug)]
struct StretchSolver {
    def_idx: usize,
    anchor_slot: u16,
    patch_slot: u16,
    kin: AnchorKinematics,
    stretch: [f32; 2],
    vel: [f32; 2],
}

#[derive(Debug)]
struct SyncSolver {
    def_idx: usize,
    patch_slot: u16,
    source_patch_slot: Option<u16>,
}

/// Complete runtime physics state for all Velvety controllers on an E-mote 3.03 rig.
#[derive(Debug)]
pub(crate) struct VelvetyRuntime {
    /// Global layer index -> anchor slot (`u16::MAX` if no Velvety controller tracks this layer).
    layer_anchor_slot: Vec<u16>,
    /// Global layer index -> output patch slot (`u16::MAX` if no Velvety patch targets this layer).
    layer_patch_slot: Vec<u16>,
    /// Recorded kinematic anchors per unique controller layer.
    anchors: Vec<LayerAnchor>,
    /// Output 4x4 Bezier FFD patches per controller (in normalized `[0, 1]^2` patch space).
    output_patches: Vec<[[f32; 2]; 16]>,
    /// Whether each patch currently deviates from identity (skip FFD work when at exact rest).
    patch_active: Vec<bool>,
    strings: Vec<StringSolver>,
    jellies: Vec<JellySolver>,
    blooms: Vec<BloomSolver>,
    catenaries: Vec<CatenarySolver>,
    stretches: Vec<StretchSolver>,
    /// Synchronize controllers sorted in topological source-before-destination order.
    syncs: Vec<SyncSolver>,
    wind: WindField,
}

impl VelvetyRuntime {
    /// Constructs a pre-bound [`VelvetyRuntime`] if the rig declares any Velvety controllers, or
    /// returns `None` for rigs without Velvety physics.
    pub fn new(data: &MotionData, emote: &EmoteMetadata, emote_rt: &EmoteRuntime) -> Option<Self> {
        let dyn_def = &emote.dynamics;
        let total_ctrl = dyn_def.velvety_strings.len()
            + dyn_def.velvety_jellies.len()
            + dyn_def.velvety_blooms.len()
            + dyn_def.velvety_catenaries.len()
            + dyn_def.velvety_stretches.len()
            + dyn_def.velvety_syncs.len();
        if total_ctrl == 0 {
            return None;
        }

        // Map `layer.uid -> Vec<global_layer_idx>` once at load.
        let mut uid_to_layers: HashMap<&str, Vec<usize>> = HashMap::new();
        for (gidx, layer) in data.layers.iter().enumerate() {
            if let Some(uid) = layer.uid.as_deref()
                && !uid.is_empty()
            {
                uid_to_layers.entry(uid).or_default().push(gidx);
            }
        }

        // Map `velvetyPartsTree` primary `uid -> dst_uids`.
        let mut tree_dst: HashMap<&str, &[String]> =
            HashMap::with_capacity(dyn_def.velvety_parts_tree.len());
        for node in &dyn_def.velvety_parts_tree {
            tree_dst.insert(node.uid.as_str(), node.dst_uids.as_slice());
        }

        let mut layer_anchor_slot = vec![u16::MAX; data.layers.len()];
        let mut layer_patch_slot = vec![u16::MAX; data.layers.len()];
        let mut anchors: Vec<LayerAnchor> = Vec::new();
        let mut output_patches: Vec<[[f32; 2]; 16]> = Vec::new();
        let mut patch_active: Vec<bool> = Vec::new();
        let mut uid_to_anchor: HashMap<&str, u16> = HashMap::new();
        let mut uid_to_patch: HashMap<&str, u16> = HashMap::new();

        let alloc_anchor = |uid: &str,
                            uid_to_layers: &HashMap<&str, Vec<usize>>,
                            uid_to_anchor: &mut HashMap<&str, u16>,
                            layer_anchor_slot: &mut [u16],
                            anchors: &mut Vec<LayerAnchor>|
         -> u16 {
            if let Some(&slot) = uid_to_anchor.get(uid) {
                return slot;
            }
            if anchors.len() >= (u16::MAX as usize) - 1 {
                return u16::MAX;
            }
            let slot = anchors.len() as u16;
            anchors.push(LayerAnchor::default());
            if let Some(indices) = uid_to_layers.get(uid) {
                for &gidx in indices {
                    layer_anchor_slot[gidx] = slot;
                }
            }
            slot
        };

        let alloc_patch = |uid: &str,
                           uid_to_layers: &HashMap<&str, Vec<usize>>,
                           tree_dst: &HashMap<&str, &[String]>,
                           layer_patch_slot: &mut [u16],
                           output_patches: &mut Vec<[[f32; 2]; 16]>,
                           patch_active: &mut Vec<bool>|
         -> u16 {
            if output_patches.len() >= (u16::MAX as usize) - 1 {
                return u16::MAX;
            }
            let slot = output_patches.len() as u16;
            output_patches.push(IDENTITY_PATCH);
            patch_active.push(false);
            if let Some(indices) = uid_to_layers.get(uid) {
                for &gidx in indices {
                    layer_patch_slot[gidx] = slot;
                }
            }
            if let Some(dsts) = tree_dst.get(uid) {
                for dst in *dsts {
                    if let Some(indices) = uid_to_layers.get(dst.as_str()) {
                        for &gidx in indices {
                            if layer_patch_slot[gidx] == u16::MAX {
                                layer_patch_slot[gidx] = slot;
                            }
                        }
                    }
                }
            }
            slot
        };

        let resolve_speed_vars = |names: &[String]| -> Vec<VarId> {
            names
                .iter()
                .filter_map(|n| emote_rt.find_var(n.as_str()))
                .collect()
        };

        // 1. String solvers (`velvetyStringControl`).
        let mut strings = Vec::with_capacity(dyn_def.velvety_strings.len());
        for (def_idx, def) in dyn_def.velvety_strings.iter().enumerate() {
            let anchor_slot = alloc_anchor(
                &def.uid,
                &uid_to_layers,
                &mut uid_to_anchor,
                &mut layer_anchor_slot,
                &mut anchors,
            );
            uid_to_anchor.entry(def.uid.as_str()).or_insert(anchor_slot);
            let patch_slot = alloc_patch(
                &def.uid,
                &uid_to_layers,
                &tree_dst,
                &mut layer_patch_slot,
                &mut output_patches,
                &mut patch_active,
            );
            uid_to_patch.insert(def.uid.as_str(), patch_slot);

            let mut strands = Vec::with_capacity(def.tresses.len().max(1));
            if def.tresses.is_empty() {
                strands.push(StringStrandState {
                    top: [0.5, 0.0],
                    bottom: [0.5, 1.0],
                    ..Default::default()
                });
            } else {
                for tr in &def.tresses {
                    strands.push(StringStrandState {
                        top: [tr.top_x, tr.top_y],
                        bottom: [tr.bottom_x, tr.bottom_y],
                        ..Default::default()
                    });
                }
            }

            strings.push(StringSolver {
                def_idx,
                anchor_slot,
                patch_slot,
                kin: AnchorKinematics::default(),
                speed_vars: resolve_speed_vars(&def.speed_variables),
                strands,
            });
        }

        // 2. Jelly solvers (`velvetyJellyControl`).
        let mut jellies = Vec::with_capacity(dyn_def.velvety_jellies.len());
        for (def_idx, def) in dyn_def.velvety_jellies.iter().enumerate() {
            let anchor_slot = alloc_anchor(
                &def.uid,
                &uid_to_layers,
                &mut uid_to_anchor,
                &mut layer_anchor_slot,
                &mut anchors,
            );
            uid_to_anchor.entry(def.uid.as_str()).or_insert(anchor_slot);
            let patch_slot = alloc_patch(
                &def.uid,
                &uid_to_layers,
                &tree_dst,
                &mut layer_patch_slot,
                &mut output_patches,
                &mut patch_active,
            );
            uid_to_patch.insert(def.uid.as_str(), patch_slot);

            let mut bobs = Vec::with_capacity(def.tresses.len().max(1));
            if def.tresses.is_empty() {
                bobs.push(JellyBobState {
                    center: [0.5, 0.5],
                    radius: 0.4,
                    ..Default::default()
                });
            } else {
                for tr in &def.tresses {
                    bobs.push(JellyBobState {
                        center: [tr.x, tr.y],
                        radius: tr.r.max(0.05),
                        ..Default::default()
                    });
                }
            }

            jellies.push(JellySolver {
                def_idx,
                anchor_slot,
                patch_slot,
                kin: AnchorKinematics::default(),
                speed_vars: resolve_speed_vars(&def.speed_variables),
                bobs,
            });
        }

        // 3. Bloom solvers (`velvetyBloomControl`).
        let mut blooms = Vec::with_capacity(dyn_def.velvety_blooms.len());
        for (def_idx, def) in dyn_def.velvety_blooms.iter().enumerate() {
            let anchor_slot = alloc_anchor(
                &def.uid,
                &uid_to_layers,
                &mut uid_to_anchor,
                &mut layer_anchor_slot,
                &mut anchors,
            );
            uid_to_anchor.entry(def.uid.as_str()).or_insert(anchor_slot);
            let patch_slot = alloc_patch(
                &def.uid,
                &uid_to_layers,
                &tree_dst,
                &mut layer_patch_slot,
                &mut output_patches,
                &mut patch_active,
            );
            uid_to_patch.insert(def.uid.as_str(), patch_slot);

            blooms.push(BloomSolver {
                def_idx,
                anchor_slot,
                patch_slot,
                kin: AnchorKinematics::default(),
                speed_vars: resolve_speed_vars(&def.speed_variables),
                disp: [0.0; 2],
                vel: [0.0; 2],
                flare: 0.0,
                flare_vel: 0.0,
            });
        }

        // 4. Catenary solvers (`velvetyCatenaryControl`).
        let mut catenaries = Vec::with_capacity(dyn_def.velvety_catenaries.len());
        for (def_idx, def) in dyn_def.velvety_catenaries.iter().enumerate() {
            let anchor_slot = alloc_anchor(
                &def.uid,
                &uid_to_layers,
                &mut uid_to_anchor,
                &mut layer_anchor_slot,
                &mut anchors,
            );
            uid_to_anchor.entry(def.uid.as_str()).or_insert(anchor_slot);
            let patch_slot = alloc_patch(
                &def.uid,
                &uid_to_layers,
                &tree_dst,
                &mut layer_patch_slot,
                &mut output_patches,
                &mut patch_active,
            );
            uid_to_patch.insert(def.uid.as_str(), patch_slot);

            catenaries.push(CatenarySolver {
                def_idx,
                anchor_slot,
                patch_slot,
                kin: AnchorKinematics::default(),
                speed_vars: resolve_speed_vars(&def.speed_variables),
                node_disp: [[0.0; 2]; 3],
                node_vel: [[0.0; 2]; 3],
            });
        }

        // 5. Stretch solvers (`velvetyStretchControl`).
        let mut stretches = Vec::with_capacity(dyn_def.velvety_stretches.len());
        for (def_idx, def) in dyn_def.velvety_stretches.iter().enumerate() {
            let anchor_slot = alloc_anchor(
                &def.uid,
                &uid_to_layers,
                &mut uid_to_anchor,
                &mut layer_anchor_slot,
                &mut anchors,
            );
            uid_to_anchor.entry(def.uid.as_str()).or_insert(anchor_slot);
            let patch_slot = alloc_patch(
                &def.uid,
                &uid_to_layers,
                &tree_dst,
                &mut layer_patch_slot,
                &mut output_patches,
                &mut patch_active,
            );
            uid_to_patch.insert(def.uid.as_str(), patch_slot);

            stretches.push(StretchSolver {
                def_idx,
                anchor_slot,
                patch_slot,
                kin: AnchorKinematics::default(),
                stretch: [0.0; 2],
                vel: [0.0; 2],
            });
        }

        // 6. Synchronize solvers (`velvetySynchronizeControl`) allocated first so chained syncs can
        //    resolve each other, then topologically ordered so sources evaluate before slaves.
        let mut sync_patch_slots = Vec::with_capacity(dyn_def.velvety_syncs.len());
        for def in &dyn_def.velvety_syncs {
            let patch_slot = alloc_patch(
                &def.uid,
                &uid_to_layers,
                &tree_dst,
                &mut layer_patch_slot,
                &mut output_patches,
                &mut patch_active,
            );
            uid_to_patch.insert(def.uid.as_str(), patch_slot);
            sync_patch_slots.push(patch_slot);
        }

        let mut syncs = Vec::with_capacity(dyn_def.velvety_syncs.len());
        let mut placed = vec![false; dyn_def.velvety_syncs.len()];
        // Up to N passes to resolve any sync -> sync chains cleanly without cycles.
        for _ in 0..=dyn_def.velvety_syncs.len() {
            let mut progress = false;
            for (def_idx, def) in dyn_def.velvety_syncs.iter().enumerate() {
                if placed[def_idx] {
                    continue;
                }
                let src_slot = uid_to_patch.get(def.source_uid.as_str()).copied();
                // Ready if source is not another unplaced sync controller.
                let waiting_on_sync = dyn_def
                    .velvety_syncs
                    .iter()
                    .enumerate()
                    .any(|(j, other)| !placed[j] && other.uid == def.source_uid);
                if !waiting_on_sync {
                    syncs.push(SyncSolver {
                        def_idx,
                        patch_slot: sync_patch_slots[def_idx],
                        source_patch_slot: src_slot,
                    });
                    placed[def_idx] = true;
                    progress = true;
                }
            }
            if !progress {
                break;
            }
        }
        // Append any cyclic remainders safely.
        for (def_idx, def) in dyn_def.velvety_syncs.iter().enumerate() {
            if !placed[def_idx] {
                syncs.push(SyncSolver {
                    def_idx,
                    patch_slot: sync_patch_slots[def_idx],
                    source_patch_slot: uid_to_patch.get(def.source_uid.as_str()).copied(),
                });
            }
        }

        Some(Self {
            layer_anchor_slot,
            layer_patch_slot,
            anchors,
            output_patches,
            patch_active,
            strings,
            jellies,
            blooms,
            catenaries,
            stretches,
            syncs,
            wind: WindField::new(0x5EED_0000_0000_2026),
        })
    }

    /// Sets the deterministic RNG seed for traveling wind gusts.
    #[inline]
    pub fn set_rng_seed(&mut self, seed: u64) {
        self.wind.set_seed(seed);
    }

    /// Starts the traveling wind generator (`startWind`, `0x1402d23e0`).
    #[inline]
    pub fn set_wind(&mut self, start: f32, goal: f32, speed: f32, pow_min: f32, pow_max: f32) {
        self.wind.start_wind(start, goal, speed, pow_min, pow_max);
    }

    /// Stops spawning new wind gusts (`stopWind`, `0x1402b3b50`).
    #[inline]
    pub fn stop_wind(&mut self) {
        self.wind.stop_wind();
    }

    /// Resets all Velvety physics bodies to zero-velocity rest pose (`skip`, `0x1402d1d10`).
    pub fn skip(&mut self) {
        self.wind.clear_all();
        for s in &mut self.strings {
            s.kin.reset();
            for st in &mut s.strands {
                st.mid_disp = [0.0; 2];
                st.mid_vel = [0.0; 2];
                st.tip_disp = [0.0; 2];
                st.tip_vel = [0.0; 2];
            }
        }
        for j in &mut self.jellies {
            j.kin.reset();
            for b in &mut j.bobs {
                b.disp = [0.0; 2];
                b.vel = [0.0; 2];
            }
        }
        for b in &mut self.blooms {
            b.kin.reset();
            b.disp = [0.0; 2];
            b.vel = [0.0; 2];
            b.flare = 0.0;
            b.flare_vel = 0.0;
        }
        for c in &mut self.catenaries {
            c.kin.reset();
            c.node_disp = [[0.0; 2]; 3];
            c.node_vel = [[0.0; 2]; 3];
        }
        for st in &mut self.stretches {
            st.kin.reset();
            st.stretch = [0.0; 2];
            st.vel = [0.0; 2];
        }
        for p in &mut self.output_patches {
            *p = IDENTITY_PATCH;
        }
        for active in &mut self.patch_active {
            *active = false;
        }
    }

    /// Records the kinematic world transform of global layer `global_layer_idx` in O(1) (no-op if
    /// no Velvety controller tracks that layer).
    #[inline]
    pub fn record_layer_anchor(&mut self, global_layer_idx: usize, pos: [f32; 2], mat: [f32; 4]) {
        let Some(&slot) = self.layer_anchor_slot.get(global_layer_idx) else {
            return;
        };
        if slot == u16::MAX {
            return;
        }
        let sx = mat[0].hypot(mat[2]).max(1e-4);
        let sy = mat[1].hypot(mat[3]).max(1e-4);
        let rot_rad = mat[2].atan2(mat[0]);
        self.anchors[slot as usize] = LayerAnchor {
            valid: true,
            pos,
            rot_rad,
            scale: [sx, sy],
        };
    }

    /// Returns the active deformed 4x4 Bezier FFD patch for `global_layer_idx` in O(1), or `None`
    /// if this layer has no active Velvety deformation.
    #[inline]
    pub fn patch_for_layer(&self, global_layer_idx: usize) -> Option<&[[f32; 2]; 16]> {
        let &slot = self.layer_patch_slot.get(global_layer_idx)?;
        if slot == u16::MAX {
            return None;
        }
        let idx = slot as usize;
        if self.patch_active[idx] {
            Some(&self.output_patches[idx])
        } else {
            None
        }
    }

    /// Steps all Velvety solvers and traveling wind by `dt_frames` (60 Hz frame units) using
    /// fixed `<= 1.0` frame sub-stepping. Performs **zero heap allocations**.
    pub fn step(&mut self, emote: &EmoteMetadata, emote_rt: &EmoteRuntime, dt_frames: f32) {
        if !dt_frames.is_finite() || dt_frames <= 0.0 {
            return;
        }
        let mut remaining = dt_frames.min(120.0);
        while remaining > 0.0 {
            let sub_dt = remaining.min(1.0);
            remaining -= sub_dt;
            self.step_sub(emote, emote_rt, sub_dt);
        }
    }

    fn step_sub(&mut self, emote: &EmoteMetadata, emote_rt: &EmoteRuntime, sub_dt: f32) {
        self.wind.step(sub_dt);
        let dyn_def = &emote.dynamics;
        let base_dt_sec = sub_dt * FRAME_DT_SEC;

        // 1. String solvers (`velvetyStringControl`).
        for solver in &mut self.strings {
            if solver.anchor_slot == u16::MAX || solver.patch_slot == u16::MAX {
                continue;
            }
            let def = &dyn_def.velvety_strings[solver.def_idx];
            let anchor = self.anchors[solver.anchor_slot as usize];
            let speed_mul = compute_speed_multiplier(def.speed, &solver.speed_vars, emote_rt);
            if speed_mul <= 0.0 {
                continue;
            }
            let dt_sec = base_dt_sec * speed_mul;
            let Some((acc_local, ang_vel, _)) = solver.kin.sample_impulse(anchor, def.ppm, dt_sec)
            else {
                continue;
            };
            let wind_world = self.wind.sample(anchor.pos[0], def.ppm);
            let c = anchor.rot_rad.cos();
            let s = anchor.rot_rad.sin();
            let wind_local = [
                c * wind_world[0] + s * wind_world[1],
                -s * wind_world[0] + c * wind_world[1],
            ];

            // Gravity tilt relative to `default_rot` (when head tilts, hair hangs downward).
            let grav_angle = if def.default_rot_as_gravity {
                anchor.rot_rad
            } else {
                anchor.rot_rad - def.default_rot
            };
            let grav_lat = def.gravity * grav_angle.sin() * 0.25;

            let inv_w = 1.0 / def.size_h.max(0.05);
            let inv_h = 1.0 / def.size_v.max(0.05);
            let sub_steps = u32::from(def.sub_step.clamp(1, 4));
            let h = dt_sec / (sub_steps as f32);

            let k_base = (def.elastic.max(0.5) * 14.0) * (0.6 + 0.8 * def.straightness);
            let damp_mid = (def.friction_top.max(0.5) * 0.6 + def.friction_bottom.max(0.5) * 0.4)
                .clamp(1.0, 40.0);
            let damp_tip = def.friction_bottom.max(0.5).clamp(1.0, 40.0);
            let e_mid = (-damp_mid * h).exp();
            let e_tip = (-damp_tip * h).exp();
            let sens = def.sensitivity.clamp(0.0, 4.0);

            let force_x = ((-acc_local[0] * def.coord_scale_h + wind_local[0]) * sens + grav_lat
                - ang_vel * def.size_v * 0.5)
                * inv_w;
            let force_y = ((-acc_local[1] * def.coord_scale_v + wind_local[1]) * sens) * inv_h;

            let mut max_mag = 0.0f32;
            for st in &mut solver.strands {
                for _ in 0..sub_steps {
                    // Mid node (row 1..2): coupled to pinned root and free tip.
                    let ax_m = force_x * 0.55 - k_base * 1.4 * st.mid_disp[0]
                        + k_base * 0.35 * (st.tip_disp[0] - st.mid_disp[0]);
                    let ay_m = force_y * 0.55 - k_base * 1.6 * st.mid_disp[1]
                        + k_base * 0.35 * (st.tip_disp[1] - st.mid_disp[1]);
                    st.mid_vel[0] = (st.mid_vel[0] + ax_m * h) * e_mid;
                    st.mid_vel[1] = (st.mid_vel[1] + ay_m * h) * e_mid;
                    st.mid_disp[0] = (st.mid_disp[0] + st.mid_vel[0] * h).clamp(-0.45, 0.45);
                    st.mid_disp[1] = (st.mid_disp[1] + st.mid_vel[1] * h).clamp(-0.35, 0.35);

                    // Tip node (row 3): free end with stronger swing.
                    let ax_t = force_x - k_base * (st.tip_disp[0] - st.mid_disp[0] * 0.65);
                    let ay_t = force_y - k_base * 1.2 * (st.tip_disp[1] - st.mid_disp[1] * 0.65);
                    st.tip_vel[0] = (st.tip_vel[0] + ax_t * h) * e_tip;
                    st.tip_vel[1] = (st.tip_vel[1] + ay_t * h) * e_tip;
                    st.tip_disp[0] = (st.tip_disp[0] + st.tip_vel[0] * h).clamp(-0.75, 0.75);
                    st.tip_disp[1] = (st.tip_disp[1] + st.tip_vel[1] * h).clamp(-0.45, 0.45);

                    if def.vertical_lock {
                        // Pendulum arc preservation: swinging sideways slightly lifts Y.
                        let arc_lift = -0.35 * st.tip_disp[0] * st.tip_disp[0];
                        st.tip_disp[1] = (st.tip_disp[1] * 0.25 + arc_lift).clamp(-0.45, 0.15);
                    }
                }
                max_mag = max_mag
                    .max(st.mid_disp[0].abs())
                    .max(st.mid_disp[1].abs())
                    .max(st.tip_disp[0].abs())
                    .max(st.tip_disp[1].abs());
            }

            let pslot = solver.patch_slot as usize;
            if max_mag > 1e-5 {
                build_string_patch(&solver.strands, &mut self.output_patches[pslot]);
                self.patch_active[pslot] = true;
            } else {
                self.output_patches[pslot] = IDENTITY_PATCH;
                self.patch_active[pslot] = false;
            }
        }

        // 2. Jelly solvers (`velvetyJellyControl`).
        for solver in &mut self.jellies {
            if solver.anchor_slot == u16::MAX || solver.patch_slot == u16::MAX {
                continue;
            }
            let def = &dyn_def.velvety_jellies[solver.def_idx];
            let anchor = self.anchors[solver.anchor_slot as usize];
            let speed_mul = compute_speed_multiplier(def.speed, &solver.speed_vars, emote_rt);
            if speed_mul <= 0.0 {
                continue;
            }
            let dt_sec = base_dt_sec * speed_mul;
            let Some((acc_local, ang_vel, _)) = solver.kin.sample_impulse(anchor, def.ppm, dt_sec)
            else {
                continue;
            };
            let wind_world = self.wind.sample(anchor.pos[0], def.ppm);
            let c = anchor.rot_rad.cos();
            let s = anchor.rot_rad.sin();
            let wind_local = [
                c * wind_world[0] + s * wind_world[1],
                -s * wind_world[0] + c * wind_world[1],
            ];

            let inv_w = 1.0 / def.size_h.max(0.05);
            let inv_h = 1.0 / def.size_v.max(0.05);
            let sub_steps = u32::from(def.sub_step.clamp(1, 4));
            let h = dt_sec / (sub_steps as f32);
            let kx = def.elastic_h.max(0.5) * 24.0;
            let ky = def.elastic_v.max(0.5) * 24.0;
            let damp = def.friction.max(0.5).clamp(1.0, 40.0);
            let exp_d = (-damp * h).exp();
            let sens = def.sensitivity.clamp(0.0, 4.0) * def.weight.clamp(0.0, 2.0);
            let limit = (0.18 * def.limit_length_ratio).clamp(0.05, 0.45);

            let fx = ((-acc_local[0] * def.coord_scale_h + wind_local[0] * 0.25) * sens
                - ang_vel * def.size_v * 0.25)
                * inv_w;
            let fy = ((-acc_local[1] * def.coord_scale_v + wind_local[1] * 0.25) * sens) * inv_h;

            let mut max_mag = 0.0f32;
            for bob in &mut solver.bobs {
                for _ in 0..sub_steps {
                    let ax = fx - kx * bob.disp[0];
                    let ay = fy - ky * bob.disp[1];
                    bob.vel[0] = (bob.vel[0] + ax * h) * exp_d;
                    bob.vel[1] = (bob.vel[1] + ay * h) * exp_d;
                    bob.disp[0] += bob.vel[0] * h;
                    bob.disp[1] += bob.vel[1] * h;
                    let r = bob.disp[0].hypot(bob.disp[1]);
                    if r > limit {
                        let s = limit / r;
                        bob.disp[0] *= s;
                        bob.disp[1] *= s;
                        bob.vel[0] *= 0.5;
                        bob.vel[1] *= 0.5;
                    }
                }
                max_mag = max_mag.max(bob.disp[0].abs()).max(bob.disp[1].abs());
            }

            let pslot = solver.patch_slot as usize;
            if max_mag > 1e-5 {
                build_jelly_patch(
                    &solver.bobs,
                    &def.fixes,
                    def.stretch_factor,
                    def.tilt_factor,
                    &mut self.output_patches[pslot],
                );
                self.patch_active[pslot] = true;
            } else {
                self.output_patches[pslot] = IDENTITY_PATCH;
                self.patch_active[pslot] = false;
            }
        }

        // 3. Bloom solvers (`velvetyBloomControl`).
        for solver in &mut self.blooms {
            if solver.anchor_slot == u16::MAX || solver.patch_slot == u16::MAX {
                continue;
            }
            let def = &dyn_def.velvety_blooms[solver.def_idx];
            let anchor = self.anchors[solver.anchor_slot as usize];
            let speed_mul = compute_speed_multiplier(def.speed, &solver.speed_vars, emote_rt);
            if speed_mul <= 0.0 {
                continue;
            }
            let dt_sec = base_dt_sec * speed_mul;
            let Some((acc_local, ang_vel, _)) = solver.kin.sample_impulse(anchor, def.ppm, dt_sec)
            else {
                continue;
            };
            let wind_world = self.wind.sample(anchor.pos[0], def.ppm);
            let c = anchor.rot_rad.cos();
            let s = anchor.rot_rad.sin();
            let wind_local = [
                c * wind_world[0] + s * wind_world[1],
                -s * wind_world[0] + c * wind_world[1],
            ];

            let inv_w = 1.0 / def.size_h.max(0.05);
            let inv_h = 1.0 / def.size_v.max(0.05);
            let sub_steps = u32::from(def.sub_step.clamp(1, 4));
            let h = dt_sec / (sub_steps as f32);
            let k = def.elastic.max(0.5) * 18.0;
            let damp = def.friction.max(0.5).clamp(1.0, 40.0);
            let exp_d = (-damp * h).exp();
            let limit = (0.22 * def.limit_length_ratio).clamp(0.05, 0.55);

            let fx = (-acc_local[0] * def.coord_scale_h + wind_local[0]) * inv_w
                - ang_vel * def.size_v * 0.35 * inv_w;
            let fy = (-acc_local[1] * def.coord_scale_v + wind_local[1]) * inv_h;
            let flare_drive = (acc_local[1].abs() * 0.08 + wind_local[0].abs() * 0.06) * inv_w;

            for _ in 0..sub_steps {
                let ax = fx - k * solver.disp[0];
                let ay = fy - k * solver.disp[1];
                solver.vel[0] = (solver.vel[0] + ax * h) * exp_d;
                solver.vel[1] = (solver.vel[1] + ay * h) * exp_d;
                solver.disp[0] = (solver.disp[0] + solver.vel[0] * h).clamp(-limit, limit);
                solver.disp[1] = (solver.disp[1] + solver.vel[1] * h).clamp(-limit, limit);

                let af = flare_drive - k * 1.2 * solver.flare;
                solver.flare_vel = (solver.flare_vel + af * h) * exp_d;
                solver.flare = (solver.flare + solver.flare_vel * h).clamp(-0.25, 0.35);
            }

            let pslot = solver.patch_slot as usize;
            let mag = solver.disp[0]
                .abs()
                .max(solver.disp[1].abs())
                .max(solver.flare.abs());
            if mag > 1e-5 {
                build_bloom_patch(
                    solver.disp,
                    solver.flare,
                    def.center_x,
                    def.center_y,
                    def.pitch_weight,
                    def.rotate_weight,
                    def.trapezium_weight,
                    def.twist_weight,
                    &mut self.output_patches[pslot],
                );
                self.patch_active[pslot] = true;
            } else {
                self.output_patches[pslot] = IDENTITY_PATCH;
                self.patch_active[pslot] = false;
            }
        }

        // 4. Catenary solvers (`velvetyCatenaryControl`).
        for solver in &mut self.catenaries {
            if solver.anchor_slot == u16::MAX || solver.patch_slot == u16::MAX {
                continue;
            }
            let def = &dyn_def.velvety_catenaries[solver.def_idx];
            let anchor = self.anchors[solver.anchor_slot as usize];
            let speed_mul = compute_speed_multiplier(def.speed, &solver.speed_vars, emote_rt);
            if speed_mul <= 0.0 {
                continue;
            }
            let dt_sec = base_dt_sec * speed_mul;
            let Some((acc_local, ang_vel, _)) = solver.kin.sample_impulse(anchor, def.ppm, dt_sec)
            else {
                continue;
            };
            let wind_world = self.wind.sample(anchor.pos[0], def.ppm);
            let c = anchor.rot_rad.cos();
            let s = anchor.rot_rad.sin();
            let wind_local = [
                c * wind_world[0] + s * wind_world[1],
                -s * wind_world[0] + c * wind_world[1],
            ];

            let inv_w = 1.0 / def.size_h.max(0.05);
            let inv_h = 1.0 / def.size_v.max(0.05);
            let sub_steps = u32::from(def.sub_step.clamp(1, 4));
            let h = dt_sec / (sub_steps as f32);
            let k = def.elastic.max(0.5) * 16.0;
            let damp = (0.5 * (def.friction_top + def.friction_bottom)).clamp(1.0, 40.0);
            let exp_d = (-damp * h).exp();

            let grav_rad = def.gravity_direction_deg * (PI / 180.0) - anchor.rot_rad;
            let grav_x = def.gravity * grav_rad.cos() * 0.08 * inv_w;
            let fx = (-acc_local[0] * def.coord_scale_h + wind_local[0]) * inv_w + grav_x
                - ang_vel * def.size_v * 0.2 * inv_w;
            let fy = (-acc_local[1] * def.coord_scale_v + wind_local[1]) * inv_h;

            let weights = [0.65f32, 1.0, 0.65];
            let mut max_mag = 0.0f32;
            for _ in 0..sub_steps {
                let d0 = solver.node_disp[0];
                let d1 = solver.node_disp[1];
                let d2 = solver.node_disp[2];
                for i in 0..3 {
                    let left = if i == 0 {
                        [0.0, 0.0]
                    } else {
                        [d0, d1, d2][i - 1]
                    };
                    let right = if i == 2 {
                        [0.0, 0.0]
                    } else {
                        [d0, d1, d2][i + 1]
                    };
                    let cur = solver.node_disp[i];
                    let coupling_x = 0.5 * (left[0] + right[0]) - cur[0];
                    let coupling_y = 0.5 * (left[1] + right[1]) - cur[1];
                    let ax = fx * weights[i] - k * cur[0] + k * 0.5 * coupling_x;
                    let ay = fy * weights[i] - k * cur[1] + k * 0.5 * coupling_y;
                    solver.node_vel[i][0] = (solver.node_vel[i][0] + ax * h) * exp_d;
                    solver.node_vel[i][1] = (solver.node_vel[i][1] + ay * h) * exp_d;
                    solver.node_disp[i][0] =
                        (solver.node_disp[i][0] + solver.node_vel[i][0] * h).clamp(-0.4, 0.4);
                    solver.node_disp[i][1] =
                        (solver.node_disp[i][1] + solver.node_vel[i][1] * h).clamp(-0.4, 0.4);
                }
            }
            for d in &solver.node_disp {
                max_mag = max_mag.max(d[0].abs()).max(d[1].abs());
            }

            let pslot = solver.patch_slot as usize;
            if max_mag > 1e-5 {
                build_catenary_patch(
                    &solver.node_disp,
                    &def.fixes,
                    &mut self.output_patches[pslot],
                );
                self.patch_active[pslot] = true;
            } else {
                self.output_patches[pslot] = IDENTITY_PATCH;
                self.patch_active[pslot] = false;
            }
        }

        // 5. Stretch solvers (`velvetyStretchControl`).
        for solver in &mut self.stretches {
            if solver.anchor_slot == u16::MAX || solver.patch_slot == u16::MAX {
                continue;
            }
            let def = &dyn_def.velvety_stretches[solver.def_idx];
            let anchor = self.anchors[solver.anchor_slot as usize];
            let Some((acc_local, _, d_scale)) =
                solver.kin.sample_impulse(anchor, def.ppm, base_dt_sec)
            else {
                continue;
            };
            let h = base_dt_sec;
            let k = 120.0f32;
            let exp_d = (-10.0 * h).exp();
            let drive_x = (-acc_local[0] * 0.03 / def.size_h.max(0.05)) + d_scale[0] * 0.15;
            let drive_y = (-acc_local[1] * 0.03 / def.size_v.max(0.05)) + d_scale[1] * 0.15;
            solver.vel[0] = (solver.vel[0] + (drive_x - k * solver.stretch[0]) * h) * exp_d;
            solver.vel[1] = (solver.vel[1] + (drive_y - k * solver.stretch[1]) * h) * exp_d;
            solver.stretch[0] = (solver.stretch[0] + solver.vel[0] * h).clamp(-0.25, 0.25);
            solver.stretch[1] = (solver.stretch[1] + solver.vel[1] * h).clamp(-0.25, 0.25);

            let pslot = solver.patch_slot as usize;
            if solver.stretch[0].abs().max(solver.stretch[1].abs()) > 1e-5 {
                build_stretch_patch(
                    solver.stretch,
                    [def.origin_x, def.origin_y],
                    &def.fixes,
                    &mut self.output_patches[pslot],
                );
                self.patch_active[pslot] = true;
            } else {
                self.output_patches[pslot] = IDENTITY_PATCH;
                self.patch_active[pslot] = false;
            }
        }

        // 6. Synchronize solvers (`velvetySynchronizeControl`, verified in `sub_140319040`).
        for solver in &self.syncs {
            let pslot = solver.patch_slot as usize;
            let Some(src_slot) = solver.source_patch_slot else {
                continue;
            };
            let sidx = src_slot as usize;
            if sidx == pslot || !self.patch_active[sidx] {
                self.output_patches[pslot] = IDENTITY_PATCH;
                self.patch_active[pslot] = false;
                continue;
            }
            let def = &dyn_def.velvety_syncs[solver.def_idx];
            let src_patch = self.output_patches[sidx];
            apply_synchronize_patch(
                &src_patch,
                def.flip_horizontal,
                def.flip_vertical,
                def.weight * def.weight_horizontal,
                def.weight * def.weight_vertical,
                &mut self.output_patches[pslot],
            );
            self.patch_active[pslot] = true;
        }
    }
}

#[inline]
fn compute_speed_multiplier(base_speed: f32, speed_vars: &[VarId], emote_rt: &EmoteRuntime) -> f32 {
    let mut mul = base_speed.clamp(0.0, 4.0);
    for &vid in speed_vars {
        let v = emote_rt.var_value(vid);
        // E-mote speed variables default to `0.0` (meaning 1.0x); non-zero overrides scale around 1.0.
        if v.abs() > 1e-4 {
            mul *= (1.0 + v).clamp(0.0, 4.0);
        }
    }
    mul
}

/// Projects one or more dynamic hair/cloth strands onto a 4x4 Bezier FFD control grid.
fn build_string_patch(strands: &[StringStrandState], out: &mut [[f32; 2]; 16]) {
    // Row 0 (`v = 0`) is pinned; rows 1, 2, 3 blend smoothly from root -> mid -> tip.
    const ROW_MID_W: [f32; 4] = [0.0, 0.55, 0.90, 0.0];
    const ROW_TIP_W: [f32; 4] = [0.0, 0.08, 0.35, 1.0];

    for row in 0..4 {
        let wm = ROW_MID_W[row];
        let wt = ROW_TIP_W[row];
        for col in 0..4 {
            let idx = row * 4 + col;
            let base = IDENTITY_PATCH[idx];
            if row == 0 {
                out[idx] = base;
                continue;
            }
            let u = base[0];
            let mut sum_w = 0.0f32;
            let mut dx = 0.0f32;
            let mut dy = 0.0f32;
            for st in strands {
                let strand_u = st.top[0] + (st.bottom[0] - st.top[0]) * base[1];
                let du = u - strand_u;
                let w = 1.0 / (0.04 + du * du);
                sum_w += w;
                dx += w * (wm * st.mid_disp[0] + wt * st.tip_disp[0]);
                dy += w * (wm * st.mid_disp[1] + wt * st.tip_disp[1]);
            }
            let inv = if sum_w > 1e-6 { 1.0 / sum_w } else { 0.0 };
            out[idx] = [base[0] + dx * inv, base[1] + dy * inv];
        }
    }
}

/// Projects soft-body jelly bobs onto a 4x4 Bezier FFD control grid while respecting `fixes`.
fn build_jelly_patch(
    bobs: &[JellyBobState],
    fixes: &[[f32; 2]],
    stretch_factor: f32,
    tilt_factor: f32,
    out: &mut [[f32; 2]; 16],
) {
    for (idx, &base) in IDENTITY_PATCH.iter().enumerate() {
        let mut dx = 0.0f32;
        let mut dy = 0.0f32;
        for bob in bobs {
            let rx = base[0] - bob.center[0];
            let ry = base[1] - bob.center[1];
            let d2 = rx * rx + ry * ry;
            let sigma2 = (bob.radius * bob.radius * 2.2).max(0.04);
            let w = (-d2 / sigma2).exp();
            // Pure translation + subtle directional squash/stretch and tilt.
            let stretch_x = -bob.disp[1] * rx * stretch_factor * 0.5;
            let stretch_y = bob.disp[1] * ry * stretch_factor * 0.5;
            let tilt_x = bob.disp[0] * (ry * tilt_factor * 0.5);
            dx += w * (bob.disp[0] + stretch_x + tilt_x);
            dy += w * (bob.disp[1] + stretch_y);
        }
        // Attenuate displacement near pinned `fixes` points.
        let mut pin = 1.0f32;
        for f in fixes {
            let fx = base[0] - f[0];
            let fy = base[1] - f[1];
            let d = fx.hypot(fy);
            pin = pin.min((d * 3.0).clamp(0.0, 1.0));
        }
        out[idx] = [base[0] + dx * pin, base[1] + dy * pin];
    }
}

/// Projects radial bloom sway & trapezoidal flare onto a 4x4 Bezier FFD control grid.
#[allow(clippy::too_many_arguments)]
fn build_bloom_patch(
    disp: [f32; 2],
    flare: f32,
    center_x: f32,
    center_y: f32,
    pitch_weight: f32,
    rotate_weight: f32,
    trapezium_weight: f32,
    twist_weight: f32,
    out: &mut [[f32; 2]; 16],
) {
    let angle = disp[0] * rotate_weight * 0.8;
    let ca = angle.cos();
    let sa = angle.sin();
    for (idx, &base) in IDENTITY_PATCH.iter().enumerate() {
        let v = base[1];
        let v_w = v * v;
        let rx = base[0] - center_x;
        let ry = base[1] - center_y;
        // Rotational swing around `(center_x, center_y)`.
        let rot_dx = (ca * rx - sa * ry) - rx;
        let rot_dy = (sa * rx + ca * ry) - ry;
        // Trapezoidal hem flare and pitch/twist modulation.
        let flare_dx = rx * flare * trapezium_weight * v_w;
        let twist_dy = rx * disp[0] * twist_weight * v * 0.35;
        let pitch_dy = disp[1] * pitch_weight * v_w;
        out[idx] = [
            base[0] + disp[0] * v_w + rot_dx * v + flare_dx,
            base[1] + pitch_dy + rot_dy * v + twist_dy,
        ];
    }
}

/// Projects a two-endpoint hanging catenary curve onto a 4x4 Bezier FFD control grid.
fn build_catenary_patch(nodes: &[[f32; 2]; 3], fixes: &[[f32; 2]], out: &mut [[f32; 2]; 16]) {
    for (idx, &base) in IDENTITY_PATCH.iter().enumerate() {
        let u = base[0];
        // Bell envelope zero at `u = 0` and `u = 1`, peaking at the 3 interior nodes.
        let w0 = (1.0 - (u - 0.25).abs() * 2.5).max(0.0);
        let w1 = (1.0 - (u - 0.50).abs() * 2.5).max(0.0);
        let w2 = (1.0 - (u - 0.75).abs() * 2.5).max(0.0);
        let sum = (w0 + w1 + w2).max(1.0);
        let env = (4.0 * u * (1.0 - u)).clamp(0.0, 1.0);
        let dx = env * (w0 * nodes[0][0] + w1 * nodes[1][0] + w2 * nodes[2][0]) / sum;
        let dy = env * (w0 * nodes[0][1] + w1 * nodes[1][1] + w2 * nodes[2][1]) / sum;

        let mut pin = 1.0f32;
        for f in fixes {
            let d = (base[0] - f[0]).hypot(base[1] - f[1]);
            pin = pin.min((d * 4.0).clamp(0.0, 1.0));
        }
        out[idx] = [base[0] + dx * pin, base[1] + dy * pin];
    }
}

/// Projects elastic stretch deformation onto a 4x4 Bezier FFD control grid.
fn build_stretch_patch(
    stretch: [f32; 2],
    origin: [f32; 2],
    fixes: &[[f32; 2]],
    out: &mut [[f32; 2]; 16],
) {
    for (idx, &base) in IDENTITY_PATCH.iter().enumerate() {
        let dx = (base[0] - origin[0]) * stretch[0];
        let dy = (base[1] - origin[1]) * stretch[1];
        let mut pin = 1.0f32;
        for f in fixes {
            let d = (base[0] - f[0]).hypot(base[1] - f[1]);
            pin = pin.min((d * 4.0).clamp(0.0, 1.0));
        }
        out[idx] = [base[0] + dx * pin, base[1] + dy * pin];
    }
}

/// Exact `velvetySynchronizeControl` patch mirroring & weighting (`sub_140319040`):
/// - `flip_h`: reverses columns `(c <-> 3 - c)` and maps `x -> 1.0 - x`
/// - `flip_v`: reverses rows `(r <-> 3 - r)` and maps `y -> 1.0 - y`
/// - Scales displacement from `IDENTITY_PATCH` by `(wh, wv)`.
fn apply_synchronize_patch(
    src: &[[f32; 2]; 16],
    flip_h: bool,
    flip_v: bool,
    wh: f32,
    wv: f32,
    out: &mut [[f32; 2]; 16],
) {
    for row in 0..4 {
        let srow = if flip_v { 3 - row } else { row };
        for col in 0..4 {
            let scol = if flip_h { 3 - col } else { col };
            let mut pt = src[srow * 4 + scol];
            if flip_h {
                pt[0] = 1.0 - pt[0];
            }
            if flip_v {
                pt[1] = 1.0 - pt[1];
            }
            let idx = row * 4 + col;
            let base = IDENTITY_PATCH[idx];
            out[idx] = [
                base[0] + (pt[0] - base[0]) * wh,
                base[1] + (pt[1] - base[1]) * wv,
            ];
        }
    }
}
