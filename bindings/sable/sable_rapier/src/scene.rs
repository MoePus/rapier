use crate::event_handler::SableEventHandler;
use crate::hooks::SablePhysicsHooks;
use crate::joints::SableJointSet;
use crate::rope::RopeMap;
use crate::sparse::{SectionIndex, SectionMask};
use crate::{ActiveLevelColliderInfo, ReportedCollision};
use marten::Real;
use marten::level::ChunkSection;
use rapier3d::dynamics::{
    CCDSolver, ImpulseJointSet, IslandManager, MultibodyJointSet, RigidBodyHandle, RigidBodySet,
    SoftBodySet,
};
use rapier3d::geometry::{ColliderSet, DefaultBroadPhase, NarrowPhase};
use rapier3d::glamx::IVec3;
use rapier3d::math::Vec3;
use rapier3d::pipeline::PhysicsPipeline;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, RwLock};

pub type LevelColliderID = usize;

#[derive(Debug, Default)]
pub struct ChunkMap {
    pub(crate) blocks: HashMap<IVec3, ChunkSection>,
    pub occupied: SectionIndex,
}

impl ChunkMap {
    pub fn boxes(
        &self,
        p: IVec3,
        com: rapier3d::glamx::DVec3,
        physics: &crate::PhysicsState,
        mut visit: impl FnMut(
            u32,
            usize,
            Vec3,
            rapier3d::prelude::Cuboid,
            &marten::level::VoxelColliderData,
        ) -> bool,
    ) -> bool {
        let (id, _) = self.block(p).unwrap();
        let mat = &physics.voxel_collider_map.voxel_colliders[id as usize - 1];
        if mat.is_fluid {
            return false;
        }
        for (i, &(x, y, z, u, v, w)) in mat.collision_boxes.iter().enumerate() {
            let lo = Vec3::new(x, y, z);
            let hi = Vec3::new(u, v, w);
            let center = (p.as_dvec3() - com + lo.as_dvec3().midpoint(hi.as_dvec3())).as_vec3();
            if visit(
                id,
                i,
                center,
                rapier3d::prelude::Cuboid::new(hi * 0.5 - lo * 0.5),
                mat,
            ) {
                return true;
            }
        }
        false
    }

    pub fn insert(&mut self, key: IVec3, chunk: ChunkSection, mask: SectionMask) {
        self.blocks.insert(key, chunk);
        self.occupied.edit(key, |m| *m = mask);
    }

    pub fn remove(&mut self, key: IVec3) -> Option<(ChunkSection, SectionMask)> {
        let chunk = self.blocks.remove(&key)?;
        let mut mask = SectionMask::default();
        self.occupied.edit(key, |m| mask = std::mem::take(m));
        Some((chunk, mask))
    }

    pub fn change(&mut self, p: IVec3, state: marten::level::BlockState) -> bool {
        let key: IVec3 = p >> 4;
        let Some(chunk) = self.blocks.get_mut(&key) else {
            return false;
        };
        chunk.set_block(p.x & 15, p.y & 15, p.z & 15, state);
        self.occupied.edit(key, |m| m.set(p, state.0 != 0));
        true
    }

    pub fn block(&self, p: IVec3) -> Option<marten::level::BlockState> {
        let q = p & IVec3::splat(15);
        Some(self.blocks.get(&(p >> 4))?.get_block(q.x, q.y, q.z))
    }
}

pub type ReportedCollisionBuffer = Mutex<Vec<ReportedCollision>>;

pub struct SimulationSceneData {
    pub rigid_bodies: HashMap<LevelColliderID, RigidBodyHandle>,

    pub pipeline: PhysicsPipeline,
    pub rigid_body_set: RigidBodySet,
    pub collider_set: ColliderSet,
    pub island_manager: IslandManager,
    pub broad_phase: DefaultBroadPhase,
    pub narrow_phase: NarrowPhase,
    pub impulse_joint_set: ImpulseJointSet,
    pub multibody_joint_set: MultibodyJointSet,
    pub soft_body_set: SoftBodySet,
    pub ccd_solver: CCDSolver,
    pub physics_hooks: SablePhysicsHooks,
    pub event_handler: SableEventHandler,
}

#[derive(Default)]
pub struct SableSceneData {
    /// A 3-dimensional map of chunk sections for collision.
    /// chunk coordinates -> chunk section
    pub main_level_chunks: ChunkMap,
    pub unclaimed: ChunkMap,
    pub unclaimed_keys: SectionIndex,
    pub uploaded_materials: std::collections::HashSet<u32>,
    pub dirty: Vec<crate::DirtyRegion>,
    pub section_owners: HashMap<IVec3, LevelColliderID>,
    pub terrain: SectionIndex,
    pub liquid: SectionIndex,

    /// The companion joint set
    pub joint_set: SableJointSet,

    /// Rope map
    pub rope_map: RopeMap,

    pub level_colliders: HashMap<LevelColliderID, ActiveLevelColliderInfo>,
}

/// A physics scene
pub struct PhysicsScene {
    pub voxel_revision: std::sync::atomic::AtomicU64,
    pub callback_edits: Mutex<Vec<(u64, crate::DirtyRegion)>>,
    pub poisoned: std::sync::atomic::AtomicBool,
    pub published: RwLock<HashMap<i32, [f64; 13]>>,
    pub sim_data: RwLock<SimulationSceneData>,
    pub sable_data: Arc<RwLock<SableSceneData>>,

    /// All collisions substantial enough to be considered for collision events.
    pub reported_collisions: Arc<ReportedCollisionBuffer>,

    pub manifold_blocks: Arc<ManifoldBlocks>,

    /// The handle to a static rigidbody
    pub ground_handle: RigidBodyHandle,

    /// The current gravity vector for all bodies. [m/s^2]
    pub gravity: Vec3,

    /// Universal linear drag applied to all bodies
    pub universal_drag: Real,
}

#[derive(Default)]
pub struct ManifoldBlocks {
    pub pairs: dashmap::DashMap<u32, Vec<SableManifoldInfo>>,
    pub next: std::sync::atomic::AtomicU32,
}

#[derive(Clone, Copy)]
pub struct SableManifoldInfo {
    pub pos_a: IVec3,
    pub pos_b: IVec3,
    pub col_a: u32,
    pub col_b: u32,
}
