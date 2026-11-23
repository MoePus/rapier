// Formal source pin: formal/RapierVerify/SparseVoxelIndex.lean sha256:8e565e690aac57fce11410f4bf3d559e9ede4c1d598d36fe8ba7e3d57f48cf78
//! A sparse voxel world.

use jni::objects::{GlobalRef, JMethodID};

/// log_2 of the size of a chunk
pub const CHUNK_SHIFT: u8 = 4;

/// The size of a chunk in blocks
pub const CHUNK_SIZE: u8 = 1 << CHUNK_SHIFT;

/// (Block Physics ID, Voxel Physics State)
pub type BlockState = (u32, VoxelPhysicsState);

/// A 16x16x16 voxel chunk.
/// Blocks are stored in xzy order. (x fastest changing)
#[derive(Debug)]
pub struct ChunkSection {
    occupied: u16,
    blocks: Option<Box<[i32; 4096]>>,
}

impl ChunkSection {
    pub fn new(mut blocks: [i32; 4096], mut visit: impl FnMut(usize, BlockState)) -> Self {
        let mut occupied = 0;
        for (i, b) in blocks.iter_mut().enumerate() {
            let id = *b as u32 >> 16;
            if id == 0 {
                *b = 0;
            } else {
                occupied += 1;
                visit(i, (id, ALL_VOXEL_PHYSICS_STATES[*b as u16 as usize]));
            }
        }
        Self {
            occupied,
            blocks: (occupied != 0).then(|| Box::new(blocks)),
        }
    }

    /// Computes the index of a coordinate inside the chunk.
    #[inline(always)]
    fn get_index(&self, x: i32, y: i32, z: i32) -> usize {
        assert!(((x | y | z) as u32) < CHUNK_SIZE as u32);
        (x + (z << 4) + (y << 8)) as usize
    }

    /// Sets the block at the given coordinate.
    pub fn set_block(&mut self, x: i32, y: i32, z: i32, state: BlockState) {
        let index = self.get_index(x, y, z);
        let packed = if state.0 == 0 {
            0
        } else {
            ((state.0 << 16) | state.1 as u32) as i32
        };
        if packed != 0 || self.blocks.is_some() {
            let cell = &mut self.blocks.get_or_insert_with(|| Box::new([0; 4096]))[index];
            self.occupied = self.occupied + u16::from(packed != 0) - u16::from(*cell != 0);
            *cell = packed;
            if self.occupied == 0 {
                self.blocks = None;
            }
        }
    }

    /// Gets the block at the given coordinate.
    pub fn get_block(&self, x: i32, y: i32, z: i32) -> BlockState {
        let index = self.get_index(x, y, z);
        let packed = self.blocks.as_ref().map_or(0, |blocks| blocks[index]) as u32;
        (packed >> 16, ALL_VOXEL_PHYSICS_STATES[packed as u16 as usize])
    }
}

/// The physics data of a blockstate
#[derive(Debug)]
pub struct VoxelColliderData {
    pub geometry_revision: u64,
    /// Collision boxes within the 0-1 voxel space.
    /// Formatted [min_x, min_y, min_z, max_x, max_y, max_z]
    pub collision_boxes: Vec<(f32, f32, f32, f32, f32, f32)>,

    /// If this should be treated as a fluid for buoyancy
    pub is_fluid: bool,

    /// The friction multiplier
    pub friction: f32,
    pub volume: f32,
    pub restitution: f32,

    /// If this block has special contact behavior
    pub contact_events: Option<(GlobalRef, JMethodID)>,
}

pub const NEEDS_HOOKS_USER_DATA: u32 = 1;

impl VoxelColliderData {
    pub fn needs_hooks(&self) -> bool {
        self.contact_events.is_some() || self.friction != 1.0 || self.restitution != 0.0
    }
}

pub fn needs_hooks(data: u32) -> bool {
        data & NEEDS_HOOKS_USER_DATA > 0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoxelPhysicsState {
    Empty,
    Face,
    Edge,
    Corner,
    Interior,
}

pub const ALL_VOXEL_PHYSICS_STATES: [VoxelPhysicsState; 5] = [
    VoxelPhysicsState::Empty,
    VoxelPhysicsState::Face,
    VoxelPhysicsState::Edge,
    VoxelPhysicsState::Corner,
    VoxelPhysicsState::Interior,
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_sections_release_their_block_page() {
        let mut section = ChunkSection::new([VoxelPhysicsState::Interior as i32; 4096], |_, _| {});
        assert!(section.blocks.is_none());
        assert_eq!(section.get_block(3, 2, 1), (0, VoxelPhysicsState::Empty));
        section.set_block(3, 2, 1, (1, VoxelPhysicsState::Corner));
        section.set_block(1, 2, 3, (2, VoxelPhysicsState::Face));
        section.set_block(1, 2, 3, (0, VoxelPhysicsState::Face));
        assert_eq!(section.get_block(3, 2, 1), (1, VoxelPhysicsState::Corner));
        section.set_block(3, 2, 1, (0, VoxelPhysicsState::Face));
        assert!(section.blocks.is_none());
    }
}
