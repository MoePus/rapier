// Formal source pin: formal/RapierVerify/SparseVoxelIndex.lean sha256:8e565e690aac57fce11410f4bf3d559e9ede4c1d598d36fe8ba7e3d57f48cf78
use jni::JNIEnv;
use jni::objects::{JClass, JDoubleArray, JObject};
use jni::sys::{jboolean, jdouble, jint};
use marten::Real;
use marten::level::VoxelColliderData;

use crate::get_physics_state_mut;

/// The physics data of a blockstate
#[derive(Debug)]
pub struct VoxelColliderMap {
    pub(crate) voxel_colliders: Vec<VoxelColliderData>,
}

impl VoxelColliderMap {
    pub fn new() -> Self {
        Self {
            voxel_colliders: Vec::new(),
        }
    }

    pub fn insert(&mut self, data: VoxelColliderData) -> jint {
        let next_index = self.voxel_colliders.len();
        if next_index >= u16::MAX as usize {
            return -1;
        }
        self.voxel_colliders.push(data);
        next_index as jint
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_newVoxelCollider<
    'local,
>(
    env: JNIEnv<'local>,
    _class: JClass<'local>,
    friction: jdouble,
    volume: jdouble,
    restitution: jdouble,
    is_fluid: jboolean,
    contact_events: JObject,
) -> jint {
    register_material(env, friction,volume,restitution,is_fluid,contact_events,Vec::new())
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_createVoxelMaterial(
    env: JNIEnv, _class: JClass, friction: jdouble, volume: jdouble, restitution: jdouble,
    is_fluid: jboolean, callback: JObject, boxes: JDoubleArray,
) -> jint {
    if boxes.is_null() {
        return -1;
    }
    let Ok(len) = env.get_array_length(&boxes) else {
        return -1;
    };
    if len % 6 != 0 {
        return -1;
    }
    let mut values = vec![0.; len as usize];
    if env.get_double_array_region(&boxes, 0, &mut values).is_err() {
        return -1;
    }
    if !crate::finite(&values) {
        return -1;
    }
    let mut bounds = Vec::with_capacity(values.len() / 6);
    for b in values.chunks_exact(6) {
        let Some(cuboid) = material_box(b) else {return -1};
        bounds.push(cuboid);
    }
    register_material(env,friction,volume,restitution,is_fluid,callback,bounds)
}

type BoxBounds = (Real,Real,Real,Real,Real,Real);

fn material_box(b: &[f64]) -> Option<BoxBounds> {
    (0..3).all(|i| b[i] <= b[i + 3]).then(|| {
        (
            b[0] as Real,
            b[1] as Real,
            b[2] as Real,
            b[3] as Real,
            b[4] as Real,
            b[5] as Real,
        )
    })
}

fn register_material(mut env: JNIEnv,friction:f64,volume:f64,restitution:f64,is_fluid:jboolean,
    contact_events:JObject,collision_boxes:Vec<BoxBounds>) -> jint {
    if ![friction,volume,restitution].iter().all(|&v| (v as Real).is_finite()) {return -1}
    let contact_events = if contact_events.is_null() {
        None
    } else {
        let Ok(class) = env.get_object_class(&contact_events) else {
            return -1;
        };
        let Ok(method) = env.get_method_id(class, "onCollision", "(IIIIIIDDDDZ)[D") else {
            let _ = env.exception_clear();
            return -1;
        };
        let Ok(target) = env.new_global_ref(contact_events) else {
            return -1;
        };
        Some((target, method))
    };

    let Some(mut state) = get_physics_state_mut() else {
        return -1;
    };
    state.voxel_collider_map.insert(VoxelColliderData {
        geometry_revision: 0,
        collision_boxes,
        is_fluid: is_fluid > 0,
        friction: friction as Real,
        volume: volume as Real,
        restitution: restitution as Real,
        contact_events,
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_addVoxelColliderBox<
    'local,
>(
    env: JNIEnv<'local>,
    _class: JClass<'local>,
    index: jint,
    box_bounds: JDoubleArray<'local>,
) {
    let Some(bounds) = crate::read_doubles::<6>(&env, &box_bounds) else {
        return;
    };

    edit_boxes(index, |boxes| {
        boxes.push(material_box(&bounds)?);
        Some(())
    });
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_clearVoxelColliderBoxes<
    'local,
>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    index: jint,
) {
    edit_boxes(index, |boxes| {
        boxes.clear();
        Some(())
    });
}

fn edit_boxes(index: jint, edit: impl FnOnce(&mut Vec<BoxBounds>) -> Option<()>) {
    let Some(mut state) = get_physics_state_mut() else {
        return;
    };
    if let Some(data) = state
        .voxel_collider_map
        .voxel_colliders
        .get_mut(index as usize)
    {
        if edit(&mut data.collision_boxes).is_none() {
            return;
        }
        data.geometry_revision += 1;
        refresh_material(index as u32 + 1, &state.voxel_collider_map);
    }
}

fn refresh_material(id: u32, materials: &VoxelColliderMap) {
    use crate::scene::ChunkMap;
    use crate::{IVec3, SableSceneData};
    let mut matches = Vec::new();
    let mut sections =
        |chunks: &ChunkMap,
         bounds: Option<crate::BlockRange>,
         visit: &mut dyn FnMut(IVec3, &[(IVec3, marten::level::BlockState)])| {
            chunks.occupied.sections(
                |a, b| bounds.as_ref().is_none_or(|r| r.meets(a, b)),
                |origin, mask| {
                    let key = origin >> 4;
                    let chunk = &chunks.blocks[&key];
                    let axes = bounds.as_ref().map_or([u16::MAX; 3], |r| {
                        std::array::from_fn(|i| r.axis_mask(i, origin[i]))
                    });
                    matches.clear();
                    mask.query(IVec3::ZERO, axes, &mut |p| {
                        let state = chunk.get_block(p.x, p.y, p.z);
                        if state.0 == id {
                            matches.push((origin + p, state));
                        }
                        false
                    });
                    if !matches.is_empty() {
                        visit(key, &matches);
                    }
                    false
                },
            );
        };
    for scene in crate::SCENES.iter() {
        let Ok(mut data) = scene.sable_data.write() else {
            continue;
        };
        if data.uploaded_materials.contains(&id) {
            let SableSceneData {
                main_level_chunks,
                terrain,
                liquid,
                level_colliders,
                dirty,
                ..
            } = &mut *data;
            sections(main_level_chunks, None, &mut |key, cells| {
                terrain.edit(key, |m| {
                    for &(p, state) in cells {
                        m.set(p, crate::has_surface(state, materials));
                        crate::mark_dirty(dirty, (None, p, p));
                    }
                });
                liquid.edit(key, |m| {
                    for &(p, state) in cells {
                        m.set(p, crate::has_liquid(state, materials));
                    }
                });
            });
            for (&owner, body) in level_colliders {
                let Some((lo, hi)) = body.local_bounds else {
                    continue;
                };
                sections(
                    &body.chunk_map,
                    Some(crate::BlockRange::new(lo, hi)),
                    &mut |key, cells| {
                        body.surface.edit(key, |m| {
                            for &(p, state) in cells {
                                m.set(p, crate::has_surface(state, materials));
                                crate::mark_dirty(dirty, (Some(owner), p, p));
                            }
                        });
                    },
                );
            }
        }
        scene.record_voxel_edit((None, crate::IVec3::MIN, crate::IVec3::MAX));
    }
}
