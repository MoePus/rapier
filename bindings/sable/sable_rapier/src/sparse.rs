// Formal source pin: formal/RapierVerify/SparseVoxelIndex.lean sha256:8e565e690aac57fce11410f4bf3d559e9ede4c1d598d36fe8ba7e3d57f48cf78
use rapier3d::glamx::IVec3;

#[cfg(test)]
thread_local! {
    pub(crate) static VISITS: std::cell::Cell<[usize; 4]> = const { std::cell::Cell::new([0; 4]) };
}

#[cfg(test)]
fn count(i: usize) {
    VISITS.set({
        let mut counts = VISITS.get();
        counts[i] += 1;
        counts
    });
}

#[derive(Debug)]
pub struct SectionMask {
    words: [u64; 64],
    summary: u64,
}

impl Default for SectionMask {
    fn default() -> Self {
        Self {
            words: [0; 64],
            summary: 0,
        }
    }
}

impl SectionMask {
    pub fn set(&mut self, p: IVec3, occupied: bool) {
        let w = ((p.y & 15) * 4 + ((p.z & 15) >> 2)) as usize;
        let bit = 1 << (((p.z & 3) << 4) + (p.x & 15));
        if occupied {
            self.words[w] |= bit;
            self.summary |= 1 << w;
        } else {
            self.words[w] &= !bit;
            if self.words[w] == 0 {
                self.summary &= !(1 << w);
            }
        }
    }

    fn bounds(&self, origin: IVec3) -> (IVec3, IVec3) {
        debug_assert_ne!(self.summary, 0);
        let mut xs = 0;
        let mut zs = 0;
        for w in set_bits(self.summary) {
            let word = self.words[w as usize];
            xs |= word | word >> 16 | word >> 32 | word >> 48;
            for row in 0..4 {
                if (word >> (16 * row)) as u16 != 0 {
                    zs |= 1u32 << ((w % 4) * 4 + row);
                }
            }
        }
        let xs = xs as u16;
        (
            origin
                + IVec3::new(
                    xs.trailing_zeros() as i32,
                    (self.summary.trailing_zeros() / 4) as i32,
                    zs.trailing_zeros() as i32,
                ),
            origin
                + IVec3::new(
                    xs.ilog2() as i32,
                    (self.summary.ilog2() / 4) as i32,
                    zs.ilog2() as i32,
                ),
        )
    }

    pub(crate) fn query(
        &self,
        origin: IVec3,
        axes: [u16; 3],
        emit: &mut impl FnMut(IVec3) -> bool,
    ) -> bool {
        let xs = u64::from(axes[0]) * 0x0001_0001_0001_0001;
        for w in set_bits(self.summary) {
            let y = w / 4;
            let z = (w as i32 % 4) * 4;
            let rows = (axes[2] >> z) & 15;
            if axes[1] & (1 << y) == 0 || rows == 0 {
                continue;
            }
            let rows = (u64::from(rows) * 0x0000_2000_4000_8001) & 0x0001_0001_0001_0001;
            #[cfg(test)]
            count(2);
            let rows = rows * 0xffff;
            for k in set_bits(self.words[w as usize] & xs & rows) {
                #[cfg(test)]
                count(3);
                if emit(origin + IVec3::new((k % 16) as i32, (w / 4) as i32, z + (k / 16) as i32)) {
                    return true;
                }
            }
        }
        false
    }
}

fn set_bits(mut mask: u64) -> impl Iterator<Item = u32> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let bit = mask.trailing_zeros();
        mask &= mask - 1;
        Some(bit)
    })
}

pub struct BlockRange {
    lo: IVec3,
    hi: IVec3,
}

impl BlockRange {
    pub fn new(lo: IVec3, hi: IVec3) -> Self {
        Self { lo, hi }
    }

    pub fn meets(&self, a: IVec3, b: IVec3) -> bool {
        a.cmple(self.hi).all() && self.lo.cmple(b).all()
    }

    pub(crate) fn axis_mask(&self, i: usize, origin: i32) -> u16 {
        let prefix = |len: i64| ((1u32 << len.clamp(0, 16)) - 1) as u16;
        prefix(i64::from(self.hi[i]) - i64::from(origin) + 1)
            & !prefix(i64::from(self.lo[i]) - i64::from(origin))
    }
}

#[derive(Debug)]
enum Contents {
    Section(Box<SectionMask>),
    Split([usize; 2]),
    Free,
}

#[derive(Debug)]
struct Node {
    lo: IVec3,
    hi: IVec3,
    contents: Contents,
}

/// A compressed binary radix tree over section coordinates. Child bounds are in block units.
/// Branches split on the most significant differing coordinate bit, breaking ties by axis.
#[derive(Default, Debug)]
pub struct SectionIndex {
    nodes: Vec<Node>,
    free: Vec<usize>,
    root: Option<usize>,
}

fn split_bit(a: IVec3, b: IVec3) -> i32 {
    let d = (a ^ b).as_uvec3();
    (0..3)
        .map(|axis| (31 - d[axis].leading_zeros() as i32) * 3 + axis as i32)
        .max()
        .unwrap()
}

fn child(key: IVec3, bit: i32) -> usize {
    ((key[(bit % 3) as usize] >> (bit / 3)) & 1) as usize
}

impl SectionIndex {
    fn allocate(&mut self, node: Node) -> usize {
        if let Some(i) = self.free.pop() {
            self.nodes[i] = node;
            i
        } else {
            self.nodes.push(node);
            self.nodes.len() - 1
        }
    }

    fn retire(&mut self, i: usize) {
        self.nodes[i].contents = Contents::Free;
        self.free.push(i);
    }

    pub fn edit(&mut self, key: IVec3, f: impl FnOnce(&mut SectionMask)) {
        self.root = self.edit_at(self.root, key, f);
    }

    fn edit_at(
        &mut self,
        index: Option<usize>,
        key: IVec3,
        edit: impl FnOnce(&mut SectionMask),
    ) -> Option<usize> {
        let origin = key << 4;
        if let Some(i) = index {
            let node = &mut self.nodes[i];
            let first = node.lo >> 4;
            let split = split_bit(first, node.hi >> 4);
            let differing = split_bit(first, key);
            if differing <= split {
                match &mut node.contents {
                    Contents::Section(mask) => {
                        edit(mask);
                        if mask.summary == 0 {
                            self.retire(i);
                            return None;
                        }
                        (node.lo, node.hi) = mask.bounds(origin);
                    }
                    Contents::Split(children) => {
                        let mut children = *children;
                        let side = child(key, split);
                        let sibling = children[1 - side];
                        let Some(changed) = self.edit_at(Some(children[side]), key, edit) else {
                            self.retire(i);
                            return Some(sibling);
                        };
                        children[side] = changed;
                        let lo = self.nodes[changed].lo.min(self.nodes[sibling].lo);
                        let hi = self.nodes[changed].hi.max(self.nodes[sibling].hi);
                        self.nodes[i] = Node {
                            lo,
                            hi,
                            contents: Contents::Split(children),
                        };
                    }
                    Contents::Free => unreachable!(),
                }
                return Some(i);
            }
        }

        let mut mask = SectionMask::default();
        edit(&mut mask);
        if mask.summary == 0 {
            return index;
        }
        let (lo, hi) = mask.bounds(origin);
        let new = self.allocate(Node {
            lo,
            hi,
            contents: Contents::Section(Box::new(mask)),
        });
        let Some(old) = index else { return Some(new) };
        let old_node = &self.nodes[old];
        let bit = split_bit(old_node.lo >> 4, key);
        let mut children = [old; 2];
        children[child(key, bit)] = new;
        Some(self.allocate(Node {
            lo: lo.min(old_node.lo),
            hi: hi.max(old_node.hi),
            contents: Contents::Split(children),
        }))
    }

    pub fn section_count(&self) -> usize {
        (self.nodes.len() - self.free.len()).div_ceil(2)
    }

    pub fn bounds(&self) -> Option<(IVec3, IVec3)> {
        self.root.map(|i| (self.nodes[i].lo, self.nodes[i].hi))
    }

    pub fn query(&self, q: &BlockRange, mut emit: impl FnMut(IVec3) -> bool) -> bool {
        self.sections(
            |a, b| q.meets(a, b),
            |origin, mask| {
                let axes = std::array::from_fn(|i| q.axis_mask(i, origin[i]));
                mask.query(origin, axes, &mut emit)
            },
        )
    }

    pub fn sections(
        &self,
        mut meets: impl FnMut(IVec3, IVec3) -> bool,
        mut leaf: impl FnMut(IVec3, &SectionMask) -> bool,
    ) -> bool {
        fn visit(
            index: &SectionIndex,
            i: usize,
            meets: &mut impl FnMut(IVec3, IVec3) -> bool,
            leaf: &mut impl FnMut(IVec3, &SectionMask) -> bool,
        ) -> bool {
            let node = &index.nodes[i];
            #[cfg(test)]
            count(0);
            if !meets(node.lo, node.hi) {
                return false;
            }
            match &node.contents {
                Contents::Section(mask) => {
                    #[cfg(test)]
                    count(1);
                    leaf(node.lo & IVec3::splat(!15), mask)
                }
                Contents::Split([a, b]) => {
                    visit(index, *a, meets, leaf) || visit(index, *b, meets, leaf)
                }
                Contents::Free => unreachable!(),
            }
        }
        self.root
            .is_some_and(|i| visit(self, i, &mut meets, &mut leaf))
    }
}
