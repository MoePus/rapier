//! Solver access to the contact manifolds selected for each graph edge.

use crate::alloc_prelude::*;
use crate::dynamics::solver::solver_contact_graph::ContactRef;
use crate::geometry::{ContactManifold, ContactPair};
use core::marker::PhantomData;

pub(crate) struct ManifoldStore<'a> {
    pairs: Vec<*mut [ContactManifold]>,
    borrow: PhantomData<&'a mut [ContactManifold]>,
}

// The table is immutable. Readers share individual manifolds, and writeback
// requires exclusive access to the addressed element.
unsafe impl Sync for ManifoldStore<'_> {}

impl<'a> ManifoldStore<'a> {
    pub(crate) fn new(pairs: impl Iterator<Item = &'a mut ContactPair>) -> Self {
        Self {
            pairs: pairs
                .map(|p| p.solver_manifolds_mut() as *mut [_])
                .collect(),
            borrow: PhantomData,
        }
    }

    #[inline]
    fn manifold_ptr(&self, r: ContactRef) -> *mut ContactManifold {
        let slice = self.pairs[r.edge as usize];
        assert!(
            (r.manifold as usize) < slice.len(),
            "stale ContactRef manifold ordinal"
        );
        unsafe { slice.cast::<ContactManifold>().add(r.manifold as usize) }
    }

    #[inline]
    pub(crate) fn get(&self, r: ContactRef) -> &ContactManifold {
        unsafe { &*self.manifold_ptr(r) }
    }

    #[inline]
    pub(crate) fn prefetch_pair(&self, r: ContactRef) {
        if let Some(slice) = self.pairs.get(r.edge as usize) {
            crate::utils::prefetch_read::<0, _>(slice);
        }
    }

    #[inline]
    pub(crate) fn prefetch_manifold(&self, r: ContactRef) {
        if !r.is_padding() {
            crate::utils::prefetch_read::<4, _>(self.manifold_ptr(r));
        }
    }

    /// # Safety
    /// Until the borrow ends, no other access to this manifold is permitted.
    #[inline]
    #[allow(clippy::mut_from_ref)]
    pub(crate) unsafe fn get_mut(&self, r: ContactRef) -> &mut ContactManifold {
        unsafe { &mut *self.manifold_ptr(r) }
    }
}
