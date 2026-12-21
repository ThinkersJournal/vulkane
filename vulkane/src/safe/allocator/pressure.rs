// SPDX-License-Identifier: MIT OR Apache-2.0
//! Budget-pressure callback state and evaluation.

use super::*;

/// Erased-type alias for a registered pressure callback. Used in a
/// few places that would otherwise hit `clippy::type_complexity`.
pub(super) type PressureCallbackFn = Arc<dyn Fn(PressureEvent) + Send + Sync>;

/// Internal state for the pressure-callback system.
pub(super) struct PressureState {
    pub(super) next_id: u64,
    pub(super) callbacks: Vec<PressureCallbackEntry>,
}

pub(super) struct PressureCallbackEntry {
    pub(super) id: u64,
    pub(super) threshold: f64,
    pub(super) hysteresis: f64,
    pub(super) callback: PressureCallbackFn,
    /// Per-heap latch: `latched[h]` is `true` iff this callback has
    /// fired a `Crossed` event on heap `h` and has not yet fired the
    /// matching `Relieved` event. Vulkan caps heap count at
    /// `VK_MAX_MEMORY_HEAPS = 16`.
    pub(super) latched: [bool; 16],
}

/// Evaluates the registered budget-pressure callbacks.
pub(super) struct PressureMonitor {
    physical: PhysicalDevice,
    memory_properties: VkPhysicalDeviceMemoryProperties,
    /// Registered callbacks + their per-heap latch state. Held behind its
    /// own `Mutex` rather than folded into [`PoolState`] so we can invoke
    /// callbacks *after* releasing the pool lock, preventing callback code
    /// from re-entering the allocator and deadlocking on itself.
    pub(super) state: Mutex<PressureState>,
}

impl PressureMonitor {
    pub(super) fn new(
        physical: PhysicalDevice,
        memory_properties: VkPhysicalDeviceMemoryProperties,
    ) -> Self {
        Self {
            physical,
            memory_properties,
            state: Mutex::new(PressureState {
                next_id: 1,
                callbacks: Vec::new(),
            }),
        }
    }

    /// Which memory heap backs the given memory type. Returns
    /// `u32::MAX` for out-of-range indices (should never happen in
    /// correct code — the allocator itself generates every
    /// `memory_type_index` from a Vulkan query).
    pub(super) fn heap_index_for_memory_type(&self, memory_type_index: u32) -> u32 {
        if memory_type_index >= self.memory_properties.memoryTypeCount {
            return u32::MAX;
        }
        self.memory_properties.memoryTypes[memory_type_index as usize].heapIndex
    }

    /// Evaluate every registered pressure callback against the current
    /// budget state for `heap_index`, latch the transitions, and invoke
    /// any callbacks whose threshold was just crossed or relieved.
    ///
    /// `predictive_size`: when `Some`, this is a
    /// [`PressureKind::Predictive`] check triggered from
    /// [`AllocatorBudget::would_fit`] — we evaluate the transitions against
    /// `current_usage + predictive_size` but **do not** update the
    /// `latched` bits (predictive events are advisory and must not
    /// suppress a real `Crossed` event on a subsequent allocation).
    /// When `None`, this is a reactive pass after an allocate/free —
    /// normal latch transitions apply.
    ///
    /// Never holds the [`PoolState`] lock; callers are expected to
    /// have dropped it before entering.
    pub(super) fn fire_for_heap(&self, heap_index: u32, predictive_size: Option<u64>) {
        if heap_index >= self.memory_properties.memoryHeapCount || heap_index >= 16 {
            return;
        }
        // Snapshot budget. Safe to do without holding pools lock.
        let Some(budget) = self.physical.memory_budget() else {
            return;
        };
        let h = heap_index as usize;
        if h >= budget.heap_count as usize {
            return;
        }
        let raw_usage = budget.usage[h];
        let raw_budget = budget.budget[h];
        let projected_usage = match predictive_size {
            Some(n) => raw_usage.saturating_add(n),
            None => raw_usage,
        };
        let fraction = if raw_budget == 0 {
            0.0
        } else {
            projected_usage as f64 / raw_budget as f64
        };

        // Collect events to fire under the pressure lock, update latches,
        // then release the lock before invoking the callbacks so they
        // can call back into the allocator without deadlocking.
        let mut to_fire: Vec<(PressureCallbackFn, PressureEvent)> = Vec::new();
        {
            let mut ps = self.state.lock().unwrap();
            for cb in ps.callbacks.iter_mut() {
                let above = fraction >= cb.threshold;
                let below_low = fraction < (cb.threshold - cb.hysteresis).max(0.0);
                match predictive_size {
                    Some(n) => {
                        // Predictive: fire only when the projection
                        // would push us above the threshold AND we're
                        // not already latched (otherwise we'd be
                        // notifying about a state the caller already
                        // knows about via Crossed).
                        if above && !cb.latched[h] {
                            to_fire.push((
                                Arc::clone(&cb.callback),
                                PressureEvent {
                                    heap_index,
                                    current_usage: raw_usage,
                                    budget: raw_budget,
                                    fraction,
                                    threshold: cb.threshold,
                                    kind: PressureKind::Predictive,
                                    predictive_size: n,
                                },
                            ));
                        }
                    }
                    None => {
                        if above && !cb.latched[h] {
                            cb.latched[h] = true;
                            to_fire.push((
                                Arc::clone(&cb.callback),
                                PressureEvent {
                                    heap_index,
                                    current_usage: raw_usage,
                                    budget: raw_budget,
                                    fraction,
                                    threshold: cb.threshold,
                                    kind: PressureKind::Crossed,
                                    predictive_size: 0,
                                },
                            ));
                        } else if below_low && cb.latched[h] {
                            cb.latched[h] = false;
                            to_fire.push((
                                Arc::clone(&cb.callback),
                                PressureEvent {
                                    heap_index,
                                    current_usage: raw_usage,
                                    budget: raw_budget,
                                    fraction,
                                    threshold: cb.threshold,
                                    kind: PressureKind::Relieved,
                                    predictive_size: 0,
                                },
                            ));
                        }
                    }
                }
            }
        }
        for (cb, event) in to_fire {
            cb(event);
        }
    }

    /// Fire pressure for a memory-type index (resolves heap and
    /// delegates). Used by the allocate/free hot paths.
    pub(super) fn fire_for_memory_type(
        &self,
        memory_type_index: u32,
        predictive_size: Option<u64>,
    ) {
        let heap = self.heap_index_for_memory_type(memory_type_index);
        if heap == u32::MAX {
            return;
        }
        self.fire_for_heap(heap, predictive_size);
    }
}
