use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::topology::Topology;
use crate::types::{NicId, TimestampNs};

/// Per-(local_nic, remote_nic) rail health state with exponential backoff cooldown.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RailState {
    error_count: u32,
    cooldown_ns: TimestampNs,
    last_error_ns: TimestampNs,
    paused: bool,
    paused_at_ns: TimestampNs,
    resume_at_ns: TimestampNs,
}

impl RailState {
    #[inline]
    fn cooldown_elapsed(&self, now_ns: TimestampNs) -> bool {
        now_ns.saturating_sub(self.paused_at_ns) >= self.cooldown_ns
    }

    pub fn error_count(&self) -> u32 {
        self.error_count
    }

    pub fn cooldown_ns(&self) -> TimestampNs {
        self.cooldown_ns
    }

    pub fn last_error_ns(&self) -> TimestampNs {
        self.last_error_ns
    }

    pub fn paused(&self) -> bool {
        self.paused
    }

    pub fn resume_at_ns(&self) -> TimestampNs {
        self.resume_at_ns
    }
}

/// Deterministic circuit-breaker & rail-optimized routing monitor.
///
/// Every method takes `now_ns: TimestampNs` explicitly rather than reading wall
/// time internally, keeping rail transitions 100% deterministic and directly
/// verifiable against the Quint specification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RailMonitor {
    error_threshold: u32,
    error_window_ns: TimestampNs,
    base_cooldown_ns: TimestampNs,
    max_cooldown_ns: TimestampNs,
    rail_states: BTreeMap<(NicId, NicId), RailState>,
    /// Preferred direct rail: `local_nic -> remote_nic`.
    direct_rails: BTreeMap<NicId, NicId>,
}

impl RailMonitor {
    pub fn new(
        error_threshold: u32,
        error_window_ns: TimestampNs,
        base_cooldown_ns: TimestampNs,
        max_cooldown_ns: TimestampNs,
    ) -> Self {
        let base_cooldown_ns = base_cooldown_ns.max(1);
        Self {
            error_threshold: error_threshold.max(1),
            error_window_ns,
            base_cooldown_ns,
            max_cooldown_ns: max_cooldown_ns.max(base_cooldown_ns),
            rail_states: BTreeMap::new(),
            direct_rails: BTreeMap::new(),
        }
    }

    pub fn rail_states(&self) -> &BTreeMap<(NicId, NicId), RailState> {
        &self.rail_states
    }

    pub fn direct_rails(&self) -> &BTreeMap<NicId, NicId> {
        &self.direct_rails
    }

    /// Initialize default full-mesh rail states and NUMA-aligned direct rails
    /// from local and remote topologies (clears prior rail states).
    pub fn load_default(&mut self, local: &Topology, remote: &Topology) {
        self.rail_states.clear();
        self.load_default_preserving(local, remote);
    }

    /// Populate full-mesh rail entries and NUMA-aligned direct rails while
    /// preserving any existing failure / cooldown state on already-known rails.
    pub fn load_default_preserving(&mut self, local: &Topology, remote: &Topology) {
        self.direct_rails.clear();

        let local_nics = local.rdma_nic_ids();
        let remote_nics = remote.rdma_nic_ids();
        self.rail_states
            .retain(|(l, r), _| local_nics.contains(l) && remote_nics.contains(r));
        for &l in &local_nics {
            for &r in &remote_nics {
                self.rail_states.entry((l, r)).or_default();
            }
        }

        let mut remote_load: BTreeMap<NicId, usize> =
            remote_nics.iter().map(|&r| (r, 0)).collect();

        for &l in &local_nics {
            let l_numa = local.get_nic(l).map(|n| n.numa_node).unwrap_or(0);
            // Prefer least-loaded remote NIC on matching NUMA node, then any remote NIC.
            let best_same_numa = remote_nics
                .iter()
                .copied()
                .filter(|&r| remote.get_nic(r).map(|n| n.numa_node) == Some(l_numa))
                .min_by_key(|r| (remote_load[r], r.0));

            let chosen = best_same_numa
                .or_else(|| remote_nics.iter().copied().min_by_key(|r| (remote_load[r], r.0)));

            if let Some(r) = chosen {
                *remote_load.entry(r).or_insert(0) += 1;
                self.direct_rails.insert(l, r);
            }
        }
    }

    /// Check if rail `(local_nic, remote_nic)` is currently available at `now_ns`.
    /// Automatically resumes a paused rail whose cooldown has elapsed.
    /// Unknown/uninitialized rails default to available (`true`), consistent with `is_available_at`.
    pub fn is_available(&mut self, local_nic: NicId, remote_nic: NicId, now_ns: TimestampNs) -> bool {
        let Some(st) = self.rail_states.get_mut(&(local_nic, remote_nic)) else {
            return true;
        };
        if st.paused {
            if st.cooldown_elapsed(now_ns) {
                st.paused = false;
                st.error_count = 0;
                return true;
            }
            return false;
        }
        true
    }

    /// Pure (non-mutating) availability check at `now_ns`.
    /// Unknown/uninitialized rails default to available (`true`).
    pub fn is_available_at(&self, local_nic: NicId, remote_nic: NicId, now_ns: TimestampNs) -> bool {
        let Some(st) = self.rail_states.get(&(local_nic, remote_nic)) else {
            return true;
        };
        !st.paused || st.cooldown_elapsed(now_ns)
    }

    /// Record a transport failure on `(local_nic, remote_nic)` at `now_ns`.
    /// Returns `true` if the rail is paused after this failure.
    pub fn mark_failed(
        &mut self,
        local_nic: NicId,
        remote_nic: NicId,
        now_ns: TimestampNs,
    ) -> bool {
        let st = self
            .rail_states
            .entry((local_nic, remote_nic))
            .or_default();

        // Already paused and cooldown has NOT elapsed: do not double-escalate cooldown
        // on concurrent inflight slice failures from the same dead rail.
        if st.paused && !st.cooldown_elapsed(now_ns) {
            st.last_error_ns = now_ns;
            return true;
        }

        // If cooldown had elapsed (`resumed`) or error window expired, start a fresh count.
        let resumed = st.paused && st.cooldown_elapsed(now_ns);
        let window_expired =
            st.error_count == 0 || now_ns.saturating_sub(st.last_error_ns) > self.error_window_ns;
        if resumed || window_expired {
            st.error_count = 1;
            st.paused = false;
            st.paused_at_ns = 0;
            st.resume_at_ns = 0;
        } else {
            st.error_count = st.error_count.saturating_add(1);
        }
        st.last_error_ns = now_ns;

        if st.error_count >= self.error_threshold {
            let base = self.base_cooldown_ns.max(1);
            let max_cd = self.max_cooldown_ns.max(base);
            st.cooldown_ns = if st.cooldown_ns == 0 {
                base
            } else {
                st.cooldown_ns.saturating_mul(2).min(max_cd)
            };
            st.paused = true;
            st.paused_at_ns = now_ns;
            st.resume_at_ns = now_ns.saturating_add(st.cooldown_ns);
            return true;
        }
        false
    }

    /// Explicitly mark a rail recovered (resets error count, cooldown, and pause state).
    pub fn mark_recovered(&mut self, local_nic: NicId, remote_nic: NicId) {
        if let Some(st) = self.rail_states.get_mut(&(local_nic, remote_nic)) {
            st.error_count = 0;
            st.cooldown_ns = 0;
            st.paused = false;
            st.resume_at_ns = 0;
        }
    }

    /// Find the best available remote NIC for `local_nic` at `now_ns`,
    /// preferring the direct rail first, then any available remote NIC in `candidates`.
    pub fn find_best_remote_nic(
        &mut self,
        local_nic: NicId,
        candidates: &[NicId],
        now_ns: TimestampNs,
    ) -> Option<NicId> {
        if let Some(&direct) = self.direct_rails.get(&local_nic) {
            if candidates.contains(&direct) && self.is_available(local_nic, direct, now_ns) {
                return Some(direct);
            }
        }
        candidates
            .iter()
            .find(|&&cand| self.is_available(local_nic, cand, now_ns))
            .copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rail_pauses_after_threshold_and_recovers_after_cooldown() {
        let local = Topology::synthetic(2, 2, 100);
        let remote = Topology::synthetic(2, 2, 100);
        let mut rm = RailMonitor::new(2, 100, 50, 200);
        rm.load_default(&local, &remote);

        assert!(rm.is_available(NicId(0), NicId(0), 10));
        assert!(!rm.mark_failed(NicId(0), NicId(0), 10));
        assert!(rm.mark_failed(NicId(0), NicId(0), 20));
        assert!(!rm.is_available(NicId(0), NicId(0), 50));
        // Fallback picks NicId(1)
        assert_eq!(
            rm.find_best_remote_nic(NicId(0), &[NicId(0), NicId(1)], 50),
            Some(NicId(1))
        );
        // After cooldown (20 + 50 = 70), NicId(0) resumes
        assert!(rm.is_available(NicId(0), NicId(0), 70));
        assert_eq!(
            rm.find_best_remote_nic(NicId(0), &[NicId(0), NicId(1)], 70),
            Some(NicId(0))
        );
    }
}
