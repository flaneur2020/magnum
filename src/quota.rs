use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::topology::Topology;
use crate::types::NicId;

/// Per-NIC adaptive latency & load estimator.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeviceQuotaEntry {
    nic_id: NicId,
    bw_gbps: f64,
    numa_node: usize,
    active_bytes: u128,
    /// Smoothed fixed latency overhead (seconds) learned via EWMA.
    beta0: f64,
}

impl DeviceQuotaEntry {
    fn default_for(nic_id: NicId) -> Self {
        Self {
            nic_id,
            bw_gbps: 100.0,
            numa_node: 0,
            active_bytes: 0,
            beta0: 0.0,
        }
    }

    pub fn nic_id(&self) -> NicId {
        self.nic_id
    }

    pub fn bw_gbps(&self) -> f64 {
        self.bw_gbps
    }

    pub fn numa_node(&self) -> usize {
        self.numa_node
    }

    pub fn active_bytes(&self) -> u128 {
        self.active_bytes
    }

    pub fn beta0(&self) -> f64 {
        self.beta0
    }
}

/// Adaptive feedback NIC selector owned by [`crate::protocol::EngineState`].
///
/// Selection (`choose_best`) is strictly read-only; quota is debited only when a
/// slice actually enters `SliceState::Inflight` (`debit`) and credited when it
/// leaves `Inflight` (`credit`), preventing speculative quota leaks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeviceQuota {
    devices: BTreeMap<NicId, DeviceQuotaEntry>,
    alpha: f64,
}

impl Default for DeviceQuota {
    fn default() -> Self {
        Self {
            devices: BTreeMap::new(),
            alpha: 0.05,
        }
    }
}

impl DeviceQuota {
    pub fn from_topology(topology: &Topology) -> Self {
        let mut q = Self::default();
        q.load_topology(topology);
        q
    }

    pub fn devices(&self) -> &BTreeMap<NicId, DeviceQuotaEntry> {
        &self.devices
    }

    pub fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Merge NIC metadata from `topology` while preserving live `active_bytes`
    /// and learned EWMA latency `beta0` for already-known NICs, and pruning
    /// idle NICs removed from `topology`.
    pub fn load_topology(&mut self, topology: &Topology) {
        let valid_nics = topology.rdma_nic_ids();
        self.devices
            .retain(|nic_id, entry| entry.active_bytes > 0 || valid_nics.contains(nic_id));
        for nic_id in valid_nics {
            if let Some(entry) = topology.get_nic(nic_id) {
                let bw_gbps = entry.bw_gbps.max(1) as f64;
                self.devices
                    .entry(nic_id)
                    .and_modify(|existing| {
                        existing.bw_gbps = bw_gbps;
                        existing.numa_node = entry.numa_node;
                    })
                    .or_insert(DeviceQuotaEntry {
                        nic_id,
                        bw_gbps,
                        numa_node: entry.numa_node,
                        active_bytes: 0,
                        beta0: 0.0,
                    });
            }
        }
    }

    fn predict_entry(d: &DeviceQuotaEntry, length: u64) -> f64 {
        let safe_bw = if d.bw_gbps.is_finite() && d.bw_gbps > 0.0 {
            d.bw_gbps
        } else {
            1.0
        };
        let safe_beta0 = if d.beta0.is_finite() && d.beta0 >= 0.0 {
            d.beta0
        } else {
            0.0
        };
        let bytes_per_sec = (safe_bw * 1e9) / 8.0;
        let queued = d.active_bytes.saturating_add(length as u128) as f64;
        safe_beta0 + queued / bytes_per_sec
    }

    /// Predict completion time (in seconds) if `length` bytes are dispatched on `nic`.
    pub fn predict_time_sec(&self, nic: NicId, length: u64) -> Option<f64> {
        let d = self.devices.get(&nic)?;
        Some(Self::predict_entry(d, length))
    }

    /// Pure read-only NIC selection: chooses the candidate NIC with lowest predicted time.
    /// Untracked candidate NICs are evaluated using [`DeviceQuotaEntry::default_for`] so they
    /// are never starved behind busy tracked NICs.
    pub fn choose_best(&self, length: u64, candidates: &[NicId]) -> Option<NicId> {
        candidates
            .iter()
            .copied()
            .map(|nic| {
                let t = self
                    .predict_time_sec(nic, length)
                    .unwrap_or_else(|| Self::predict_entry(&DeviceQuotaEntry::default_for(nic), length));
                (nic, t)
            })
            .min_by(|(a_id, a_t), (b_id, b_t)| {
                a_t.total_cmp(b_t).then_with(|| a_id.0.cmp(&b_id.0))
            })
            .map(|(nic, _)| nic)
    }

    /// Debit `length` active bytes on `nic` when a slice transitions into `Inflight`.
    pub fn debit(&mut self, nic: NicId, length: u64) {
        let entry = self
            .devices
            .entry(nic)
            .or_insert_with(|| DeviceQuotaEntry::default_for(nic));
        entry.active_bytes = entry.active_bytes.saturating_add(length as u128);
    }

    /// Credit `length` active bytes on `nic` when a slice leaves `Inflight`,
    /// updating smoothed latency `beta0` if `observed_sec` is provided.
    pub fn credit(&mut self, nic: NicId, length: u64, observed_sec: Option<f64>) {
        if let Some(d) = self.devices.get_mut(&nic) {
            d.active_bytes = d.active_bytes.saturating_sub(length as u128);
            if let Some(obs) = observed_sec {
                if obs.is_finite() && obs >= 0.0 {
                    let safe_bw = if d.bw_gbps.is_finite() && d.bw_gbps > 0.0 {
                        d.bw_gbps
                    } else {
                        1.0
                    };
                    let alpha = if self.alpha.is_finite() {
                        self.alpha.clamp(0.0, 1.0)
                    } else {
                        0.05
                    };
                    let prev_beta0 = if d.beta0.is_finite() && d.beta0 >= 0.0 {
                        d.beta0
                    } else {
                        0.0
                    };
                    let bytes_per_sec = (safe_bw * 1e9) / 8.0;
                    let ideal = (length as f64) / bytes_per_sec;
                    let overhead = (obs - ideal).max(0.0);
                    d.beta0 = (1.0 - alpha) * prev_beta0 + alpha * overhead;
                }
            }
        }
    }

    pub fn active_bytes(&self, nic: NicId) -> u128 {
        self.devices.get(&nic).map(|d| d.active_bytes).unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quota_balances_across_nics_and_preserves_learned_beta0() {
        let topo = Topology::synthetic(2, 1, 100);
        let mut q = DeviceQuota::from_topology(&topo);
        let cands = vec![NicId(0), NicId(1)];

        let first = q.choose_best(65536, &cands).unwrap();
        q.debit(first, 65536);
        let second = q.choose_best(65536, &cands).unwrap();
        q.debit(second, 65536);
        assert_ne!(first, second);
        q.credit(first, 65536, Some(0.0005));
        assert_eq!(q.active_bytes(first), 0);
        assert_eq!(q.active_bytes(second), 65536);

        let learned_beta0 = q.devices[&first].beta0;
        assert!(learned_beta0 > 0.0);

        // Reloading topology (e.g. when a new peer opens) must preserve learned beta0 and active_bytes
        q.load_topology(&topo);
        assert_eq!(q.devices[&first].beta0, learned_beta0);
        assert_eq!(q.active_bytes(second), 65536);
    }
}
