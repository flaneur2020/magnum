use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::{Result, MagnumError};
use crate::topology::Topology;
use crate::types::NicId;

/// Per-NIC adaptive latency & load estimator (mirrors Mooncake TENT's `DeviceQuota::DeviceInfo`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeviceQuotaEntry {
    pub nic_id: NicId,
    pub bw_gbps: f64,
    pub numa_node: usize,
    pub active_bytes: u64,
    /// Smoothed fixed latency overhead (seconds).
    pub beta0: f64,
    /// Effective bandwidth correction factor.
    pub beta1: f64,
}

/// Adaptive feedback NIC selector inspired by Mooncake TENT's `DeviceQuota`.
///
/// Predicts completion time on each candidate NIC as:
/// `predicted_time = beta0 + ((active_bytes + length) / bytes_per_sec) * beta1`
/// and chooses the NIC with minimum predicted completion time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeviceQuota {
    pub devices: BTreeMap<NicId, DeviceQuotaEntry>,
    pub allow_cross_numa: bool,
    pub alpha: f64,
}

impl DeviceQuota {
    pub fn from_topology(topology: &Topology, allow_cross_numa: bool) -> Self {
        let mut devices = BTreeMap::new();
        for nic_id in topology.rdma_nic_ids() {
            if let Some(entry) = topology.get_nic(nic_id) {
                devices.insert(
                    nic_id,
                    DeviceQuotaEntry {
                        nic_id,
                        bw_gbps: entry.bw_gbps.max(1) as f64,
                        numa_node: entry.numa_node,
                        active_bytes: 0,
                        beta0: 0.0,
                        beta1: 1.0,
                    },
                );
            }
        }
        Self {
            devices,
            allow_cross_numa,
            alpha: 0.05,
        }
    }

    /// Predict completion time (in seconds) if `length` bytes are dispatched on `nic`.
    pub fn predict_time_sec(&self, nic: NicId, length: u64) -> Option<f64> {
        let d = self.devices.get(&nic)?;
        let bytes_per_sec = (d.bw_gbps * 1e9) / 8.0;
        let queued = d.active_bytes.saturating_add(length) as f64;
        Some(d.beta0 + (queued / bytes_per_sec) * d.beta1)
    }

    /// Allocate `length` bytes on the best candidate NIC from `candidates`.
    pub fn allocate_from(&mut self, length: u64, candidates: &[NicId]) -> Result<NicId> {
        let chosen = candidates
            .iter()
            .copied()
            .filter_map(|nic| self.predict_time_sec(nic, length).map(|t| (nic, t)))
            .min_by(|(a_id, a_t), (b_id, b_t)| {
                a_t.total_cmp(b_t).then_with(|| a_id.0.cmp(&b_id.0))
            })
            .map(|(nic, _)| nic)
            .ok_or_else(|| MagnumError::DeviceNotFound("no candidate NIC in DeviceQuota".into()))?;

        if let Some(d) = self.devices.get_mut(&chosen) {
            d.active_bytes = d.active_bytes.saturating_add(length);
        }
        Ok(chosen)
    }

    /// Release `length` bytes on `nic` and update smoothed latency estimate if `observed_sec` is given.
    pub fn release(&mut self, nic: NicId, length: u64, observed_sec: Option<f64>) {
        if let Some(d) = self.devices.get_mut(&nic) {
            d.active_bytes = d.active_bytes.saturating_sub(length);
            if let Some(obs) = observed_sec {
                if obs.is_finite() && obs >= 0.0 {
                    let bytes_per_sec = (d.bw_gbps * 1e9) / 8.0;
                    let ideal = (length as f64) / bytes_per_sec;
                    let overhead = (obs - ideal).max(0.0);
                    d.beta0 = (1.0 - self.alpha) * d.beta0 + self.alpha * overhead;
                }
            }
        }
    }

    pub fn active_bytes(&self, nic: NicId) -> u64 {
        self.devices.get(&nic).map(|d| d.active_bytes).unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quota_balances_across_nics() {
        let topo = Topology::synthetic(2, 1, 100);
        let mut q = DeviceQuota::from_topology(&topo, true);
        let cands = vec![NicId(0), NicId(1)];

        let first = q.allocate_from(65536, &cands).unwrap();
        let second = q.allocate_from(65536, &cands).unwrap();
        assert_ne!(first, second);
        q.release(first, 65536, Some(0.0001));
        assert_eq!(q.active_bytes(first), 0);
        assert_eq!(q.active_bytes(second), 65536);
    }
}
