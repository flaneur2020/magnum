use serde::{Deserialize, Serialize};

use crate::types::{MemId, NicId, WILDCARD_LOCATION};

/// Number of device priority tiers per memory domain (same PCIe switch, same NUMA, cross-NUMA).
pub const DEVICE_PRIORITY_RANKS: usize = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NicType {
    Rdma,
    Tcp,
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MemType {
    Host,
    Cuda,
    Rocm,
    Ascend,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NicEntry {
    pub name: String,
    pub pci_bus_id: String,
    pub nic_type: NicType,
    pub numa_node: usize,
    /// Link bandwidth in Gbps (used by DeviceQuota).
    pub bw_gbps: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemEntry {
    pub name: String,
    pub pci_bus_id: String,
    pub mem_type: MemType,
    pub numa_node: usize,
    /// Ranked NIC affinity lists: tier 0 (same PCIe switch), tier 1 (same NUMA), tier 2 (cross-NUMA).
    pub device_list: [Vec<NicId>; DEVICE_PRIORITY_RANKS],
}

/// Hardware topology mapping memory domains to prioritized NIC lists.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Topology {
    pub nic_list: Vec<NicEntry>,
    pub mem_list: Vec<MemEntry>,
}

impl Topology {
    pub fn new() -> Self {
        Self::default()
    }

    /// Build a synthetic multi-NIC, multi-NUMA topology for simulation and testing.
    pub fn synthetic(num_nics: usize, num_numa: usize, bw_gbps: u64) -> Self {
        let num_numa = num_numa.max(1);
        let mut nic_list = Vec::with_capacity(num_nics);
        for i in 0..num_nics {
            let numa_node = i % num_numa;
            nic_list.push(NicEntry {
                name: format!("mlx5_{i}"),
                pci_bus_id: format!("0000:{:02x}:00.0", i + 1),
                nic_type: NicType::Rdma,
                numa_node,
                bw_gbps,
            });
        }

        let mut mem_list = Vec::with_capacity(num_numa);
        for numa in 0..num_numa {
            let mut tier0 = Vec::new();
            let tier1 = Vec::new();
            let mut tier2 = Vec::new();
            for (idx, nic) in nic_list.iter().enumerate() {
                if nic.numa_node == numa {
                    tier0.push(NicId(idx));
                } else {
                    tier2.push(NicId(idx));
                }
            }
            mem_list.push(MemEntry {
                name: format!("cpu:{numa}"),
                pci_bus_id: String::new(),
                mem_type: MemType::Host,
                numa_node: numa,
                device_list: [tier0, tier1, tier2],
            });
        }

        Self { nic_list, mem_list }
    }

    /// Build a synthetic multi-GPU + multi-NIC topology modeling PCIe-switch and
    /// NUMA affinity (`cuda:0..num_gpus` plus `cpu:0..num_numa`).
    ///
    /// Each GPU's tier-0 list contains the NIC(s) attached to the same PCIe switch,
    /// tier-1 contains other NICs on the same NUMA node, and tier-2 contains cross-NUMA NICs.
    pub fn synthetic_gpu(
        num_gpus: usize,
        nics_per_gpu: usize,
        num_numa: usize,
        bw_gbps: u64,
    ) -> Self {
        let num_gpus = num_gpus.max(1);
        let nics_per_gpu = nics_per_gpu.max(1);
        let num_numa = num_numa.max(1);
        let total_nics = num_gpus * nics_per_gpu;

        let mut nic_list = Vec::with_capacity(total_nics);
        for g in 0..num_gpus {
            let numa_node = (g * num_numa) / num_gpus;
            for k in 0..nics_per_gpu {
                let idx = g * nics_per_gpu + k;
                nic_list.push(NicEntry {
                    name: format!("mlx5_{idx}"),
                    pci_bus_id: format!("0000:{:02x}:{:02x}.0", g + 1, k),
                    nic_type: NicType::Rdma,
                    numa_node,
                    bw_gbps,
                });
            }
        }

        let mut mem_list = Vec::with_capacity(num_numa + num_gpus);

        for numa in 0..num_numa {
            let mut tier0 = Vec::new();
            let mut tier2 = Vec::new();
            for (idx, nic) in nic_list.iter().enumerate() {
                if nic.numa_node == numa {
                    tier0.push(NicId(idx));
                } else {
                    tier2.push(NicId(idx));
                }
            }
            mem_list.push(MemEntry {
                name: format!("cpu:{numa}"),
                pci_bus_id: String::new(),
                mem_type: MemType::Host,
                numa_node: numa,
                device_list: [tier0, Vec::new(), tier2],
            });
        }

        for g in 0..num_gpus {
            let numa_node = (g * num_numa) / num_gpus;
            let switch_start = g * nics_per_gpu;
            let switch_end = switch_start + nics_per_gpu;
            let mut tier0 = Vec::new();
            let mut tier1 = Vec::new();
            let mut tier2 = Vec::new();
            for (idx, nic) in nic_list.iter().enumerate() {
                if idx >= switch_start && idx < switch_end {
                    tier0.push(NicId(idx));
                } else if nic.numa_node == numa_node {
                    tier1.push(NicId(idx));
                } else {
                    tier2.push(NicId(idx));
                }
            }
            mem_list.push(MemEntry {
                name: format!("cuda:{g}"),
                pci_bus_id: format!("0000:{:02x}:00.0", g + 1),
                mem_type: MemType::Cuda,
                numa_node,
                device_list: [tier0, tier1, tier2],
            });
        }

        Self { nic_list, mem_list }
    }

    pub fn is_empty(&self) -> bool {
        self.nic_list.is_empty() && self.mem_list.is_empty()
    }

    pub fn nic_count(&self) -> usize {
        self.nic_list.len()
    }

    pub fn rdma_nic_ids(&self) -> Vec<NicId> {
        self.nic_list
            .iter()
            .enumerate()
            .filter(|(_, n)| n.nic_type == NicType::Rdma)
            .map(|(i, _)| NicId(i))
            .collect()
    }

    pub fn get_nic(&self, id: NicId) -> Option<&NicEntry> {
        self.nic_list.get(id.0)
    }

    pub fn get_nic_id(&self, name: &str) -> Option<NicId> {
        self.nic_list
            .iter()
            .position(|n| n.name == name)
            .map(NicId)
    }

    pub fn get_mem(&self, id: MemId) -> Option<&MemEntry> {
        self.mem_list.get(id.0)
    }

    pub fn get_mem_by_name(&self, name: &str) -> Option<&MemEntry> {
        if name == WILDCARD_LOCATION {
            return self.mem_list.first();
        }
        self.mem_list.iter().find(|m| m.name == name)
    }

    /// Return all valid candidate RDMA NICs for a memory location ordered by priority tier.
    /// Filters out any out-of-bounds, non-RDMA, or (when `!allow_cross_numa`) cross-NUMA NIC IDs
    /// (e.g. from untrusted remote topologies).
    pub fn preferred_nics(&self, location: &str, allow_cross_numa: bool) -> Vec<NicId> {
        if location == WILDCARD_LOCATION {
            return self.rdma_nic_ids();
        }
        if let Some(mem) = self.get_mem_by_name(location) {
            let mut out = Vec::new();
            let max_tier = if allow_cross_numa {
                DEVICE_PRIORITY_RANKS
            } else {
                2
            };
            for tier in &mem.device_list[..max_tier] {
                for &nic in tier {
                    let is_valid_rdma = self
                        .nic_list
                        .get(nic.0)
                        .map(|n| {
                            n.nic_type == NicType::Rdma
                                && (allow_cross_numa || n.numa_node == mem.numa_node)
                        })
                        .unwrap_or(false);
                    if is_valid_rdma && !out.contains(&nic) {
                        out.push(nic);
                    }
                }
            }
            if !out.is_empty() || !allow_cross_numa {
                return out;
            }
        }
        self.rdma_nic_ids()
    }

    pub fn to_json(&self) -> crate::error::Result<String> {
        Ok(serde_json::to_string(self)?)
    }

    pub fn from_json(s: &str) -> crate::error::Result<Self> {
        Ok(serde_json::from_str(s)?)
    }
}

/// Parses location strings like `"cpu:0"` or `"cuda:1"`.
pub fn parse_location(location: &str) -> (&str, Option<usize>) {
    if location == WILDCARD_LOCATION {
        return (WILDCARD_LOCATION, None);
    }
    match location.split_once(':') {
        Some((kind, idx)) => (kind, idx.parse::<usize>().ok()),
        None => (location, None),
    }
}

/// Infer `(MemType, device_id)` from a location string (e.g. `"cuda:1"` -> `(MemType::Cuda, 1)`).
pub fn location_mem_type(location: &str) -> (MemType, usize) {
    let (kind, idx) = parse_location(location);
    let dev = idx.unwrap_or(0);
    let mem_type = match kind.to_ascii_lowercase().as_str() {
        "cuda" | "gpu" => MemType::Cuda,
        "rocm" | "hip" => MemType::Rocm,
        "npu" | "ascend" => MemType::Ascend,
        "cpu" | "host" | "*" | "" => MemType::Host,
        _ => MemType::Unknown,
    };
    (mem_type, dev)
}

impl MemType {
    /// Returns `true` for accelerator device memory (CUDA, ROCm, Ascend).
    pub fn is_device(self) -> bool {
        matches!(self, MemType::Cuda | MemType::Rocm | MemType::Ascend)
    }
}
