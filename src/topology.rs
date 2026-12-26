use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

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

    /// Discover the local host's RDMA NICs, NUMA domains, and (when `feature = "cuda"` is
    /// enabled and `libcuda.so.1` is available) CUDA GPUs from Linux `/sys`.
    pub fn discover() -> crate::error::Result<Self> {
        #[cfg(feature = "cuda")]
        let gpus: Vec<(usize, String, usize)> = {
            let mut found = Vec::new();
            if let Ok(loader) = crate::memory::cuda::CudaLoader::load() {
                if let Ok(count) = loader.device_count() {
                    for ordinal in 0..count {
                        if let Ok(pci_bus_id) = loader.device_pci_bus_id(ordinal) {
                            let numa =
                                read_pci_numa_node(Path::new("/sys"), &pci_bus_id).unwrap_or(0);
                            found.push((ordinal, pci_bus_id, numa));
                        }
                    }
                }
            }
            found
        };
        #[cfg(not(feature = "cuda"))]
        let gpus: Vec<(usize, String, usize)> = Vec::new();
        Self::discover_from_sysfs(Path::new("/sys"), &gpus)
    }

    /// Pure, testable Linux sysfs topology parser.
    ///
    /// Inspects:
    /// - `<sysfs_root>/class/infiniband/<dev>/device/{numa_node,uevent}`
    /// - `<sysfs_root>/class/infiniband/<dev>/ports/1/rate` (e.g. `"200 Gb/sec (4X HDR)"`)
    /// - `<sysfs_root>/devices/system/node/node<N>`
    /// - PCIe ancestor paths (`<sysfs_root>/bus/pci/devices/<bdf>`) to classify GPU-to-NIC
    ///   affinity into tier 0 (shared PCIe switch / root port), tier 1 (same NUMA), and
    ///   tier 2 (cross-NUMA).
    ///
    /// `gpu_devices` supplies `(gpu_ordinal, pci_bus_id, numa_node)` tuples (e.g. from CUDA).
    pub fn discover_from_sysfs(
        sysfs_root: &Path,
        gpu_devices: &[(usize, String, usize)],
    ) -> crate::error::Result<Self> {
        let mut nic_list: Vec<NicEntry> = Vec::new();
        let mut nic_pci_paths: Vec<Option<PathBuf>> = Vec::new();
        let mut numa_nodes: BTreeSet<usize> = BTreeSet::new();

        // 1. Discover NUMA nodes from `<sysfs_root>/devices/system/node/node<N>`
        let node_dir = sysfs_root.join("devices/system/node");
        if let Ok(entries) = std::fs::read_dir(&node_dir) {
            for entry in entries.flatten() {
                let name = entry.file_name();
                if let Some(s) = name.to_str().and_then(|n| n.strip_prefix("node")) {
                    if let Ok(idx) = s.parse::<usize>() {
                        numa_nodes.insert(idx);
                    }
                }
            }
        }

        // 2. Discover InfiniBand / RoCE RDMA devices from `<sysfs_root>/class/infiniband/*`
        let ib_dir = sysfs_root.join("class/infiniband");
        if let Ok(entries) = std::fs::read_dir(&ib_dir) {
            let mut dev_names: Vec<String> = entries
                .flatten()
                .filter_map(|e| e.file_name().into_string().ok())
                .collect();
            dev_names.sort();

            for name in dev_names {
                let dev_root = ib_dir.join(&name);
                let pci_dir = dev_root.join("device");

                let numa_node = read_numa_file(&pci_dir.join("numa_node")).unwrap_or(0);
                numa_nodes.insert(numa_node);

                let pci_bus_id = read_pci_slot_from_uevent(&pci_dir.join("uevent"))
                    .or_else(|| {
                        std::fs::canonicalize(&pci_dir)
                            .ok()
                            .and_then(|p| p.file_name().map(|f| f.to_string_lossy().into_owned()))
                    })
                    .unwrap_or_default()
                    .to_ascii_lowercase();

                let bw_gbps = std::fs::read_to_string(dev_root.join("ports/1/rate"))
                    .ok()
                    .and_then(|s| parse_ib_port_rate_gbps(&s))
                    .unwrap_or(100);

                let canonical_pci = resolve_pci_device_path(sysfs_root, &pci_dir, &pci_bus_id);
                nic_pci_paths.push(canonical_pci);
                nic_list.push(NicEntry {
                    name,
                    pci_bus_id,
                    nic_type: NicType::Rdma,
                    numa_node,
                    bw_gbps,
                });
            }
        }

        for &(_, _, numa) in gpu_devices {
            numa_nodes.insert(numa);
        }
        if numa_nodes.is_empty() {
            numa_nodes.insert(0);
        }

        // 3. Build host CPU memory entries (`cpu:<numa>`)
        let mut mem_list: Vec<MemEntry> = Vec::with_capacity(numa_nodes.len() + gpu_devices.len());
        for &numa in &numa_nodes {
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

        // 4. Build GPU memory entries (`cuda:<ordinal>`) with PCIe-switch / NUMA ranking
        for (ordinal, raw_bdf, numa) in gpu_devices {
            let bdf = raw_bdf.to_ascii_lowercase();
            let gpu_pci = resolve_pci_device_path(sysfs_root, &sysfs_root.join("bus/pci/devices").join(&bdf), &bdf);
            let mut tier0 = Vec::new();
            let mut tier1 = Vec::new();
            let mut tier2 = Vec::new();
            for (idx, nic) in nic_list.iter().enumerate() {
                let same_switch = match (&gpu_pci, &nic_pci_paths[idx]) {
                    (Some(gp), Some(np)) => shares_pcie_bridge(gp, np),
                    _ => false,
                };
                if same_switch {
                    tier0.push(NicId(idx));
                } else if nic.numa_node == *numa {
                    tier1.push(NicId(idx));
                } else {
                    tier2.push(NicId(idx));
                }
            }
            mem_list.push(MemEntry {
                name: format!("cuda:{ordinal}"),
                pci_bus_id: bdf,
                mem_type: MemType::Cuda,
                numa_node: *numa,
                device_list: [tier0, tier1, tier2],
            });
        }

        Ok(Self { nic_list, mem_list })
    }
}

fn read_numa_file(path: &Path) -> Option<usize> {
    let raw = std::fs::read_to_string(path).ok()?;
    let val: isize = raw.trim().parse().ok()?;
    if val < 0 {
        Some(0)
    } else {
        Some(val as usize)
    }
}

#[cfg(feature = "cuda")]
fn read_pci_numa_node(sysfs_root: &Path, pci_bus_id: &str) -> Option<usize> {
    read_numa_file(
        &sysfs_root
            .join("bus/pci/devices")
            .join(pci_bus_id)
            .join("numa_node"),
    )
}

fn read_pci_slot_from_uevent(path: &Path) -> Option<String> {
    let content = std::fs::read_to_string(path).ok()?;
    for line in content.lines() {
        if let Some(slot) = line.strip_prefix("PCI_SLOT_NAME=") {
            let trimmed = slot.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

/// Parse InfiniBand/RoCE sysfs `ports/1/rate` strings such as `"200 Gb/sec (4X HDR)"`
/// or `"400 Gb/sec (4X NDR)"` into integer Gbps.
pub fn parse_ib_port_rate_gbps(rate_str: &str) -> Option<u64> {
    let first = rate_str.split_whitespace().next()?;
    let val = first.parse::<u64>().ok()?;
    if val > 0 {
        Some(val)
    } else {
        None
    }
}

fn resolve_pci_device_path(sysfs_root: &Path, candidate: &Path, bdf: &str) -> Option<PathBuf> {
    if let Ok(p) = std::fs::canonicalize(candidate) {
        return Some(p);
    }
    if !bdf.is_empty() {
        let bus_path = sysfs_root.join("bus/pci/devices").join(bdf);
        if let Ok(p) = std::fs::canonicalize(&bus_path) {
            return Some(p);
        }
    }
    None
}

/// Returns `true` if two canonical sysfs PCIe device paths share a PCIe bridge/switch
/// beneath a `pci0000:XX` root complex (i.e. their parent directory is the same bridge
/// or they share a non-root PCIe bridge ancestor).
fn shares_pcie_bridge(a: &Path, b: &Path) -> bool {
    let a_comps: Vec<&str> = a
        .components()
        .filter_map(|c| c.as_os_str().to_str())
        .collect();
    let b_comps: Vec<&str> = b
        .components()
        .filter_map(|c| c.as_os_str().to_str())
        .collect();
    // Walk common prefix and check whether the deepest shared component is a PCIe bridge
    // (looks like `DDDD:BB:DD.F` and is not the device leaf itself).
    let common_len = a_comps
        .iter()
        .zip(b_comps.iter())
        .take_while(|(x, y)| x == y)
        .count();
    if common_len == 0 {
        return false;
    }
    let deepest = a_comps[common_len - 1];
    // PCIe bridge BDF format: e.g. `0000:00:01.0` or `0000:10:00.0` (contains two `:` and `.`)
    is_pci_bdf(deepest)
}

fn is_pci_bdf(s: &str) -> bool {
    let mut parts = s.split(':');
    let (Some(dom), Some(bus), Some(dev_fn), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return false;
    };
    let Some((dev, func)) = dev_fn.split_once('.') else {
        return false;
    };
    dom.len() == 4
        && bus.len() == 2
        && dev.len() == 2
        && func.len() == 1
        && dom.bytes().all(|b| b.is_ascii_hexdigit())
        && bus.bytes().all(|b| b.is_ascii_hexdigit())
        && dev.bytes().all(|b| b.is_ascii_hexdigit())
        && func.bytes().all(|b| b.is_ascii_hexdigit())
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
