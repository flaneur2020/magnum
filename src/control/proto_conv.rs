use crate::control::pb;
use crate::segment::{BootstrapDesc, BufferDesc, DeviceDesc, MemorySegmentDesc, SegmentDesc};
use crate::topology::{MemEntry, MemType, NicEntry, NicType, Topology, DEVICE_PRIORITY_RANKS};
use crate::types::{NicId, Notification, TransportType};

impl From<NicType> for pb::NicType {
    fn from(value: NicType) -> Self {
        match value {
            NicType::Rdma => pb::NicType::Rdma,
            NicType::Tcp => pb::NicType::Tcp,
            NicType::Unknown => pb::NicType::Unknown,
        }
    }
}

impl From<pb::NicType> for NicType {
    fn from(value: pb::NicType) -> Self {
        match value {
            pb::NicType::Rdma => NicType::Rdma,
            pb::NicType::Tcp => NicType::Tcp,
            pb::NicType::Unknown => NicType::Unknown,
        }
    }
}

impl From<MemType> for pb::MemType {
    fn from(value: MemType) -> Self {
        match value {
            MemType::Host => pb::MemType::Host,
            MemType::Cuda => pb::MemType::Cuda,
            MemType::Rocm => pb::MemType::Rocm,
            MemType::Ascend => pb::MemType::Ascend,
            MemType::Unknown => pb::MemType::Unknown,
        }
    }
}

impl From<pb::MemType> for MemType {
    fn from(value: pb::MemType) -> Self {
        match value {
            pb::MemType::Host => MemType::Host,
            pb::MemType::Cuda => MemType::Cuda,
            pb::MemType::Rocm => MemType::Rocm,
            pb::MemType::Ascend => MemType::Ascend,
            pb::MemType::Unknown => MemType::Unknown,
        }
    }
}

impl From<TransportType> for pb::TransportType {
    fn from(value: TransportType) -> Self {
        match value {
            TransportType::Rdma => pb::TransportType::Rdma,
            TransportType::Shm => pb::TransportType::Shm,
            TransportType::Tcp => pb::TransportType::Tcp,
            TransportType::Unspec => pb::TransportType::Unspec,
        }
    }
}

impl From<pb::TransportType> for TransportType {
    fn from(value: pb::TransportType) -> Self {
        match value {
            pb::TransportType::Rdma => TransportType::Rdma,
            pb::TransportType::Shm => TransportType::Shm,
            pb::TransportType::Tcp => TransportType::Tcp,
            pb::TransportType::Unspec => TransportType::Unspec,
        }
    }
}

impl From<&Topology> for pb::TopologyMsg {
    fn from(topo: &Topology) -> Self {
        let nic_list = topo
            .nic_list
            .iter()
            .map(|n| pb::NicEntryMsg {
                name: n.name.clone(),
                pci_bus_id: n.pci_bus_id.clone(),
                nic_type: pb::NicType::from(n.nic_type) as i32,
                numa_node: n.numa_node as u64,
                bw_gbps: n.bw_gbps,
            })
            .collect();

        let mem_list = topo
            .mem_list
            .iter()
            .map(|m| pb::MemEntryMsg {
                name: m.name.clone(),
                pci_bus_id: m.pci_bus_id.clone(),
                mem_type: pb::MemType::from(m.mem_type) as i32,
                numa_node: m.numa_node as u64,
                device_list: m
                    .device_list
                    .iter()
                    .map(|tier| pb::NicTierMsg {
                        nic_ids: tier.iter().map(|id| id.0 as u64).collect(),
                    })
                    .collect(),
            })
            .collect();

        pb::TopologyMsg { nic_list, mem_list }
    }
}

impl TryFrom<pb::TopologyMsg> for Topology {
    type Error = crate::error::MagnumError;

    fn try_from(msg: pb::TopologyMsg) -> crate::error::Result<Self> {
        let mut nic_list = Vec::with_capacity(msg.nic_list.len());
        for n in msg.nic_list {
            let numa_node = usize::try_from(n.numa_node).map_err(|_| {
                crate::error::MagnumError::InvalidArgument(format!(
                    "TopologyMsg nic numa_node out of usize range: {}",
                    n.numa_node
                ))
            })?;
            nic_list.push(NicEntry {
                name: n.name,
                pci_bus_id: n.pci_bus_id,
                nic_type: pb::NicType::try_from(n.nic_type)
                    .unwrap_or(pb::NicType::Unknown)
                    .into(),
                numa_node,
                bw_gbps: n.bw_gbps,
            });
        }

        let mut mem_list = Vec::with_capacity(msg.mem_list.len());
        for m in msg.mem_list {
            let mut device_list: [Vec<NicId>; DEVICE_PRIORITY_RANKS] =
                std::array::from_fn(|_| Vec::new());
            for (i, tier) in m
                .device_list
                .into_iter()
                .take(DEVICE_PRIORITY_RANKS)
                .enumerate()
            {
                let mut ids = Vec::with_capacity(tier.nic_ids.len());
                for id in tier.nic_ids {
                    let idx = usize::try_from(id).map_err(|_| {
                        crate::error::MagnumError::InvalidArgument(format!(
                            "TopologyMsg nic_id out of usize range: {id}"
                        ))
                    })?;
                    ids.push(NicId(idx));
                }
                device_list[i] = ids;
            }
            let numa_node = usize::try_from(m.numa_node).map_err(|_| {
                crate::error::MagnumError::InvalidArgument(format!(
                    "TopologyMsg mem numa_node out of usize range: {}",
                    m.numa_node
                ))
            })?;
            mem_list.push(MemEntry {
                name: m.name,
                pci_bus_id: m.pci_bus_id,
                mem_type: pb::MemType::try_from(m.mem_type)
                    .unwrap_or(pb::MemType::Unknown)
                    .into(),
                numa_node,
                device_list,
            });
        }

        Ok(Topology { nic_list, mem_list })
    }
}

impl From<&SegmentDesc> for pb::SegmentDescMsg {
    fn from(desc: &SegmentDesc) -> Self {
        let buffers = desc
            .memory
            .buffers
            .iter()
            .map(|b| pb::BufferDescMsg {
                addr: b.addr,
                length: b.length,
                location: b.location.clone(),
                transports: b
                    .transports
                    .iter()
                    .copied()
                    .map(|t| pb::TransportType::from(t) as i32)
                    .collect(),
                rkeys: b.rkeys.clone(),
                internal: b.internal,
                mem_type: pb::MemType::from(b.mem_type) as i32,
                gdr_registered: b.gdr_registered,
            })
            .collect();

        let devices = desc
            .memory
            .devices
            .iter()
            .map(|d| pb::DeviceDescMsg {
                name: d.name.clone(),
                lid: d.lid as u32,
                gid: d.gid.clone(),
            })
            .collect();

        pb::SegmentDescMsg {
            name: desc.name.clone(),
            machine_id: desc.machine_id.clone(),
            memory: Some(pb::MemorySegmentDescMsg {
                topology: Some(pb::TopologyMsg::from(&desc.memory.topology)),
                buffers,
                rpc_server_addr: desc.memory.rpc_server_addr.clone(),
                devices,
            }),
        }
    }
}

impl TryFrom<pb::SegmentDescMsg> for SegmentDesc {
    type Error = crate::error::MagnumError;

    fn try_from(msg: pb::SegmentDescMsg) -> crate::error::Result<Self> {
        let mem = msg.memory.ok_or_else(|| {
            crate::error::MagnumError::InvalidArgument(
                "SegmentDescMsg missing required memory field".into(),
            )
        })?;
        let topology = match mem.topology {
            Some(t) => Topology::try_from(t)?,
            None => Topology::default(),
        };
        let mut buffers: Vec<BufferDesc> = Vec::with_capacity(mem.buffers.len());
        for b in mem.buffers {
            if b.length == 0 || b.addr.checked_add(b.length).is_none() {
                return Err(crate::error::MagnumError::InvalidArgument(format!(
                    "BufferDescMsg invalid range: addr={:#x}, length={}",
                    b.addr, b.length
                )));
            }
            buffers.push(BufferDesc {
                addr: b.addr,
                length: b.length,
                location: b.location,
                transports: b
                    .transports
                    .into_iter()
                    .map(|t| {
                        pb::TransportType::try_from(t)
                            .unwrap_or(pb::TransportType::Unspec)
                            .into()
                    })
                    .collect(),
                rkeys: b.rkeys,
                lkeys: Vec::new(),
                internal: b.internal,
                mem_type: pb::MemType::try_from(b.mem_type)
                    .unwrap_or(pb::MemType::Unknown)
                    .into(),
                gdr_registered: b.gdr_registered,
            });
        }
        buffers.sort_by_key(|b| b.addr);
        for w in buffers.windows(2) {
            if w[0].addr + w[0].length > w[1].addr {
                return Err(crate::error::MagnumError::InvalidArgument(format!(
                    "SegmentDescMsg contains overlapping buffers: [{:#x}, {:#x}) and [{:#x}, {:#x})",
                    w[0].addr,
                    w[0].addr + w[0].length,
                    w[1].addr,
                    w[1].addr + w[1].length
                )));
            }
        }
        let mut devices = Vec::with_capacity(mem.devices.len());
        for d in mem.devices {
            let lid = u16::try_from(d.lid).map_err(|_| {
                crate::error::MagnumError::InvalidArgument(format!(
                    "DeviceDescMsg lid out of u16 range: {}",
                    d.lid
                ))
            })?;
            devices.push(DeviceDesc {
                name: d.name,
                lid,
                gid: d.gid,
            });
        }

        Ok(SegmentDesc {
            name: msg.name,
            machine_id: msg.machine_id,
            memory: MemorySegmentDesc {
                topology,
                buffers,
                rpc_server_addr: mem.rpc_server_addr,
                devices,
            },
        })
    }
}

impl From<BootstrapDesc> for pb::BootstrapDescMsg {
    fn from(d: BootstrapDesc) -> Self {
        pb::BootstrapDescMsg {
            local_segment_name: d.local_segment_name,
            local_nic_name: d.local_nic_name,
            peer_segment_name: d.peer_segment_name,
            peer_nic_name: d.peer_nic_name,
            qp_nums: d.qp_nums,
            notify_qp_num: d.notify_qp_num,
            reply_msg: d.reply_msg,
        }
    }
}

impl From<pb::BootstrapDescMsg> for BootstrapDesc {
    fn from(m: pb::BootstrapDescMsg) -> Self {
        BootstrapDesc {
            local_segment_name: m.local_segment_name,
            local_nic_name: m.local_nic_name,
            peer_segment_name: m.peer_segment_name,
            peer_nic_name: m.peer_nic_name,
            qp_nums: m.qp_nums,
            notify_qp_num: m.notify_qp_num,
            reply_msg: m.reply_msg,
        }
    }
}

impl From<Notification> for pb::NotificationMsg {
    fn from(n: Notification) -> Self {
        pb::NotificationMsg {
            name: n.name,
            msg: n.msg,
        }
    }
}

impl From<pb::NotificationMsg> for Notification {
    fn from(m: pb::NotificationMsg) -> Self {
        Notification {
            name: m.name,
            msg: m.msg,
        }
    }
}
