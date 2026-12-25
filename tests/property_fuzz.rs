//! Deterministic property-based differential & fuzzing harnesses for `magnum`.
//!
//! Tests:
//! 1. O(log N) `SegmentDesc::find_buffer` vs. O(N) linear oracle across 5,000 queries
//!    including `0`, `1`, boundary edges, and `u64::MAX` overflow attempts.
//! 2. `SimMemorySpace` O(log N) `BTreeMap` range lookups & `copy_between` vs. a shadow
//!    linear reference model across 3,000 randomized operations.
//! 3. Untrusted / malformed Protobuf (`pb::SegmentDescMsg`, `pb::BootstrapDescMsg`)
//!    wire conversion fuzzing asserting zero panics.

use magnum::control::pb;
use magnum::dst::SeededRng;
use magnum::memory::{MemorySpace, SimMemorySpace};
use magnum::segment::{BootstrapDesc, BufferDesc, SegmentDesc};
use magnum::topology::{MemType, Topology};
use magnum::types::TransportType;

#[test]
fn differential_segment_find_buffer_vs_linear_oracle() {
    let mut rng = SeededRng::new(0xFA57_BEEF);
    let mut desc = SegmentDesc::new("fuzz-seg", "m0", Topology::new(), "127.0.0.1:1");
    let mut oracle: Vec<BufferDesc> = Vec::new();

    // Insert 40 non-overlapping buffers in random order to stress binary search sorting
    let mut bases: Vec<(u64, u64)> = Vec::new();
    let mut cursor = 0x1000u64;
    for _ in 0..40 {
        let gap = (rng.next_u64() % 0x4000) + 1;
        let len = (rng.next_u64() % 0x2000) + 1;
        cursor = cursor.saturating_add(gap);
        bases.push((cursor, len));
        cursor = cursor.saturating_add(len);
    }
    // Fisher-Yates shuffle
    for i in (1..bases.len()).rev() {
        let j = rng.gen_range(i + 1);
        bases.swap(i, j);
    }

    for (addr, length) in bases {
        let buf = BufferDesc {
            addr,
            length,
            location: "cpu:0".into(),
            transports: vec![TransportType::Rdma],
            rkeys: vec![1],
            lkeys: vec![2],
            internal: false,
            mem_type: MemType::Host,
            gdr_registered: false,
        };
        desc.add_buffer(buf.clone());
        oracle.push(buf);
    }

    // 5,000 queries: random hits, boundary edges, zero-length, and u64::MAX overflows
    let edge_queries = [
        (0u64, 0u64),
        (0, 1),
        (0, u64::MAX),
        (u64::MAX, 0),
        (u64::MAX, 1),
        (u64::MAX - 10, 20),
    ];
    for (addr, len) in edge_queries {
        let expected = oracle.iter().find(|b| b.contains_range(addr, len));
        let actual = desc.find_buffer(addr, len);
        assert_eq!(actual, expected, "edge query mismatch ({addr:#x}, {len})");
    }

    for _ in 0..5_000 {
        let (addr, len) = if rng.gen_percent(60) {
            let b = &oracle[rng.gen_range(oracle.len())];
            let off = rng.next_u64() % (b.length + 16);
            let len = rng.next_u64() % (b.length + 32);
            (b.addr.saturating_add(off).saturating_sub(4), len)
        } else {
            (rng.next_u64() % (cursor + 0x2000), rng.next_u64() % 0x3000)
        };
        let expected = oracle.iter().find(|b| b.contains_range(addr, len));
        let actual = desc.find_buffer(addr, len);
        assert_eq!(actual, expected, "query mismatch ({addr:#x}, {len})");
    }
}

#[test]
fn differential_sim_memory_contains_and_copy_vs_oracle() {
    let mut rng = SeededRng::new(0xCAFE_1234);
    let mem = SimMemorySpace::new();
    let mut oracle: Vec<(u64, Vec<u8>)> = Vec::new();

    for _ in 0..3_000 {
        let op = rng.gen_range(5);
        match op {
            0 if oracle.len() < 24 => {
                let size = 64 + rng.gen_range(4096);
                let loc = if rng.gen_percent(50) { "cpu:0" } else { "cuda:0" };
                let addr = mem.allocate_at(size, loc).unwrap();
                oracle.push((addr, vec![0u8; size]));
            }
            1 if !oracle.is_empty() => {
                let idx = rng.gen_range(oracle.len());
                let (addr, _) = oracle.swap_remove(idx);
                mem.free(addr).unwrap();
            }
            2 if !oracle.is_empty() => {
                let idx = rng.gen_range(oracle.len());
                let (addr, ref mut shadow) = oracle[idx];
                let off = rng.gen_range(shadow.len());
                let max_len = (shadow.len() - off).min(256);
                let len = 1 + rng.gen_range(max_len);
                let data: Vec<u8> = (0..len).map(|_| (rng.next_u64() & 0xff) as u8).collect();
                mem.write(addr, off, &data).unwrap();
                shadow[off..off + len].copy_from_slice(&data);
                let got = mem.read(addr, off, len).unwrap();
                assert_eq!(got, shadow[off..off + len]);
            }
            3 if oracle.len() >= 2 => {
                let src_idx = rng.gen_range(oracle.len());
                let mut dst_idx = rng.gen_range(oracle.len());
                if dst_idx == src_idx {
                    dst_idx = (src_idx + 1) % oracle.len();
                }
                let src_len = oracle[src_idx].1.len();
                let dst_len = oracle[dst_idx].1.len();
                let copy_len = 1 + rng.gen_range(src_len.min(dst_len).min(512));
                let s_off = rng.gen_range(src_len - copy_len + 1);
                let d_off = rng.gen_range(dst_len - copy_len + 1);
                let s_addr = oracle[src_idx].0 + s_off as u64;
                let d_addr = oracle[dst_idx].0 + d_off as u64;

                mem.copy_between(s_addr, d_addr, copy_len).unwrap();
                let bytes = oracle[src_idx].1[s_off..s_off + copy_len].to_vec();
                oracle[dst_idx].1[d_off..d_off + copy_len].copy_from_slice(&bytes);
                let readback = mem.read(oracle[dst_idx].0, d_off, copy_len).unwrap();
                assert_eq!(readback, bytes);
            }
            _ => {
                // Adversarial `contains` check including overflow boundaries
                let (q_addr, q_len) = if !oracle.is_empty() && rng.gen_percent(50) {
                    let (base, ref data) = oracle[rng.gen_range(oracle.len())];
                    (
                        base.saturating_add(rng.next_u64() % (data.len() as u64 + 16))
                            .saturating_sub(8),
                        rng.next_u64() % (data.len() as u64 + 32),
                    )
                } else {
                    (
                        if rng.gen_percent(20) {
                            u64::MAX - (rng.next_u64() % 16)
                        } else {
                            rng.next_u64()
                        },
                        rng.next_u64() % 128,
                    )
                };
                let expected = oracle.iter().any(|(base, data)| {
                    let end = base.checked_add(data.len() as u64);
                    let req_end = q_addr.checked_add(q_len);
                    matches!((end, req_end), (Some(e), Some(re)) if q_addr >= *base && re <= e)
                });
                assert_eq!(mem.contains(q_addr, q_len), expected);
            }
        }
    }

    for (addr, _) in oracle {
        mem.free(addr).unwrap();
    }
    assert_eq!(mem.live_buffer_count(), 0);
}

#[test]
fn fuzz_untrusted_protobuf_conversions_never_panic() {
    let mut rng = SeededRng::new(0xD00D_F00D);

    for i in 0..500 {
        let num_bufs = rng.gen_range(6);
        let mut buffers = Vec::with_capacity(num_bufs);
        for _ in 0..num_bufs {
            let addr = if rng.gen_percent(25) {
                u64::MAX - rng.next_u64() % 16
            } else {
                rng.next_u64()
            };
            let length = if rng.gen_percent(25) {
                u64::MAX
            } else {
                rng.next_u64() % 65536
            };
            buffers.push(pb::BufferDescMsg {
                addr,
                length,
                location: if rng.gen_percent(30) {
                    "".into()
                } else {
                    format!("cuda:{}", rng.gen_range(4))
                },
                transports: vec![(rng.next_u64() % 10) as i32 - 2],
                rkeys: vec![rng.next_u64() as u32; rng.gen_range(4)],
                internal: rng.gen_percent(50),
                mem_type: (rng.next_u64() % 12) as i32 - 3,
                gdr_registered: rng.gen_percent(50),
            });
        }

        let seg_msg = pb::SegmentDescMsg {
            name: format!("untrusted-{i}"),
            machine_id: String::new(),
            memory: if rng.gen_percent(10) {
                None
            } else {
                Some(pb::MemorySegmentDescMsg {
                    topology: Some(pb::TopologyMsg {
                        nic_list: vec![pb::NicEntryMsg {
                            name: "mlx5_0".into(),
                            pci_bus_id: String::new(),
                            nic_type: (rng.next_u64() % 8) as i32 - 2,
                            numa_node: rng.next_u64() % 4,
                            bw_gbps: rng.next_u64() % 400,
                        }],
                        mem_list: vec![pb::MemEntryMsg {
                            name: "cpu:0".into(),
                            pci_bus_id: String::new(),
                            mem_type: (rng.next_u64() % 10) as i32 - 2,
                            numa_node: 0,
                            device_list: vec![pb::NicTierMsg { nic_ids: vec![0, 99] }],
                        }],
                    }),
                    buffers,
                    rpc_server_addr: "127.0.0.1:0".into(),
                    devices: vec![pb::DeviceDescMsg {
                        name: "mlx5_0".into(),
                        lid: rng.next_u64() as u32,
                        gid: "fe80::1".into(),
                    }],
                })
            },
        };

        let Ok(seg) = SegmentDesc::try_from(seg_msg) else {
            continue;
        };
        // Post-deserialization structural invariant: buffers MUST be sorted by `addr`
        // so O(log N) binary search in `find_buffer` holds even for untrusted wire inputs.
        assert!(
            seg.memory.buffers.windows(2).all(|w| w[0].addr <= w[1].addr),
            "deserialized SegmentDesc buffers are not sorted by addr!"
        );

        // Verify `find_buffer` matches an O(N) linear oracle across edge & random queries
        let queries = [
            (0u64, 0u64),
            (u64::MAX, 1),
            (rng.next_u64(), rng.next_u64() % 1024),
        ];
        for (q_addr, q_len) in queries {
            let actual = seg.find_buffer(q_addr, q_len);
            let linear_hit = seg
                .memory
                .buffers
                .iter()
                .any(|b| b.contains_range(q_addr, q_len));
            assert_eq!(actual.is_some(), linear_hit);
            if let Some(b) = actual {
                assert!(b.contains_range(q_addr, q_len));
            }
        }

        let bs_msg = pb::BootstrapDescMsg {
            local_segment_name: String::new(),
            local_nic_name: "mlx5_0".into(),
            peer_segment_name: "peer".into(),
            peer_nic_name: "mlx5_0".into(),
            qp_nums: vec![rng.next_u64() as u32; rng.gen_range(5)],
            notify_qp_num: rng.next_u64() as u32,
            reply_msg: String::new(),
        };
        let bs = BootstrapDesc::from(bs_msg);
        let roundtrip = pb::BootstrapDescMsg::from(bs.clone());
        assert_eq!(BootstrapDesc::from(roundtrip), bs);
    }
}
