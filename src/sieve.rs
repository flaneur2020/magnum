use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::error::InvariantViolation;
use crate::types::{EndpointId, PostPath};

/// A deterministic, safe, index-based SIEVE cache (NSDI'24) for RDMA endpoints.
///
/// Evicted or explicitly removed endpoints are placed in `waiting_list` and
/// retained until `inflight_count == 0` before destruction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SieveEndpointStore {
    max_size: usize,
    /// Active key -> (EndpointId, visited)
    active: BTreeMap<PostPath, (EndpointId, bool)>,
    /// Insertion order: newest at index 0 (head), oldest at `order.len() - 1` (tail).
    order: Vec<PostPath>,
    /// SIEVE scan hand index into `order` (`None` means start from tail).
    hand: Option<usize>,
    /// Evicted or removed endpoints awaiting zero inflight slices before destruction.
    waiting_list: BTreeSet<EndpointId>,
}

impl SieveEndpointStore {
    pub fn new(max_size: usize) -> Self {
        Self {
            max_size: max_size.max(1),
            active: BTreeMap::new(),
            order: Vec::new(),
            hand: None,
            waiting_list: BTreeSet::new(),
        }
    }

    pub fn capacity(&self) -> usize {
        self.max_size
    }

    pub fn len(&self) -> usize {
        self.active.len()
    }

    pub fn is_empty(&self) -> bool {
        self.active.is_empty()
    }

    pub fn waiting_len(&self) -> usize {
        self.waiting_list.len()
    }

    pub fn waiting_ids(&self) -> &BTreeSet<EndpointId> {
        &self.waiting_list
    }

    pub fn order(&self) -> &[PostPath] {
        &self.order
    }

    pub fn hand(&self) -> Option<usize> {
        self.hand
    }

    pub fn active_ids(&self) -> impl Iterator<Item = EndpointId> + '_ {
        self.active.values().map(|(id, _)| *id)
    }

    /// Look up an active endpoint and mark it visited (SIEVE hit).
    pub fn get(&mut self, key: &PostPath) -> Option<EndpointId> {
        let entry = self.active.get_mut(key)?;
        entry.1 = true;
        Some(entry.0)
    }

    /// Peek an active endpoint without mutating its visited bit.
    pub fn peek(&self, key: &PostPath) -> Option<EndpointId> {
        self.active.get(key).map(|(id, _)| *id)
    }

    /// Insert a newly created endpoint for `key`, evicting a victim if at capacity.
    /// Returns any replaced or evicted `EndpointId` (which is also placed in `waiting_list`).
    /// Preserves the `active ∩ waiting_list == ∅` invariant even if `ep_id` was previously
    /// active under another key or present in `waiting_list`.
    pub fn insert(&mut self, key: PostPath, ep_id: EndpointId) -> Option<EndpointId> {
        self.waiting_list.remove(&ep_id);
        let prev_key_for_ep = self
            .active
            .iter()
            .find(|&(k, &(id, _))| id == ep_id && k != &key)
            .map(|(k, _)| *k);
        if let Some(old_key) = prev_key_for_ep {
            self.active.remove(&old_key);
            self.remove_from_order(&old_key);
        }

        let replaced = if let Some((old_id, _)) = self.active.remove(&key) {
            self.remove_from_order(&key);
            if old_id != ep_id {
                self.waiting_list.insert(old_id);
                Some(old_id)
            } else {
                None
            }
        } else {
            None
        };

        let evicted = if self.active.len() >= self.max_size {
            self.evict_one()
        } else {
            None
        };

        self.active.insert(key, (ep_id, false));
        self.order.insert(0, key);
        if let Some(h) = self.hand.as_mut() {
            *h += 1;
        }
        evicted.or(replaced)
    }

    /// Explicitly remove an endpoint (e.g., after reset) and move it to `waiting_list`.
    pub fn remove_by_path(&mut self, key: &PostPath) -> Option<EndpointId> {
        let (ep_id, _) = self.active.remove(key)?;
        self.remove_from_order(key);
        self.waiting_list.insert(ep_id);
        Some(ep_id)
    }

    /// Remove an endpoint by its `EndpointId` if active, moving it to `waiting_list`.
    pub fn remove_by_id(&mut self, ep_id: EndpointId) -> bool {
        let key = self
            .active
            .iter()
            .find(|(_, (id, _))| *id == ep_id)
            .map(|(k, _)| *k);
        if let Some(k) = key {
            self.remove_by_path(&k);
            true
        } else {
            false
        }
    }

    /// Evict one unvisited victim using the SIEVE hand algorithm, moving it to `waiting_list`.
    pub fn evict_one(&mut self) -> Option<EndpointId> {
        if self.order.is_empty() {
            return None;
        }

        let mut idx = self.hand.unwrap_or(self.order.len() - 1);
        if idx >= self.order.len() {
            idx = self.order.len() - 1;
        }

        loop {
            let key = self.order[idx];
            let visited = self.active.get(&key).map(|(_, v)| *v).unwrap_or(false);
            if visited {
                if let Some(entry) = self.active.get_mut(&key) {
                    entry.1 = false;
                }
                idx = if idx == 0 {
                    self.order.len() - 1
                } else {
                    idx - 1
                };
            } else {
                let victim_key = self.order.remove(idx);
                self.hand = if self.order.is_empty() {
                    None
                } else if idx == 0 {
                    Some(self.order.len() - 1)
                } else {
                    Some(idx - 1)
                };
                if let Some((victim_id, _)) = self.active.remove(&victim_key) {
                    self.waiting_list.insert(victim_id);
                    return Some(victim_id);
                }
                return None;
            }
        }
    }

    /// Reclaim all waiting endpoints for which `can_reclaim(ep_id)` is true (`inflight == 0`).
    pub fn reclaim<F: Fn(EndpointId) -> bool>(&mut self, can_reclaim: F) -> Vec<EndpointId> {
        let ready: Vec<EndpointId> = self
            .waiting_list
            .iter()
            .copied()
            .filter(|&id| can_reclaim(id))
            .collect();
        for &id in &ready {
            self.waiting_list.remove(&id);
        }
        ready
    }

    /// Reclaim a specific endpoint from `waiting_list`.
    pub fn reclaim_one(&mut self, ep_id: EndpointId) -> bool {
        self.waiting_list.remove(&ep_id)
    }

    fn remove_from_order(&mut self, key: &PostPath) {
        if let Some(pos) = self.order.iter().position(|k| k == key) {
            self.order.remove(pos);
            self.hand = match self.hand {
                None => None,
                Some(_) if self.order.is_empty() => None,
                Some(h) if h == pos => {
                    if pos == 0 {
                        Some(self.order.len() - 1)
                    } else {
                        Some(pos - 1)
                    }
                }
                Some(h) if h > pos => Some(h - 1),
                Some(h) => Some(h),
            };
        }
    }

    /// Verify internal SIEVE invariants (mirrored in Quint).
    pub fn check_invariants(&self) -> std::result::Result<(), InvariantViolation> {
        if self.active.len() > self.max_size {
            return Err(InvariantViolation(format!(
                "SIEVE active len {} exceeds max_size {}",
                self.active.len(),
                self.max_size
            )));
        }
        if self.active.len() != self.order.len() {
            return Err(InvariantViolation(format!(
                "SIEVE active len {} != order len {}",
                self.active.len(),
                self.order.len()
            )));
        }
        if let Some(h) = self.hand {
            if h >= self.order.len() {
                return Err(InvariantViolation(format!(
                    "SIEVE hand {h} out of bounds for len {}",
                    self.order.len()
                )));
            }
        }
        for (id, _) in self.active.values() {
            if self.waiting_list.contains(id) {
                return Err(InvariantViolation(format!(
                    "Endpoint {id:?} is in both active map and waiting_list"
                )));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{NicId, SegmentId};

    fn path(n: usize) -> PostPath {
        PostPath {
            local_nic: NicId(0),
            remote_segment: SegmentId(1),
            remote_nic: NicId(n),
        }
    }

    #[test]
    fn sieve_evicts_unvisited_and_defers_reclamation() {
        let mut store = SieveEndpointStore::new(2);
        assert_eq!(store.insert(path(0), EndpointId(1)), None);
        assert_eq!(store.insert(path(1), EndpointId(2)), None);
        assert_eq!(store.get(&path(0)), Some(EndpointId(1)));
        let evicted = store.insert(path(2), EndpointId(3));
        assert_eq!(evicted, Some(EndpointId(2)));
        assert!(store.waiting_ids().contains(&EndpointId(2)));
        store.check_invariants().unwrap();

        assert!(store.reclaim(|_| false).is_empty());
        assert_eq!(store.reclaim(|_| true), vec![EndpointId(2)]);
        assert_eq!(store.waiting_len(), 0);
        store.check_invariants().unwrap();
    }
}
