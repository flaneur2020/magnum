//! Quint ITF (Informal Trace Format) integration helpers.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{MagnumError, Result};
use crate::protocol::action::EngineAction;
use crate::protocol::state::EngineState;

/// Top-level Quint ITF trace document.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ItfTrace {
    #[serde(rename = "#meta", default)]
    pub meta: Value,
    #[serde(default)]
    pub vars: Vec<String>,
    pub states: Vec<Value>,
}

impl ItfTrace {
    pub fn from_json_str(s: &str) -> Result<Self> {
        Ok(serde_json::from_str(s)?)
    }

    pub fn to_json_pretty(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }
}

/// Extract a signed integer from a Quint ITF value (which encodes `int` as
/// either a JSON number or `{"#bigint": "42"}`).
pub fn itf_as_i64(v: &Value) -> Result<i64> {
    if let Some(n) = v.as_i64() {
        return Ok(n);
    }
    if let Some(obj) = v.as_object() {
        if let Some(s) = obj.get("#bigint").and_then(|b| b.as_str()) {
            return s
                .parse::<i64>()
                .map_err(|e| MagnumError::InvalidArgument(format!("invalid #bigint {s}: {e}")));
        }
    }
    Err(MagnumError::InvalidArgument(format!(
        "expected ITF integer, got {v}"
    )))
}

pub fn itf_as_u64(v: &Value) -> Result<u64> {
    if let Some(n) = v.as_u64() {
        return Ok(n);
    }
    if let Some(obj) = v.as_object() {
        if let Some(s) = obj.get("#bigint").and_then(|b| b.as_str()) {
            return s
                .parse::<u64>()
                .map_err(|e| MagnumError::InvalidArgument(format!("invalid u64 #bigint {s}: {e}")));
        }
    }
    Err(MagnumError::InvalidArgument(format!(
        "expected non-negative ITF u64, got {v}"
    )))
}

pub fn itf_as_usize(v: &Value) -> Result<usize> {
    let n = itf_as_u64(v)?;
    usize::try_from(n).map_err(|_| {
        MagnumError::InvalidArgument(format!("ITF u64 out of usize range: {n}"))
    })
}

/// Extract a Quint ITF map (`{"#map": [[k, v], ...]}`) into a list of `(key, val)` pairs.
pub fn itf_as_map(v: &Value) -> Result<&Vec<Value>> {
    v.get("#map")
        .and_then(|m| m.as_array())
        .ok_or_else(|| MagnumError::InvalidArgument(format!("expected ITF #map, got {v}")))
}

/// Extract a Quint ITF set (`{"#set": [...]}`) into a slice of values.
pub fn itf_as_set(v: &Value) -> Result<&Vec<Value>> {
    v.get("#set")
        .and_then(|s| s.as_array())
        .ok_or_else(|| MagnumError::InvalidArgument(format!("expected ITF #set, got {v}")))
}

/// Records a Rust protocol execution trace in ITF JSON format.
#[derive(Debug, Default)]
pub struct TraceRecorder {
    states: Vec<Value>,
}

impl TraceRecorder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record_initial(&mut self, state: &EngineState) {
        self.states.push(serde_json::json!({
            "#meta": { "index": 0 },
            "action": "init",
            "now_ns": state.now_ns,
            "num_batches": state.batches.len(),
            "num_tasks": state.tasks.len(),
            "num_slices": state.slices.len(),
            "num_endpoints": state.endpoints.len(),
            "sieve_active": state.sieve.len(),
            "sieve_waiting": state.sieve.waiting_len(),
        }));
    }

    pub fn record_step(&mut self, action: &EngineAction, state: &EngineState) {
        let index = self.states.len();
        self.states.push(serde_json::json!({
            "#meta": { "index": index },
            "action": action,
            "now_ns": state.now_ns,
            "num_batches": state.batches.len(),
            "num_tasks": state.tasks.len(),
            "num_slices": state.slices.len(),
            "num_endpoints": state.endpoints.len(),
            "sieve_active": state.sieve.len(),
            "sieve_waiting": state.sieve.waiting_len(),
        }));
    }

    pub fn into_itf(self) -> ItfTrace {
        ItfTrace {
            meta: serde_json::json!({
                "format": "ITF",
                "format-description": "https://apalache.informal.systems/docs/adr/015adr-trace.html",
                "source": "magnum-rust-protocol-machine"
            }),
            vars: vec![
                "action".into(),
                "now_ns".into(),
                "num_batches".into(),
                "num_tasks".into(),
                "num_slices".into(),
                "num_endpoints".into(),
                "sieve_active".into(),
                "sieve_waiting".into(),
            ],
            states: self.states,
        }
    }
}
