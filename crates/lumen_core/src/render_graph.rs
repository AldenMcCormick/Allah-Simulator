use std::collections::{HashMap, HashSet, VecDeque};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Logical category of a render graph pass (useful for profiling & future plugin passes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PassCategory {
    Culling,
    Shadow,
    Geometry,
    DepthPyramid,
    ScreenSpace,
    RayTracing,
    Lighting,
    Volumetric,
    PostProcess,
    Custom,
}

/// Declarative pass descriptor in the extensible Frame Render Graph.
#[derive(Debug, Clone)]
pub struct PassDesc {
    pub name: String,
    pub category: PassCategory,
    pub enabled: bool,
    pub reads: Vec<String>,
    pub writes: Vec<String>,
    /// True if this pass produces the final swapchain output (root of dead-pass culling).
    pub is_output: bool,
}

impl PassDesc {
    pub fn new(name: impl Into<String>, category: PassCategory) -> Self {
        Self {
            name: name.into(),
            category,
            enabled: true,
            reads: Vec::new(),
            writes: Vec::new(),
            is_output: false,
        }
    }

    pub fn read(mut self, resource: impl Into<String>) -> Self {
        self.reads.push(resource.into());
        self
    }

    pub fn write(mut self, resource: impl Into<String>) -> Self {
        self.writes.push(resource.into());
        self
    }

    pub fn enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    pub fn output(mut self) -> Self {
        self.is_output = true;
        self
    }
}

#[derive(Debug, Error)]
pub enum RenderGraphError {
    #[error("RenderGraph cycle detected involving passes: {0:?}")]
    CycleDetected(Vec<String>),
    #[error("RenderGraph has no enabled output pass")]
    NoOutputPass,
}

/// Compiled execution schedule after dead-pass culling and topological sorting.
#[derive(Debug, Clone)]
pub struct CompiledGraph {
    pub ordered_passes: Vec<String>,
    pub culled_passes: Vec<String>,
}

/// Declarative Frame Render Graph supporting arbitrary future passes (water, particles, decals,
/// custom post-FX) with automatic resource-hazard topological sorting and dead-pass elimination.
#[derive(Debug, Default, Clone)]
pub struct RenderGraph {
    passes: Vec<PassDesc>,
}

impl RenderGraph {
    pub fn new() -> Self {
        Self { passes: Vec::new() }
    }

    pub fn add_pass(&mut self, pass: PassDesc) {
        self.passes.push(pass);
    }

    pub fn clear(&mut self) {
        self.passes.clear();
    }

    /// Compiles the pass graph:
    /// 1. Resolves producer->consumer edges based on resource `writes` and `reads`.
    /// 2. Backward-reaches from `is_output` passes to cull unused/dead passes.
    /// 3. Topologically sorts live passes via Kahn's algorithm (preserving declaration order on ties).
    pub fn compile(&self) -> Result<CompiledGraph, RenderGraphError> {
        let active_indices: Vec<usize> = self
            .passes
            .iter()
            .enumerate()
            .filter(|(_, p)| p.enabled)
            .map(|(i, _)| i)
            .collect();

        // Map each resource to the list of active passes that write it (in declaration order).
        let mut writers: HashMap<&str, Vec<usize>> = HashMap::new();
        for &idx in &active_indices {
            for res in &self.passes[idx].writes {
                writers.entry(res.as_str()).or_default().push(idx);
            }
        }

        // Build adjacency: producer -> consumer
        let mut adj: HashMap<usize, Vec<usize>> = HashMap::new();
        let mut rev_adj: HashMap<usize, Vec<usize>> = HashMap::new();
        for &idx in &active_indices {
            adj.entry(idx).or_default();
            rev_adj.entry(idx).or_default();
        }

        for &consumer in &active_indices {
            // Read-after-write dependencies: depend on the most recent writer before this pass
            // (or any writer if declared later).
            for res in &self.passes[consumer].reads {
                if let Some(res_writers) = writers.get(res.as_str()) {
                    let chosen = res_writers
                        .iter()
                        .rev()
                        .find(|&&w| w < consumer)
                        .or_else(|| res_writers.iter().find(|&&w| w != consumer));
                    if let Some(&producer) = chosen {
                        if producer != consumer {
                            adj.entry(producer).or_default().push(consumer);
                            rev_adj.entry(consumer).or_default().push(producer);
                        }
                    }
                }
            }
            // Write-after-write serialization in declaration order for in-place resources
            for res in &self.passes[consumer].writes {
                if let Some(res_writers) = writers.get(res.as_str()) {
                    if let Some(&prev_writer) = res_writers.iter().rev().find(|&&w| w < consumer) {
                        adj.entry(prev_writer).or_default().push(consumer);
                        rev_adj.entry(consumer).or_default().push(prev_writer);
                    }
                }
            }
        }

        // Deduplicate edges
        for list in adj.values_mut() {
            list.sort_unstable();
            list.dedup();
        }
        for list in rev_adj.values_mut() {
            list.sort_unstable();
            list.dedup();
        }

        // Dead-pass culling: BFS backward from all enabled output passes
        let mut live: HashSet<usize> = HashSet::new();
        let mut queue: VecDeque<usize> = VecDeque::new();
        for &idx in &active_indices {
            if self.passes[idx].is_output {
                live.insert(idx);
                queue.push_back(idx);
            }
        }
        if live.is_empty() {
            return Err(RenderGraphError::NoOutputPass);
        }

        while let Some(node) = queue.pop_front() {
            if let Some(preds) = rev_adj.get(&node) {
                for &p in preds {
                    if live.insert(p) {
                        queue.push_back(p);
                    }
                }
            }
        }

        // Kahn's topological sort over live nodes
        let mut in_degree: HashMap<usize, usize> = HashMap::new();
        for &idx in &live {
            in_degree.insert(idx, 0);
        }
        for &u in &live {
            if let Some(neighbors) = adj.get(&u) {
                for &v in neighbors {
                    if live.contains(&v) {
                        *in_degree.get_mut(&v).unwrap() += 1;
                    }
                }
            }
        }

        let mut ready: Vec<usize> = in_degree
            .iter()
            .filter(|(_, deg)| **deg == 0)
            .map(|(&idx, _)| idx)
            .collect();
        ready.sort_unstable();

        let mut ordered = Vec::with_capacity(live.len());
        while !ready.is_empty() {
            let u = ready.remove(0);
            ordered.push(u);
            if let Some(neighbors) = adj.get(&u) {
                for &v in neighbors {
                    if let Some(deg) = in_degree.get_mut(&v) {
                        *deg -= 1;
                        if *deg == 0 {
                            ready.push(v);
                            ready.sort_unstable();
                        }
                    }
                }
            }
        }

        if ordered.len() != live.len() {
            let cycle_names = live
                .iter()
                .filter(|idx| !ordered.contains(idx))
                .map(|&idx| self.passes[idx].name.clone())
                .collect();
            return Err(RenderGraphError::CycleDetected(cycle_names));
        }

        let culled_passes = self
            .passes
            .iter()
            .enumerate()
            .filter(|(i, _)| !live.contains(i))
            .map(|(_, p)| p.name.clone())
            .collect();

        Ok(CompiledGraph {
            ordered_passes: ordered
                .into_iter()
                .map(|i| self.passes[i].name.clone())
                .collect(),
            culled_passes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_graph_sorts_dependencies_and_culls_dead_passes() {
        let mut g = RenderGraph::new();
        g.add_pass(PassDesc::new("UnusedDebugPass", PassCategory::Custom).write("unused_tex"));
        g.add_pass(
            PassDesc::new("Composite", PassCategory::PostProcess)
                .read("hdr_lit")
                .write("swapchain")
                .output(),
        );
        g.add_pass(
            PassDesc::new("Lighting", PassCategory::Lighting)
                .read("gbuffer")
                .read("shadows")
                .write("hdr_lit"),
        );
        g.add_pass(PassDesc::new("Shadows", PassCategory::Shadow).write("shadows"));
        g.add_pass(PassDesc::new("GBuffer", PassCategory::Geometry).write("gbuffer"));

        let compiled = g.compile().expect("graph should compile");
        assert_eq!(compiled.culled_passes, vec!["UnusedDebugPass"]);
        let pos = |name: &str| compiled.ordered_passes.iter().position(|n| n == name).unwrap();
        assert!(pos("Shadows") < pos("Lighting"));
        assert!(pos("GBuffer") < pos("Lighting"));
        assert!(pos("Lighting") < pos("Composite"));
    }
}
