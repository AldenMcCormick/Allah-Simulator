use std::collections::{HashMap, HashSet};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum ShaderError {
    #[error("Unknown shader source '{0}'")]
    NotFound(String),
    #[error("Circular shader #include detected for '{0}'")]
    CircularInclude(String),
}

/// Embedded WGSL shader sources + deterministic `#include` preprocessor with `#pragma once` semantics.
pub struct ShaderLibrary {
    sources: HashMap<&'static str, &'static str>,
}

impl Default for ShaderLibrary {
    fn default() -> Self {
        Self::new()
    }
}

impl ShaderLibrary {
    pub fn new() -> Self {
        let mut sources = HashMap::new();
        // Shared libraries
        sources.insert("common.wgsl", include_str!("../shaders/common.wgsl"));
        sources.insert("noise.wgsl", include_str!("../shaders/noise.wgsl"));
        sources.insert("brdf.wgsl", include_str!("../shaders/brdf.wgsl"));
        sources.insert("atmosphere.wgsl", include_str!("../shaders/atmosphere.wgsl"));
        sources.insert("bvh.wgsl", include_str!("../shaders/bvh.wgsl"));
        sources.insert(
            "shadows_common.wgsl",
            include_str!("../shaders/shadows_common.wgsl"),
        );
        sources.insert("tonemap.wgsl", include_str!("../shaders/tonemap.wgsl"));

        // Entry-point shaders
        sources.insert("cull.wgsl", include_str!("../shaders/cull.wgsl"));
        sources.insert("shadow.wgsl", include_str!("../shaders/shadow.wgsl"));
        sources.insert("gbuffer.wgsl", include_str!("../shaders/gbuffer.wgsl"));
        sources.insert("forward.wgsl", include_str!("../shaders/forward.wgsl"));
        sources.insert("hiz_copy.wgsl", include_str!("../shaders/hiz_copy.wgsl"));
        sources.insert("hiz_down.wgsl", include_str!("../shaders/hiz_down.wgsl"));
        sources.insert("gtao.wgsl", include_str!("../shaders/gtao.wgsl"));
        sources.insert("gtao_blur.wgsl", include_str!("../shaders/gtao_blur.wgsl"));
        sources.insert("raytrace.wgsl", include_str!("../shaders/raytrace.wgsl"));
        sources.insert("atrous.wgsl", include_str!("../shaders/atrous.wgsl"));
        sources.insert(
            "deferred_lighting.wgsl",
            include_str!("../shaders/deferred_lighting.wgsl"),
        );
        sources.insert("sky.wgsl", include_str!("../shaders/sky.wgsl"));
        sources.insert("volumetric.wgsl", include_str!("../shaders/volumetric.wgsl"));
        sources.insert("taa.wgsl", include_str!("../shaders/taa.wgsl"));
        sources.insert("bloom_down.wgsl", include_str!("../shaders/bloom_down.wgsl"));
        sources.insert("bloom_up.wgsl", include_str!("../shaders/bloom_up.wgsl"));
        sources.insert("composite.wgsl", include_str!("../shaders/composite.wgsl"));
        Self { sources }
    }

    pub fn preprocess(&self, entry_name: &str) -> Result<String, ShaderError> {
        let mut included = HashSet::new();
        let mut stack = Vec::new();
        let mut out = String::with_capacity(8192);
        self.expand_recursive(entry_name, &mut included, &mut stack, &mut out)?;
        Ok(out)
    }

    fn expand_recursive(
        &self,
        name: &str,
        included: &mut HashSet<String>,
        stack: &mut Vec<String>,
        out: &mut String,
    ) -> Result<(), ShaderError> {
        if stack.iter().any(|s| s == name) {
            return Err(ShaderError::CircularInclude(name.to_string()));
        }
        if included.contains(name) {
            return Ok(());
        }
        let src = self
            .sources
            .get(name)
            .ok_or_else(|| ShaderError::NotFound(name.to_string()))?;

        included.insert(name.to_string());
        stack.push(name.to_string());

        for line in src.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("#include") {
                let target = rest.trim().trim_matches('"');
                self.expand_recursive(target, included, stack, out)?;
            } else {
                out.push_str(line);
                out.push('\n');
            }
        }

        stack.pop();
        Ok(())
    }

    pub fn create_module(
        &self,
        device: &wgpu::Device,
        name: &str,
    ) -> Result<wgpu::ShaderModule, ShaderError> {
        let source = self.preprocess(name)?;
        Ok(device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(name),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_all_wgsl_shaders_with_naga() {
        let lib = ShaderLibrary::new();
        let entry_shaders = [
            "cull.wgsl",
            "shadow.wgsl",
            "gbuffer.wgsl",
            "forward.wgsl",
            "hiz_copy.wgsl",
            "hiz_down.wgsl",
            "gtao.wgsl",
            "gtao_blur.wgsl",
            "raytrace.wgsl",
            "atrous.wgsl",
            "deferred_lighting.wgsl",
            "sky.wgsl",
            "volumetric.wgsl",
            "taa.wgsl",
            "bloom_down.wgsl",
            "bloom_up.wgsl",
            "composite.wgsl",
        ];

        for shader_name in entry_shaders {
            let wgsl = lib
                .preprocess(shader_name)
                .unwrap_or_else(|e| panic!("Preprocess failed for {shader_name}: {e}"));
            let module = naga::front::wgsl::parse_str(&wgsl).unwrap_or_else(|e| {
                panic!(
                    "WGSL parse failed for {shader_name}:\n{}",
                    e.emit_to_string(&wgsl)
                )
            });
            let mut validator = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            );
            validator.validate(&module).unwrap_or_else(|e| {
                panic!(
                    "Naga validation failed for {shader_name}:\n{}",
                    e.emit_to_string(&wgsl)
                )
            });
        }
    }
}
