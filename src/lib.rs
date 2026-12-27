pub mod mesh;
mod sample;
mod network;
mod sparse;
mod surface;

use anyhow::{Context, Result};
use std::path::Path;

/// Reconstruct the geometry of an input mesh with the local 256i1024o VAE.
pub fn reconstruct(weights: &Path, mesh: &Path, output: &Path) -> Result<()> {
    reconstruct_seeded(weights, mesh, output, 42)
}

pub fn reconstruct_seeded(weights: &Path, mesh: &Path, output: &Path, seed: u32) -> Result<()> {
    let input = mesh::Mesh::read(mesh).with_context(|| format!("reading {}", mesh.display()))?;
    let model = network::Weights::load(weights)?;
    let samples = sample::sample(&input, 256, 819_200, seed.into())?;
    eprintln!("Encoding {} surface cells", samples.len());
    let (coords, latent) = model.encode(samples, seed, false)?;
    let decoded = model.decode(&coords, &latent)?;
    let field = model.upsample(&coords, &decoded)?;
    drop(decoded);
    drop(model);
    let result = field.extract()?;
    result.write(output).with_context(|| format!("writing {}", output.display()))
}

type Coord = [i32; 3];
