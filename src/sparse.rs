use crate::{
    Coord,
    network::{WIDTH, Weights, add},
    surface::Field,
};
use mage_inference::gemm::matmul;
use anyhow::{Result, ensure};
use rayon::prelude::*;
use std::collections::HashMap;

// SparseGroupNorm reduces over the entire occupied chunk, not each voxel.
fn group_silu(x: &mut [f32], scale: &[f32], bias: &[f32]) {
    let width = scale.len();
    let group = width / 32;
    let count = (x.len() / 32) as f64;
    let mut sum = [0f64; 32];
    let mut square = [0f64; 32];
    for row in x.chunks_exact(width) {
        for (i, &v) in row.iter().enumerate() {
            sum[i / group] += v as f64;
            square[i / group] += (v as f64).powi(2);
        }
    }
    let mean = sum.map(|s| (s / count) as f32);
    let inv: [f32; 32] = std::array::from_fn(|j| {
        let var = square[j] / count - (sum[j] / count).powi(2);
        (var.max(0.) + 1e-5).sqrt().recip() as f32
    });
    x.par_chunks_exact_mut(width).for_each(|row| {
        for (i, v) in row.iter_mut().enumerate() {
            let t = (*v - mean[i / group]) * inv[i / group] * scale[i] + bias[i];
            *v = t / (1. + (-t).exp());
        }
    });
}

fn children(coords: &[Coord]) -> Vec<Coord> {
    coords.iter().flat_map(|p| {
        (0..8).map(move |k| std::array::from_fn(|i| 2 * p[i] + ((k >> i) & 1)))
    }).collect()
}

// Both submanifold convolutions keep the same active sites. The first
// reads parent features eight times instead of allocating repeated rows.
fn neighbors(coords: &[Coord]) -> Vec<[u32; 27]> {
    let index: HashMap<_, _> = coords.iter().enumerate().map(|(i, &p)| (p, i as u32)).collect();
    coords.par_iter().map(|&[x,y,z]| {
        std::array::from_fn(|k| {
            let k = k as i32;
            let p = [x + k / 9 - 1, y + k / 3 % 3 - 1, z + k % 3 - 1];
            index.get(&p).copied().unwrap_or(u32::MAX)
        })
    }).collect()
}

fn conv(x: &[f32], sites: &[[u32; 27]], weights: &[f32], bias: &[f32], repeat: usize) -> Vec<f32> {
    let d = bias.len();
    let c = weights.len() / (27 * d);
    // spconv's KRSC -> one contiguous output-by-input matrix per offset.
    let kernels: Vec<_> = (0..27).map(|k| {
        weights.chunks_exact(27 * c).flat_map(|w| &w[k*c..][..c]).copied().collect::<Vec<_>>()
    }).collect();
    let mut out = vec![0.; sites.len() * d];
    out.par_chunks_mut(512 * d).zip(sites.par_chunks(512)).for_each(|(tile, sites)| {
        for row in tile.chunks_exact_mut(d) {
            row.copy_from_slice(bias);
        }
        let mut input = Vec::with_capacity(c * sites.len());
        let mut dst = Vec::with_capacity(sites.len());
        let mut product = vec![0.; d * sites.len()];
        for (k, kernel) in kernels.iter().enumerate() {
            input.clear();
            dst.clear();
            for (i, adjacent) in sites.iter().enumerate() {
                let j = adjacent[k];
                if j != u32::MAX {
                    input.extend_from_slice(&x[j as usize / repeat * c..][..c]);
                    dst.push(i);
                }
            }
            if dst.is_empty() {
                continue;
            }
            matmul(&input, kernel, &mut product[..dst.len()*d], c, d, true);
            for (&i, row) in dst.iter().zip(product.chunks_exact(d)) {
                add(&mut tile[i*d..][..d], row);
            }
        }
    });
    out
}

impl Weights {
    fn subdivide(&self, coords: &[Coord], mut x: Vec<f32>, level: usize) -> (Vec<Coord>, Vec<f32>) {
        let prefix = format!("decoder.upsample.{level}");
        let layer = |name: &str| {
            let path = format!("{prefix}.{name}");
            (&self.0[&format!("{path}.weight")], &self.0[&format!("{path}.bias")])
        };
        let c = x.len() / coords.len();
        let skip = self.linear(&format!("{prefix}.skip_connection.conv"), &x, c);
        let (w,b) = layer("act_layers.0");
        group_silu(&mut x, w, b);
        let coords = children(coords);
        let sites = neighbors(&coords);
        let (w,b) = layer("out_layers.0.conv");
        let mut h = conv(&x, &sites, w, b, 8);
        drop(x);
        let (w,b) = layer("out_layers.1");
        group_silu(&mut h, w, b);
        let (w,b) = layer("out_layers.3.conv");
        let mut y = conv(&h, &sites, w, b, 1);
        for (rows, s) in y.chunks_exact_mut(8*b.len()).zip(skip.chunks_exact(b.len())) {
            for row in rows.chunks_exact_mut(b.len()) {
                add(row, s);
            }
        }
        (coords, y)
    }

    pub fn upsample(&self, coords: &[Coord], x: &[f32]) -> Result<Field> {
        let mut field = Field::default();
        // Use the inference config's unpruned 4x4x4 partition and four-cell
        // halo. Keep global coordinates and crop halo predictions after both
        // blocks so each output cube has exactly one owner.
        for chunk in 0..64 {
            let base = [chunk / 16, chunk / 4 % 4, chunk % 4].map(|a| a * 64);
            let contains = |p: Coord, pad| (0..3).all(|a| {
                (base[a]-pad..base[a]+64+pad).contains(&p[a])
            });
            let mut active = Vec::new();
            let mut features = Vec::new();
            for (&p, row) in coords.iter().zip(x.chunks_exact(WIDTH)) {
                if contains(p, 4) {
                    active.push(p);
                    features.extend_from_slice(row);
                }
            }
            if !active.iter().any(|&p| contains(p, 0)) {
                continue;
            }
            eprintln!("Upsampling chunk {}/64 ({} cells)", chunk + 1, active.len());
            for level in 0..2 {
                (active, features) = self.subdivide(&active, features, level);
            }
            for (sites, rows) in active.chunks(1024).zip(features.chunks(1024 * 96)) {
                let output = self.linear("decoder.out_layer", rows, 96);
                ensure!(output.iter().all(|v| v.is_finite()), "non-finite decoder output");
                for (&p, row) in sites.iter().zip(output.chunks_exact(53)) {
                    if contains(p.map(|i| i / 4), 0) {
                        field.insert(p, row);
                    }
                }
            }
        }
        Ok(field)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn submanifold_convolution_preserves_sites_and_respects_axis_order() {
        let sites = neighbors(&[[1,2,3], [2,2,3], [1,2,4]]);
        let mut w = vec![0.; 27];
        w[22] = 2.;
        w[14] = -1.;
        assert_eq!(conv(&[3.,4.,5.], &sites, &w, &[1.], 1), [4.,1.,1.]);
        let sites = neighbors(&children(&[[1,0,0],[2,0,0]]));
        let y = conv(&[2.,5.], &sites, &w, &[0.], 8);
        assert_eq!(y[1], 8.);
        assert_eq!(y[8], 5.);
    }

    #[test]
    fn group_normalization_includes_all_sites() {
        let mut x = [vec![2.; 32], vec![4.; 32]].concat();
        group_silu(&mut x, &[1.;32], &[0.;32]);
        assert!((x[0] + 0.26894).abs() < 1e-5);
        assert!((x[32] - 0.73106).abs() < 1e-5);
    }
}
