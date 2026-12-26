use crate::{Coord, mesh::Mesh};
use anyhow::{Result, ensure};
use glam::Vec3;
use std::collections::HashMap;

const RES: f32 = 1024.;
// FlexiCubes beta channels follow this order (not lexicographic).
const EDGES: [(usize, usize); 12] = [
    (0,1), (1,5), (4,5), (0,4), (2,3), (3,7),
    (6,7), (2,6), (2,0), (3,1), (7,5), (6,4),
];

fn corner(p: Coord, i: usize) -> Coord {
    std::array::from_fn(|a| p[a] + ((i >> a) & 1) as i32)
}

#[derive(Default)]
struct Sample {
    sdf: f32,
    deform: Vec3,
    n: u8,
}

#[derive(Default)]
pub struct Field {
    samples: HashMap<Coord, Sample>,
    cubes: Vec<(Coord, [f32; 21])>,
}

// At an ambiguous face separate the two negative corners. Both cubes
// sharing the face therefore generate the same contour segments.
fn components(inside: [bool; 8]) -> [usize; 12] {
    let mut labels = std::array::from_fn(|i| i);
    for side in [1,2,4] {
        for offset in [0, side] {
            let mut hits = [0;4];
            let mut n = 0;
            for (e, &(a,b)) in EDGES.iter().enumerate() {
                if a & side == offset && b & side == offset && inside[a] != inside[b] {
                    hits[n] = e;
                    n += 1;
                }
            }
            for i in 0..n {
                for j in i+1..n {
                    let (a,b) = EDGES[hits[i]];
                    let (c,d) = EDGES[hits[j]];
                    if n == 2 || (if inside[a] {a} else {b}) == (if inside[c] {c} else {d}) {
                        let old = labels[hits[j]];
                        let new = labels[hits[i]];
                        for l in &mut labels {
                            if *l == old {
                                *l = new;
                            }
                        }
                    }
                }
            }
        }
    }
    labels
}

impl Field {
    pub fn insert(&mut self, p: Coord, attrs: &[f32]) {
        for i in 0..8 {
            let s = self.samples.entry(corner(p, i)).or_default();
            s.sdf += 4. * attrs[i] - 1.;
            s.deform += Vec3::from_slice(&attrs[8+3*i..]);
            s.n += 1;
        }
        self.cubes.push((p, attrs[32..].try_into().unwrap()));
    }

    pub fn extract(mut self) -> Result<Mesh> {
        for (p, s) in &mut self.samples {
            s.sdf /= s.n as f32;
            let offset = (s.deform / s.n as f32).to_array().map(f32::tanh);
            let grid = Vec3::from_array(p.map(|i| i as f32));
            s.deform = (grid + 0.5 * Vec3::from_array(offset)) / RES - 0.5;
        }
        let mut mesh = Mesh::default();
        let mut gamma = Vec::new();
        let mut quads = HashMap::<(Coord, u32), [u32; 4]>::new();
        for (p, w) in self.cubes {
            let samples: [_;8] = std::array::from_fn(|i| &self.samples[&corner(p, i)]);
            let inside = samples.map(|s| s.sdf < 0.);
            if inside.iter().all(|v| *v == inside[0]) {
                continue;
            }
            let groups = components(inside);
            let mut pos = [Vec3::ZERO;12];
            let mut total = [0.;12];
            let mut ids = [u32::MAX;12];
            for (e, &(a,b)) in EDGES.iter().enumerate() {
                if inside[a] == inside[b] {
                    continue;
                }
                let g = groups[e];
                let beta = 1. + 0.99 * w[e].tanh();
                let sdf = |i:usize| samples[i].sdf * (1. + 0.99 * w[12+i].tanh());
                let t = sdf(a) / (sdf(a) - sdf(b));
                pos[g] += samples[a].deform.lerp(samples[b].deform, t) * beta;
                total[g] += beta;
            }
            for g in 0..12 {
                if total[g] > 0. {
                    ids[g] = u32::try_from(mesh.vertices.len())?;
                    mesh.vertices.push(pos[g] / total[g]);
                    gamma.push(0.99 / (1. + (-w[20]).exp()) + 0.005);
                }
            }
            for (e, &(a,b)) in EDGES.iter().enumerate() {
                if inside[a] == inside[b] {
                    continue;
                }
                let lo = a.min(b);
                let axis = (a ^ b).trailing_zeros();
                // Order the four incident cubes cyclically. Reverse that
                // order for positive-to-negative edges to face outward.
                let u = (lo >> ((axis + 1) % 3)) & 1;
                let v = (lo >> ((axis + 2) % 3)) & 1;
                let slot = [0,1,3,2][u + 2*v];
                let slot = if inside[lo] {slot} else {(4 - slot) % 4};
                let key = (corner(p,lo), axis);
                let q = quads.entry(key).or_insert([u32::MAX;4]);
                q[slot] = ids[groups[e]];
                if !q.contains(&u32::MAX) {
                    let [a,b,c,d] = *q;
                    let [ga,gb,gc,gd] = q.map(|id| gamma[id as usize]);
                    let tris = if ga*gc > gb*gd {
                        [[a,b,c],[a,c,d]]
                    } else {
                        [[a,b,d],[d,b,c]]
                    };
                    mesh.triangles.extend(tris);
                    quads.remove(&key);
                }
            }
        }
        ensure!(!mesh.triangles.is_empty(), "decoded field has no closed surface edges");
        Ok(mesh)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closed_field_is_outward_and_roundtrips_through_glb() -> Result<()> {
        let mut field = Field::default();
        for k in 0..8 {
            let mut attrs = [0.; 53];
            attrs[..8].fill(0.5);
            attrs[7-k] = 0.;
            field.insert(corner([511;3],k), &attrs);
        }
        let mesh = field.extract()?;
        assert_eq!((mesh.vertices.len(),mesh.triangles.len()), (8,12));
        for tri in &mesh.triangles {
            let [a,b,c] = tri.map(|i| mesh.vertices[i as usize]);
            assert!((b-a).cross(c-a).dot(a) > 0.);
        }
        let path = std::env::temp_dir().join(format!("triposf-{}-field.glb",std::process::id()));
        mesh.write(&path)?;
        let decoded = Mesh::read(&path)?;
        std::fs::remove_file(path)?;
        assert_eq!(decoded.vertices,mesh.vertices);
        assert_eq!(decoded.triangles,mesh.triangles);
        Ok(())
    }

    #[test]
    fn disconnected_corners_get_separate_dual_vertices() {
        let labels = components([true,false,false,false,false,false,false,true]);
        assert_eq!(labels[0], labels[3]);
        assert_ne!(labels[0], labels[5]);
    }
}
