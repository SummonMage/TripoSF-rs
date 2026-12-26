use super::{Coord, mesh::Mesh};
use anyhow::{Result, ensure};
use glam::Vec3;
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::collections::BTreeMap;

pub type Samples = BTreeMap<Coord, Vec<[f32; 6]>>;

// Triangle-box separating axes. The three box axes are already accounted for
// by the integer bounds. Precompute the remaining projection intervals per face.
fn rasterize(points: [Vec3; 3], grid: &mut Samples) {
    let [a,b,c] = points;
    let min = a.min(b).min(c).floor().as_ivec3();
    let max = a.max(b).max(c).floor().as_ivec3();
    let mut axes = [(Vec3::ZERO, 0., 0.); 10];
    for (i, axis) in std::iter::once((b-a).cross(c-a))
        .chain([b-a,c-b,a-c].into_iter().flat_map(|d| Vec3::AXES.map(|e| d.cross(e))))
        .enumerate()
    {
        let [x,y,z] = points.map(|p| axis.dot(p));
        let r = axis.abs().element_sum() * 0.5;
        axes[i] = (axis,x.min(y).min(z)-r,x.max(y).max(z)+r);
    }
    for x in min.x..=max.x {
        for y in min.y..=max.y {
            for z in min.z..=max.z {
                let p = Vec3::new(x as f32,y as f32,z as f32)+0.5;
                if axes.iter().all(|&(axis,lo,hi)| (lo..=hi).contains(&axis.dot(p))) {
                    grid.entry([x,y,z]).or_default();
                }
            }
        }
    }
}

pub fn sample(mesh: &Mesh, resolution: usize, count: usize, seed: u64) -> Result<Samples> {
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = -lo;
    for &index in mesh.triangles.iter().flatten() {
        let v = mesh.vertices[index as usize];
        lo = lo.min(v);
        hi = hi.max(v);
    }
    let extent = (hi-lo).max_element();
    ensure!(extent > 0. && extent.is_finite(), "invalid mesh extent");
    let center = lo+(hi-lo)*0.5;
    let vertices = mesh.vertices.iter().map(|&v| {
        ((v-center)/extent+0.5).clamp(Vec3::splat(1e-6),Vec3::splat(1.-1e-6)) * resolution as f32
    }).collect::<Vec<_>>();
    let mut grid = Samples::new();
    let mut areas = Vec::new();
    let mut total = 0_f64;
    for face in &mesh.triangles {
        let [a,b,c] = face.map(|i| vertices[i as usize]);
        let cross = (b-a).cross(c-a);
        if cross.length_squared() == 0. { continue; }
        total += cross.length() as f64;
        areas.push((total, a,b-a,c-a,cross.normalize()));
        rasterize([a,b,c], &mut grid);
    }
    ensure!(total > 0., "mesh has no non-degenerate faces");
    let mut rng = StdRng::seed_from_u64(seed);
    for _ in 0..count {
        let selector = rng.random::<f64>() * total;
        let (_,a,u,v,n) = areas[areas.partition_point(|&(area,..)| area <= selector)];
        let (mut s, mut t) = rng.random::<(f32,f32)>();
        if s+t>1. { s=1.-s; t=1.-t; }
        let p = a+s*u+t*v;
        let d = 2.*(p-p.floor())-1.;
        grid.entry(p.as_ivec3().to_array()).or_default().push([d.x,d.y,d.z,n.x,n.y,n.z]);
    }
    Ok(grid)
}

#[test]
fn coverage_includes_unsampled_cells() -> Result<()> {
    let m = Mesh { vertices: vec![Vec3::ZERO,Vec3::X,Vec3::Y],triangles:vec![[0,1,2]] };
    let s = sample(&m, 8, 5, 42)?;
    assert!(s.len()>5 && s.contains_key(&[0,0,4]) && !s.contains_key(&[7,7,4]));
    assert_eq!(s.values().flatten().count(),5);
    assert!(s.values().flatten().all(|v| v[5]==1. && v[..3].iter().all(|x| x.abs()<=1.)));
    Ok(())
}
