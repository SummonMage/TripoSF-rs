use anyhow::{Context, Result, bail, ensure};
use glam::{Mat4, Vec3};
use serde_json::json;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

#[derive(Default)]
pub struct Mesh {
    pub vertices: Vec<Vec3>,
    pub triangles: Vec<[u32; 3]>,
}

fn extension(path: &Path) -> String {
    path.extension().unwrap_or_default().to_string_lossy().to_lowercase()
}

impl Mesh {
    pub fn read(path: &Path) -> Result<Self> {
        let mesh = match extension(path).as_str() {
            "obj" => Self::obj(BufReader::new(File::open(path)?))?,
            "glb" => Self::glb(gltf::Gltf::open(path)?)?,
            _ => bail!("input must be .obj or uncompressed .glb"),
        };
        mesh.validate()?;
        Ok(mesh)
    }

    fn validate(&self) -> Result<()> {
        ensure!(!self.triangles.is_empty(), "no triangles in mesh");
        ensure!(self.vertices.iter().all(|v| v.is_finite()), "non-finite vertex");
        ensure!(self.triangles.iter().flatten().all(|&i| (i as usize) < self.vertices.len()), "invalid triangle index");
        Ok(())
    }

    fn obj(input: impl BufRead) -> Result<Self> {
        let mut mesh = Self::default();
        for line in input.lines() {
            let line = line?;
            let mut fields = line.split('#').next().unwrap().split_whitespace();
            match fields.next() {
                Some("v") => {
                    let mut next = || -> Result<f32> { Ok(fields.next().context("missing vertex component")?.parse()?) };
                    mesh.vertices.push(Vec3::new(next()?, next()?, next()?));
                }
                Some("f") => {
                    let ids = fields.map(|s| -> Result<u32> {
                        let i: i64 = s.split('/').next().unwrap().parse()?;
                        let index = if i < 0 { mesh.vertices.len() as i64 + i } else { i - 1 };
                        Ok(index.try_into()?)
                    }).collect::<Result<Vec<_>>>()?;
                    ensure!(ids.len() >= 3, "invalid OBJ face");
                    for pair in ids[1..].windows(2) {
                        mesh.triangles.push([ids[0], pair[0], pair[1]]);
                    }
                }
                _ => {}
            }
        }
        Ok(mesh)
    }

    fn glb(file: gltf::Gltf) -> Result<Self> {
        let bytes = file.blob.as_deref().context("missing GLB BIN chunk")?;
        let scene = file.default_scene().or_else(|| file.scenes().next()).context("no GLB scene")?;
        let mut result = Self::default();
        let mut stack: Vec<_> = scene.nodes().map(|n| (n, Mat4::IDENTITY, 0)).collect();
        while let Some((node, parent, depth)) = stack.pop() {
            ensure!(depth < 256, "cyclic or too deeply nested GLB scene");
            let mat = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
            stack.extend(node.children().map(|n| (n, mat, depth + 1)));
            let Some(mesh) = node.mesh() else { continue };
            for p in mesh.primitives() {
                ensure!(p.mode() == gltf::mesh::Mode::Triangles, "only GLB triangles supported");
                let reader = p.reader(|b| matches!(b.source(), gltf::buffer::Source::Bin).then_some(bytes));
                let start = result.vertices.len();
                result.vertices.extend(reader.read_positions().context("missing embedded GLB positions")?
                    .map(|v| mat.transform_point3(v.into())));
                let len = u32::try_from(result.vertices.len() - start)?;
                let indices: Vec<u32> = if p.indices().is_some() {
                    reader.read_indices().context("invalid embedded indices")?.into_u32().collect()
                } else { (0..len).collect() };
                ensure!(indices.len().is_multiple_of(3) && indices.iter().all(|&i| i < len), "bad GLB indices");
                let offset = u32::try_from(start)?;
                ensure!(offset.checked_add(len).is_some(), "too many vertices");
                for ids in indices.chunks_exact(3) {
                    let mut face = [ids[0]+offset, ids[1]+offset, ids[2]+offset];
                    if mat.determinant() < 0. { face.swap(1, 2); }
                    result.triangles.push(face);
                }
            }
        }
        Ok(result)
    }

    pub fn write(&self, path: &Path) -> Result<()> {
        self.validate()?;
        let ext = extension(path);
        ensure!(matches!(ext.as_str(), "obj"|"glb"), "output must be .obj or .glb");
        let mut out = BufWriter::new(File::create(path)?);
        if ext == "glb" {
            self.write_glb(&mut out)?;
        } else {
            for p in &self.vertices { writeln!(out, "v {} {} {}", p.x, p.y, p.z)?; }
            for [a,b,c] in &self.triangles { writeln!(out, "f {} {} {}", a+1, b+1, c+1)?; }
        }
        Ok(out.flush()?)
    }

    fn write_glb(&self, out: &mut impl Write) -> Result<()> {
        let lo = self.vertices.iter().copied().reduce(Vec3::min).context("no vertices")?;
        let hi = self.vertices.iter().copied().reduce(Vec3::max).unwrap();
        let pos = self.vertices.len() * 12;
        let idx = self.triangles.len() * 12;
        let mut header = serde_json::to_vec(&json!({
            "asset":{"version":"2.0","generator":"TripoSF-rs"},
            "scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}],
            "buffers":[{"byteLength":pos+idx}],
            "bufferViews":[{"buffer":0,"byteLength":pos,"target":34962},
                {"buffer":0,"byteOffset":pos,"byteLength":idx,"target":34963}],
            "accessors":[{"bufferView":0,"componentType":5126,"count":self.vertices.len(),
                "type":"VEC3","min":lo.to_array(),"max":hi.to_array()},
                {"bufferView":1,"componentType":5125,"count":self.triangles.len()*3,"type":"SCALAR"}]
        }))?;
        header.resize(header.len().next_multiple_of(4), b' ');
        out.write_all(b"glTF\x02\0\0\0")?;
        out.write_all(&u32::try_from(28+header.len()+pos+idx)?.to_le_bytes())?;
        out.write_all(&(header.len() as u32).to_le_bytes())?;
        out.write_all(b"JSON")?;
        out.write_all(&header)?;
        out.write_all(&((pos+idx) as u32).to_le_bytes())?;
        out.write_all(b"BIN\0")?;
        for v in &self.vertices { for f in v.to_array() { out.write_all(&f.to_le_bytes())?; } }
        for i in self.triangles.iter().flatten() { out.write_all(&i.to_le_bytes())?; }
        Ok(())
    }
}

#[test]
fn glb_round_trip() -> Result<()> {
    let mesh = Mesh::obj(&b"v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf -4/1 -3 -2 -1\n"[..])?;
    let mut bytes = Vec::new();
    mesh.write_glb(&mut bytes)?;
    let result = Mesh::glb(gltf::Gltf::from_slice(&bytes)?)?;
    assert_eq!(result.vertices, mesh.vertices);
    assert_eq!(result.triangles, [[0,1,2],[0,2,3]]);
    Ok(())
}
