use crate::{Coord, sample::Samples};
use anyhow::{Context, Result, ensure};
use candle_core::{Device, Module, Tensor};
use mage_inference::{candle, noise::Noise};
use rayon::prelude::*;
use safetensors::{Dtype, SafeTensors};
use std::{collections::{BTreeMap,HashMap}, path::Path};

pub const FILE: &str = "pretrained_TripoSFVAE_256i1024o.safetensors";
pub(crate) const WIDTH: usize = 768;
const HEAD: usize = 64;
const BLOCKS: usize = 12;
const TILE: usize = 1024;

pub struct Weights(pub HashMap<String, Vec<f32>>, HashMap<String, candle::Linear>);

fn schema() -> BTreeMap<String, Vec<usize>> {
    let mut keys = BTreeMap::new();
    let mut layer = |name:&str, dims:&[usize]| {
        keys.insert(format!("{name}.weight"),dims.to_vec());
        if !name.ends_with(".shortcut") {
            keys.insert(format!("{name}.bias"),vec![dims[0]]);
        }
    };
    layer("local_pc_encoder.fc_pos",&[512,6]);
    for i in 0..5 {
        let p = format!("local_pc_encoder.blocks.{i}");
        layer(&format!("{p}.fc_0"), &[256,512]);
        layer(&format!("{p}.fc_1"), &[256,256]);
        layer(&format!("{p}.shortcut"), &[256,512]);
    }
    layer("local_pc_encoder.fc_c",&[1024,256]);
    for (p,dim) in [("encoder",1024),("decoder",8)] {
        layer(&format!("{p}.input_layer"), &[WIDTH,dim]);
        for i in 0..BLOCKS {
            let b = format!("{p}.blocks.{i}");
            for (name,out,input) in [("attn.to_qkv",3*WIDTH,WIDTH),("attn.to_out",WIDTH,WIDTH),
                ("mlp.mlp.0",4*WIDTH,WIDTH),("mlp.mlp.2",WIDTH,4*WIDTH)] {
                layer(&format!("{b}.{name}"), &[out,input]);
            }
        }
    }
    layer("encoder.out_layer",&[16,WIDTH]);
    for (i,(c,d)) in [(WIDTH,192),(192,96)].into_iter().enumerate() {
        let p = format!("decoder.upsample.{i}");
        layer(&format!("{p}.act_layers.0"), &[c]);
        layer(&format!("{p}.out_layers.0.conv"), &[d,3,3,3,c]);
        layer(&format!("{p}.out_layers.1"), &[d]);
        layer(&format!("{p}.out_layers.3.conv"), &[d,3,3,3,d]);
        layer(&format!("{p}.skip_connection.conv"), &[d,1,1,1,c]);
        layer(&format!("{p}.pruning_head.mlp.0"), &[4*d,d]);
        layer(&format!("{p}.pruning_head.mlp.2"), &[1,4*d]);
    }
    layer("decoder.out_layer",&[53,96]);
    keys
}

impl Weights {
    pub fn load(dir: &Path) -> Result<Self> {
        let path = [dir.join(FILE),dir.join("vae").join(FILE),dir.join("ckpts").join(FILE),dir.to_owned()]
            .into_iter().find(|p| p.is_file()).with_context(|| format!("missing {FILE} in {}", dir.display()))?;
        let data = std::fs::read(&path).with_context(|| format!("read {}", path.display()))?;
        let tensors = SafeTensors::deserialize(&data)?;
        let mut weights = HashMap::new();
        let mut projections = HashMap::new();
        let pack = candle::enabled();
        for (name,shape) in schema() {
            let view = tensors.tensor(&name)?;
            ensure!(view.dtype()==Dtype::F32 && view.shape()==shape, "{name}: expected F32 {shape:?}, got {:?} {:?}",view.dtype(),view.shape());
            let values: Vec<f32> = bytemuck::pod_collect_to_vec(view.data());
            ensure!(values.iter().all(|v| v.is_finite()),"non-finite weights in {name}");
            // Only the window transformers. Keep point pooling, latent moments,
            // pruning and surface heads on their original f32 path.
            if pack && (name.starts_with("encoder.blocks.") || name.starts_with("decoder.blocks.")) {
                if let Some(layer) = name.strip_suffix(".weight") {
                    // The sorted schema visits the bias before its weight.
                    let bias = weights.remove(&format!("{layer}.bias"))
                        .with_context(|| format!("missing bias for {layer}"))?;
                    let bias = Tensor::from_vec(bias, shape[0], &Device::Cpu)?;
                    let weight = Tensor::from_vec(values, shape.as_slice(), &Device::Cpu)?;
                    projections.insert(layer.to_owned(), candle::Linear::new(&weight, Some(bias))?);
                    continue;
                }
            }
            weights.insert(name, values);
        }
        Ok(Self(weights, projections))
    }

    fn project(&self, name: &str, x: &[f32], c: usize) -> Result<Vec<f32>> {
        let Some(layer) = self.1.get(name) else {
            return Ok(self.linear(name, x, c));
        };
        let input = Tensor::from_slice(x, (x.len()/c, c), &Device::Cpu)?;
        Ok(layer.forward(&input)?.flatten_all()?.to_vec1::<f32>()?)
    }

    pub fn linear(&self, name: &str, x: &[f32], c: usize) -> Vec<f32> {
        let w = &self.0[&format!("{name}.weight")];
        let d = w.len()/c;
        let mut y = vec![0.; x.len()/c*d];
        matmul(x, w, &mut y, c, d, true);
        if let Some(b) = self.0.get(&format!("{name}.bias")) {
            for row in y.chunks_exact_mut(d) { add(row,b); }
        }
        y
    }

    // Pool after each residual block, never across voxel boundaries. Empty
    // rasterized cells have zero features before the encoder's affine layer.
    fn points(&self, points: &[[f32;6]], spans: &[std::ops::Range<usize>]) -> Vec<f32> {
        if points.is_empty() { return vec![0.;spans.len()*1024]; }
        let mut x = self.linear("local_pc_encoder.fc_pos", points.as_flattened(), 6);
        for i in 0..5 {
            let p = format!("local_pc_encoder.blocks.{i}");
            if i>0 {
                let mut next = Vec::with_capacity(points.len()*512);
                for r in spans {
                    let avg = mean(&x[r.start*256..r.end*256],256);
                    for j in r.clone() {
                        next.extend_from_slice(&x[j*256..][..256]);
                        next.extend_from_slice(&avg);
                    }
                }
                x = next;
            }
            let mut skip = self.linear(&format!("{p}.shortcut"), &x,512);
            for v in &mut x { *v=v.max(0.); }
            let mut h = self.linear(&format!("{p}.fc_0"), &x,512);
            for v in &mut h { *v=v.max(0.); }
            add(&mut skip,&self.linear(&format!("{p}.fc_1"), &h,256));
            x=skip;
        }
        let h = self.linear("local_pc_encoder.fc_c",&x,256);
        spans.iter().flat_map(|r| mean(&h[r.start*1024..r.end*1024],1024)).collect()
    }

    pub fn encode(&self, samples: Samples, seed:u32, posterior_mean:bool) -> Result<(Vec<Coord>, Vec<f32>)> {
        let coords:Vec<_> = samples.keys().copied().collect();
        let mut x=Vec::with_capacity(coords.len()*WIDTH);
        let mut points=Vec::new();
        let mut spans=Vec::new();
        for (i,(_,mut vox)) in samples.into_iter().enumerate() {
            spans.push(points.len()..points.len()+vox.len());
            points.append(&mut vox);
            if points.len()>=4096 || spans.len()>=TILE || i+1==coords.len() {
                let features = self.points(&points,&spans);
                x.extend(self.linear("encoder.input_layer",&features,1024));
                points.clear();
                spans.clear();
            }
        }
        self.transform("encoder",&coords,&mut x)?;
        let mut z=if posterior_mean {vec![0.;coords.len()*8]} else { Noise::new(seed).latent(coords.len()*8) };
        for (h,noise) in x.chunks_mut(TILE*WIDTH).zip(z.chunks_mut(TILE*8)) {
            normalize(h,WIDTH,1e-5);
            let moments=self.linear("encoder.out_layer",h,WIDTH);
            for (m,n) in moments.chunks_exact(16).zip(noise.chunks_exact_mut(8)) {
                for j in 0..8 { n[j]=m[j]+n[j]*(0.5*m[j+8].clamp(-30.,20.)).exp(); }
            }
        }
        Ok((coords,z))
    }

    pub fn decode(&self, coords:&[Coord], z:&[f32]) -> Result<Vec<f32>> {
        let mut x=self.linear("decoder.input_layer",z,8);
        self.transform("decoder",coords,&mut x)?;
        Ok(x)
    }

    fn transform(&self,p:&str,coords:&[Coord],x:&mut [f32]) -> Result<()> {
        let mut pe=[[0.;256];256];
        for (i,v) in pe.iter_mut().enumerate() {
            for j in 0..128 {
                (v[j],v[j+128])=(i as f32 * 10000_f32.powf(-(j as f32)/128.)).sin_cos();
            }
        }
        for (row,coord) in x.chunks_exact_mut(WIDTH).zip(coords) {
            for (part,&axis) in row.chunks_exact_mut(256).zip(coord) { add(part,&pe[axis as usize]); }
        }
        let windows = [0,4].map(|shift| {
            let mut groups=BTreeMap::<Coord,Vec<usize>>::new();
            for (i,c) in coords.iter().enumerate() {
                groups.entry(c.map(|a|(a+shift)/8)).or_default().push(i);
            }
            let mut batches:Vec<Vec<Vec<usize>>>=Vec::new();
            let mut len=TILE;
            for g in groups.into_values() {
                if len+g.len()>TILE { batches.push(vec![]); len=0; }
                len+=g.len();
                batches.last_mut().unwrap().push(g);
            }
            batches
        });
        for i in 0..BLOCKS {
            eprintln!("{p}: block {}/{}",i+1,BLOCKS);
            let name=format!("{p}.blocks.{i}");
            for groups in &windows[i%2] {
                let mut batch=Vec::new();
                for &j in groups.iter().flatten() { batch.extend_from_slice(&x[j*WIDTH..][..WIDTH]); }
                let mut h=batch.clone();
                normalize(&mut h,WIDTH,1e-6);
                let qkv=self.project(&format!("{name}.attn.to_qkv"),&h,WIDTH)?;
                let mut off=0;
                for g in groups {
                    let end=off+g.len()*WIDTH;
                    attention(&qkv[3*off..3*end],&mut h[off..end]);
                    off=end;
                }
                add(&mut batch,&self.project(&format!("{name}.attn.to_out"),&h,WIDTH)?);
                h.copy_from_slice(&batch);
                normalize(&mut h,WIDTH,1e-6);
                let mut mid=self.project(&format!("{name}.mlp.mlp.0"),&h,WIDTH)?;
                for v in &mut mid { *v *= 0.5*(1.+(0.7978846 * (*v+0.044715 * v.powi(3))).tanh()); }
                add(&mut batch,&self.project(&format!("{name}.mlp.mlp.2"),&mid,4*WIDTH)?);
                for (&j,row) in groups.iter().flatten().zip(batch.chunks_exact(WIDTH)) {
                    x[j*WIDTH..][..WIDTH].copy_from_slice(row);
                }
            }
        }
        Ok(())
    }
}

fn attention(qkv:&[f32],out:&mut [f32]) {
    let n=out.len()/WIDTH;
    let heads:Vec<Vec<f32>>=(0..WIDTH/HEAD).into_par_iter().map(|h|{
        let [q,k,v]=[0,1,2].map(|projection|{
            qkv.chunks_exact(3*WIDTH).flat_map(|row| row[projection*WIDTH+h*HEAD..][..HEAD].iter().copied()).collect::<Vec<_>>()
        });
        let mut scores=vec![0.;n*n];
        matmul(&q,&k,&mut scores,HEAD,n,true);
        for row in scores.chunks_exact_mut(n) {
            let max=row.iter().copied().fold(f32::NEG_INFINITY,f32::max);
            let mut sum=0.;
            for s in row.iter_mut() { *s=((*s-max)/8.).exp();sum+=*s; }
            for s in row { *s/=sum; }
        }
        let mut y=vec![0.;n*HEAD];
        matmul(&scores,&v,&mut y,n,HEAD,false);
        y
    }).collect();
    for (h,values) in heads.into_iter().enumerate() {
        for (row,v) in out.chunks_exact_mut(WIDTH).zip(values.chunks_exact(HEAD)) {
            row[h*HEAD..][..HEAD].copy_from_slice(v);
        }
    }
}

fn mean(values:&[f32],c:usize)->Vec<f32>{
    let mut result=vec![0.;c];
    for row in values.chunks_exact(c) {add(&mut result,row);}
    for v in &mut result { *v/=(values.len()/c).max(1) as f32; }
    result
}

pub fn add(a:&mut [f32],b:&[f32]){
    assert_eq!(a.len(),b.len());
    for (x,y) in a.iter_mut().zip(b) { *x+=y; }
}

fn normalize(x:&mut [f32],c:usize,eps:f32) {
    for row in x.chunks_exact_mut(c) {
        let mu=row.iter().sum::<f32>()/c as f32;
        let var=row.iter().map(|v|(v-mu).powi(2)).sum::<f32>()/c as f32;
        let scale=(var+eps).sqrt().recip();
        for v in row { *v=(*v-mu)*scale; }
    }
}

pub fn matmul(a:&[f32],b:&[f32],dst:&mut [f32],k:usize,n:usize,transpose:bool){
    let m=a.len()/k;
    assert_eq!(m*k,a.len());
    assert_eq!(k*n,b.len());
    assert_eq!(m*n,dst.len());
    let (cs,rs)=if transpose {(k,1)}else{(1,n)};
    let par=if m*k*n>4_000_000 { gemm::Parallelism::Rayon(0) } else { gemm::Parallelism::None };
    // SAFETY: contiguous matrix sizes checked above; only B's strides can
    // change, and the mutable destination cannot alias either input slice.
    unsafe {
        gemm::gemm(m,n,k,dst.as_mut_ptr(),1,n as isize,false,
            a.as_ptr(),1,k as isize,b.as_ptr(),cs as isize,rs as isize,
            0.,1.,false,false,false,par);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn window_matches_mage_attention() {
        let x:Vec<_>=(0..9*WIDTH).map(|i| (i as f32*0.07).sin()).collect();
        let mut out=vec![0.;3*WIDTH];
        attention(&x,&mut out);
        for h in 0..12 {
            let [q,k,v]=[0,1,2].map(|i| x.chunks_exact(3*WIDTH).flat_map(|r|r[i*WIDTH+h*HEAD..][..HEAD].iter().copied()).collect::<Vec<_>>());
            let shape=mage_inference::attention::AttentionShape{heads:1,query_tokens:3,key_tokens:3,channels:HEAD};
            let reference=mage_inference::attention::reference(shape,&q,&k,&v).unwrap();
            for (i,v) in reference.iter().enumerate() {
                assert!((v-out[(i/HEAD)*WIDTH+h*HEAD+i%HEAD]).abs()<1e-5);
            }
        }
    }
    #[test]
    fn published_parameter_count() {
        // VAST-AI/TripoSF@b2b9757572417d34767d88b36a81c43153f0b818
        // vae/pretrained_TripoSFVAE_256i1024o.safetensors
        // The 8-byte length prefix and JSON header are not F32 parameters.
        let shapes = schema();
        let parameters: usize = shapes.values().map(|s| s.iter().product::<usize>()).sum();
        assert_eq!(shapes.len(), 257);
        assert_eq!(parameters, 178_833_479);
        assert_eq!(8 + 27_304 + parameters * size_of::<f32>(), 715_361_228);

        // FNV-1a of the header's sorted {name: shape} map as compact JSON.
        // Also catch renamed tensors and transposed axes with the same count.
        let signature = serde_json::to_vec(&shapes)
            .unwrap()
            .iter()
            .fold(0xcbf2_9ce4_8422_2325_u64, |hash, &byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
            });
        assert_eq!(signature, 0xdd70_ba47_97a9_04d3);
    }
}
