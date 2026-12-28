use anyhow::{Context, Result, bail, ensure};
use std::path::PathBuf;

const USAGE: &str = "Usage: triposf --weights DIR --mesh FILE.glb --output FILE.glb [--seed N]";

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let mut weights = None;
    let mut mesh = None;
    let mut output = None;
    let mut seed = None;
    while let Some(arg) = args.next() {
        let slot = match arg.to_str() {
            Some("-h" | "--help") => {
                println!("{USAGE}");
                return Ok(());
            }
            Some("--weights") => &mut weights,
            Some("--seed") => {
                ensure!(seed.is_none(), "duplicate --seed");
                seed = Some(args.next().context(USAGE)?.to_string_lossy().parse::<u32>()?);
                continue;
            }
            Some("--mesh") => &mut mesh,
            Some("--output") => &mut output,
            _ => bail!("unknown argument {arg:?}\n{USAGE}"),
        };
        ensure!(slot.is_none(), "duplicate argument {arg:?}\n{USAGE}");
        let path = args.next().context(USAGE)?;
        ensure!(!path.is_empty() && !path.to_string_lossy().starts_with("--"), "missing value for {arg:?}\n{USAGE}");
        *slot = Some(PathBuf::from(path));
    }
    let weights = weights.context(USAGE)?;
    let _session = mage_inference::runtime::Session::enter().map_err(anyhow::Error::msg)?;
    let mesh = mesh.context(USAGE)?;
    let output = output.context(USAGE)?;
    ensure!(weights.is_dir(), "weights directory not found: {}", weights.display());
    ensure!(matches!(output.extension().and_then(|v| v.to_str()), Some(v) if v.eq_ignore_ascii_case("glb") || v.eq_ignore_ascii_case("obj")), "output must be .glb or .obj");
    ensure!(mesh != output, "choose an output path different from the input");
    mage_inference::candle::init_worker()?;
    triposf::reconstruct_seeded(&weights, &mesh, &output, seed.unwrap_or(42))
}
