//! Run the tiny 2-layer MLP example using `kiri_runtime::Session`.
//!
//! Usage:
//!   python3 examples/generate_tiny_model.py
//!   cargo run --manifest-path bindings/rust/kiri-runtime/Cargo.toml --example run_tiny

use std::env;
use std::path::PathBuf;

use kiri_runtime::Session;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model_dir = env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("examples/tiny_model"));

    let mut sess = Session::load(
        model_dir.join("kiri_graph.json"),
        model_dir.join("model.safetensors"),
    )?;

    let input_data: [f32; 4] = [0.5, -0.25, 1.0, -0.75];
    sess.set_input_f32("x", &input_data, &[1, 4])?;
    sess.run()?;

    let (output, _shape) = sess.output_f32("y")?;
    let formatted: Vec<String> = output.iter().map(|v| format!("{v:.6}")).collect();
    println!("y = [{}]", formatted.join(", "));

    let stats = sess.arena_stats()?;
    println!(
        "arena_bytes={} run_alloc_count={}",
        stats.arena_bytes, stats.run_alloc_count
    );
    assert_eq!(stats.run_alloc_count, 0);

    Ok(())
}
