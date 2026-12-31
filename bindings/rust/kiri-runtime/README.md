# kiri-runtime (Rust)

Safe, ergonomic Rust bindings for **kiri-runtime**, a lightweight C++20 inference engine for KIRI-family quantized models with static-arena Graph IR execution and zero-copy `safetensors` weight loading.

## Quick Start

```rust
use kiri_runtime::Session;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut sess = Session::load("model/kiri_graph.json", "model/model.safetensors")?;
    let input_data = vec![0.5f32, -0.25, 1.0, -0.75];
    sess.set_input_f32("x", &input_data, &[1, 4])?;
    sess.run()?;

    let (output, shape) = sess.output_f32("y")?;
    println!("output shape={:?}, len={}", shape, output.len());
    Ok(())
}
```

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for details.
