## Summary

Describe the motivation and high-level changes in this pull request.

## Changes

- ...

## Verification

Describe the tests and commands you ran locally:

- [ ] C / C++: `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j && ctest --test-dir build --output-on-failure`
- [ ] Rust: `cargo fmt --all -- --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace`
- [ ] Python: `test_no_torch.py`, `test_python_runtime.py`, `test_bundle_v2.py`
- [ ] Web: `npm pack` & browser verification (if applicable)
- [ ] Vendor & license sync: `python3 scripts/sync_vendor.py --check`

## Checklist

- [ ] Changes adhere to Apache License 2.0 and OSS hygiene guidelines
- [ ] `bindings/web/src/` remains strictly browser-only (no Node.js / Deno APIs)
- [ ] Documentation / examples updated where needed
