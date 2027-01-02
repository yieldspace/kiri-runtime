# kiri-runtime

[English](README.md) | **日本語**

[![Live Demo: GitHub Pages](https://img.shields.io/badge/Live%20Demo-WebGPU%20Playground-6366f1.svg)](https://yieldspace.github.io/kiri-runtime/#demo)
[![PyPI: kiri-runtime](https://img.shields.io/badge/PyPI-kiri--runtime-3776ab.svg)](https://pypi.org/project/kiri-runtime/)
[![WASM: 0 Imports](https://img.shields.io/badge/WASM32%2BSIMD128-0%20Imports-emerald.svg)](bindings/web/dist/kiri_runtime.wasm)
[![WebGPU: Core WGSL](https://img.shields.io/badge/WebGPU-Core%20WGSL%20(No%20Extensions)-38bdf8.svg)](bindings/web/src/kernels.wgsl)
[![Static arena](https://img.shields.io/badge/Memory-Static%20arena-brightgreen.svg)](#なぜ-kiri-runtime-なのか)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

**KIRI 圧縮モデル向けのゼロ依存・静的アリーナ推論ランタイム。LLM・ストリーミング音声認識（ASR）・ニューラル TTS を、C/C++20・CUDA・Apple Metal・Rust・NumPy のみ Python・Web ブラウザ（Core WebGPU + 0-import WASM32+SIMD128）で一貫して高速実行します。**

> **ライブブラウザプレイグラウンド（インストール不要・100% ローカル実行）:**
> **FP16 1.2 GB → 309 MB（3.9× 軽量化）** まで圧縮した **Qwen3-0.6B**（Thinking モード `/think` ↔ `/no_think`、リアルタイムテレメトリ HUD `0 allocs`、WebGPU ↔ WASM 切替、Cache API オフライン対応）を **[https://yieldspace.github.io/kiri-runtime/#demo](https://yieldspace.github.io/kiri-runtime/#demo)** から今すぐ体験できます。

<!-- Tip: Replace this comment with a 10–15s GIF or screenshot of the browser WebGPU playground HUD (309 MB · ~100 tok/s · 0 allocs). -->

---

## 実機ベンチマーク

NVIDIA RTX 5090（ネイティブ CUDA Graph、`sm_120`、CUDA 13.2）および Chrome 実機（Apple Silicon M4、Core WebGPU + 0-import WASM、サーバー通信ゼロ）での測定結果です。

| ワークロード | モデルバンドル | バックエンド構成 | 実行速度 | Static Arena | `run()` ヒープ確保 |
|---|---|---|---|---:|---:|
| **自己回帰 LLM** | **Qwen3-0.6B**（`1.2 GB FP16 → 309 MB`, **3.9× 圧縮**・151,936 語彙・[HF バンドル](https://huggingface.co/yieldspace/qwen3-0.6b-kiri)） | ネイティブ CUDA（`RTX 5090`）/ Core WebGPU（ブラウザ） | **2,556 tok/s**（RTX 5090 CUDA Graph, `0.374 ms/step`）・**~100 tok/s**（Chrome WebGPU） | `28.0 MB` | **`0`** |
| **ストリーミング音声認識** | **Haas-ja v1.5**（日本語＆日英コードスイッチング） | Chrome ハイブリッド WebGPU Encoder + WASM Decoder（`Apple M4`） | **RTF 0.360×**（2.78× リアルタイム超え・`415 ms/チャンク`） | `47.1 MB` | **`0`** |

---

## 30 秒で試す

### 1. ブラウザで試す（インストール不要）

**[https://yieldspace.github.io/kiri-runtime/#demo](https://yieldspace.github.io/kiri-runtime/#demo)** を開いて **Load Model** をクリックするか、ローカルで [`site/`](site/index.html) を配信して試せます：

```bash
python3 -m http.server 8000
# http://127.0.0.1:8000/site/#demo をブラウザで開く
```

### 2. Python でローカル実行（NumPy のみ・PyTorch 不要）

28 層・151,936 語彙の同じ **Qwen3-0.6B** バンドル（`yieldspace/qwen3-0.6b-kiri`、約 309 MB、初回実行時に自動ダウンロード）をトークン単位ストリーミングで実行できます。詳細は [examples/qwen3/](examples/qwen3/) を参照してください。

```bash
pip install kiri-runtime   # NumPy のみで動作（ソースから入れる場合: pip install ./bindings/python）

# 高速回答（Thinking オフ）
python3 examples/qwen3/run_qwen3.py --no-think --prompt "Which is larger: 9.11 or 9.9? Explain concisely."

# Thinking モード（<think>...</think>）や対話チャットモード
python3 examples/qwen3/run_qwen3.py --prompt "Write a concise Rust dot product function."
python3 examples/qwen3/run_qwen3.py --interactive
```

---

## `kiri` と `kiri-runtime` の役割分担

```text
  PyTorch モデル ──► [ kiri ]（圧縮・量子化・ループ畳み込み・C++23 IR 最適化）
                       │
                       ▼  kiri_graph.json + model.safetensors
                    [ kiri-runtime ]（本リポジトリ: C++20 / CUDA / Metal / Rust / Python / WebGPU / WASM）
```

- 自分の PyTorch モデルを **圧縮・量子化・コンパイル** したい場合は **[`yieldspace/kiri`](https://github.com/yieldspace/kiri)** から始めてください。
- 変換済みの KIRI バンドルを **最小メモリ・ゼロ依存で組み込み・実行** したい場合は、本リポジトリ（`kiri-runtime`）を使います。

---

## なぜ `kiri-runtime` なのか？

従来の推論基盤は、数 GB のフレームワーク依存や推論ごとの動的メモリ確保、ブラウザ固有の WebGPU 拡張機能に依存しがちです。**`kiri-runtime`** はその逆のアプローチを取ります。

- **静的アクティベーションアリーナと予測可能なメモリ再利用**: 読み込み時にアリーナとカーネル作業領域を確保します。`scratch_bytes` はアリーナ外の一時領域容量を示し、`run_alloc_count` は直近の `run()` におけるネイティブの作業領域拡張・WASM アロケータ呼び出し・WebGPU バッファ新規確保の回数を数えます（Python/JS ホストオブジェクトやドライバー内部の割り当ては含みません）。
- **自立型 WASM（ホストインポート 0）＋ Core WebGPU**: オプション拡張不要の Core WGSL（`requiredFeatures: []`、150k+ 語彙 LLM 向け 3D ワークグループ分割対応）でブラウザ GPU ネイティブに実行し、WebGPU 非対応環境では C++20 コアから直接コンパイルされた単一の `WASM32+SIMD128` バイナリへ自動フォールバックします。外部 JS 依存ゼロ・ホストインポートゼロ・サーバー送信 0 バイトです。
- **単一バンドルでマルチファンクション＆マルチモーダル対応**: 1 組の `kiri_graph.json` ＋ ゼロコピー `model.safetensors`（共有重みの自動重複排除対応）で、自己回帰 LLM・ストリーミング音声認識（ASR）・ニューラル TTS・Vision まで一貫実行でき、関数ごとに最適なバックエンド（例：重い Encoder は WebGPU、低遅延 Decoder は WASM）へ自動配置します。
- **フレームワーク非依存の 4 言語バインディング**: 単一の C++20 コアを、安定した C11 ABI（`include/kiri_runtime.h`）・安全な Rust クレート（`bindings/rust`）・**NumPy のみで動く軽量 Python パッケージ**（`bindings/python`、PyTorch 不要）・ゼロ依存ブラウザ ES モジュール（`@yieldspace/kiri-runtime`）から利用でき、全ターゲットで一貫した出力を得られます。
- **再現可能なビルドと独立性**: リポジトリ内の WASM バイナリはソースからビット完全一致で再ビルド可能（`bindings/web/scripts/build_wasm.py`）で、非公開パッケージへの依存はありません。

### 対応バックエンドと動作要件

| ターゲット | バックエンド | 動作要件 |
|---|---|---|
| **Web（ブラウザ）** | Core WGSL WebGPU（`requiredFeatures: []`）＋ 自立型 `WASM32+SIMD128` 自動フォールバック | WebGPU および／または WASM SIMD128 対応モダンブラウザ（Chrome, Edge, Safari, Firefox） |
| **Python** | `ctypes` 経由のネイティブ C ABI（任意で PyTorch CUDA / Metal カーネル＆Graph IR エクスポーター） | Python ≥ 3.10, NumPy ≥ 1.24（任意 `[torch]`: PyTorch ≥ 2.2, `safetensors` ≥ 0.4） |
| **Rust** | C++20 静的アリーナコアの安全ラッパー（`kiri-runtime` + `kiri-runtime-sys`） | Rust ツールチェーン（`cargo`）, CMake または C++20 コンパイラ |
| **C / C++20** | SIMD（Apple NEON, x86-64 AVX2/FMA/F16C）＋ Apple Accelerate / OpenBLAS, CUDA, Metal | CMake ≥ 3.18, C++20 コンパイラ（Clang / GCC / MSVC） |

---

## 組み込みガイド

### Web（ブラウザ WebGPU & WASM32+SIMD128）

`@yieldspace/kiri-runtime`（`bindings/web`）は標準 Web API（`fetch`, `WebAssembly`, `navigator.gpu`）のみで動作する純ブラウザ ES モジュールパッケージです。

```js
import { KiriBundleSession, KiriWebSession } from "@yieldspace/kiri-runtime";

// マルチファンクション Graph IR バンドル（Qwen3-0.6B やストリーミング ASR など）
const bundle = await KiriBundleSession.load(
  "model/kiri_graph.json",
  "model/model.safetensors",
  { backend: "auto" } // Core WebGPU（非対応時は 0-import WASM へ自動フォールバック）
);
await bundle.runPipeline(
  { input_ids: { data: BigInt64Array.from(promptIds, BigInt), shape: [1, promptIds.length] } },
  { maxTokens: 160, onToken: (id, stats) => console.log(id, `${stats.tokPerSec.toFixed(1)} tok/s`) }
);
bundle.destroy();

// バンドルの既定関数だけを実行
const manifest = await (await fetch("model/kiri_graph.json")).json();
const graphJson = manifest.functions[manifest.default_function];
const weightsBuf = await (await fetch("model/model.safetensors")).arrayBuffer();
const session = await KiriWebSession.load(graphJson, weightsBuf, { backend: "auto" });
session.setInput("x", inputFloat32Array, [1, 16, 1024]);
await session.run();
const output = await session.getOutput("y");
session.destroy();
```

<details>
<summary>WASM のビット一致再ビルド &amp; ブラウザ検証スイート</summary>

```bash
python3 bindings/web/scripts/build_wasm.py
python3 -m http.server 8080
# http://127.0.0.1:8080/bindings/web/tests/browser_test.html をブラウザで開く
```

</details>

### Python（NumPy のみ軽量ランタイム＋任意 PyTorch エクスポーター）

```bash
pip install kiri-runtime            # 軽量ランタイム（NumPy のみ）
# またはソースからインストール:
pip install ./bindings/python
```

```python
import kiri_runtime as kr

# 単一関数バンドル
with kr.Session.load("model/kiri_graph.json", "model/model.safetensors") as sess:
    outputs = sess.run({"x": input_np})
    print(sess.arena_stats())

# マルチファンクション Graph IR バンドル（LLM・ストリーミング ASR・TTS）
with kr.Session.load("bundle/kiri_graph.json") as bundle:
    result = bundle.run_pipeline({"input_ids": prompt_ids}, max_tokens=128)
```

`Session.run` には全入力を渡してください（直前の成功時入力を再利用する場合は `reuse_inputs=True`）。並行処理には別セッションを使い、KV キャッシュ更新後に失敗した場合は `reset_state()` で状態を初期化してください。

<details>
<summary><code>kiri-runtime[torch]</code> で PyTorch モデルを直接エクスポート</summary>

```bash
pip install "kiri-runtime[torch]"   # または: pip install "./bindings/python[torch]"
```

```python
import kiri_runtime as kr

kr.export_kiri_bundle(
    {"main": {"model": model.eval(), "example_inputs": (example_input,)}},
    out_dir="exported",
)
```

</details>

### Rust

リポジトリルートからワークスペーステスト（`cargo test --workspace`）を実行、または `kiri-runtime` を依存関係として追加できます。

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

低レベルカーネル関数やステート制御（`reset_state`, `output_i64`）も `kiri_runtime` クレートからエクスポートされています。

### C / C++20

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

<details>
<summary>C11 API サンプル &amp; CPU / BLAS ビルドオプション</summary>

x86-64 では既定の `KIRI_ENABLE_AVX2=AUTO` が CPU と OS の対応を実行時に判定します（`ON` は AVX2・FMA・F16C を必須にし、`OFF` は専用カーネルを無効化）。リンク可能な CBLAS は既定で有効化されます（無効化は `-DKIRI_ENABLE_BLAS=OFF`）。選択結果は `kiri_cpu_features()` で確認できます。既存のビルドディレクトリには以前の設定が残るため、実行時判定へ切り替える際は `-DKIRI_ENABLE_AVX2=AUTO` を明示して再構成・再ビルドしてください。2 コアでの測定例は `KIRI_CPU_THREADS=2 OPENBLAS_NUM_THREADS=1 ./build/bench_native` です。

```c
#include "kiri_runtime.h"
#include <stddef.h>
#include <stdio.h>

int main(void) {
    KiriSession* sess = kiri_session_load("model/kiri_graph.json", "model/model.safetensors");
    if (!sess) return 1;

    static const float input_data[4] = {0.5f, -0.25f, 1.0f, -0.75f};
    const int64_t shape[] = {1, 4};
    if (kiri_session_set_input_f32(sess, "x", input_data, shape, 2) != KIRI_OK) {
        kiri_session_free(sess);
        return 1;
    }
    if (kiri_session_run(sess) != KIRI_OK) {
        kiri_session_free(sess);
        return 1;
    }

    const float* out_ptr = NULL;
    int64_t out_shape[KIRI_MAX_RANK];
    int out_ndim = 0;
    if (kiri_session_get_output_f32(sess, "y", &out_ptr, out_shape, &out_ndim) == KIRI_OK) {
        printf("output[0] = %.6f\n", out_ptr[0]);
    }

    kiri_session_free(sess);
    return 0;
}
```

</details>

---

## モデルバンドルとサンプル

セッションは以下の 2 ファイルを読み込みます：

- **`model.safetensors`**: KIRI ファミリーモデルの標準 `safetensors` 重みファイル（共有重みの自動重複排除対応）
- **`kiri_graph.json`**: KIRI Graph IR マニフェスト（`functions`, `default_function`, `pipeline`, `metadata`）による入出力・パイプライン設定・実行グラフ記述

### クロス言語最小一致サンプル（Python / C11 / Rust）

モデルダウンロード不要のオフライン一致確認サンプル（CI でも自動検証）：

```bash
python3 examples/generate_tiny_model.py
python3 examples/python/run_tiny.py
cc -std=c11 -O2 -Iinclude examples/c/run_tiny.c -Lbuild -lkiri_runtime -Wl,-rpath,"$(pwd)/build" -o /tmp/run_tiny_c && /tmp/run_tiny_c examples/tiny_model
cargo run --manifest-path bindings/rust/kiri-runtime/Cargo.toml --example run_tiny -- examples/tiny_model
```

<details>
<summary>詳細: Trellis 射影・Zipf 埋め込み・カーネルベンチマーク</summary>

[KIRI](https://github.com/yieldspace/kiri) の `TrellisVQLinear` と `ZipfMixedEmbedding` は `export_kiri_bundle` で書き出せます。Zipf グラフには `zipf_embedding` 対応のランタイムが必要で、未対応のランタイムでは読み込み時にエラーになります。

- 入力と回転が共通の射影は FP32 の高速 Walsh–Hadamard 変換を共有できます。CPU・WASM・CUDA では互換性のある射影をまとめて実行し、疎な外れ値と内蔵の低ランク補正には回転前の入力を使います。
- Zipf は圧縮された 2 つのテーブルと `int32[V]` の行マップを保持します。マップ値が非負なら高頻度側の行、負なら低頻度側の `~entry` 行を参照します。和だけを使う場合は両テーブルから出力の各行に直接書き込み、密な語彙行列を展開しません。
- WebGPU は疎な外れ値を含む `ih4` 射影を実行できます。`backend: "auto"` では `gauss_inv` または `trellis_linear` 内に低ランク補正の重みを持つグラフに WASM を使います。補正を独立した線形演算として書き出した場合は WebGPU でも実行できます。
- ネイティブ CPU は既定で浮動小数点の活性値を使います。Arm の内積命令または x86 の AVX-VNNI を備える環境では、初回実行前に `KIRI_TRELLIS_INT8=1` を設定することで、条件を満たす 1 行の `ih4` 射影でグループごとの **近似 INT8 量子化** を有効にできます（生成トークンが変わる場合があるため、実データで精度を確認してください）。

PyTorch と KIRI をインストール後、参照出力と速度を比較できます（測定時間にはホスト入出力コピーを含みます）：

```bash
python3 tools/bench_trellis_backends.py --devices cpu,cuda --ms 1,64
# Apple Silicon の場合:
python3 tools/bench_trellis_backends.py --devices cpu,metal --ms 1,64
```

</details>

---

## テストの実行

```bash
# C / C++
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j && ctest --test-dir build --output-on-failure

# Rust
cargo test --workspace

# Python（PyTorch なしの軽量テスト + PyTorch ありテスト + マルチファンクションバンドルテスト）
PYTHONPATH=bindings/python python3 bindings/python/tests/test_no_torch.py
PYTHONPATH=bindings/python python3 bindings/python/tests/test_python_runtime.py
PYTHONPATH=bindings/python python3 bindings/python/tests/test_bundle.py

# Web ブラウザ（http://127.0.0.1:8080/bindings/web/tests/browser_test.html を開く）
python3 -m http.server 8080
```

## コントリビュート & セキュリティ

- 開発手順やプルリクエストのガイドラインは [CONTRIBUTING.md](CONTRIBUTING.md) を参照してください。
- 脆弱性の報告手順や信頼できないモデルファイル取り扱い時の注意点は [SECURITY.md](SECURITY.md) を参照してください。
- リリースノートは [CHANGELOG.md](CHANGELOG.md) を参照してください。

## ライセンス

Apache License, Version 2.0 の下でライセンスされています。詳細は [LICENSE](LICENSE) を参照してください。

<sub>*KIRI は **K**eep **I**nvariant **R**otated **I**ntervention の略称です。*</sub>
