/*
 * kiri_runtime_fusion.hpp — Load-Time Graph Fusion & Zero-Copy Aliasing (kiri-runtime v2).
 *
 * Runs once inside `compile_session()` on every backend (CPU / Metal / CUDA / WASM)
 * on logical SSA tensor indices *before* `sess.arena` allocation, followed by an exact
 * union-find-aware static arena re-plan (`replan_arena_for_compiled_ops`).
 * Zero runtime overhead and zero heap allocations during `kiri_session_run()`:
 *   - Pass B: Vertical `SiLU(gate) * up` -> `FusedSwiglu`
 *   - Pass C: Vertical `Add(a, b) + RMSNorm` -> `FusedResidualRmsNorm`
 *   - Pass D: Horizontal `QKV` / `Gate+Up` fusion for `W4Linear` / `W8Linear` / `TrellisLinear`
 *   - Pass A: Zero-copy `Reshape` aliasing (Union-Find, eliminates redundant memcpy ops)
 *   - Step E: Exact static arena re-planning over fused active ops & alias roots
 */

#pragma once

#include "kiri_graph_ir.hpp"
#include "kiri_safetensors.hpp"

namespace detail {

inline bool op_writes_tensor(const CompiledOp& op, size_t tidx) noexcept {
    if (op.kind == OpKind::Nop) return false;
    if (op.kind == OpKind::Reshape && op.is_zero_copy_reshape) return false;
    if (op.horiz_count > 0) {
        for (int k = 0; k < op.horiz_count; ++k) {
            if (op.horiz_out_tidx[k] == tidx) return true;
        }
        return false;
    }
    if (op.out_tensor_idx == tidx) return true;
    if (op.kind == OpKind::FusedResidualRmsNorm && op.aux_out_tensor_idx == tidx) return true;
    return false;
}

// Trellis projections keep their original compressed streams and per-row scales.
// LRQ and sparse corrections also read the unrotated input and cannot be hoisted.
inline bool horizontal_candidate(const CompiledOp& op) noexcept {
    if (op.horiz_count || op.fused_act != ActKind::None || op.fused_residual ||
        !op.w0 || !op.w1 || op.out_tensor_idx == op.in_tensor_idx[0]) return false;
    if (op.kind == OpKind::TrellisLinear) return !op.w3 && !op.w_sp_row_ptr;
    return (op.kind == OpKind::W4Linear || op.kind == OpKind::W8Linear) &&
           !op.w2 && !op.w3 && op.w0->shape.size() == 2 && op.w1->shape.size() == 2 &&
           (op.w0->dtype == KIRI_DTYPE_U8 || op.w0->dtype == KIRI_DTYPE_I8);
}

inline bool same_projection_layout(const CompiledOp& a, const CompiledOp& b) noexcept {
    if (a.w0->dtype != b.w0->dtype || a.w1->dtype != b.w1->dtype) return false;
    if (a.kind != OpKind::TrellisLinear)
        return a.w0->shape[1] == b.w0->shape[1] && a.w1->shape[1] == b.w1->shape[1];
    if (a.trellis_L != b.trellis_L || a.trellis_k_bits != b.trellis_k_bits ||
        a.trellis_tile_n != b.trellis_tile_n || a.trellis_seed != b.trellis_seed ||
        a.trellis_codebook != b.trellis_codebook) return false;
    if (a.flag0 || (!a.w2 && !b.w2)) return true;
    // Exporters sometimes give identical signs different weight names.
    return a.w2 && b.w2 && a.block_size == b.block_size &&
           (a.w2 == b.w2 || mem_cmp(a.w2->ptr, b.w2->ptr, size_t(a.K)) == 0);
}

inline bool op_reads_tensor(const CompiledOp& op, size_t tidx) noexcept {
    if (op.kind == OpKind::Nop) return false;
    if (op.kind == OpKind::Reshape && op.is_zero_copy_reshape) return false;
    for (int i = 0; i < op.num_inputs; ++i) {
        if (op.in_tensor_idx[i] == tidx) return true;
    }
    return false;
}

inline bool op_is_active(const CompiledOp& op) noexcept {
    if (op.kind == OpKind::Nop) return false;
    if (op.kind == OpKind::Reshape && op.is_zero_copy_reshape) return false;
    return true;
}

inline bool is_graph_output(const GraphIR& g, size_t tidx) noexcept {
    if (tidx >= g.tensors.size()) return false;
    const int32_t id = g.tensors[tidx].id;
    for (int32_t oid : g.output_ids) {
        if (oid == id) return true;
    }
    return false;
}

inline bool is_graph_input(const GraphIR& g, size_t tidx) noexcept {
    if (tidx >= g.tensors.size()) return false;
    const int32_t id = g.tensors[tidx].id;
    for (int32_t iid : g.input_ids) {
        if (iid == id) return true;
    }
    return false;
}

inline bool same_shape(const TensorDesc& a, const TensorDesc& b) noexcept {
    if (a.max_shape.size() != b.max_shape.size()) return false;
    if (a.sym_shape.size() != b.sym_shape.size()) return false;
    for (size_t i = 0; i < a.max_shape.size(); ++i) {
        if (a.max_shape[i] != b.max_shape[i]) return false;
    }
    for (size_t i = 0; i < a.sym_shape.size(); ++i) {
        if (a.sym_shape[i] != b.sym_shape[i]) return false;
    }
    return true;
}

inline size_t uf_find(Vec<size_t>& parent, size_t x) noexcept {
    size_t r = x;
    while (parent[r] != r) r = parent[r];
    while (parent[x] != r) {
        size_t nx = parent[x];
        parent[x] = r;
        x = nx;
    }
    return r;
}

struct PinnedRange {
    size_t tid = 0;
    int64_t birth = -1;
    int64_t death = 0;
};

template <typename SessionT>
KIRI_LOAD_ONLY
inline bool replan_arena_for_compiled_ops(
    SessionT& sess,
    Vec<size_t>& alias_parent,
    Str& err,
    const Vec<PinnedRange>* extra_pinned = nullptr,
    const Vec<size_t>* size_override = nullptr
) {
    GraphIR& g = sess.graph;
    const size_t nt = g.tensors.size();
    const int64_t num_ops = static_cast<int64_t>(sess.ops.size());
    if (nt == 0) {
        g.arena_bytes = 0;
        g.num_slots = 0;
        sess.arena_bytes = 0;
        return true;
    }

    constexpr int64_t INF_OP = max_int64() / 4;
    Vec<int64_t> birth(nt, INF_OP);
    Vec<int64_t> death(nt, -INF_OP);

    auto touch_input = [&](size_t tid, int64_t k) {
        const size_t r = uf_find(alias_parent, tid);
        if (birth[r] == INF_OP) birth[r] = -1;
        if (k > death[r]) death[r] = k;
    };
    auto touch_output = [&](size_t tid, int64_t k) {
        const size_t r = uf_find(alias_parent, tid);
        if (k < birth[r]) birth[r] = k;
        if (k > death[r]) death[r] = k;
    };

    // Graph inputs live from -1 through num_ops (pinned so repeated runs never overwrite inputs)
    for (int32_t id : g.input_ids) {
        auto it = g.id_to_index.find(id);
        if (it != g.id_to_index.end()) {
            const size_t r = uf_find(alias_parent, it->second);
            birth[r] = -1;
            death[r] = num_ops;
        }
    }

    for (int64_t k = 0; k < num_ops; ++k) {
        const CompiledOp& op = sess.ops[static_cast<size_t>(k)];
        if (!op_is_active(op)) continue;

        if (op.horiz_count > 0) {
            for (int h = 0; h < op.horiz_count; ++h) {
                touch_output(op.horiz_out_tidx[h], k);
            }
        } else {
            touch_output(op.out_tensor_idx, k);
        }
        if (op.kind == OpKind::FusedResidualRmsNorm) {
            touch_output(op.aux_out_tensor_idx, k);
        }
        for (int i = 0; i < op.num_inputs; ++i) {
            touch_input(op.in_tensor_idx[i], k);
        }
    }

    // Graph outputs stay pinned alive until num_ops
    for (int32_t id : g.output_ids) {
        auto it = g.id_to_index.find(id);
        if (it != g.id_to_index.end()) {
            const size_t r = uf_find(alias_parent, it->second);
            if (birth[r] == INF_OP) birth[r] = 0;
            death[r] = num_ops;
        }
    }

    // Extra tensors pinned across multi-chunk execution intervals so chunks never clobber inputs/outputs.
    if (extra_pinned) {
        for (const auto& pr : *extra_pinned) {
            if (pr.tid < nt) {
                const size_t r = uf_find(alias_parent, pr.tid);
                if (pr.birth < birth[r]) birth[r] = pr.birth;
                if (pr.death > death[r]) death[r] = pr.death;
            }
        }
    }

    auto eff_bytes = [&](size_t t) -> size_t {
        return (size_override && t < size_override->size()) ? (*size_override)[t] : g.tensors[t].bytes;
    };

    // Collect only live canonical roots
    Vec<size_t> order;
    order.reserve(nt);
    for (size_t t = 0; t < nt; ++t) {
        const size_t r = uf_find(alias_parent, t);
        if (r != t) continue;
        if (birth[r] == INF_OP) {
            g.tensors[r].arena_offset = 0;
            continue;
        }
        if (align_up(eff_bytes(r)) == 0) {
            g.tensors[r].arena_offset = 0;
            continue;
        }
        order.push_back(r);
    }

    sort_range(order.begin(), order.end(), [&](size_t a, size_t b) {
        size_t sa = align_up(eff_bytes(a));
        size_t sb = align_up(eff_bytes(b));
        if (sa != sb) return sa > sb;
        if (birth[a] != birth[b]) return birth[a] < birth[b];
        return g.tensors[a].id < g.tensors[b].id;
    });

    IntervalIndex placed(nt, [&](size_t i) { return birth[i]; });
    Vec<Pair<size_t, size_t>> conflicts;
    conflicts.reserve(order.size());

    size_t peak_bytes = 0;
    Set<int64_t> unique_offsets;

    for (size_t idx : order) {
        const size_t sz = align_up(eff_bytes(idx));
        const int64_t b_i = birth[idx];
        const int64_t d_i = death[idx];

        conflicts.clear();
        placed.overlaps(b_i, d_i + 1, [&](size_t i) {
            const auto& t = g.tensors[i];
            const size_t start = static_cast<size_t>(t.arena_offset);
            conflicts.emplace_back(start, start + align_up(eff_bytes(i)));
            return false;
        });
        sort_range(conflicts.begin(), conflicts.end());

        size_t best_offset = max_size_t();
        size_t best_gap = max_size_t();
        size_t cursor = 0;
        for (const auto& iv : conflicts) {
            if (iv.first > cursor) {
                size_t gap = iv.first - cursor;
                if (gap >= sz && gap < best_gap) {
                    best_gap = gap;
                    best_offset = cursor;
                }
            }
            if (iv.second > cursor) cursor = iv.second;
        }

        size_t chosen = (best_offset != max_size_t()) ? best_offset : cursor;
        chosen = align_up(chosen);
        if (sz > max_buffer_bytes() || chosen > max_buffer_bytes() - sz) {
            err = "Re-planned aligned arena size overflow";
            return false;
        }
        size_t end_off = chosen + sz;
        g.tensors[idx].arena_offset = static_cast<int64_t>(chosen);
        placed.set_end(idx, d_i + 1);
        unique_offsets.insert(static_cast<int64_t>(chosen));
        if (end_off > peak_bytes) peak_bytes = end_off;
    }

    // Propagate canonical offsets to every tensor in each alias group
    for (size_t t = 0; t < nt; ++t) {
        const size_t r = uf_find(alias_parent, t);
        if (r != t) {
            g.tensors[t].arena_offset = (birth[r] == INF_OP) ? 0 : g.tensors[r].arena_offset;
        }
    }

    g.arena_bytes = align_up(peak_bytes);
    g.num_slots = static_cast<uint32_t>(unique_offsets.size());
    sess.arena_bytes = g.arena_bytes;
    return true;
}

} // namespace detail

template <typename SessionT>
KIRI_LOAD_ONLY
inline bool apply_runtime_fusion(SessionT& sess, Str& err) {
    const GraphIR& g = sess.graph;
    const size_t n_ops = sess.ops.size();
    const size_t n_tensors = g.tensors.size();
    FusionStats stats{};
    stats.ops_before = static_cast<uint32_t>(n_ops);

    if (n_ops == 0) {
        sess.fusion_stats = stats;
        return true;
    }

    // Build per-tensor producer/consumer counts on logical SSA indices.
    Vec<uint32_t> use_count(n_tensors, 0);
    Vec<uint32_t> write_count(n_tensors, 0);
    for (size_t i = 0; i < n_ops; ++i) {
        const CompiledOp& op = sess.ops[i];
        write_count[op.out_tensor_idx]++;
        for (int k = 0; k < op.num_inputs; ++k) {
            use_count[op.in_tensor_idx[k]]++;
        }
    }

    // ------------------------------------------------------------------
    // Pass B: Vertical SiLU(gate) * up -> FusedSwiglu
    // ------------------------------------------------------------------
    for (size_t i = 0; i < n_ops; ++i) {
        CompiledOp& silu_op = sess.ops[i];
        if (silu_op.kind != OpKind::Silu) continue;
        const size_t t_silu = silu_op.out_tensor_idx;
        if (use_count[t_silu] != 1 || detail::is_graph_output(g, t_silu)) continue;
        const size_t t_gate = silu_op.in_tensor_idx[0];
        if (sess.kv_by_tensor[t_silu] >= 0 || sess.kv_by_tensor[t_gate] >= 0) continue;

        size_t mul_idx = n_ops;
        bool gate_clobbered = false;
        for (size_t j = i + 1; j < n_ops; ++j) {
            const CompiledOp& cand = sess.ops[j];
            if (cand.kind == OpKind::Nop) continue;
            if (cand.kind == OpKind::Mul && cand.num_inputs == 2 &&
                (cand.in_tensor_idx[0] == t_silu || cand.in_tensor_idx[1] == t_silu)) {
                mul_idx = j;
                break;
            }
            if (detail::op_writes_tensor(cand, t_gate)) {
                gate_clobbered = true;
                break;
            }
        }
        if (mul_idx >= n_ops || gate_clobbered) continue;

        CompiledOp& mul_op = sess.ops[mul_idx];
        const size_t t_up = (mul_op.in_tensor_idx[0] == t_silu) ? mul_op.in_tensor_idx[1] : mul_op.in_tensor_idx[0];
        const TensorDesc& td_gate = g.tensors[t_gate];
        const TensorDesc& td_up = g.tensors[t_up];
        const TensorDesc& td_out = g.tensors[mul_op.out_tensor_idx];
        if (!is_float_dtype(td_gate.dtype) || td_gate.dtype != td_up.dtype || td_gate.dtype != td_out.dtype) continue;
        if (!detail::same_shape(td_gate, td_up) || !detail::same_shape(td_gate, td_out)) continue;

        mul_op.kind = OpKind::FusedSwiglu;
        mul_op.in_tensor_idx[0] = t_gate;
        mul_op.in_tensor_idx[1] = t_up;
        mul_op.in_dtypes[0] = td_gate.dtype;
        mul_op.in_dtypes[1] = td_up.dtype;
        mul_op.in_numels[0] = silu_op.in_numels[0];
        mul_op.in_numels[1] = silu_op.in_numels[0];
        mul_op.ndim = 0; // non-broadcast elementwise

        silu_op.kind = OpKind::Nop;
        if (use_count[t_silu] > 0) use_count[t_silu]--;
        if (write_count[t_silu] > 0) write_count[t_silu]--;
        stats.fused_swiglu++;
    }

    // The hot and cold maps partition the vocabulary. Both lookups can
    // scatter directly into the sum when neither partial result escapes.
    bool zipf_scatter = false;
    for (size_t i = 0; i + 2 < n_ops; ++i) {
        CompiledOp& a = sess.ops[i];
        if (!a.w_row_map) continue;
        CompiledOp& b = sess.ops[i + 1];
        CompiledOp& sum = sess.ops[i + 2];
        if (sum.kind != OpKind::Add || sum.num_inputs != 2 || sum.f0 != 1.f ||
            a.w_row_map != b.w_row_map || a.zipf_cold == b.zipf_cold ||
            a.in_tensor_idx[0] != b.in_tensor_idx[0] || a.K != b.K ||
            a.out_dtype != b.out_dtype || a.out_dtype != sum.out_dtype) continue;
        const size_t x = a.out_tensor_idx, y = b.out_tensor_idx, dst = sum.out_tensor_idx;
        if (!((sum.in_tensor_idx[0] == x && sum.in_tensor_idx[1] == y) ||
              (sum.in_tensor_idx[0] == y && sum.in_tensor_idx[1] == x))) continue;
        if (use_count[x] != 1 || use_count[y] != 1 || write_count[x] != 1 || write_count[y] != 1 ||
            write_count[dst] != 1 || sess.kv_by_tensor[x] >= 0 || sess.kv_by_tensor[y] >= 0 ||
            sess.kv_by_tensor[dst] >= 0 || detail::is_graph_output(g, x) || detail::is_graph_output(g, y) ||
            !detail::same_shape(g.tensors[x], g.tensors[y]) || !detail::same_shape(g.tensors[x], g.tensors[dst]))
            continue;
        a.out_tensor_idx = b.out_tensor_idx = dst;
        a.zipf_scatter = b.zipf_scatter = true;
        sum.kind = OpKind::Nop;
        write_count[dst] = 2;
        zipf_scatter = true;
        i += 2;
    }

    // ------------------------------------------------------------------
    // Pass C: Vertical Add(a, b) + RMSNorm -> FusedResidualRmsNorm
    // ------------------------------------------------------------------
    for (size_t i = 0; i + 1 < n_ops; ++i) {
        CompiledOp& add_op = sess.ops[i];
        if (add_op.kind != OpKind::Add || add_op.num_inputs != 2) continue;
        size_t j = i + 1;
        while (j < n_ops && sess.ops[j].kind == OpKind::Nop) ++j;
        if (j >= n_ops) continue;
        CompiledOp& rms_op = sess.ops[j];
        if (rms_op.kind != OpKind::RmsNorm) continue;
        const size_t t_sum = add_op.out_tensor_idx;
        if (rms_op.in_tensor_idx[0] != t_sum) continue;
        if (sess.kv_by_tensor[t_sum] >= 0 || sess.kv_by_tensor[rms_op.out_tensor_idx] >= 0) continue;

        const TensorDesc& td_a = g.tensors[add_op.in_tensor_idx[0]];
        const TensorDesc& td_b = g.tensors[add_op.in_tensor_idx[1]];
        const TensorDesc& td_s = g.tensors[t_sum];
        const TensorDesc& td_y = g.tensors[rms_op.out_tensor_idx];
        if (!is_float_dtype(td_a.dtype) || td_a.dtype != td_b.dtype ||
            td_a.dtype != td_s.dtype || td_a.dtype != td_y.dtype) continue;
        if (!detail::same_shape(td_a, td_b) || !detail::same_shape(td_a, td_s)) continue;

        add_op.kind = OpKind::FusedResidualRmsNorm;
        add_op.aux_out_tensor_idx = t_sum;
        add_op.out_tensor_idx = rms_op.out_tensor_idx;
        add_op.out_numel = rms_op.out_numel;
        add_op.out_dtype = rms_op.out_dtype;
        add_op.w0 = rms_op.w0;
        add_op.f0 = rms_op.f0;
        add_op.M = rms_op.M;
        add_op.K = rms_op.K;
        add_op.ndim = 0;

        rms_op.kind = OpKind::Nop;
        stats.fused_residual_rms++;
    }

    // ------------------------------------------------------------------
    // Pass D: Horizontal Linear Fusion (QKV / Gate+Up), including shared FWHT
    // ------------------------------------------------------------------
    if (sess.options.enable_repack != 0) {
        for (size_t i0 = 0; i0 < n_ops; ++i0) {
            CompiledOp& base = sess.ops[i0];
            if (!detail::horizontal_candidate(base)) continue;
            if (base.kind == OpKind::TrellisLinear && sess.active_backend == KIRI_BACKEND_METAL) continue;
            if (sess.kv_by_tensor[base.out_tensor_idx] >= 0 || write_count[base.out_tensor_idx] != 1) continue;

            const size_t x_tid = base.in_tensor_idx[0];
            size_t grp_idx[3] = {i0, 0, 0};
            int gcnt = 1;
            const size_t scan_end = (i0 + 65 < n_ops) ? (i0 + 65) : n_ops;

            for (size_t j = i0 + 1; j < scan_end && gcnt < 3; ++j) {
                const CompiledOp& cand = sess.ops[j];
                if (cand.kind == OpKind::Nop) continue;
                // Stop if an intervening op writes to shared input x
                if (detail::op_writes_tensor(cand, x_tid)) break;

                if (cand.kind == base.kind &&
                    detail::horizontal_candidate(cand) &&
                    cand.in_tensor_idx[0] == x_tid &&
                    cand.in_dtypes[0] == base.in_dtypes[0] &&
                    cand.out_dtype == base.out_dtype &&
                    cand.M == base.M &&
                    cand.K == base.K &&
                    cand.group_size == base.group_size &&
                    cand.flag0 == base.flag0 &&
                    detail::same_projection_layout(base, cand) &&
                    sess.kv_by_tensor[cand.out_tensor_idx] < 0 &&
                    write_count[cand.out_tensor_idx] == 1) {
                    // Verify hoisting cand from j to i0 preserves all dependencies on cand.out_tensor_idx
                    bool hoist_safe = true;
                    for (size_t m = i0 + 1; m < j; ++m) {
                        const CompiledOp& mid = sess.ops[m];
                        if (detail::op_reads_tensor(mid, cand.out_tensor_idx) ||
                            detail::op_writes_tensor(mid, cand.out_tensor_idx)) {
                            hoist_safe = false;
                            break;
                        }
                    }
                    if (hoist_safe) {
                        grp_idx[gcnt++] = j;
                    }
                }
            }

            if (gcnt < 2) continue;

            int64_t n_tot64 = 0;
            for (int k = 0; k < gcnt; ++k) n_tot64 += sess.ops[grp_idx[k]].N;
            if (n_tot64 <= 0 || int64_t(base.M) * n_tot64 > max_index) continue;
            const int n_tot = static_cast<int>(n_tot64);

            // Preserve the original slices. Materializing a second set of
            // weights here can exhaust the host (especially a WASM heap)
            // before the device backend even gets to plan its storage.
            base.horiz_count = gcnt;
            for (int k = 0; k < gcnt; ++k) {
                const CompiledOp& ok = sess.ops[grp_idx[k]];
                base.horiz_N[k] = ok.N;
                base.horiz_out_tidx[k] = ok.out_tensor_idx;
                base.horiz_out_ptrs[k] = nullptr; // populated after arena allocation
                base.horiz_ops[k] = grp_idx[k];
            }
            base.N = n_tot;
            base.out_numel = static_cast<size_t>(base.M) * static_cast<size_t>(n_tot);

            for (int k = 1; k < gcnt; ++k) {
                sess.ops[grp_idx[k]].kind = OpKind::Nop;
            }
            stats.fused_horiz_linears += static_cast<uint32_t>(gcnt - 1);
        }
    }

    // ------------------------------------------------------------------
    // Pass A: Zero-Copy Reshape Aliasing (Union-Find on logical tensors)
    // ------------------------------------------------------------------
    Vec<size_t> alias_parent(n_tensors);
    Vec<uint32_t> root_writes = write_count;
    for (size_t t = 0; t < n_tensors; ++t) alias_parent[t] = t;

    for (size_t i = 0; i < n_ops; ++i) {
        CompiledOp& op = sess.ops[i];
        if (op.kind != OpKind::Reshape) continue;
        const size_t in_tid = op.in_tensor_idx[0];
        const size_t out_tid = op.out_tensor_idx;
        const size_t r_in = detail::uf_find(alias_parent, in_tid);
        const size_t r_out = detail::uf_find(alias_parent, out_tid);
        if (r_in == r_out) {
            op.is_zero_copy_reshape = true;
            if (root_writes[r_out] > 0) root_writes[r_out]--;
            stats.zero_copy_reshapes++;
            continue;
        }
        if (g.tensors[in_tid].bytes != g.tensors[out_tid].bytes) continue;
        if (g.tensors[in_tid].dtype != g.tensors[out_tid].dtype) continue;
        if (sess.kv_by_tensor[in_tid] >= 0 || sess.kv_by_tensor[out_tid] >= 0) continue;
        if (write_count[out_tid] != 1 || root_writes[r_in] > 1) continue;
        if (detail::is_graph_input(g, in_tid) || detail::is_graph_input(g, out_tid)) continue;

        alias_parent[r_out] = r_in;
        // The reshape op itself becomes zero-copy and no longer writes; subtract its write.
        if (root_writes[r_out] > 0) root_writes[r_out]--;
        root_writes[r_in] += root_writes[r_out];
        op.is_zero_copy_reshape = true;
        stats.zero_copy_reshapes++;
    }

    // ------------------------------------------------------------------
    // Step E: Exact Static Arena Re-Planning for Fused Active Ops
    // ------------------------------------------------------------------
    const bool any_fusion = (zipf_scatter || stats.zero_copy_reshapes > 0 ||
                             stats.fused_swiglu > 0 ||
                             stats.fused_residual_rms > 0 ||
                             stats.fused_horiz_linears > 0);
    if (any_fusion) {
        if (!detail::replan_arena_for_compiled_ops(sess, alias_parent, err)) {
            return false;
        }
    }

    uint32_t active = 0;
    for (size_t i = 0; i < n_ops; ++i) {
        if (detail::op_is_active(sess.ops[i])) ++active;
    }
    stats.ops_after = active;
    sess.fusion_stats = stats;
    return true;
}
