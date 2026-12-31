/*
 * kiri_runtime_fusion.hpp — Load-Time Graph Fusion & Zero-Copy Aliasing (kiri-runtime v2).
 *
 * Runs once inside `compile_session()` on every backend (CPU / Metal / CUDA / WASM)
 * on logical SSA tensor indices *before* `sess.arena` allocation, followed by an exact
 * union-find-aware static arena re-plan (`replan_arena_for_compiled_ops`).
 * Zero runtime overhead and zero heap allocations during `kiri_session_run()`:
 *   - Pass B: Vertical `SiLU(gate) * up` -> `FusedSwiglu`
 *   - Pass C: Vertical `Add(a, b) + RMSNorm` -> `FusedResidualRmsNorm`
 *   - Pass D: Horizontal `QKV` / `Gate+Up` fusion for `W4Linear` / `W8Linear`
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

template <typename SessionT>
inline bool replan_arena_for_compiled_ops(
    SessionT& sess,
    Vec<size_t>& alias_parent,
    Str& err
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
        if (align_up(g.tensors[r].bytes) == 0) {
            g.tensors[r].arena_offset = 0;
            continue;
        }
        order.push_back(r);
    }

    sort_range(order.begin(), order.end(), [&](size_t a, size_t b) {
        size_t sa = align_up(g.tensors[a].bytes);
        size_t sb = align_up(g.tensors[b].bytes);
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
        const size_t sz = align_up(g.tensors[idx].bytes);
        const int64_t b_i = birth[idx];
        const int64_t d_i = death[idx];

        conflicts.clear();
        placed.overlaps(b_i, d_i + 1, [&](size_t i) {
            const auto& t = g.tensors[i];
            const size_t start = static_cast<size_t>(t.arena_offset);
            conflicts.emplace_back(start, start + align_up(t.bytes));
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
inline bool apply_runtime_fusion(SessionT& sess, size_t& max_scratch_bytes, Str& err) {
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
    // Pass D: Horizontal Linear Fusion (QKV / Gate+Up) for W4Linear / W8Linear
    // ------------------------------------------------------------------
    if (sess.options.enable_repack != 0) {
        size_t max_groups = n_ops / 2 + 1;
        sess.owned_tensor_views.reserve(max_groups * 2);

        for (size_t i0 = 0; i0 < n_ops; ++i0) {
            CompiledOp& base = sess.ops[i0];
            if (base.kind != OpKind::W4Linear && base.kind != OpKind::W8Linear) continue;
            if (base.horiz_count != 0) continue;
            if (base.w2 != nullptr || base.w3 != nullptr) continue;
            if (base.fused_act != ActKind::None || base.fused_residual) continue;
            if (!base.w0 || !base.w1 || base.w0->shape.size() != 2 || base.w1->shape.size() != 2) continue;
            if (base.w0->dtype != KIRI_DTYPE_U8 && base.w0->dtype != KIRI_DTYPE_I8) continue;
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
                    cand.horiz_count == 0 &&
                    cand.in_tensor_idx[0] == x_tid &&
                    cand.in_dtypes[0] == base.in_dtypes[0] &&
                    cand.out_dtype == base.out_dtype &&
                    cand.M == base.M &&
                    cand.K == base.K &&
                    cand.group_size == base.group_size &&
                    cand.flag0 == base.flag0 &&
                    cand.w2 == nullptr && cand.w3 == nullptr &&
                    cand.fused_act == ActKind::None && !cand.fused_residual &&
                    cand.w0 && cand.w1 &&
                    cand.w0->dtype == base.w0->dtype &&
                    cand.w1->dtype == base.w1->dtype &&
                    cand.w0->shape.size() == 2 && cand.w1->shape.size() == 2 &&
                    cand.w0->shape[1] == base.w0->shape[1] &&
                    cand.w1->shape[1] == base.w1->shape[1] &&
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

            const size_t w0_row_bytes = static_cast<size_t>(base.w0->shape[1]) * dtype_nbytes(base.w0->dtype);
            const size_t w1_row_bytes = static_cast<size_t>(base.w1->shape[1]) * dtype_nbytes(base.w1->dtype);
            const size_t total_w0_bytes = static_cast<size_t>(n_tot) * w0_row_bytes;
            const size_t total_w1_bytes = static_cast<size_t>(n_tot) * w1_row_bytes;
            uint8_t* w0_buf = static_cast<uint8_t*>(alloc_aligned64(total_w0_bytes));
            uint8_t* w1_buf = static_cast<uint8_t*>(alloc_aligned64(total_w1_bytes));
            if (!w0_buf || !w1_buf) {
                free_aligned64(w0_buf);
                free_aligned64(w1_buf);
                continue;
            }
            size_t off0 = 0, off1 = 0;
            for (int k = 0; k < gcnt; ++k) {
                const CompiledOp& ok = sess.ops[grp_idx[k]];
                const size_t b0 = static_cast<size_t>(ok.N) * w0_row_bytes;
                const size_t b1 = static_cast<size_t>(ok.N) * w1_row_bytes;
                mem_copy(w0_buf + off0, ok.w0->ptr, b0);
                mem_copy(w1_buf + off1, ok.w1->ptr, b1);
                off0 += b0;
                off1 += b1;
            }
            sess.owned_aligned_bufs.push_back(w0_buf);
            sess.owned_aligned_bufs.push_back(w1_buf);

            TensorView tv0;
            tv0.dtype = base.w0->dtype;
            tv0.shape.clear();
            tv0.shape.push_back(n_tot64);
            tv0.shape.push_back(base.w0->shape[1]);
            tv0.ptr = w0_buf;
            tv0.nbytes = total_w0_bytes;
            TensorView tv1;
            tv1.dtype = base.w1->dtype;
            tv1.shape.clear();
            tv1.shape.push_back(n_tot64);
            tv1.shape.push_back(base.w1->shape[1]);
            tv1.ptr = w1_buf;
            tv1.nbytes = total_w1_bytes;

            sess.owned_tensor_views.push_back(kiri::move_val(tv0));
            const TensorView* p_tv0 = &sess.owned_tensor_views.back();
            sess.owned_tensor_views.push_back(kiri::move_val(tv1));
            const TensorView* p_tv1 = &sess.owned_tensor_views.back();

            base.horiz_count = gcnt;
            for (int k = 0; k < gcnt; ++k) {
                const CompiledOp& ok = sess.ops[grp_idx[k]];
                base.horiz_N[k] = ok.N;
                base.horiz_out_tidx[k] = ok.out_tensor_idx;
                base.horiz_out_ptrs[k] = nullptr; // populated after arena allocation
            }
            base.N = n_tot;
            base.out_numel = static_cast<size_t>(base.M) * static_cast<size_t>(n_tot);
            base.w0 = p_tv0;
            base.w1 = p_tv1;

            const size_t need_scratch = static_cast<size_t>(base.M) * static_cast<size_t>(n_tot) * dtype_nbytes(base.out_dtype);
            if (need_scratch > max_scratch_bytes) max_scratch_bytes = need_scratch;

            for (int k = 1; k < gcnt; ++k) {
                sess.ops[grp_idx[k]].kind = OpKind::Nop;
            }
            stats.fused_horiz_linears += static_cast<uint32_t>(gcnt - 1);
            stats.repacked_bytes += total_w0_bytes + total_w1_bytes;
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
    const bool any_fusion = (stats.zero_copy_reshapes > 0 ||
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
