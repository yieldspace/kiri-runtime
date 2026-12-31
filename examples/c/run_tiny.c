/*
 * Standalone C11 example loading and executing `examples/tiny_model` via `kiri_runtime.h`.
 *
 * Build (after CMake build in ./build):
 *   cc -std=c11 -O2 -Iinclude examples/c/run_tiny.c -Lbuild -lkiri_runtime \
 *      -Wl,-rpath,$(pwd)/build -o /tmp/run_tiny_c
 *   /tmp/run_tiny_c examples/tiny_model
 */

#include "kiri_runtime.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char** argv) {
    const char* model_dir = (argc > 1 && argv[1][0] != '\0') ? argv[1] : "examples/tiny_model";

    char graph_path[1024];
    char weights_path[1024];
    int n1 = snprintf(graph_path, sizeof(graph_path), "%s/kiri_graph.json", model_dir);
    int n2 = snprintf(weights_path, sizeof(weights_path), "%s/model.safetensors", model_dir);
    if (n1 < 0 || (size_t)n1 >= sizeof(graph_path) || n2 < 0 || (size_t)n2 >= sizeof(weights_path)) {
        fprintf(stderr, "error: model directory path too long\n");
        return 1;
    }

    KiriSession* sess = kiri_session_load(graph_path, weights_path);
    if (!sess) {
        fprintf(stderr, "error: failed to load model from '%s'\n", model_dir);
        return 1;
    }

    const float input_data[4] = {0.5f, -0.25f, 1.0f, -0.75f};
    const int64_t input_shape[2] = {1, 4};

    int rc = kiri_session_set_input_f32(sess, "x", input_data, input_shape, 2);
    if (rc != KIRI_OK) {
        fprintf(stderr, "error: kiri_session_set_input_f32 failed (%d): %s\n",
                rc, kiri_session_last_error(sess));
        kiri_session_free(sess);
        return 1;
    }

    rc = kiri_session_run(sess);
    if (rc != KIRI_OK) {
        fprintf(stderr, "error: kiri_session_run failed (%d): %s\n",
                rc, kiri_session_last_error(sess));
        kiri_session_free(sess);
        return 1;
    }

    const float* out_ptr = NULL;
    int64_t out_shape[KIRI_MAX_RANK] = {0};
    int out_ndim = 0;
    rc = kiri_session_get_output_f32(sess, "y", &out_ptr, out_shape, &out_ndim);
    if (rc != KIRI_OK || !out_ptr) {
        fprintf(stderr, "error: kiri_session_get_output_f32 failed (%d): %s\n",
                rc, kiri_session_last_error(sess));
        kiri_session_free(sess);
        return 1;
    }

    size_t numel = 1;
    for (int i = 0; i < out_ndim; ++i) {
        numel *= (size_t)out_shape[i];
    }

    printf("y = [");
    for (size_t i = 0; i < numel; ++i) {
        printf("%s%.6f", (i > 0 ? ", " : ""), out_ptr[i]);
    }
    printf("]\n");

    KiriArenaStats stats;
    memset(&stats, 0, sizeof(stats));
    if (kiri_session_arena_stats(sess, &stats) == KIRI_OK) {
        printf("arena_bytes=%zu run_alloc_count=%llu\n",
               stats.arena_bytes, (unsigned long long)stats.run_alloc_count);
    }

    kiri_session_free(sess);
    return 0;
}
