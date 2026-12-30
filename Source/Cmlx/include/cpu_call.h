#ifndef MLX_SWIFT_CPU_CALL_H
#define MLX_SWIFT_CPU_CALL_H

#include "mlx/c/array.h"
#include "mlx/c/stream.h"

#ifdef __cplusplus
extern "C" {
#endif

/// An array of the shape and type of `input`, written by `fun` on the thread of the CPU stream `s` once `input` is computed.
/// `fun` also runs when an earlier step failed. It must not call MLX, which may hold its lock while it waits for `fun`.
int mlx_cpu_call(
    mlx_array* res,
    const mlx_array input,
    void (*fun)(const void* input, void* output, size_t bytes, void* payload),
    void* payload,
    void (*dtor)(void*),
    const mlx_stream s);

#ifdef __cplusplus
}
#endif

#endif
