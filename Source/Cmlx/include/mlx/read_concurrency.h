// Copyright © 2026 Apple Inc.

#ifndef MLX_READ_CONCURRENCY_H
#define MLX_READ_CONCURRENCY_H

#ifdef __cplusplus
extern "C" {
#endif

/// Reads the arrays of files evaluated from now on 16 at a time (`many` != 0)
/// or 4 at a time (0, the default). More helps a reader that spends its time
/// on the bytes, such as one that checks them; it also takes more cores from
/// everything else that runs. Reads that already wait keep their number. Can
/// be called from any thread at any time.
void mlx_io_set_many_readers(int many);

#ifdef __cplusplus
}
#endif

#endif
