// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXNN
import XCTest

/// Regression coverage for the M5-series NAX quantized kernel optimizations
/// (`qmm_t_nax_staged_ksplit_impl` in `quantized_nax.h` and double-buffered
/// NVFP4 `fp_qmm_t_nax` / MoE gather / peeled `fp_qmv_nax` in `fp_quantized_nax.h`).
///
/// Shapes are chosen to match `QuantizedMatmul::eval_gpu` routing on M5+ NAX
/// GPUs (`arch_gen >= 17`):
/// - Affine K-split split-K (`N=K=2048`, biases present, `M in {8, 12, 16}`)
///   and direct staged `qmm_nax` (`N=K=4160 = 65*64`, `M in {13, 16}`).
/// - Unbatched (`M=512, N=1024`) and batched (`B=2, M=64, N in {128, 96}`)
///   NVFP4 double-buffered `fp_qmm_t_nax`.
/// - Peeled `fp_qmv_nax` (`K=N=2048, M in {6, 7, 8}`) and unpeeled (`M=9`).
/// - NVFP4 MoE gather (`fp_gather_qmm_t_nax` and `fp_gather_qmm_rhs_nax`).
/// - Genuinely misaligned weight (4B offset) and scale (1B offset) views that
///   force `fast_nvfp4 == false` and must match the aligned fast path bitwise.
///
/// On non-NAX GPUs (M1-M4) these tests validate numerical and bitwise parity on
/// the fallback Metal paths.
class NAXQuantizedKernelTests: XCTestCase {

    private func makeUniform(shape: [Int], seed: UInt64, dtype: DType) -> MLXArray {
        MLXRandom.seed(seed)
        return MLXRandom.uniform(low: -0.5, high: 0.5, shape).asType(dtype)
    }

    private func sameBytes(_ a: MLXArray, _ b: MLXArray) -> Bool {
        let bitsType: DType = a.dtype == .float32 ? .uint32 : .uint16
        let aBits = Device.withDefaultDevice(.gpu) {
            contiguous(a).view(dtype: bitsType)
        }
        let bBits = Device.withDefaultDevice(.gpu) {
            contiguous(b).view(dtype: bitsType)
        }
        let eq = Device.withDefaultDevice(.cpu) {
            arrayEqual(aBits, bBits)
        }
        eval(eq)
        return eq.item(Bool.self)
    }

    /// Returns a row-contiguous view shifted by `elementOffset` elements in a
    /// freshly allocated 1D buffer (e.g. `elementOffset = 1` gives a 4-byte
    /// offset for `uint32` weights and a 1-byte offset for `uint8` scales,
    /// genuinely failing the 16B `wl` and 2B `scales` alignment guards).
    private func offsetView(_ src: MLXArray, elementOffset: Int) -> MLXArray {
        Device.withDefaultDevice(.cpu) {
            let flat = contiguous(src).reshaped([-1])
            let pad = MLXArray.zeros([elementOffset], dtype: src.dtype)
            let buf = concatenated([pad, flat], axis: 0)
            eval(buf)
            let shifted = buf[elementOffset ..< (elementOffset + src.size)]
            let out = shifted.reshaped(src.shape)
            eval(out)
            return out
        }
    }

    func testAffineKSplitSplitKAndDirectStagedRoutes() {
        let ksplitEnv = ProcessInfo.processInfo.environment["MLX_NAX_KSPLIT"]
        let invariantEnv = ProcessInfo.processInfo.environment["MLX_QMV_BATCH_INVARIANT"]
        let ksplitEnabled = ksplitEnv.flatMap(Int.init).map { $0 != 0 } ?? false
        let invariantEnabled = invariantEnv.flatMap(Int.init).map { $0 != 0 } ?? false
        let ksplitDisabled = !ksplitEnabled || invariantEnabled

        // Route 1: split-K NAX staged (M in 8..16, N=K=2048, biases present).
        // Route 2: direct qmm_nax staged (M in 13..16, N=K=4160 = 65*64 so
        // K % 64 == 0, K % 128 != 0, vector_limit = 13/12, split_k = 1).
        let shapes: [(nDim: Int, kDim: Int, rows: [Int])] = [
            (2048, 2048, [8, 12, 16, 17]),
            (4160, 4160, [13, 16, 17]),
        ]
        let dtypes: [DType] = [.bfloat16, .float16]

        for shape in shapes {
            for dtype in dtypes {
                let (wq, scales, biases, dqRef) = Device.withDefaultDevice(.cpu) {
                    let w = makeUniform(
                        shape: [shape.nDim, shape.kDim], seed: UInt64(100 + shape.nDim),
                        dtype: dtype)
                    let (wq, scales, biases) = MLX.quantized(
                        w, groupSize: 64, bits: 4, mode: .affine)
                    let dq = dequantized(
                        wq, scales: scales, biases: biases,
                        groupSize: 64, bits: 4, mode: .affine, dtype: .float32)
                    eval(wq, scales, dq)
                    if let biases { eval(biases) }
                    return (wq, scales, biases, dq)
                }

                let maxM = shape.rows.last!
                let xAll = Device.withDefaultDevice(.cpu) {
                    let arr = makeUniform(
                        shape: [maxM, shape.kDim], seed: UInt64(200 + shape.nDim), dtype: dtype)
                    eval(arr)
                    return arr
                }
                let outMax = Device.withDefaultDevice(.gpu) {
                    let out = quantizedMM(
                        xAll, wq, scales: scales, biases: biases,
                        transpose: true, groupSize: 64, bits: 4, mode: .affine)
                    eval(out)
                    return out
                }

                let tol: Double = dtype == .bfloat16 ? 8e-2 : 2e-2
                for m in shape.rows {
                    let x = Device.withDefaultDevice(.cpu) {
                        let sliceX = xAll[0 ..< m]
                        eval(sliceX)
                        return sliceX
                    }
                    let expected = Device.withDefaultDevice(.cpu) {
                        let ref = matmul(x.asType(.float32), dqRef.T)
                        eval(ref)
                        return ref
                    }
                    let actual = Device.withDefaultDevice(.gpu) {
                        let out = quantizedMM(
                            x, wq, scales: scales, biases: biases,
                            transpose: true, groupSize: 64, bits: 4, mode: .affine)
                        eval(out)
                        return out
                    }
                    assertEqual(actual.asType(.float32), expected, rtol: tol, atol: tol)

                    // When K-split is disabled (default MLX_NAX_KSPLIT=0, or
                    // MLX_QMV_BATCH_INVARIANT=1), the direct staged route
                    // (N=K=4160, M >= 13) uses the identical unsplit staged
                    // kernel for M <= 16 and M = 17, so prefix rows match
                    // bitwise.
                    if ksplitDisabled && shape.nDim == 4160 && m < maxM {
                        XCTAssertTrue(
                            sameBytes(actual, outMax[0 ..< m]),
                            "Expected bitwise parity for M=\(m) vs M=\(maxM) when K-split is disabled (\(dtype))"
                        )
                    }
                }
            }
        }
    }

    func testNVFP4DoubleBufferedGEMMAndMisalignedFallbackBitwiseParity() {
        let dtypes: [DType] = [.bfloat16, .float16]

        for dtype in dtypes {
            let tol: Double = dtype == .bfloat16 ? 1e-1 : 3e-2

            // 1. Unbatched double-buffered fp_qmm_t_nax (M=512, N=1024 -> 512
            // tiles -> split_k <= 1 -> routes directly to qmm_nax on M5).
            do {
                let mDim = 512
                let nDim = 1024
                let kDim = 256
                let (x, wq, scales, expected) = Device.withDefaultDevice(.cpu) {
                    let w = makeUniform(shape: [nDim, kDim], seed: 301, dtype: dtype)
                    let x = makeUniform(shape: [mDim, kDim], seed: 302, dtype: dtype)
                    let (wq, scales, _) = MLX.quantized(w, groupSize: 16, bits: 4, mode: .nvfp4)
                    let dq = dequantized(
                        wq, scales: scales, biases: nil,
                        groupSize: 16, bits: 4, mode: .nvfp4, dtype: .float32)
                    let ref = matmul(x.asType(.float32), dq.T)
                    eval(x, wq, scales, ref)
                    return (x, wq, scales, ref)
                }
                let actual = Device.withDefaultDevice(.gpu) {
                    let out = quantizedMM(
                        x, wq, scales: scales, biases: nil,
                        transpose: true, groupSize: 16, bits: 4, mode: .nvfp4)
                    eval(out)
                    return out.asType(.float32)
                }
                assertEqual(actual, expected, rtol: tol, atol: tol)
            }

            // 2. Batched double-buffered fp_qmm_t_nax (B=2, M=64, aligned
            // N=128 and unaligned N=96) plus genuinely misaligned 4B weight /
            // 1B scale offset fallback, which must match bitwise (0 ULP).
            for nDim in [128, 96] {
                let bDim = 2
                let mDim = 64
                let kDim = 128
                let (x, wq, scales, wqMis, scMis, expected) = Device.withDefaultDevice(.cpu) {
                    let w = makeUniform(
                        shape: [bDim, nDim, kDim], seed: UInt64(401 + nDim), dtype: dtype)
                    let x = makeUniform(
                        shape: [bDim, mDim, kDim], seed: UInt64(402 + nDim), dtype: dtype)
                    let (wq, scales, _) = MLX.quantized(w, groupSize: 16, bits: 4, mode: .nvfp4)
                    let dq = dequantized(
                        wq, scales: scales, biases: nil,
                        groupSize: 16, bits: 4, mode: .nvfp4, dtype: .float32)
                    let ref = matmul(x.asType(.float32), dq.swappedAxes(-1, -2))
                    eval(x, wq, scales, ref)
                    let wqMis = offsetView(wq, elementOffset: 1)
                    let scMis = offsetView(scales, elementOffset: 1)
                    return (x, wq, scales, wqMis, scMis, ref)
                }

                let (alignedOut, fallbackOut) = Device.withDefaultDevice(.gpu) {
                    let aligned = quantizedMM(
                        x, wq, scales: scales, biases: nil,
                        transpose: true, groupSize: 16, bits: 4, mode: .nvfp4)
                    let fallback = quantizedMM(
                        x, wqMis, scales: scMis, biases: nil,
                        transpose: true, groupSize: 16, bits: 4, mode: .nvfp4)
                    eval(aligned, fallback)
                    return (aligned, fallback)
                }

                assertEqual(alignedOut.asType(.float32), expected, rtol: tol, atol: tol)
                XCTAssertTrue(
                    sameBytes(alignedOut, fallbackOut),
                    "NVFP4 fast path must be bitwise identical to misaligned fallback (N=\(nDim), \(dtype))"
                )
            }
        }
    }

    func testNVFP4PeeledQMVAndGatherMoEBitwiseParity() {
        let dtypes: [DType] = [.bfloat16, .float16]

        for dtype in dtypes {
            let tol: Double = dtype == .bfloat16 ? 1e-1 : 3e-2

            // 1. Peeled fp_qmv_nax (6 <= M <= 8) and unpeeled fp_qmv_nax (M=9).
            do {
                let kDim = 2048
                let nDim = 2048
                let (wq, scales, dqRef) = Device.withDefaultDevice(.cpu) {
                    let w = makeUniform(shape: [nDim, kDim], seed: 501, dtype: dtype)
                    let (wq, scales, _) = MLX.quantized(w, groupSize: 16, bits: 4, mode: .nvfp4)
                    let dq = dequantized(
                        wq, scales: scales, biases: nil,
                        groupSize: 16, bits: 4, mode: .nvfp4, dtype: .float32)
                    eval(wq, scales, dq)
                    return (wq, scales, dq)
                }
                for m in [6, 7, 8, 9] {
                    let x = Device.withDefaultDevice(.cpu) {
                        let arr = makeUniform(
                            shape: [m, kDim], seed: UInt64(510 + m), dtype: dtype)
                        eval(arr)
                        return arr
                    }
                    let expected = Device.withDefaultDevice(.cpu) {
                        let ref = matmul(x.asType(.float32), dqRef.T)
                        eval(ref)
                        return ref
                    }
                    let actual = Device.withDefaultDevice(.gpu) {
                        let out = quantizedMM(
                            x, wq, scales: scales, biases: nil,
                            transpose: true, groupSize: 16, bits: 4, mode: .nvfp4)
                        eval(out)
                        return out.asType(.float32)
                    }
                    assertEqual(actual, expected, rtol: tol, atol: tol)
                }
            }

            // 2. NVFP4 MoE gather paths (fp_gather_qmm_t_nax for sorted=false,
            // fp_gather_qmm_rhs_nax for sorted=true) + misaligned bitwise parity.
            do {
                let experts = 4
                let mDim = 64
                let nDim = 128
                let kDim = 128
                let (x, wq, scales, wqMis, scMis, dqRef, rhsSorted, rhsUnsorted) =
                    Device.withDefaultDevice(.cpu) {
                        let w = makeUniform(
                            shape: [experts, nDim, kDim], seed: 601, dtype: dtype)
                        let x = makeUniform(
                            shape: [mDim, 1, 1, kDim], seed: 602, dtype: dtype)
                        let (wq, scales, _) = MLX.quantized(
                            w, groupSize: 16, bits: 4, mode: .nvfp4)
                        let dq = dequantized(
                            wq, scales: scales, biases: nil,
                            groupSize: 16, bits: 4, mode: .nvfp4, dtype: .float32)
                        let wqMis = offsetView(wq, elementOffset: 1)
                        let scMis = offsetView(scales, elementOffset: 1)
                        let sortedVals = (0 ..< mDim).map { UInt32($0 / (mDim / experts)) }
                        let rhsSorted = MLXArray(sortedVals, [mDim, 1])
                        MLXRandom.seed(603)
                        let rhsUnsorted = MLXRandom.randInt(
                            low: 0, high: experts, [mDim, 1]
                        ).asType(.uint32)
                        eval(x, wq, scales, dq, wqMis, scMis, rhsSorted, rhsUnsorted)
                        return (x, wq, scales, wqMis, scMis, dq, rhsSorted, rhsUnsorted)
                    }

                for sorted in [false, true] {
                    let rhs = sorted ? rhsSorted : rhsUnsorted
                    let expected = Device.withDefaultDevice(.cpu) {
                        let wGathered = take(dqRef, rhs.squeezed(axis: 1), axis: 0)
                        let ref = matmul(
                            x.asType(.float32).reshaped([mDim, 1, kDim]),
                            wGathered.swappedAxes(-1, -2)
                        ).reshaped([mDim, 1, 1, nDim])
                        eval(ref)
                        return ref
                    }
                    let (alignedOut, fallbackOut) = Device.withDefaultDevice(.gpu) {
                        let aligned = gatherQuantizedMM(
                            x, wq, scales: scales, biases: nil,
                            rhsIndices: rhs, transpose: true, groupSize: 16, bits: 4,
                            mode: .nvfp4, sortedIndices: sorted)
                        let fallback = gatherQuantizedMM(
                            x, wqMis, scales: scMis, biases: nil,
                            rhsIndices: rhs, transpose: true, groupSize: 16, bits: 4,
                            mode: .nvfp4, sortedIndices: sorted)
                        eval(aligned, fallback)
                        return (aligned, fallback)
                    }
                    assertEqual(alignedOut.asType(.float32), expected, rtol: tol, atol: tol)
                    XCTAssertTrue(
                        sameBytes(alignedOut, fallbackOut),
                        "NVFP4 gather fast path must match misaligned fallback bitwise (sorted=\(sorted), \(dtype))"
                    )
                }
            }
        }
    }

    func testNVFP4GlobalScaleGEMMRouteUnchanged() {
        // M=512, N=1024, K=128 routes to fp_qmm_t_nax_..._hgs (kDoubleBuf=false)
        // on M5 rather than qmv.
        let mDim = 512
        let nDim = 1024
        let kDim = 128
        let (x, wq, scales, globalScale, expected) = Device.withDefaultDevice(.cpu) {
            let w = makeUniform(shape: [nDim, kDim], seed: 701, dtype: .bfloat16)
            let x = makeUniform(shape: [mDim, kDim], seed: 702, dtype: .bfloat16)
            let gs = MLX.max(abs(w)).asType(.float32)
            let (wq, scales, _) = MLX.quantized(
                w, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: gs)
            let dq = dequantized(
                wq, scales: scales, biases: nil, groupSize: 16, bits: 4,
                mode: .nvfp4, globalScale: gs, dtype: .float32)
            let exp = matmul(x.asType(.float32), dq.T)
            eval(x, wq, scales, gs, exp)
            return (x, wq, scales, gs, exp)
        }

        let actual = Device.withDefaultDevice(.gpu) {
            let linear = QuantizedLinear(
                weight: wq, bias: nil, scales: scales, biases: nil,
                groupSize: 16, bits: 4, mode: .nvfp4, globalScale: globalScale)
            let out = linear(x)
            eval(out)
            return out.asType(.float32)
        }

        assertEqual(actual, expected, rtol: 8e-2, atol: 8e-2)
    }
}
