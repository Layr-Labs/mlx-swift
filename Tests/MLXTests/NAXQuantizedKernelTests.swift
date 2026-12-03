// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXNN
import XCTest

/// Regression coverage for the M5-series NAX quantized kernel optimizations
/// (`qmm_t_nax_staged_ksplit_impl` in `quantized_nax.h` and double-buffered
/// NVFP4 `fp_qmm_t_nax` / peeled-prefetch `fp_qmv_nax` in `fp_quantized_nax.h`).
///
/// On M5+ NAX GPUs these tests directly execute both new NAX kernel paths; on
/// non-NAX GPUs they verify numerical parity on the fallback paths.
class NAXQuantizedKernelTests: XCTestCase {

    private func makeWeights(rows: Int, cols: Int, seed: UInt64, dtype: DType) -> MLXArray {
        MLXRandom.seed(seed)
        return MLXRandom.uniform(low: -0.5, high: 0.5, [rows, cols]).asType(dtype)
    }

    private func makeInputs(rows: Int, cols: Int, seed: UInt64, dtype: DType) -> MLXArray {
        MLXRandom.seed(seed)
        return MLXRandom.uniform(low: -0.5, high: 0.5, [rows, cols]).asType(dtype)
    }

    func testSmallMAffineQuantizedMMMatchesDequantizedReference() {
        let configs: [(bits: Int, groupSize: Int, kDim: Int, nDim: Int)] = [
            (4, 32, 256, 128),
            (5, 64, 512, 128),
            (8, 64, 512, 128),
        ]
        let rowCounts = [1, 2, 7, 8, 16, 17, 32]
        let dtypes: [DType] = [.bfloat16, .float16]

        for (idx, cfg) in configs.enumerated() {
            for dtype in dtypes {
                let (wq, scales, biases, dqRef) = Device.withDefaultDevice(.cpu) {
                    let w = makeWeights(
                        rows: cfg.nDim, cols: cfg.kDim, seed: UInt64(100 + idx), dtype: dtype)
                    let (wq, scales, biases) = MLX.quantized(
                        w, groupSize: cfg.groupSize, bits: cfg.bits, mode: .affine)
                    let dq = dequantized(
                        wq, scales: scales, biases: biases,
                        groupSize: cfg.groupSize, bits: cfg.bits, mode: .affine, dtype: .float32)
                    eval(wq, scales, dq)
                    if let biases { eval(biases) }
                    return (wq, scales, biases, dq)
                }

                let tol: Double = dtype == .bfloat16 ? 5e-2 : 1e-2
                for m in rowCounts {
                    let x = Device.withDefaultDevice(.cpu) {
                        let arr = makeInputs(
                            rows: m, cols: cfg.kDim, seed: UInt64(200 + m), dtype: dtype)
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
                            x, wq, scales: scales, biases: biases,
                            transpose: true, groupSize: cfg.groupSize, bits: cfg.bits, mode: .affine
                        )
                        eval(out)
                        return out.asType(.float32)
                    }
                    assertEqual(actual, expected, rtol: tol, atol: tol)
                }
            }
        }
    }

    func testNVFP4QuantizedMMMatchesDequantizedReferenceAcrossRows() {
        // Small/medium shape hits fp_qmm_t_nax (double-buffered Ws);
        // large K=2048, N=2048 hits fp_qmv_nax (M <= 8 peeled prefetch and M > 8).
        let shapes: [(kDim: Int, nDim: Int, rows: [Int])] = [
            (128, 128, [1, 4, 7, 8, 9, 16, 32, 64]),
            (2048, 2048, [1, 7, 8, 9]),
        ]
        let dtypes: [DType] = [.bfloat16, .float16]

        for (sIdx, shape) in shapes.enumerated() {
            for dtype in dtypes {
                let (wq, scales, dqRef) = Device.withDefaultDevice(.cpu) {
                    let w = makeWeights(
                        rows: shape.nDim, cols: shape.kDim, seed: UInt64(300 + sIdx), dtype: dtype)
                    let (wq, scales, _) = MLX.quantized(
                        w, groupSize: 16, bits: 4, mode: .nvfp4)
                    let dq = dequantized(
                        wq, scales: scales, biases: nil,
                        groupSize: 16, bits: 4, mode: .nvfp4, dtype: .float32)
                    eval(wq, scales, dq)
                    return (wq, scales, dq)
                }

                let tol: Double = dtype == .bfloat16 ? 8e-2 : 2e-2
                for m in shape.rows {
                    let x = Device.withDefaultDevice(.cpu) {
                        let arr = makeInputs(
                            rows: m, cols: shape.kDim, seed: UInt64(400 + m), dtype: dtype)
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
        }
    }

    func testNVFP4UnalignedNAndSlicedOffsetFallbackMatchesReference() {
        // Exercises alN_false (N = 96) and sliced weight/scale views with
        // non-zero offsets that must respect alignment guards in fp_quantized_nax.h.
        let kDim = 128
        let fullN = 160
        let (x, wqUnaligned, scUnaligned, expectedUnaligned, wqSliced, scSliced, expectedSliced) =
            Device.withDefaultDevice(.cpu) {
                let w = makeWeights(rows: fullN, cols: kDim, seed: 501, dtype: .bfloat16)
                let x = makeInputs(rows: 8, cols: kDim, seed: 502, dtype: .bfloat16)
                let (wq, sc, _) = MLX.quantized(w, groupSize: 16, bits: 4, mode: .nvfp4)
                let dq = dequantized(
                    wq, scales: sc, biases: nil, groupSize: 16, bits: 4, mode: .nvfp4,
                    dtype: .float32)

                let wqU = wq[0 ..< 96]
                let scU = sc[0 ..< 96]
                let expU = matmul(x.asType(.float32), dq[0 ..< 96].T)

                let wqS = wq[1 ..< 65]
                let scS = sc[1 ..< 65]
                let expS = matmul(x.asType(.float32), dq[1 ..< 65].T)

                eval(x, wqU, scU, expU, wqS, scS, expS)
                return (x, wqU, scU, expU, wqS, scS, expS)
            }

        let (actualU, actualS) = Device.withDefaultDevice(.gpu) {
            let outU = quantizedMM(
                x, wqUnaligned, scales: scUnaligned, biases: nil,
                transpose: true, groupSize: 16, bits: 4, mode: .nvfp4)
            let outS = quantizedMM(
                x, wqSliced, scales: scSliced, biases: nil,
                transpose: true, groupSize: 16, bits: 4, mode: .nvfp4)
            eval(outU, outS)
            return (outU.asType(.float32), outS.asType(.float32))
        }

        assertEqual(actualU, expectedUnaligned, rtol: 5e-2, atol: 5e-2)
        assertEqual(actualS, expectedSliced, rtol: 5e-2, atol: 5e-2)
    }

    func testNVFP4WithGlobalScaleUnchanged() {
        let kDim = 128
        let nDim = 128
        let (x, wq, scales, globalScale, expected) = Device.withDefaultDevice(.cpu) {
            let w = makeWeights(rows: nDim, cols: kDim, seed: 601, dtype: .bfloat16)
            let x = makeInputs(rows: 16, cols: kDim, seed: 602, dtype: .bfloat16)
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

        assertEqual(actual, expected, rtol: 5e-2, atol: 5e-2)
    }
}
