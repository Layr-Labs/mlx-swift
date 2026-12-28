// Copyright © 2026 Eigen Labs.
import Foundation
import MLX
import XCTest

final class KernelWarmupTests: XCTestCase {
    override func tearDown() {
        GPU.finishKernelWarmup()
        try? GPU.recordKernels(to: nil)
    }

    /// `factor` is part of the source, so each new value is a new compile.
    private func scaleOnGPU(_ factor: Int) -> [Float] {
        let kernel = MLXFast.metalKernel(
            name: "kernel_warmup_test_\(factor)", inputNames: ["x"], outputNames: ["y"],
            source: "uint i = thread_position_in_grid.x; y[i] = x[i] * \(factor).0f;")
        let y = kernel(
            [MLXArray([1, 2, 3] as [Float])], grid: (3, 1, 1), threadGroup: (3, 1, 1),
            outputShapes: [[3]], outputDTypes: [.float32], stream: .gpu)[0]
        eval(y)
        return y.asArray(Float.self)
    }

    /// The replay in a second process is the MLX core test `kernel_warmup_metal`.
    func testRecordingIsAListAndNewKernelsAreMissed() throws {
        let file = FileManager.default.temporaryDirectory
            .appendingPathComponent("kernels-\(UUID().uuidString).jsonl")
        defer { try? FileManager.default.removeItem(at: file) }
        try GPU.recordKernels(to: file)
        XCTAssertEqual(scaleOnGPU(7), [7, 14, 21])
        try GPU.recordKernels(to: nil)
        XCTAssertEqual(scaleOnGPU(8), [8, 16, 24])
        let list = try Data(contentsOf: file)
        XCTAssertTrue(String(decoding: list, as: UTF8.self).contains("kernel_warmup_test_7"))
        XCTAssertFalse(String(decoding: list, as: UTF8.self).contains("kernel_warmup_test_8"))

        try GPU.warmKernels(list)
        GPU.waitForKernelWarmup()
        XCTAssertThrowsError(try GPU.warmKernels(list)) { error in
            XCTAssertTrue("\(error)".contains("already active"), "\(error)")
        }
        // This process has kernel 7, so only kernel 9 asks the warm-up.
        XCTAssertEqual(scaleOnGPU(7), [7, 14, 21])
        XCTAssertEqual(scaleOnGPU(9), [9, 18, 27])
        let statistics = try XCTUnwrap(GPU.finishKernelWarmup())
        XCTAssertGreaterThanOrEqual(statistics.libraries, 1)
        XCTAssertGreaterThanOrEqual(statistics.pipelines, 1)
        XCTAssertEqual(statistics.librariesUsed, 0)
        XCTAssertGreaterThanOrEqual(statistics.librariesMissed, 1)
        XCTAssertNil(GPU.finishKernelWarmup())
        GPU.waitForKernelWarmup()
    }

    func testABadListThrowsAndStartsNothing() throws {
        XCTAssertThrowsError(try GPU.warmKernels(Data("not a recording\n".utf8))) { error in
            XCTAssertTrue("\(error)".contains("Line 1 "), "\(error)")
        }
        XCTAssertNil(GPU.finishKernelWarmup())
        XCTAssertThrowsError(
            try GPU.recordKernels(to: URL(fileURLWithPath: "/nonexistent/kernels.jsonl")))
    }
}
