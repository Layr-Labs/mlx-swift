// Copyright © 2026 Eigen Labs.

import Foundation
import XCTest

@testable import MLX

/// Tests for the sealed pipeline switch that can run in a shared test process. The mode is
/// process-wide and must be set before the first GPU kernel, so these tests only check that the
/// default is off, that a late call fails and changes nothing, and that recording works. The
/// core's `tests/standalone/sealed_pipelines_metal.cpp` (Layr-Labs/mlx) runs the sealed modes,
/// one process for each case.
class SealedPipelinesTests: XCTestCase {

    private func runGPUKernel() {
        Device.withDefaultDevice(.gpu) {
            let x = MLXArray.ones([8]) + 1
            eval(x)
            XCTAssertEqual(x.sum().item(Float.self), 16)
        }
    }

    func testTheDefaultModeIsOff() {
        XCTAssertEqual(GPU.sealedPipelinesMode, .off)
        let counts = GPU.sealedPipelinesCounts()
        XCTAssertEqual(counts.archiveMisses, 0)
        XCTAssertEqual(counts.libraryMisses, 0)
        XCTAssertEqual(GPU.sealedPipelinesMisses(), [])
    }

    func testALateCallThrowsAndKeepsTheModeOff() {
        runGPUKernel()
        XCTAssertThrowsError(try GPU.setSealedPipelines(.enforce, archives: [])) { error in
            XCTAssertTrue(
                String(describing: error).contains("before the first GPU kernel"),
                String(describing: error))
        }
        XCTAssertThrowsError(
            try GPU.setSealedPipelines(.report, archives: ["/nonexistent.mtlarchive"]))
        XCTAssertEqual(GPU.sealedPipelinesMode, .off)
        // Off when it is already off changes nothing and does not fail.
        XCTAssertNoThrow(try GPU.setSealedPipelines(.off, archives: []))
        runGPUKernel()
    }

    func testRecordingReturnsTheGeneratedSourceAndPipeline() throws {
        // A kernel name and source that no other test uses, so that the library and the
        // pipeline are new in this process.
        let kernel = MLXFast.metalKernel(
            name: "sealed_pipelines_recording_probe", inputNames: ["x"], outputNames: ["y"],
            source: """
                uint i = thread_position_in_grid.x;
                y[i] = x[i] * 7.0f;
                """)
        GPU.startPipelineRecording()
        let result = Device.withDefaultDevice(.gpu) {
            let x = MLXArray([Float(1), 2, 3, 4])
            let y = kernel(
                [x], grid: (4, 1, 1), threadGroup: (4, 1, 1), outputShapes: [[4]],
                outputDTypes: [.float32])[0]
            eval(y)
            return y.asArray(Float.self)
        }
        let json = try XCTUnwrap(GPU.stopPipelineRecording())
        XCTAssertEqual(result, [7, 14, 21, 28])
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any])
        XCTAssertEqual(object["schema"] as? String, "mlx-metal-pipelines/1")
        let libraries = try XCTUnwrap(object["libraries"] as? [[String: Any]])
        let library = try XCTUnwrap(
            libraries.first {
                ($0["name"] as? String)?.contains("sealed_pipelines_recording_probe") ?? false
            }, json)
        XCTAssertTrue((library["source"] as? String)?.contains("x[i] * 7.0f") ?? false)
        let pipelines = try XCTUnwrap(object["pipelines"] as? [[String: Any]])
        XCTAssertTrue(
            pipelines.contains { ($0["library"] as? String) == (library["key"] as? String) },
            json)
        XCTAssertEqual(GPU.sealedPipelinesMode, .off)
    }
}
