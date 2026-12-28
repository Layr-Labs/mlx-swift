// Copyright © 2026 Eigen Labs.
import Cmlx
import Foundation
import MLX
import XCTest

/// Library bytes that record when MLX released them.
private final class TrackedLibrary: @unchecked Sendable {
    private let lock = NSLock()
    private var freed = false

    var released: Bool { lock.withLock { freed } }

    func make(_ bytes: [UInt8]) -> NSData {
        let pointer = UnsafeMutableRawPointer.allocate(
            byteCount: max(bytes.count, 1), alignment: 16)
        bytes.withUnsafeBytes { source in
            if let base = source.baseAddress {
                pointer.copyMemory(from: base, byteCount: bytes.count)
            }
        }
        return NSData(bytesNoCopy: pointer, length: bytes.count) { [self] pointer, _ in
            pointer.deallocate()
            lock.withLock { freed = true }
        }
    }
}

private func addOnGPU() -> [Float] {
    let sum = MLXArray([1, 2, 3] as [Float]) + MLXArray([4, 5, 6] as [Float])
    eval(sum)
    return sum.asArray(Float.self)
}

final class MetallibDataTests: XCTestCase {
    func testLateCallThrowsAndReleasesTheBytes() throws {
        // The first GPU operation loads the default library.
        XCTAssertEqual(addOnGPU(), [5, 7, 9])
        let tracked = TrackedLibrary()
        try autoreleasepool {
            let library = tracked.make([UInt8](repeating: 7, count: 4096))
            XCTAssertThrowsError(try GPU.setDefaultLibrary(library)) { error in
                XCTAssertTrue("\(error)".contains("before the first GPU operation"), "\(error)")
            }
        }
        XCTAssertTrue(tracked.released)
        XCTAssertEqual(addOnGPU(), [5, 7, 9])
    }

    func testEmptyBytesThrow() throws {
        XCTAssertThrowsError(try GPU.setDefaultLibrary(NSData())) { error in
            XCTAssertTrue("\(error)".contains("empty"), "\(error)")
        }
    }
}

/// Each case needs a process in which no GPU operation ran
/// (`MLX_TEST_METALLIB_DATA`, .github/workflows/fork-tests.yml).
final class MetallibDataFreshProcessTests: XCTestCase {
    private func requireFreshProcess(_ name: String) throws {
        guard ProcessInfo.processInfo.environment["MLX_TEST_METALLIB_DATA"] == name else {
            throw XCTSkip("requires a dedicated fresh process")
        }
    }

    /// The metallib beside the test binary, where `scripts/build-metallib.sh install` puts it.
    private func colocatedMetallib() throws -> URL {
        let url = Bundle(for: Self.self).bundleURL.appendingPathComponent(
            "Contents/MacOS/mlx.metallib")
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw XCTSkip("no mlx.metallib beside the test binary")
        }
        return url
    }

    func testFreshProcessBytes() throws {
        try requireFreshProcess("bytes")
        let library = try NSData(contentsOf: colocatedMetallib(), options: [])
        try GPU.setDefaultLibrary(library)
        XCTAssertEqual(addOnGPU(), [5, 7, 9])
        XCTAssertThrowsError(try GPU.setDefaultLibrary(library))
    }

    func testFreshProcessRefused() throws {
        try requireFreshProcess("refused")
        // A valid metallib is beside the binary: refused bytes must not fall back to it.
        _ = try colocatedMetallib()
        try GPU.setDefaultLibrary(NSData(data: Data(repeating: 0x78, count: 1 << 16)))
        for _ in 0 ..< 2 {
            // A Swift GPU stream stops the process when the device does not open, so the
            // test opens one through the C API.
            XCTAssertThrowsError(
                try withError { error in
                    let device = mlx_device_new_type(MLX_GPU, 0)
                    defer { mlx_device_free(device) }
                    let stream = mlx_stream_new_device(device)
                    if stream.ctx != nil { mlx_stream_free(stream) }
                    try error.check()
                }
            ) { error in
                XCTAssertTrue("\(error)".contains("from memory"), "\(error)")
            }
        }
    }
}
