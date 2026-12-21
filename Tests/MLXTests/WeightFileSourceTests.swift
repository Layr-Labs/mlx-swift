// Copyright © 2026 Apple Inc.

import Foundation
import XCTest

@testable import MLX

final class WeightFileSourceTests: XCTestCase {

    private struct Refused: Error {}

    /// Serves fixed bytes and records each read; refuses reads at or past `refuseFrom`.
    private final class Source: WeightFileSource, @unchecked Sendable {
        let bytes: Data
        let refuseFrom: Int?
        private let lock = NSLock()
        private var recorded: [Range<Int>] = []

        init(_ bytes: Data, refuseFrom: Int? = nil) {
            self.bytes = bytes
            self.refuseFrom = refuseFrom
        }

        var byteCount: Int { bytes.count }
        var reads: [Range<Int>] { lock.withLock { recorded } }

        func read(into buffer: UnsafeMutableRawBufferPointer, at offset: Int) throws {
            lock.withLock { recorded.append(offset ..< offset + buffer.count) }
            if let refuseFrom, offset + buffer.count > refuseFrom { throw Refused() }
            bytes.withUnsafeBytes {
                buffer.copyMemory(
                    from: UnsafeRawBufferPointer(rebasing: $0[offset ..< offset + buffer.count]))
            }
        }
    }

    let directory = FileManager.default.temporaryDirectory.appending(
        path: UUID().uuidString, directoryHint: .isDirectory)

    override func setUpWithError() throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    }

    override func tearDownWithError() throws {
        WeightFileSources.setOpener(nil)
        try FileManager.default.removeItem(at: directory)
    }

    /// A file on disk holding `onDisk`, and a source holding the same layout with
    /// other values: what a load returns shows which one it read.
    private func fileAndSource(name: String = "weights.safetensors") throws -> (URL, Source) {
        let onDisk = directory.appending(path: name)
        try save(
            arrays: ["a": MLXArray(Int32(0) ..< 64), "b": MLXArray.zeros([8, 8])], url: onDisk)
        let other = directory.appending(path: "other-\(name)")
        try save(
            arrays: ["a": MLXArray(Int32(100) ..< 164), "b": MLXArray.ones([8, 8])], url: other)
        let source = Source(try Data(contentsOf: other))
        XCTAssertEqual(source.byteCount, try Data(contentsOf: onDisk).count)
        return (onDisk, source)
    }

    private func install(_ source: Source, for url: URL) {
        let path = url.path(percentEncoded: false)
        WeightFileSources.setOpener { $0.path(percentEncoded: false) == path ? source : nil }
    }

    private func assertFromSource(
        _ arrays: [String: MLXArray], file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertTrue(
            arrays["a"]!.arrayEqual(MLXArray(Int32(100) ..< 164)).item(), file: file, line: line)
        XCTAssertTrue(
            arrays["b"]!.arrayEqual(MLXArray.ones([8, 8])).item(), file: file, line: line)
    }

    func testLoadsReadThroughTheInstalledSource() throws {
        let (url, source) = try fileAndSource()
        install(source, for: url)

        assertFromSource(try loadArrays(url: url))
        let (arrays, _) = try loadArraysAndMetadata(url: url)
        assertFromSource(arrays)
        // The tensors are read lazily, at evaluation, through the same source.
        XCTAssertTrue(source.reads.contains { $0.lowerBound > 8 && $0.count == 64 * 4 })
    }

    func testConcurrentLoadsOnDispatchThreadsReadThroughTheSource() throws {
        let (first, firstSource) = try fileAndSource(name: "first.safetensors")
        let (second, secondSource) = try fileAndSource(name: "second.safetensors")
        let paths = [
            first.path(percentEncoded: false): firstSource,
            second.path(percentEncoded: false): secondSource,
        ]
        WeightFileSources.setOpener { paths[$0.path(percentEncoded: false)] }

        let (arrays, _) = try loadArraysAndMetadata(urls: [first, second])
        assertFromSource(arrays)
        XCTAssertFalse(firstSource.reads.isEmpty)
        XCTAssertFalse(secondSource.reads.isEmpty)
    }

    func testProgressIsReportedForReadsFromASource() throws {
        let (url, source) = try fileAndSource()
        install(source, for: url)
        let reported = LockedProgress()

        let handler: @Sendable (LoadProgress) -> Void = { reported.append($0) }
        let arrays = try withLoadProgressHandler(handler) {
            let arrays = try loadArrays(url: url)
            eval(Array(arrays.values))
            return arrays
        }
        assertFromSource(arrays)
        XCTAssertEqual(reported.values.first?.completedUnitCount, 0)
        XCTAssertEqual(reported.values.last?.totalUnitCount, Int64(source.byteCount))
        XCTAssertGreaterThan(reported.values.last?.completedUnitCount ?? 0, 0)
    }

    func testARefusedReadFailsTheEvaluation() throws {
        let (url, readable) = try fileAndSource()
        // The header reads, the first tensor's bytes do not.
        let source = Source(readable.bytes, refuseFrom: readable.bytes.count - 64)
        install(source, for: url)

        XCTAssertThrowsError(
            try withError {
                let arrays = try loadArrays(url: url)
                eval(Array(arrays.values))
            }
        ) { error in
            XCTAssertTrue(String(describing: error).contains("Refused"), "\(error)")
        }
    }

    func testAnOpenerErrorFailsTheLoad() throws {
        let (url, _) = try fileAndSource()
        WeightFileSources.setOpener { _ in throw Refused() }

        XCTAssertThrowsError(try loadArrays(url: url)) { XCTAssertTrue($0 is Refused) }
    }

    func testAGivenSourceIsReadWithoutTheOpenerOrTheFile() throws {
        let (url, source) = try fileAndSource()
        let asked = LockedCount()
        WeightFileSources.setOpener { _ in
            asked.increment()
            throw Refused()
        }
        try FileManager.default.removeItem(at: url)

        let (arrays, _) = try loadArraysAndMetadata(source: source, url: url)
        eval(Array(arrays.values))
        assertFromSource(arrays)
        XCTAssertTrue(source.reads.contains { $0.lowerBound > 8 && $0.count == 64 * 4 })
        XCTAssertEqual(asked.value, 0)
    }

    func testWithoutASourceTheFileIsRead() throws {
        let (url, source) = try fileAndSource()
        WeightFileSources.setOpener { _ in nil }
        XCTAssertTrue(try loadArrays(url: url)["a"]!.arrayEqual(MLXArray(Int32(0) ..< 64)).item())

        install(source, for: url)
        WeightFileSources.setOpener(nil)
        XCTAssertTrue(try loadArrays(url: url)["a"]!.arrayEqual(MLXArray(Int32(0) ..< 64)).item())
        XCTAssertTrue(source.reads.isEmpty)
    }

    private final class LockedCount: @unchecked Sendable {
        private let lock = NSLock()
        private var count = 0
        var value: Int { lock.withLock { count } }
        func increment() { lock.withLock { count += 1 } }
    }

    private final class LockedProgress: @unchecked Sendable {
        private let lock = NSLock()
        private var reported: [LoadProgress] = []
        var values: [LoadProgress] { lock.withLock { reported } }
        func append(_ progress: LoadProgress) { lock.withLock { reported.append(progress) } }
    }
}
