// Copyright © 2026 Apple Inc.

import Cmlx
import Foundation

/// The bytes of one weight file, read in place of the file by `safetensors` loads.
///
/// A source lets the process that loads a model decide where each read comes from
/// and check it before MLX uses it, for example against digests measured when the
/// file was verified.
public protocol WeightFileSource: AnyObject, Sendable {
    /// The size of the file in bytes.
    var byteCount: Int { get }

    /// Fill `buffer` with the file's bytes at `offset`, or throw.
    ///
    /// Lazily loaded arrays call this from MLX worker threads, possibly concurrently,
    /// when they are evaluated. A thrown error fails that evaluation.
    func read(into buffer: UnsafeMutableRawBufferPointer, at offset: Int) throws
}

/// The process-wide opener that `safetensors` loads read their files through.
///
/// ``loadArrays(url:stream:)``, ``loadArraysAndMetadata(url:stream:)``, their
/// progress-reporting forms and ``loadArrays(urls:stream:)`` ask the opener for each
/// file. The opener is process-wide rather than task-local because model loaders
/// evaluate on dispatch threads that do not inherit task-local values.
public enum WeightFileSources {
    /// Returns the source to read `url` from, `nil` to read the file itself, or
    /// throws to fail the load.
    public typealias Opener = @Sendable (URL) throws -> (any WeightFileSource)?

    private static let lock = NSLock()
    nonisolated(unsafe) private static var opener: Opener?

    /// Install `opener` for every later load in the process, or remove it with `nil`.
    public static func setOpener(_ opener: Opener?) {
        lock.withLock { self.opener = opener }
    }

    /// The installed opener's source for `url`, or `nil` when there is no opener or
    /// it reads the file itself. Readers that open weight files directly use this
    /// to read through the same sources.
    public static func source(for url: URL) throws -> (any WeightFileSource)? {
        guard let opener = lock.withLock({ opener }) else { return nil }
        return try opener(url)
    }
}

/// How many arrays MLX reads from files at a time.
public enum ArrayReaders {
    /// Reads the arrays evaluated from now on 16 at a time, or 4 at a time (`false`, the
    /// default). More loads a model faster whose ``WeightFileSource`` checks what it reads,
    /// and takes the cores for it from everything else that runs. Every array is read by one
    /// `read(into:at:)` either way, and an error it throws fails the evaluation either way.
    public static func setMany(_ many: Bool) {
        mlx_io_set_many_readers(many ? 1 : 0)
    }
}

/// Reads a ``WeightFileSource`` for `mlx_io_reader`, reporting progress like a file.
final class WeightFileSourceIOState {
    private let source: any WeightFileSource
    private let url: URL
    private let progressHandler: (@Sendable (LoadProgress) -> Void)?
    private let lock = NSLock()
    private var offset = 0
    private var completedUnitCount: Int64 = 0
    private var labels: [UnsafeMutablePointer<CChar>]

    init(
        source: any WeightFileSource, url: URL, progressHandler: (@Sendable (LoadProgress) -> Void)?
    )
        throws
    {
        guard let label = strdup("weight source \(url.path(percentEncoded: false))") else {
            throw LoadSaveError.unableToOpen(url, String(cString: strerror(errno)))
        }
        self.source = source
        self.url = url
        self.progressHandler = progressHandler
        self.labels = [label]
        progressHandler?(
            .init(url: url, completedUnitCount: 0, totalUnitCount: Int64(source.byteCount)))
    }

    deinit {
        for label in labels { free(label) }
    }

    /// The reader's label; after a failed read it also names the failure, which
    /// `mlx_io_reader` puts in the error it throws.
    var label: UnsafePointer<CChar> {
        lock.withLock { UnsafePointer(labels[labels.count - 1]) }
    }

    func tell() -> Int {
        lock.withLock { offset }
    }

    func seek(offset newOffset: Int64, whence: Int32) -> Int32 {
        lock.withLock { () -> Int32 in
            let base: Int
            switch whence {
            case SEEK_SET: base = 0
            case SEEK_CUR: base = offset
            case SEEK_END: base = source.byteCount
            default: return -1
            }
            let (updated, overflow) = Int64(base).addingReportingOverflow(newOffset)
            guard !overflow, updated >= 0, updated <= Int64(source.byteCount) else { return -1 }
            offset = Int(updated)
            return 0
        }
    }

    func read(to data: UnsafeMutablePointer<CChar>?, count: Int) -> Int {
        let start = lock.withLock { offset }
        let read = read(to: data, count: count, offset: start)
        lock.withLock { offset = start + read }
        return read
    }

    /// Reads all `count` bytes or none: a short result makes `mlx_io_reader` throw.
    func read(to data: UnsafeMutablePointer<CChar>?, count: Int, offset readOffset: Int) -> Int {
        guard let data, count > 0, readOffset >= 0, readOffset <= source.byteCount,
            count <= source.byteCount - readOffset
        else {
            if count != 0 {
                recordFailure("read of \(count) bytes at \(readOffset) is out of range")
            }
            return 0
        }
        do {
            try source.read(
                into: UnsafeMutableRawBufferPointer(start: data, count: count), at: readOffset)
        } catch {
            recordFailure(String(describing: error))
            return 0
        }
        reportProgress(count)
        return count
    }

    private func recordFailure(_ message: String) {
        guard let label = strdup("weight source \(url.path(percentEncoded: false)): \(message)")
        else { return }
        lock.withLock { labels.append(label) }
    }

    private func reportProgress(_ count: Int) {
        guard let progressHandler else { return }
        let total = Int64(source.byteCount)
        let completed = lock.withLock {
            completedUnitCount += min(total - completedUnitCount, Int64(count))
            return completedUnitCount
        }
        progressHandler(.init(url: url, completedUnitCount: completed, totalUnitCount: total))
    }
}

private func state(_ pointer: UnsafeMutableRawPointer?) -> WeightFileSourceIOState {
    Unmanaged<WeightFileSourceIOState>.fromOpaque(pointer!).takeUnretainedValue()
}

private func newWeightFileSourceVTable() -> mlx_io_vtable {
    mlx_io_vtable { pointer in
        pointer != nil
    } good: { pointer in
        pointer != nil
    } tell: { pointer in
        state(pointer).tell()
    } seek: { pointer, offset, whence in
        state(pointer).seek(offset: Int64(offset), whence: whence)
    } read: { pointer, data, count in
        state(pointer).read(to: data, count: count)
    } read_at_offset: { pointer, data, count, offset in
        state(pointer).read(to: data, count: count, offset: offset)
    } write: { _, _, _ in
        0
    } label: { pointer in
        state(pointer).label
    } free: { pointer in
        Unmanaged<WeightFileSourceIOState>.fromOpaque(pointer!).release()
    }
}

/// An `mlx_io_reader` over `source`; the caller frees it with `mlx_io_reader_free`.
func newWeightFileSourceReader(
    _ source: any WeightFileSource, url: URL, progressHandler: (@Sendable (LoadProgress) -> Void)?
) throws -> mlx_io_reader {
    let state = try WeightFileSourceIOState(
        source: source, url: url, progressHandler: progressHandler)
    return mlx_io_reader_new(Unmanaged.passRetained(state).toOpaque(), newWeightFileSourceVTable())
}

/// Load dictionary of ``MLXArray`` and metadata `[String:String]` from the `safetensors`
/// bytes of `source`, which stands for the file at `url`.
///
/// The header and every lazily evaluated tensor are read through `source`. The installed
/// ``WeightFileSources`` opener is not asked and the file at `url` is never opened: a loader
/// that has already chosen the source of a file, for example the verified bytes of a model
/// snapshot, reads exactly that source. `url` names the file in errors and progress.
///
/// - Note: when a scoped progress handler is installed with
/// ``withLoadProgressHandler(_:_:)-3ghip`` this reports byte progress to it.
public func loadArraysAndMetadata(
    source: any WeightFileSource, url: URL, stream: StreamOrDevice = .cpu
) throws -> ([String: MLXArray], [String: String]) {
    try loadSafetensors(
        source: source, url: url, stream: stream, progressHandler: LoadProgressHandler.current)
}

/// Loads `safetensors` arrays and metadata through `source`.
func loadSafetensors(
    source: any WeightFileSource, url: URL, stream: StreamOrDevice,
    progressHandler: (@Sendable (LoadProgress) -> Void)?
) throws -> ([String: MLXArray], [String: String]) {
    var arrays = mlx_map_string_to_array_new()
    var metadata = mlx_map_string_to_string_new()
    defer { mlx_map_string_to_array_free(arrays) }
    defer { mlx_map_string_to_string_free(metadata) }
    let reader = try newWeightFileSourceReader(source, url: url, progressHandler: progressHandler)
    defer { mlx_io_reader_free(reader) }
    _ = try withError {
        mlx_load_safetensors_reader(&arrays, &metadata, reader, stream.ctx)
    }
    return (mlx_map_array_values(arrays), mlx_map_string_values(metadata))
}
