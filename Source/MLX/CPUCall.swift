#if canImport(Metal)
    import Cmlx

    /// Runs `body` on the CPU once `input` is computed. Returns what it wrote: an array of the shape and type of `input`.
    ///
    /// The steps before and after may run on the GPU, which goes on with everything that does not need the result.
    /// `body` runs on the thread of `stream`, one call at a time, in the order in which they are evaluated.
    ///
    /// - Important: `body` must write its whole output and must not call MLX, which may hold its lock while it waits for `body`.
    ///   It also runs when an earlier step failed, so `input` can hold anything.
    public func cpuCall(
        _ input: MLXArray, stream: StreamOrDevice = .cpu,
        _ body: @escaping @Sendable (_ input: UnsafeRawBufferPointer, _ output: UnsafeMutableRawBufferPointer) -> Void
    ) -> MLXArray {
        final class Payload {
            let body: @Sendable (UnsafeRawBufferPointer, UnsafeMutableRawBufferPointer) -> Void
            init(_ body: @escaping @Sendable (UnsafeRawBufferPointer, UnsafeMutableRawBufferPointer) -> Void) { self.body = body }
        }
        var result = mlx_array_new()
        mlx_cpu_call(
            &result, input.ctx,
            { input, output, bytes, payload in
                Unmanaged<Payload>.fromOpaque(payload!).takeUnretainedValue()
                    .body(.init(start: input, count: bytes), .init(start: output, count: bytes))
            },
            Unmanaged.passRetained(Payload(body)).toOpaque(),
            { Unmanaged<Payload>.fromOpaque($0!).release() },
            stream.ctx)
        return MLXArray(result)
    }
#endif
