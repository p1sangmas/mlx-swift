import Foundation
import Testing

@testable import MLX

extension EvalLockSuites {
    @Suite(.serialized) struct CPUCallTests {}
}

private final class Log: @unchecked Sendable {
    private let lock = NSLock()
    private var calls: [Int] = []
    func add(_ call: Int) { lock.withLock { calls.append(call) } }
    var all: [Int] { lock.withLock { calls } }
}

extension EvalLockSuites.CPUCallTests {

    /// GPU step, call, GPU step, 24 times in a row, for 40 results asked for without waiting: every step needs the one
    /// before, so a lost, late or swapped answer changes the numbers.
    @Test func everyAnswerArrivesInTimeAndInOrder() throws {
        let stream = Stream(.cpu)
        let log = Log()
        var x = MLXArray(0 ..< 8, [8]).asType(.uint32)
        var expected = (0 ..< 8).map { UInt32($0) }
        var results: [(MLXArray, [UInt32])] = []
        for step in 0 ..< 40 {
            for call in 0 ..< 24 {
                let id = step * 24 + call
                let answer = cpuCall(x * 5 + 1, stream: .stream(stream)) { input, output in
                    if id % 7 == 0 { usleep(2_000) }  // a slow answer: the GPU has to wait for it
                    log.add(id)
                    let (from, to) = (input.bindMemory(to: UInt32.self), output.bindMemory(to: UInt32.self))
                    for i in from.indices { to[i] = from[i] ^ UInt32(id) }
                }
                x = x + answer * 3
                expected = expected.map { $0 &+ (($0 &* 5 &+ 1) ^ UInt32(id)) &* 3 }
            }
            asyncEval(x)
            results.append((x, expected))
        }
        for (x, expected) in results { #expect(x.asArray(UInt32.self) == expected) }
        #expect(log.all == Array(0 ..< 40 * 24))
    }

    /// An error in an earlier step must not keep the GPU waiting: the call runs with whatever is there.
    @Test func answersAlsoAfterAnEarlierStepFailed() {
        let (failing, stream) = (Stream(.cpu), Stream(.cpu))
        let broken = MLXLinalg.inv(MLXArray.zeros([4, 4]), stream: .stream(failing))  // fails while it runs, not before
        let answer = cpuCall(broken, stream: .stream(stream)) { _, output in
            output.initializeMemory(as: UInt8.self, repeating: 0)
        }
        try? withError { #expect((answer + 1).asArray(Float.self) == [Float](repeating: 1, count: 16)) }
        // The error stays with both streams until someone asks; other tests get these streams next.
        for stream in [failing, stream] { #expect(throws: MLXError.self) { try withError { stream.synchronize() } } }
    }

    @Test func theBodyIsLetGoAfterwards() {
        final class Held: Sendable {}
        let stream = Stream(.cpu)
        weak var used: Held?
        weak var unused: Held?
        do {
            let (first, second) = (Held(), Held())
            (used, unused) = (first, second)
            let input = MLXArray([1, 2] as [Int32])
            let result = cpuCall(input, stream: .stream(stream)) { [first] input, output in
                _ = first
                output.copyMemory(from: input)
            }
            _ = cpuCall(input, stream: .stream(stream)) { [second] _, _ in _ = second }  // never evaluated
            #expect(result.asArray(Int32.self) == [1, 2])
        }
        stream.synchronize()
        #expect(used == nil)
        #expect(unused == nil)
    }
}
