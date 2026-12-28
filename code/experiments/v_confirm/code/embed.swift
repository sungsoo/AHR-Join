// Mean of the token vectors of Apple's on-device contextual (transformer) embedding for English, one line of text per record.
// usage: embed INPUT.txt OUTPUT.f32     writes float32, 512 per line; prints model id and revision
import Foundation
import NaturalLanguage
let a = CommandLine.arguments
let m = NLContextualEmbedding(language: .english)!
guard m.hasAvailableAssets else { print("model not on this machine"); exit(2) }
try m.load()
let lines = try String(contentsOfFile: a[1], encoding: .utf8).components(separatedBy: "\n").dropLast()
var out = Data()
for t in lines {
    var v = [Float](repeating: 0, count: m.dimension); var n: Float = 0
    if !t.isEmpty {
        let r = try m.embeddingResult(for: t, language: .english)
        r.enumerateTokenVectors(in: t.startIndex..<t.endIndex) { x, _ in for i in 0..<v.count { v[i] += Float(x[i]) }; n += 1; return true }
    }
    if n > 0 { for i in 0..<v.count { v[i] /= n } }
    v.withUnsafeBufferPointer { out.append(Data(buffer: $0)) }
}
try out.write(to: URL(fileURLWithPath: a[2]))
print(m.modelIdentifier, m.revision, m.dimension, lines.count)
