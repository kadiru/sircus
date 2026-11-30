import Foundation

struct Sound: Codable, Identifiable {
    let name: String
    let title: String
    let family: String
    let file: String
    var id: String { name }

    static func load(from directory: URL) throws -> [Sound] {
        let sounds = try JSONDecoder().decode([Sound].self, from: Data(contentsOf: directory.appendingPathComponent("catalog.json")))
        guard !sounds.isEmpty, Set(sounds.map(\.id)).count == sounds.count,
              sounds.allSatisfy({ $0.file == URL(fileURLWithPath: $0.file).lastPathComponent && $0.file.hasSuffix(".wav") }) else {
            throw AudioError.invalidCatalog
        }
        return sounds
    }
}

enum AudioError: LocalizedError {
    case invalidCatalog, invalidAsset(String), unavailable(String)
    var errorDescription: String? {
        switch self {
        case .invalidCatalog: return "The bundled sound catalog is invalid. Reinstall the app."
        case .invalidAsset(let name): return "Invalid or missing bundled sound: \(name)"
        case .unavailable(let message): return message
        }
    }
}

struct BallSettings: Codable, Identifiable, Equatable {
    var id = UUID()
    var name = "Ball"
    var sourceID: Int32? = nil
    var soundID = "boing"
    var channel = 1
    // Manufacturer reference says note 1; this user's observed tap was note 0.
    // Learn next tap resolves that difference on each actual device.
    var note = 0
    var gain = 0.8
    var muted = false
    var duplicateWindowMS = 0.0

    mutating func sanitize(soundIDs: Set<String>) {
        name = String(name.prefix(40))
        channel = min(16, max(1, channel)); note = min(127, max(0, note))
        gain = gain.isFinite ? min(1, max(0, gain)) : 0.8
        duplicateWindowMS = duplicateWindowMS.isFinite ? min(10, max(0, duplicateWindowMS)) : 0
        if !soundIDs.contains(soundID) { soundID = soundIDs.sorted().first ?? "boing" }
        if sourceID == 0 { sourceID = nil }
    }
}

struct SavedSettings: Codable {
    let version: Int
    var volume: Double
    var balls: [BallSettings]
    // FX enabled is deliberately never persisted.
    static func defaults() -> SavedSettings {
        var a = BallSettings(); a.name = "Ball 1"
        var b = BallSettings(); b.name = "Ball 2"; b.soundID = "pinball"
        return SavedSettings(version: 1, volume: 0.6, balls: [a, b])
    }
    mutating func sanitize(soundIDs: Set<String>) {
        volume = volume.isFinite ? min(1, max(0, volume)) : 0.6
        balls = Array(balls.prefix(8))
        var ids = Set<UUID>(); var sources = Set<Int32>()
        for index in balls.indices {
            balls[index].sanitize(soundIDs: soundIDs)
            if !ids.insert(balls[index].id).inserted { balls[index].id = UUID() }
            if let source = balls[index].sourceID, !sources.insert(source).inserted { balls[index].sourceID = nil }
        }
    }
    static func read(_ url: URL, soundIDs: Set<String>) throws -> SavedSettings {
        var value = try JSONDecoder().decode(Self.self, from: Data(contentsOf: url))
        guard value.version == 1 else { throw AudioError.unavailable("Settings use an unsupported version. The original file has been preserved.") }
        value.sanitize(soundIDs: soundIDs)
        return value
    }
    func write(_ url: URL) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let encoder = JSONEncoder(); encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(self).write(to: url, options: .atomic)
    }
}

struct MIDIMessage: Equatable {
    let status: UInt8
    let data: [UInt8]
    var channel: Int { Int(status & 15) + 1 }
    var kind: UInt8 { status & 0xf0 }
    var isImpactCandidate: Bool { kind == 0x90 && data.count == 2 && data[1] > 0 }
    var description: String {
        let type = kind == 0xb0 ? "CC" : kind == 0x90 ? "Note on" : kind == 0x80 ? "Note off" : String(format: "%02X", status)
        return "\(type) · ch \(channel) · \(data.map(String.init).joined(separator: ", "))"
    }
}

/// One decoder per input. Handles packet boundaries, running status and interleaved clocks.
struct MIDIStreamDecoder {
    private var status: UInt8 = 0
    private var pending: [UInt8] = []
    private var sysex = false
    mutating func feed(_ bytes: [UInt8]) -> [MIDIMessage] {
        var messages: [MIDIMessage] = []
        for byte in bytes {
            if byte >= 0xf8 { continue }
            if byte == 0xf0 { sysex = true; status = 0; pending.removeAll(); continue }
            if byte == 0xf7 { sysex = false; status = 0; pending.removeAll(); continue }
            if byte & 0x80 != 0 {
                // A channel status also recovers from malformed / interrupted SysEx.
                sysex = false; status = byte < 0xf0 ? byte : 0; pending.removeAll(); continue
            }
            if sysex || status == 0 { continue }
            pending.append(byte)
            let count = (status & 0xf0 == 0xc0 || status & 0xf0 == 0xd0) ? 1 : 2
            if pending.count == count {
                messages.append(MIDIMessage(status: status, data: pending)); pending.removeAll(keepingCapacity: true)
            }
        }
        return messages
    }
}

/// Only explicit note-on mappings produce sounds. CCs never imply capture or motion.
struct ImpactRouter {
    private var last: [UUID: (message: MIDIMessage, time: Double)] = [:]
    mutating func clear() { last.removeAll() }
    mutating func velocity(for message: MIDIMessage, ball: BallSettings, time: Double) -> Int? {
        guard !ball.muted, message.isImpactCandidate, message.channel == ball.channel,
              Int(message.data[0]) == ball.note else { return nil }
        if let previous = last[ball.id], ball.duplicateWindowMS > 0,
           previous.message == message, time >= previous.time,
           (time - previous.time) * 1000 < ball.duplicateWindowMS { return nil }
        last[ball.id] = (message, time)
        return Int(message.data[1])
    }
}
