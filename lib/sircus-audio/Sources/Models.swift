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

enum BallColor: String, Codable, CaseIterable, Identifiable {
    case gray, purple, green, pink
    var id: String { rawValue }
    var title: String { rawValue.capitalized }
}

struct BallSettings: Codable, Identifiable, Equatable {
    var id = UUID()
    var name = ""
    var color: BallColor = .gray
    var number = 1
    var label: String { "\(color.title) \(number)" }
    var displayName: String { name.isEmpty ? label : "\(label) · \(name)" }
    var sourceID: Int32? = nil
    var soundID = "boing"
    var channel = 1
    // Manufacturer reference says note 1; this user's observed tap was note 0.
    // Learn next tap resolves that difference on each actual device.
    var note = 0
    var gain = 0.8
    var muted = false
    var duplicateWindowMS = 0.0

    init() {}
    private enum CodingKeys: String, CodingKey {
        case id, name, color, number, sourceID, soundID, channel, note, gain, muted, duplicateWindowMS
    }
    init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        id = try values.decode(UUID.self, forKey: .id)
        name = try values.decode(String.self, forKey: .name)
        color = try values.decodeIfPresent(BallColor.self, forKey: .color) ?? .gray
        number = try values.decodeIfPresent(Int.self, forKey: .number) ?? 1
        sourceID = try values.decodeIfPresent(Int32.self, forKey: .sourceID)
        soundID = try values.decode(String.self, forKey: .soundID)
        channel = try values.decode(Int.self, forKey: .channel)
        note = try values.decode(Int.self, forKey: .note)
        gain = try values.decode(Double.self, forKey: .gain)
        muted = try values.decode(Bool.self, forKey: .muted)
        duplicateWindowMS = try values.decode(Double.self, forKey: .duplicateWindowMS)
    }

    mutating func sanitize(soundIDs: Set<String>) {
        name = String(name.prefix(40))
        number = min(99, max(1, number))
        channel = min(16, max(1, channel)); note = min(127, max(0, note))
        gain = gain.isFinite ? min(1, max(0, gain)) : 0.8
        duplicateWindowMS = duplicateWindowMS.isFinite ? min(10, max(0, duplicateWindowMS)) : 0
        if !soundIDs.contains(soundID) { soundID = soundIDs.sorted().first ?? "boing" }
        if sourceID == 0 { sourceID = nil }
    }
}

enum BallInventory {
    static let maximumCards = 16
    static let roster: [(BallColor, [String])] = [
        (.gray, ["bone_low", "bone_high", "eerie_bell", "pinball", "cartoon_plop"]),
        (.purple, ["boing", "cartoon_boing"]),
        (.green, ["cartoon_spring", "cartoon_squeak"]),
        (.pink, ["cartoon_celebration"])
    ]
    static func nextNumber(for color: BallColor, in balls: [BallSettings], excluding: UUID? = nil) -> Int {
        let used = Set(balls.filter { $0.color == color && $0.id != excluding }.map(\.number))
        return (1...99).first { !used.contains($0) } ?? 99
    }
    @discardableResult static func complete(_ balls: inout [BallSettings]) -> Int {
        let before = balls.count
        for (color, sounds) in roster {
            for index in sounds.indices where balls.count < maximumCards {
                if balls.contains(where: { $0.color == color && $0.number == index + 1 }) { continue }
                var ball = BallSettings(); ball.color = color; ball.number = index + 1; ball.soundID = sounds[index]
                balls.append(ball)
            }
        }
        return balls.count - before
    }
}

struct SavedSettings: Codable {
    static let currentVersion = 2
    var version: Int
    var volume: Double
    var balls: [BallSettings]
    // FX enabled is deliberately never persisted.
    static func defaults() -> SavedSettings {
        var balls: [BallSettings] = []; BallInventory.complete(&balls)
        return SavedSettings(version: currentVersion, volume: 0.6, balls: balls)
    }
    mutating func sanitize(soundIDs: Set<String>) {
        volume = volume.isFinite ? min(1, max(0, volume)) : 0.6
        balls = Array(balls.prefix(BallInventory.maximumCards))
        var ids = Set<UUID>(); var sources = Set<Int32>(); var labels = Set<String>()
        for index in balls.indices {
            balls[index].sanitize(soundIDs: soundIDs)
            if !ids.insert(balls[index].id).inserted { balls[index].id = UUID(); ids.insert(balls[index].id) }
            if labels.contains(balls[index].label) {
                balls[index].number = BallInventory.nextNumber(for: balls[index].color, in: Array(balls.prefix(index)))
            }
            labels.insert(balls[index].label)
            if let source = balls[index].sourceID, !sources.insert(source).inserted { balls[index].sourceID = nil }
        }
    }
    static func read(_ url: URL, soundIDs: Set<String>) throws -> SavedSettings {
        var value = try JSONDecoder().decode(Self.self, from: Data(contentsOf: url))
        guard [1, currentVersion].contains(value.version) else { throw AudioError.unavailable("Settings use an unsupported version. The original file has been preserved.") }
        value.sanitize(soundIDs: soundIDs)
        if value.version == 1 { BallInventory.complete(&value.balls); value.version = currentVersion }
        return value
    }
    func write(_ url: URL) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let encoder = JSONEncoder(); encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(self).write(to: url, options: .atomic)
    }
}

struct TapObservation: Equatable {
    let sourceID: Int32
    let channel: Int
    let note: Int
    let velocity: Int
    let time: Double
    static func capture(source: Int32, message: MIDIMessage, time: Double, additionalNotes: Set<Int> = []) -> TapObservation? {
        guard message.isImpactCandidate, [0, 1].contains(Int(message.data[0])) || additionalNotes.contains(Int(message.data[0])) else { return nil }
        return TapObservation(sourceID: source, channel: message.channel, note: Int(message.data[0]), velocity: Int(message.data[1]), time: time)
    }
}

/// A tap proposes a source; it never silently steals a ball's existing mapping.
struct IdentificationSession: Identifiable {
    let id = UUID()
    let targetID: UUID
    let startedAt: Double
    var candidate: TapObservation?
    var ambiguous = false
    mutating func observe(_ tap: TapObservation) {
        guard tap.time >= startedAt, tap.time - startedAt < 30 else { return }
        if let candidate {
            if candidate.sourceID != tap.sourceID { ambiguous = true }
        } else { candidate = tap }
    }
    func assignment(in balls: [BallSettings], connected: Set<Int32>, now: Double) -> [BallSettings]? {
        guard !ambiguous, now >= startedAt, now - startedAt < 30,
              let candidate, connected.contains(candidate.sourceID),
              let target = balls.firstIndex(where: { $0.id == targetID }) else { return nil }
        var updated = balls
        // Called only by the explicit Assign / Move input confirmation button.
        for i in updated.indices where updated[i].sourceID == candidate.sourceID { updated[i].sourceID = nil }
        updated[target].sourceID = candidate.sourceID
        updated[target].channel = candidate.channel; updated[target].note = candidate.note
        return updated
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
