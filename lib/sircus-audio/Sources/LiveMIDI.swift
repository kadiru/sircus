import Foundation

struct MIDIControlValue: Identifiable, Equatable {
    let channel: Int
    let controller: Int
    var value: Int
    var changedAt: Double?
    var id: Int { (channel - 1) * 128 + controller }
}

struct MIDIReading: Identifiable, Equatable {
    let id: Int
    let message: MIDIMessage
    let time: Double
    var hex: String { ([message.status] + message.data).map { String(format: "%02X", $0) }.joined(separator: " ") }
}

/// Session-only MIDI display data. No sensor interpretation, assignment or audio routing.
struct LiveMIDISnapshot: Equatable {
    private(set) var messageCount = 0
    private(set) var ccChanges = 0
    private(set) var controls: [Int: MIDIControlValue] = [:]
    private(set) var recent: [MIDIReading] = []
    private(set) var lastNote: MIDIReading?
    var latest: MIDIReading? { recent.first }
    var sortedControls: [MIDIControlValue] { controls.values.sorted { $0.id < $1.id } }

    mutating func observe(_ message: MIDIMessage, time: Double) {
        messageCount += 1
        let reading = MIDIReading(id: messageCount, message: message, time: time)
        recent.insert(reading, at: 0)
        if recent.count > 12 { recent.removeLast(recent.count - 12) }
        if [0x80, 0x90].contains(message.kind) { lastNote = reading }
        if message.kind == 0xb0, message.data.count == 2 {
            let controller = Int(message.data[0]); let value = Int(message.data[1])
            let key = (message.channel - 1) * 128 + controller
            var entry = controls[key] ?? MIDIControlValue(channel: message.channel, controller: controller, value: value)
            // Repeated packets and first observations are not value changes.
            if entry.value != value { ccChanges += 1; entry.changedAt = time; entry.value = value }
            controls[key] = entry
        }
    }
}

/// Ingest every decoded channel message; publish latest values at a bounded UI rate.
struct LiveMIDIStore {
    private(set) var sources: [Int32: LiveMIDISnapshot] = [:]
    private var dirty = false
    mutating func observe(source: Int32, message: MIDIMessage, time: Double) {
        sources[source, default: LiveMIDISnapshot()].observe(message, time: time)
        dirty = true
    }
    mutating func retain(_ connected: Set<Int32>) {
        let oldCount = sources.count
        sources = sources.filter { connected.contains($0.key) }
        dirty = dirty || sources.count != oldCount
    }
    mutating func takeUpdate() -> [Int32: LiveMIDISnapshot]? {
        guard dirty else { return nil }
        dirty = false; return sources
    }
}
