import Foundation
import CoreMIDI

private var checks = 0
private func check(_ condition: @autoclosure () -> Bool, _ label: String) {
    checks += 1
    if !condition() { fputs("FAIL model: \(label)\n", stderr); exit(1) }
}

@main
struct ModelTests {
    static func main() throws {
        let resources = URL(fileURLWithPath: CommandLine.arguments[1])
        let temporary = FileManager.default.temporaryDirectory.appendingPathComponent("sircus-identification-\(UUID())")
        try FileManager.default.createDirectory(at: temporary, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: temporary) }
        try directAssignment(resources: resources, temporary: temporary)
        let settings = temporary.appendingPathComponent("settings.json")
        let model = AppModel(resources: resources, settings: settings, connectMIDI: false, offlineAudio: true)
        check(model.audioReady && model.balls.count == 10 && !model.fxEnabled, "ten-ball startup, audio ready but off")
        let rows = (0..<10).map { MIDIInput(id: Int32(1000 + $0), name: "ODD Ball", endpoint: UInt32(100 + $0), online: true) }
        let connected = Set(rows.map(\.id)); model.updateInputs(rows, connected: connected)
        func tap(_ index: Int, note: UInt8 = 0) {
            model.receive(source: rows[index].id, midiMessage: MIDIMessage(status: 0x90, data: [note, 90]), time: ProcessInfo.processInfo.systemUptime)
        }
        model.receive(source: 1000, midiMessage: MIDIMessage(status: 0xb0, data: [5, 100]), time: ProcessInfo.processInfo.systemUptime)
        check(model.lastTap == nil, "CC updates monitor without identification")
        model.publishLiveMIDI()
        check(model.liveMIDI[1000]?.controls[5]?.value == 100 && !model.fxEnabled && model.hits.isEmpty, "unassigned device CC is visible while FX stays off")
        model.receive(source: 1000, midiMessage: MIDIMessage(status: 0xb0, data: [5, 45]), time: ProcessInfo.processInfo.systemUptime)
        model.publishLiveMIDI()
        check(model.liveMIDI[1000]?.ccChanges == 1 && model.owner(of: 1000) == nil, "moving MIDI values never auto-assign a label")
        model.identify(model.balls[0].id)
        model.receive(source: 1000, midiMessage: MIDIMessage(status: 0xb0, data: [5, 70]), time: ProcessInfo.processInfo.systemUptime)
        model.publishLiveMIDI()
        check(model.liveMIDI[1000]?.controls[5]?.value == 70 && model.identification?.candidate == nil, "live CC observation does not bypass tap confirmation")
        model.cancelIdentification()
        model.receive(source: 9999, midiMessage: MIDIMessage(status: 0xb0, data: [5, 80]), time: ProcessInfo.processInfo.systemUptime)
        model.publishLiveMIDI()
        check(model.liveMIDI[9999] == nil, "disconnected sources cannot populate live readings")
        tap(0)
        check(model.lastTap?.sourceID == 1000 && model.owner(of: 1000) == nil, "unassigned tap visible without choosing an input first")
        let ids = model.balls.map(\.id)
        for i in ids.indices {
            model.identify(ids[i])
            check(!model.fxEnabled && model.identification?.candidate == nil, "fresh silent session \(i)")
            model.test(ids[i]); check(model.identification?.candidate == nil, "mock audition cannot identify physical ball \(i)")
            tap(i, note: UInt8(i % 2))
            check(model.balls[i].sourceID == nil, "tap proposal does not auto-assign \(i)")
            model.setFX(true); check(!model.fxEnabled, "FX cannot start during identification \(i)")
            model.confirmIdentification()
            model.cancelIdentification() // SwiftUI may write false when the sheet closes programmatically.
            check(model.message.hasPrefix("Assigned"), "sheet dismissal cannot overwrite successful confirmation \(i)")
            check(model.balls[i].sourceID == rows[i].id && model.balls[i].note == i % 2, "confirmed independent mapping \(i)")
            check(model.inputTitle(rows[i].id).contains(model.balls[i].label), "input menu includes color ID \(i)")
        }
        check(Set(model.balls.compactMap(\.sourceID)).count == 10, "ten simultaneous identities retained")
        let seen = model.tapCounts[ids[0], default: 0]
        tap(0)
        check(model.tapCounts[ids[0], default: 0] == seen + 1 && model.hits.isEmpty, "live identity highlight works silently")
        model.changeColor(ids[0], to: .purple)
        check(model.balls[0].label == "Purple 3" && model.balls[0].sourceID == 1000, "color change uses next free number, preserves source")
        model.update(ids[0]) { $0.number = 1 }
        check(model.balls[0].label == "Purple 3", "duplicate label rejected")
        model.changeColor(ids[0], to: .gray)
        model.update(ids[0]) { $0.name = "My favorite" }
        check(model.balls[0].label == "Gray 1" && model.balls[0].name == "My favorite", "nickname independent of stable color label")
        model.setFX(true)
        for i in ids.indices { tap(i, note: UInt8(i % 2)) }
        check(model.hits.values.reduce(0, +) == 10, "all ten mapped balls reach sampler")
        model.identify(ids[1]); tap(0); tap(1, note: 1)
        let before = model.balls
        model.confirmIdentification()
        check(model.identification?.ambiguous == true && model.balls == before && !model.fxEnabled, "ambiguous inputs preserve all mappings and silence")
        model.identify(ids[1]); tap(0)
        check(model.owner(of: 1000)?.id == ids[0], "existing owner remains until move confirmed")
        model.confirmIdentification()
        check(model.owner(of: 1000)?.id == ids[1] && model.balls[0].sourceID == nil, "explicit reassignment moves ownership")
        model.identify(ids[0]); tap(2)
        model.updateInputs(rows.filter { $0.id != 1002 }, connected: connected.subtracting([1002]))
        check(model.liveMIDI[1002] == nil, "disconnect removes stale live readings")
        check(model.identification == nil && model.lastTap == nil && !model.fxEnabled, "disconnect cancels pending identity and clears vanished tap")
        model.confirmIdentification()
        check(model.balls[0].sourceID == nil, "stale confirmation cannot bind disconnected ball")
        model.updateInputs(rows, connected: connected)
        check(!model.fxEnabled, "reconnection stays muted")
        model.identify(ids[0]); tap(1, note: 1); model.cancelIdentification()
        check(model.balls[0].sourceID == nil && model.identification == nil, "cancel does not assign")
        model.close()
        let restored = try SavedSettings.read(settings, soundIDs: Set(model.sounds.map(\.id)))
        check(restored.version == 2 && restored.balls == model.balls, "all ten labels and maps persist")
        let reopened = AppModel(resources: resources, settings: settings, connectMIDI: false, offlineAudio: true)
        check(reopened.balls == model.balls && !reopened.fxEnabled, "relaunch restores labels but never FX")
        reopened.close()
        check(reopened.liveMIDI.isEmpty, "raw MIDI observations are never persisted")

        var legacyBall = BallSettings(); legacyBall.name = "Old named ball"; legacyBall.sourceID = 771; legacyBall.soundID = "pinball"
        let encoded = try JSONEncoder().encode(SavedSettings(version: 1, volume: 0.4, balls: [legacyBall]))
        var object = try JSONSerialization.jsonObject(with: encoded) as! [String: Any]
        var oldBalls = object["balls"] as! [[String: Any]]; oldBalls[0].removeValue(forKey: "color"); oldBalls[0].removeValue(forKey: "number"); object["balls"] = oldBalls
        let legacy = try JSONSerialization.data(withJSONObject: object)
        let legacyPath = temporary.appendingPathComponent("legacy.json"); try legacy.write(to: legacyPath)
        let migrated = AppModel(resources: resources, settings: legacyPath, connectMIDI: false, offlineAudio: true)
        check(migrated.balls.count == 10 && migrated.balls[0].name == "Old named ball" && migrated.balls[0].sourceID == 771 && migrated.balls[0].soundID == "pinball", "v1 migration preserves sound, nickname and connection while completing roster")
        let backups = try FileManager.default.contentsOfDirectory(at: temporary, includingPropertiesForKeys: nil).filter { $0.lastPathComponent.hasPrefix("settings-v1-") }
        check(backups.count == 1 && (try! Data(contentsOf: backups[0])) == legacy, "exact original profile backed up before migration")
        migrated.close()
        let migratedAgain = AppModel(resources: resources, settings: legacyPath, connectMIDI: false, offlineAudio: true)
        check(migratedAgain.balls.count == 10, "migration never duplicates roster on reopening")
        migratedAgain.close()

        let futurePath = temporary.appendingPathComponent("future.json")
        let future = Data("{\"version\":99,\"volume\":0.6,\"balls\":[]}".utf8); try future.write(to: futurePath)
        let unknown = AppModel(resources: resources, settings: futurePath, connectMIDI: false, offlineAudio: true)
        unknown.addBall(); unknown.close()
        check(try! Data(contentsOf: futurePath) == future, "unsupported profile never overwritten")
        print("PASS: \(checks) app-model assertions; ten synthetic inputs, offline audio, isolated temporary profiles.")
    }

    static func directAssignment(resources: URL, temporary: URL) throws {
        let settings = temporary.appendingPathComponent("direct.json")
        let model = AppModel(resources: resources, settings: settings, connectMIDI: false, offlineAudio: true)
        let rows = [MIDIInput(id: 101, name: "ODD Ball", endpoint: 1, online: true), MIDIInput(id: 102, name: "ODD Ball", endpoint: 2, online: true)]
        model.updateInputs(rows, connected: [101, 102])
        model.receive(source: 101, midiMessage: MIDIMessage(status: 0xb4, data: [5, 99]), time: 1)
        check(model.owner(of: 101) == nil, "movement data cannot label an input automatically")
        let purple = model.balls.first { $0.label == "Purple 1" }!
        model.removeBall(purple.id)
        model.setFX(true)
        check(model.assignInput(101, color: .purple, number: 1), "direct assignment recreates missing Purple 1 without a tap")
        let saved = model.owner(of: 101)!
        check(saved.label == "Purple 1" && saved.channel == 1 && saved.note == 0, "CC channel does not change tap mapping")
        check(!model.fxEnabled && model.balls.count == 10, "assignment mutes audio and preserves roster size")
        let before = model.balls
        check(!model.assignInput(102, color: .purple, number: 1) && model.balls == before, "occupied label cannot be stolen")
        check(!model.assignInput(999, color: .pink, number: 1) && model.balls == before, "disconnected source cannot be assigned")
        check(!model.assignInput(101, color: .pink, number: 0) && !model.assignInput(101, color: .pink, number: 100), "invalid label numbers rejected")
        let pink = model.balls.first { $0.label == "Pink 1" }!
        check(model.assignInput(101, color: .pink, number: 1), "explicit move to an available label succeeds")
        check(model.balls.first { $0.id == saved.id }?.sourceID == nil && model.owner(of: 101)?.id == pink.id, "moving leaves one owner and preserves previous card")
        check(model.owner(of: 101)?.soundID == pink.soundID, "target label retains selected sound")
        check(model.assignInput(102, color: .purple, number: 1), "second ball uses released label")
        model.setFX(true)
        model.receive(source: 101, midiMessage: MIDIMessage(status: 0x90, data: [0, 100]), time: 2)
        check(model.hits[pink.id] == 1, "physical-style tap tests sound after direct onboarding")
        model.disable()
        for _ in 0..<6 { model.addBall() }
        check(!model.assignInput(101, color: .green, number: 99) && model.owner(of: 101)?.id == pink.id, "capacity rejection preserves current mapping")
        check(model.assignInput(101, color: .gray, number: 1), "full inventory still allows an existing free label")
        model.close()
        let restored = try SavedSettings.read(settings, soundIDs: Set(model.sounds.map(\.id)))
        check(restored.balls == model.balls, "direct menu assignments persist")
    }
}
