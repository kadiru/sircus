import Foundation
import CoreMIDI

private var checks = 0
private func check(_ condition: @autoclosure () -> Bool, _ message: String) {
    checks += 1
    if !condition() { fputs("FAIL: \(message)\n", stderr); exit(1) }
}
private func spin(_ seconds: Double) { RunLoop.current.run(until: Date().addingTimeInterval(seconds)) }

@main
struct AudioTests {
    static func main() throws {
        let directory = URL(fileURLWithPath: CommandLine.arguments[1])
        parserAndRouter()
        try settings(directory)
        try audio(directory)
        if CommandLine.arguments.contains("--midi") { try coreMIDI() }
        print("PASS: \(checks) assertions. Audio rendered offline; no test sent to speakers.")
    }
    static func parserAndRouter() {
        var a = MIDIStreamDecoder(); var b = MIDIStreamDecoder()
        check(a.feed([0x90, 0]).isEmpty, "fragmented note waits for velocity")
        check(b.feed([0x91, 1, 90]) == [MIDIMessage(status: 0x91, data: [1, 90])], "second ball independent channel")
        check(a.feed([0xf8, 80]) == [MIDIMessage(status: 0x90, data: [0, 80])], "clock does not interrupt fragmented note")
        check(a.feed([0, 60, 0, 61, 0, 62]).map { $0.data[1] } == [60, 61, 62], "running status preserves every fast bounce")
        check(b.feed([1, 91]).first?.channel == 2, "running status does not leak between balls")
        check(a.feed([0xf0, 1, 2, 0xf8, 3, 0xf7, 0, 80]).isEmpty, "SysEx and orphan data cannot trigger impacts")
        check(a.feed([0x90, 0, 127, 0x80, 0, 0]).count == 2, "normal status after SysEx")
        check(a.feed([0xf2, 1, 2, 0, 90]).isEmpty, "system common clears running status")
        check(a.feed([0xf0, 1, 2, 0x90, 0, 77]).first?.data == [0, 77], "channel status recovers interrupted SysEx")
        check(a.feed([0xc0, 10, 11, 0xd0, 90]).count == 3, "one-byte messages decoded")
        var router = ImpactRouter(); var ball = BallSettings()
        let tap = MIDIMessage(status: 0x90, data: [0, 90])
        check(router.velocity(for: tap, ball: ball, time: 1) == 90, "matching velocity preserved")
        check(router.velocity(for: tap, ball: ball, time: 1.001) == 90, "no blanket cooldown")
        check(router.velocity(for: MIDIMessage(status: 0x90, data: [0, 0]), ball: ball, time: 2) == nil, "velocity-zero note is off")
        check(router.velocity(for: MIDIMessage(status: 0x80, data: [0, 90]), ball: ball, time: 2) == nil, "note off ignored")
        check(router.velocity(for: MIDIMessage(status: 0xb0, data: [0, 90]), ball: ball, time: 2) == nil, "CC not interpreted as movement/impact")
        check(router.velocity(for: MIDIMessage(status: 0x91, data: [0, 90]), ball: ball, time: 2) == nil, "other channel ignored")
        check(router.velocity(for: MIDIMessage(status: 0x90, data: [1, 90]), ball: ball, time: 2) == nil, "wrong note ignored")
        ball.note = 1
        check(router.velocity(for: MIDIMessage(status: 0x90, data: [1, 90]), ball: ball, time: 2) == 90, "note 1 configurable")
        ball.note = 0; ball.duplicateWindowMS = 5; router.clear()
        check(router.velocity(for: tap, ball: ball, time: 3) == 90, "dedup first note accepted")
        check(router.velocity(for: tap, ball: ball, time: 3.001) == nil, "configured identical duplicate suppressed")
        check(router.velocity(for: MIDIMessage(status: 0x90, data: [0, 91]), ball: ball, time: 3.002) == 91, "different intensity preserved")
        check(router.velocity(for: tap, ball: ball, time: 3.01) == 90, "rapid bounce beyond 5ms preserved")
        var second = ball; second.id = UUID()
        check(router.velocity(for: tap, ball: second, time: 3.011) == 90, "ball dedup independent")
        router.clear()
        check(router.velocity(for: tap, ball: ball, time: 3.012) == 90, "connection reset clears dedup")
        ball.muted = true
        check(router.velocity(for: tap, ball: ball, time: 4) == nil, "muted ball ignored")
    }
    static func settings(_ directory: URL) throws {
        let sounds = try Sound.load(from: directory)
        check(sounds.count == 16, "original catalog complete")
        let ids = Set(sounds.map(\.id))
        var saved = SavedSettings.defaults()
        saved.balls[0].sourceID = 22; saved.balls[1] = saved.balls[0]
        saved.balls[0].gain = 9; saved.balls[0].channel = 30; saved.balls[0].note = -1
        saved.balls[0].duplicateWindowMS = 1000; saved.volume = -1
        saved.balls[0].soundID = "../../private"
        saved.sanitize(soundIDs: ids)
        check(saved.volume == 0 && saved.balls[0].gain == 1, "settings gains clamped")
        check(saved.balls[0].channel == 16 && saved.balls[0].note == 0, "settings note/channel clamped")
        check(saved.balls[0].duplicateWindowMS == 10, "no long cooldown from saved config")
        check(ids.contains(saved.balls[0].soundID), "unknown sound replaced with catalog entry")
        check(saved.balls[1].sourceID == nil, "duplicate input assignment removed")
        check(saved.balls[0].id != saved.balls[1].id, "duplicate card IDs repaired")
        let temporary = FileManager.default.temporaryDirectory.appendingPathComponent("sircus-test-\(UUID())")
        defer { try? FileManager.default.removeItem(at: temporary) }
        let path = temporary.appendingPathComponent("settings.json")
        try saved.write(path)
        let restored = try SavedSettings.read(path, soundIDs: ids)
        check(restored.balls == saved.balls && restored.volume == saved.volume, "atomic settings roundtrip")
        let json = String(data: try Data(contentsOf: path), encoding: .utf8)!
        check(!json.contains("enabled") && !json.contains("token"), "profile cannot restore FX on or credentials")
        let malformed = Data("{\"version\":99,\"volume\":1,\"balls\":[]}".utf8)
        try malformed.write(to: path)
        do { _ = try SavedSettings.read(path, soundIDs: ids); check(false, "future settings must fail") }
        catch { check(try! Data(contentsOf: path) == malformed, "unsupported settings preserved") }
    }
    static func audio(_ directory: URL) throws {
        let sounds = try Sound.load(from: directory)
        let engine = try SoundEngine(sounds: sounds, directory: directory, offline: true)
        check(!engine.enabled, "FX off on construction")
        check(!engine.play("boing", velocity: 127, gain: 1), "disabled rejects notes")
        try engine.enable(); engine.setVolume(1)
        for sound in sounds {
            engine.disable(); try engine.enable()
            check(engine.play(sound.id, velocity: 127, gain: 1), "audition schedules \(sound.id)")
            let peak = try engine.render(frames: 12000)
            check(peak > 0.001 && peak <= 0.053, "audition audible/conservative \(sound.id): \(peak)")
        }
        engine.disable(); try engine.enable()
        for _ in 0..<SoundEngine.voiceCount { engine.play("boing", velocity: 127, gain: 1) }
        let peak = try engine.render(frames: 4096)
        check(peak > 0.05 && peak < 0.85, "16 overlapping voices below clipping: \(peak)")
        engine.disable()
        check(try! engine.render(frames: 4800) < 0.000001, "FX off silences active voices and tails in actual graph")
        try engine.enable()
        check(try! engine.render(frames: 4800) < 0.000001, "reenable does not resurrect voices")
        engine.play("transport", velocity: 127, gain: 1)
        check(try! engine.render(frames: 2400) > 0.001, "long active sound starts")
        engine.disable()
        check(try! engine.render(frames: 4800) < 0.000001, "panic silences long sound")
        try engine.enable(); engine.setVolume(0)
        engine.play("boing", velocity: 127, gain: 1)
        check(try! engine.render(frames: 4096) < 0.000001, "zero master volume")
        engine.disable(); engine.setVolume(1); try engine.enable()
        engine.play("boing", velocity: 127, gain: 1)
        let loud = try engine.render(frames: 4096)
        engine.disable(); try engine.enable(); engine.play("boing", velocity: 32, gain: 0.5)
        let soft = try engine.render(frames: 4096)
        check(soft > 0 && soft < loud * 0.2, "velocity and per-ball gain affect rendered loudness (soft \(soft), loud \(loud))")
        engine.close()
    }
    static func coreMIDI() throws {
        // Isolated synthetic sources exist only in this test binary; never broadcast to hardware.
        var client = MIDIClientRef(); var first = MIDIEndpointRef(); var second = MIDIEndpointRef()
        check(MIDIClientCreate("Sircus test sender" as CFString, nil, nil, &client) == noErr, "test MIDI client")
        defer { if first != 0 { MIDIEndpointDispose(first) }; MIDIEndpointDispose(second); MIDIClientDispose(client) }
        let prefix = "Sircus test \(UUID())"
        check(MIDISourceCreate(client, "\(prefix) A" as CFString, &first) == noErr, "test source A")
        check(MIDISourceCreate(client, "\(prefix) B" as CFString, &second) == noErr, "test source B")
        func uid(_ ep: MIDIEndpointRef) -> Int32 { var id: Int32 = 0; MIDIObjectGetIntegerProperty(ep, kMIDIPropertyUniqueID, &id); return id }
        let aid = uid(first); let bid = uid(second)
        let excluded = MIDIInputs(); try excluded.start(); excluded.refresh()
        check(!excluded.inputs.contains(where: { $0.id == aid || $0.id == bid }), "shipping input filter excludes virtual ports")
        excluded.close()
        let reader = MIDIInputs(); reader.allowedVirtualTestSources = ["\(prefix) A", "\(prefix) B"]
        var events: [(Int32, MIDIMessage)] = []; var changes = 0; var connected = Set<Int32>()
        reader.onMessage = { id, message, _ in events.append((id, message)) }
        reader.onConnectionChange = { changes += 1 }
        reader.onInputs = { _, ids in connected = ids }
        try reader.start(); reader.select([aid, bid]); spin(0.1)
        check(connected == [aid, bid], "two sources connected concurrently")
        func send(_ endpoint: MIDIEndpointRef, _ bytes: [UInt8]) {
            let raw = UnsafeMutableRawPointer.allocate(byteCount: 1024, alignment: 16); defer { raw.deallocate() }
            let list = raw.assumingMemoryBound(to: MIDIPacketList.self)
            let packet = MIDIPacketListInit(list)
            bytes.withUnsafeBufferPointer { data in _ = MIDIPacketListAdd(list, 1024, packet, 0, data.count, data.baseAddress!) }
            check(MIDIReceived(endpoint, list) == noErr, "synthetic packet delivered")
        }
        send(first, [0x90, 0, 90]); send(second, [0x91, 1, 70]); spin(0.1)
        check(events.contains(where: { $0.0 == aid && $0.1.channel == 1 }) && events.contains(where: { $0.0 == bid && $0.1.channel == 2 }), "CoreMIDI callback preserves source identity")
        let count = events.count
        send(first, [0x90, 0, 80, 0, 81, 0, 82, 0, 83]); spin(0.1)
        check(events.count == count + 4, "four fast bounces through real CoreMIDI")
        let before = changes
        MIDIEndpointDispose(first); first = 0; spin(0.1); reader.refresh()
        check(connected == [bid] && changes > before, "disconnection detected without disturbing second input")
        check(MIDISourceCreate(client, "\(prefix) A" as CFString, &first) == noErr, "recreated source")
        check(MIDIObjectSetIntegerProperty(first, kMIDIPropertyUniqueID, aid) == noErr, "restore source identity")
        spin(0.1); reader.refresh()
        check(connected == [aid, bid], "source reconnect detected")
        let post = events.count
        send(first, [0, 80]); spin(0.1)
        check(events.count == post, "reconnect cleared running status")
        send(first, [0x90, 0, 95]); spin(0.1)
        check(events.count == post + 1, "reconnected source receives new note")
        reader.close()
    }
}
