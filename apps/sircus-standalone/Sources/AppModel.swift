import SwiftUI
import AppKit

struct MonitorLine: Identifiable {
    let id = UUID()
    let text: String
}

final class AppModel: ObservableObject {
    @Published private(set) var sounds: [Sound] = []
    @Published private(set) var balls: [BallSettings] = []
    @Published private(set) var inputs: [MIDIInput] = []
    @Published private(set) var connected = Set<Int32>()
    @Published private(set) var fxEnabled = false
    @Published private(set) var volume = 0.6
    @Published private(set) var message = "Choose a sound, enable FX, then press Test bounce."
    @Published private(set) var error: String?
    @Published private(set) var events: [MonitorLine] = []
    @Published private(set) var learning: UUID?
    @Published private(set) var identification: IdentificationSession?
    @Published private(set) var lastTap: TapObservation?
    @Published private(set) var tapCounts: [UUID: Int] = [:]
    @Published private(set) var hits: [UUID: Int] = [:]
    @Published private(set) var lastMIDI: [UUID: String] = [:]
    @Published private(set) var audioReady = false
    @Published private(set) var liveMIDI: [Int32: LiveMIDISnapshot] = [:]
    private var liveStore = LiveMIDIStore()
    private var liveTimer: Timer?
    private let midi = MIDIInputs()
    private var audio: SoundEngine?
    private var router = ImpactRouter()
    private var saveWork: DispatchWorkItem?
    private var generation = 0
    private var lastCC: [Int32: Double] = [:]
    private var settingsWritable = true
    private let settingsURL: URL

    init(resources: URL? = nil, settings: URL? = nil, connectMIDI: Bool = true, offlineAudio: Bool = false) {
        settingsURL = settings ?? FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Sircus Standalone/settings.json")
        do {
            guard let directory = resources ?? Bundle.main.resourceURL?.appendingPathComponent("Sounds") else { throw AudioError.invalidCatalog }
            sounds = try Sound.load(from: directory)
            var saved = SavedSettings.defaults()
            if FileManager.default.fileExists(atPath: settingsURL.path) {
                do {
                    saved = try SavedSettings.read(settingsURL, soundIDs: Set(sounds.map(\.id)))
                    let original = try Data(contentsOf: settingsURL)
                    let metadata = try JSONSerialization.jsonObject(with: original) as? [String: Any]
                    if metadata?["version"] as? Int == 1 {
                        let backup = settingsURL.deletingLastPathComponent().appendingPathComponent("settings-v1-\(UUID()).json")
                        try original.write(to: backup, options: .withoutOverwriting)
                    }
                }
                catch {
                    // Never overwrite a damaged / newer user preset implicitly.
                    settingsWritable = false; self.error = "Settings not loaded: \(error.localizedDescription) Changes will stay in this session."
                }
            }
            balls = saved.balls; volume = saved.volume
            audio = try SoundEngine(sounds: sounds, directory: directory, offline: offlineAudio)
            audio?.setVolume(volume); audioReady = true
            audio?.onRouteChange = { [weak self] in self?.disable("Audio output changed. Check the Mac’s output, then enable FX again.") }
        } catch { self.error = error.localizedDescription }
        midi.observeAllPhysicalInputs = true
        midi.onInputs = { [weak self] inputs, connected in self?.updateInputs(inputs, connected: connected) }
        midi.onConnectionChange = { [weak self] in self?.disable("MIDI connections changed. Check your ball inputs, then enable FX.") }
        midi.onError = { [weak self] error in self?.error = error; self?.disable("MIDI connection error.") }
        midi.onMessage = { [weak self] source, message, time in self?.receive(source: source, midiMessage: message, time: time) }
        do {
            if connectMIDI {
                try midi.start(); syncInputs()
                liveTimer = Timer.scheduledTimer(withTimeInterval: 0.1, repeats: true) { [weak self] _ in self?.publishLiveMIDI() }
            }
        }
        catch { self.error = "\(error.localizedDescription). Test buttons still work." }
        NotificationCenter.default.addObserver(forName: NSApplication.willTerminateNotification, object: nil, queue: .main) { [weak self] _ in self?.close() }
        NSWorkspace.shared.notificationCenter.addObserver(forName: NSWorkspace.willSleepNotification, object: nil, queue: .main) { [weak self] _ in self?.disable("Mac went to sleep. Enable FX after waking.") }
        log("Ready · FX off · local audio only")
    }
    func setFX(_ value: Bool) {
        guard value else { disable("FX off. All voices stopped."); return }
        guard identification == nil else { message = "Finish or cancel identification before enabling FX."; return }
        guard let audio else { return }
        learning = nil; router.clear(); generation += 1
        do { try audio.enable(); fxEnabled = true; message = "FX on · tap a connected ball, or try a test bounce."; log("FX enabled") }
        catch { self.error = error.localizedDescription; disable("Audio could not start.") }
    }
    func disable(_ reason: String = "Audio panic · all voices stopped.") {
        generation += 1; fxEnabled = false; learning = nil; identification = nil; router.clear(); audio?.disable()
        message = reason; log(reason)
    }
    func setVolume(_ value: Double) {
        volume = min(1, max(0, value)); audio?.setVolume(volume); saveSoon()
    }
    func update(_ id: UUID, _ change: (inout BallSettings) -> Void) {
        guard let index = balls.firstIndex(where: { $0.id == id }) else { return }
        let before = balls[index]; change(&balls[index])
        balls[index].sanitize(soundIDs: Set(sounds.map(\.id)))
        if balls.contains(where: { $0.id != id && $0.label == balls[index].label }) {
            balls[index] = before; message = "That color and number already belong to another ball."; return
        }
        if before.sourceID != balls[index].sourceID {
            if let source = balls[index].sourceID, balls.contains(where: { $0.id != id && $0.sourceID == source }) {
                balls[index].sourceID = before.sourceID; message = "That input already belongs to another ball."; return
            }
            disable("Ball input changed. Enable FX when ready."); syncInputs()
        }
        if before.note != balls[index].note || before.channel != balls[index].channel { router.clear() }
        // Muting a card must stop its existing tail too. Global voice flush is deliberate.
        if (!before.muted && balls[index].muted) || (before.gain > 0 && balls[index].gain == 0) {
            audio?.disable()
            if fxEnabled {
                do { try audio?.enable() }
                catch { self.error = error.localizedDescription; disable("Audio could not resume.") }
            }
        }
        saveSoon()
    }
    func addBall() {
        guard balls.count < BallInventory.maximumCards else { return }
        var ball = BallSettings(); ball.number = BallInventory.nextNumber(for: .gray, in: balls)
        balls.append(ball); saveSoon()
    }
    func completeInventory() {
        let added = BallInventory.complete(&balls)
        message = added == 0 ? "Your ten-ball set is already present." : "Added \(added) missing ball labels. Existing assignments are preserved."
        saveSoon()
    }
    func changeColor(_ id: UUID, to color: BallColor) {
        guard let ball = balls.first(where: { $0.id == id }), ball.color != color else { return }
        let number = BallInventory.nextNumber(for: color, in: balls, excluding: id)
        update(id) { $0.color = color; $0.number = number }
    }
    func removeBall(_ id: UUID) {
        disable("Ball removed. Enable FX when ready."); balls.removeAll { $0.id == id }; syncInputs(); saveSoon()
    }
    func learn(_ id: UUID) {
        guard let ball = balls.first(where: { $0.id == id }), let source = ball.sourceID, connected.contains(source) else {
            message = "Choose a connected MIDI input before learning a tap."; return
        }
        if learning == id { learning = nil; message = "Tap learning cancelled."; return }
        disable("Tap \(ball.label) once, without shaking or twisting. FX stays off while learning.")
        learning = id
        let token = generation
        DispatchQueue.main.asyncAfter(deadline: .now() + 15) { [weak self] in
            guard let self, self.learning == id, self.generation == token else { return }; self.learning = nil; self.message = "No note learned. Check Bluetooth MIDI and try again."
        }
    }
    func updateInputs(_ inputs: [MIDIInput], connected: Set<Int32>) {
        if self.connected != connected { disable("MIDI connections changed. Check your inputs, then enable FX or identify a ball.") }
        self.inputs = inputs; self.connected = connected
        liveStore.retain(connected); publishLiveMIDI()
        if let tap = lastTap, !connected.contains(tap.sourceID) { lastTap = nil }
    }
    func owner(of source: Int32) -> BallSettings? { balls.first { $0.sourceID == source } }
    @discardableResult func assignInput(_ source: Int32, color: BallColor, number: Int) -> Bool {
        guard connected.contains(source), (1...99).contains(number) else {
            message = "Choose a connected input and a valid color/ID."; return false
        }
        let target = balls.firstIndex { $0.color == color && $0.number == number }
        if let target, let existing = balls[target].sourceID, existing != source {
            message = "\(balls[target].label) already belongs to another input. Choose a different ID."; return false
        }
        guard target != nil || balls.count < BallInventory.maximumCards else {
            message = "All ball cards are in use. Choose an existing unassigned label."; return false
        }
        // Explicit operator assignment: CC values never choose a color, note or channel.
        disable("Saving ball identity. FX remains off.")
        for i in balls.indices where balls[i].sourceID == source { balls[i].sourceID = nil }
        if let target { balls[target].sourceID = source }
        else {
            var ball = BallSettings(); ball.color = color; ball.number = number; ball.sourceID = source
            balls.append(ball)
        }
        syncInputs(); saveSoon()
        message = "Assigned \(color.title) \(number). Choose its sound below; FX remains off."
        log(message); return true
    }
    var inventorySummary: String {
        BallColor.allCases.map { color in "\(balls.filter { $0.color == color }.count) \(color.rawValue)" }.joined(separator: " · ")
    }
    func inputTitle(_ source: Int32) -> String {
        let name = inputs.first(where: { $0.id == source })?.name ?? "Unavailable input"
        return "\(owner(of: source)?.label ?? "Unassigned") · \(name) [\(source)]"
    }
    func identify(_ id: UUID) {
        guard let ball = balls.first(where: { $0.id == id }) else { return }
        disable("Tap \(ball.label) once. Keep the other balls still. Identification is silent.")
        let session = IdentificationSession(targetID: id, startedAt: ProcessInfo.processInfo.systemUptime)
        identification = session
        DispatchQueue.main.asyncAfter(deadline: .now() + 30) { [weak self] in
            guard let self, self.identification?.id == session.id else { return }
            self.identification = nil; self.message = "Identification timed out. Press Identify by tap to retry."
        }
    }
    func cancelIdentification() {
        guard identification != nil else { return }
        identification = nil; message = "Identification cancelled. FX remains off."
    }
    func confirmIdentification() {
        guard let session = identification,
              let updated = session.assignment(in: balls, connected: connected, now: ProcessInfo.processInfo.systemUptime) else {
            message = "Cannot assign this tap. Retry with one connected ball."; return
        }
        balls = updated; identification = nil; router.clear(); saveSoon()
        message = "Assigned \(balls.first(where: { $0.id == session.targetID })!.label). Tap it again to check the highlight, or identify the next ball."
        log(message)
    }
    func receive(source: Int32, midiMessage: MIDIMessage, time: Double) {
        guard connected.contains(source) else { return }
        liveStore.observe(source: source, message: midiMessage, time: time)
        let ball = owner(of: source)
        var extraNotes = Set(ball.map { [$0.note] } ?? [])
        if let target = identification?.targetID, let targetBall = balls.first(where: { $0.id == target }) { extraNotes.insert(targetBall.note) }
        if let tap = TapObservation.capture(source: source, message: midiMessage, time: time, additionalNotes: extraNotes) {
            lastTap = tap
            if let ball { tapCounts[ball.id, default: 0] += 1 }
            identification?.observe(tap)
        }
        if midiMessage.kind != 0xb0 || time - (lastCC[source] ?? 0) > 0.15 {
            if let ball { lastMIDI[ball.id] = midiMessage.description }
            log("\(ball?.label ?? "Unassigned") [\(source)] · \(midiMessage.description)")
            if midiMessage.kind == 0xb0 { lastCC[source] = time }
        }
        guard identification == nil, let ball else { return }
        if learning == ball.id, midiMessage.isImpactCandidate {
            update(ball.id) { $0.channel = midiMessage.channel; $0.note = Int(midiMessage.data[0]) }
            learning = nil; message = "Learned \(ball.label): channel \(midiMessage.channel), note \(midiMessage.data[0]). Enable FX to play."
            return
        }
        guard fxEnabled, let velocity = router.velocity(for: midiMessage, ball: ball, time: time) else { return }
        play(ball: ball, velocity: velocity, synthetic: false)
    }
    private func play(ball: BallSettings, velocity: Int, synthetic: Bool) {
        guard !ball.muted, audio?.play(ball.soundID, velocity: velocity, gain: ball.gain) == true else { return }
        hits[ball.id, default: 0] += 1
        log("\(synthetic ? "TEST" : "LIVE") · \(ball.label) → \(ball.soundID) · velocity \(velocity)")
    }
    func test(_ id: UUID, rapid: Bool = false) {
        guard fxEnabled else { message = "Enable FX first to hear the test sounds."; return }
        let token = generation
        let velocities: [Int] = rapid ? [100, 70, 90, 60] : [100]
        for index in velocities.indices {
            let velocity = velocities[index]
            DispatchQueue.main.asyncAfter(deadline: .now() + Double(index) * 0.075) { [weak self] in
                guard let self, self.fxEnabled, token == self.generation,
                      let ball = self.balls.first(where: { $0.id == id }) else { return }
                self.play(ball: ball, velocity: velocity, synthetic: true)
            }
        }
    }
    func openMIDISetup() { NSWorkspace.shared.open(URL(fileURLWithPath: "/System/Applications/Utilities/Audio MIDI Setup.app")) }
    func clearMonitor() { events.removeAll() }
    func publishLiveMIDI() {
        if let update = liveStore.takeUpdate() { liveMIDI = update }
    }
    private func syncInputs() { midi.select(Set(balls.compactMap(\.sourceID))) }
    private func log(_ text: String) {
        events.insert(MonitorLine(text: text), at: 0)
        if events.count > 100 { events.removeLast(events.count - 100) }
    }
    private func saveSoon() {
        saveWork?.cancel()
        let work = DispatchWorkItem { [weak self] in self?.save() }; saveWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.35, execute: work)
    }
    private func save() {
        guard settingsWritable else { return }
        do { try SavedSettings(version: SavedSettings.currentVersion, volume: volume, balls: balls).write(settingsURL) }
        catch { self.error = "Could not save settings: \(error.localizedDescription)" }
    }
    func close() { liveTimer?.invalidate(); liveTimer = nil; saveWork?.cancel(); save(); audio?.close(); midi.close() }
}
