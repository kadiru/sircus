import Foundation
import AVFoundation
import Accelerate

/// In-process sampler: no network, MIDI output, plugins, or robot dependencies.
/// All methods are called on the main thread. AVAudioEngine owns its render thread.
final class SoundEngine {
    static let voiceCount = 16
    private let engine = AVAudioEngine()
    private let master = AVAudioMixerNode()
    private var players: [AVAudioPlayerNode] = []
    private var buffers: [String: AVAudioPCMBuffer] = [:]
    private var next = 0
    private var observer: NSObjectProtocol?
    private(set) var enabled = false
    private(set) var volume: Float = 0.6
    private let offline: Bool
    var onRouteChange: (() -> Void)?

    init(sounds: [Sound], directory: URL, offline: Bool = false) throws {
        self.offline = offline
        let format = AVAudioFormat(standardFormatWithSampleRate: 48000, channels: 1)!
        engine.attach(master)
        engine.connect(master, to: engine.mainMixerNode, format: format)
        for _ in 0..<Self.voiceCount {
            let player = AVAudioPlayerNode(); engine.attach(player)
            engine.connect(player, to: master, format: format); players.append(player)
        }
        for sound in sounds {
            let file = try AVAudioFile(forReading: directory.appendingPathComponent(sound.file))
            guard file.length > 0, file.length <= 48000 * 10,
                  file.processingFormat.sampleRate == 48000, file.processingFormat.channelCount == 1,
                  let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length)) else {
                throw AudioError.invalidAsset(sound.file)
            }
            try file.read(into: buffer)
            guard let samples = buffer.floatChannelData?[0] else { throw AudioError.invalidAsset(sound.file) }
            // All bundled originals peak <=0.20. 16 voices * .21 * .25 <=.84.
            for i in 0..<Int(buffer.frameLength) {
                if !samples[i].isFinite || abs(samples[i]) > 0.21 { throw AudioError.invalidAsset(sound.file) }
            }
            buffers[sound.id] = buffer
        }
        master.outputVolume = 0
        if offline { try engine.enableManualRenderingMode(.offline, format: format, maximumFrameCount: 1024) }
        else {
            observer = NotificationCenter.default.addObserver(forName: .AVAudioEngineConfigurationChange, object: engine, queue: .main) { [weak self] _ in
                guard let self else { return }
                self.disable(); self.engine.stop(); self.onRouteChange?()
            }
        }
    }
    func enable() throws {
        if !engine.isRunning { try engine.start() }
        enabled = true; applyGain()
    }
    func setVolume(_ value: Double) {
        volume = Float(value.isFinite ? min(1, max(0, value)) : 0); applyGain()
        // Mixers ramp gain changes. Flush voices at zero instead of allowing a
        // newly scheduled note to leak into that short ramp.
        if volume == 0 { for player in players { player.stop(); player.reset() } }
    }
    private func applyGain() { master.outputVolume = enabled ? volume * 0.25 : 0 }
    func disable() {
        enabled = false; master.outputVolume = 0
        for player in players { player.stop(); player.reset() }
    }
    @discardableResult func play(_ soundID: String, velocity: Int, gain: Double) -> Bool {
        guard enabled, volume > 0, gain.isFinite, gain > 0, engine.isRunning,
              velocity > 0, let buffer = buffers[soundID] else { return false }
        let player = players[next]; next = (next + 1) % players.count
        player.stop(); player.reset()
        // Player volume changes ramp from the previous voice's gain. Scale a
        // private scheduled buffer so even the attack has the requested velocity.
        guard let scaled = AVAudioPCMBuffer(pcmFormat: buffer.format, frameCapacity: buffer.frameLength) else { return false }
        scaled.frameLength = buffer.frameLength
        var amplitude = Float(min(127, velocity)) / 127 * Float(min(1, gain))
        vDSP_vsmul(buffer.floatChannelData![0], 1, &amplitude, scaled.floatChannelData![0], 1, vDSP_Length(buffer.frameLength))
        player.scheduleBuffer(scaled, at: nil, options: [], completionHandler: nil); player.play()
        return true
    }
    func close() { disable(); engine.stop() }
    deinit { if let observer { NotificationCenter.default.removeObserver(observer) }; engine.stop() }

    #if TESTING
    /// Exercises the same graph without sending test sounds to a speaker.
    func render(frames: Int) throws -> Float {
        precondition(offline)
        let buffer = AVAudioPCMBuffer(pcmFormat: engine.manualRenderingFormat, frameCapacity: 1024)!
        var remaining = frames; var peak: Float = 0; var attempts = 0
        while remaining > 0 {
            attempts += 1
            guard attempts < frames + 100 else { throw AudioError.unavailable("Offline renderer stalled") }
            let count = AVAudioFrameCount(min(1024, remaining))
            let status = try engine.renderOffline(count, to: buffer)
            if status == .cannotDoInCurrentContext { continue }
            guard status == .success else { throw AudioError.unavailable("Offline render failed: \(status)") }
            for i in 0..<Int(buffer.frameLength) { peak = max(peak, abs(buffer.floatChannelData![0][i])) }
            remaining -= Int(count)
        }
        return peak
    }
    #endif
}
