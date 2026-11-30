import Foundation
import CoreMIDI

struct MIDIInput: Identifiable, Equatable {
    let id: Int32
    let name: String
    let endpoint: MIDIEndpointRef
    let online: Bool
}

/// CoreMIDI input only. No output ports or virtual sources exist in the app.
final class MIDIInputs {
    private var client = MIDIClientRef()
    private var port = MIDIPortRef()
    private var timer: Timer?
    private var wanted = Set<Int32>()
    private var connections: [Int32: (endpoint: MIDIEndpointRef, token: Int)] = [:]
    private var decoders: [Int32: MIDIStreamDecoder] = [:]
    private var nextToken = 1
    private(set) var inputs: [MIDIInput] = []
    // Passive input observation makes unassigned physical balls identifiable.
    // Playback remains restricted to the app's explicitly assigned ball cards.
    var observeAllPhysicalInputs = false
    var onInputs: (([MIDIInput], Set<Int32>) -> Void)?
    var onConnectionChange: (() -> Void)?
    var onMessage: ((Int32, MIDIMessage, Double) -> Void)?
    var onError: ((String) -> Void)?
    #if TESTING
    var allowedVirtualTestSources = Set<String>()
    #endif

    func start() throws {
        guard client == 0 else { return }
        let status = MIDIClientCreateWithBlock("Sircus Standalone" as CFString, &client) { [weak self] _ in
            DispatchQueue.main.async { self?.refresh() }
        }
        guard status == noErr else { throw AudioError.unavailable("CoreMIDI client error \(status)") }
        let inputStatus = MIDIInputPortCreateWithBlock(client, "Ball inputs" as CFString, &port) { [weak self] list, context in
            let token = Int(bitPattern: context)
            var packet = UnsafeRawPointer(list).advanced(by: MemoryLayout<MIDIPacketList>.offset(of: \.packet)!).assumingMemoryBound(to: MIDIPacket.self)
            var batches: [[UInt8]] = []
            for _ in 0..<list.pointee.numPackets {
                let data = UnsafeRawPointer(packet).advanced(by: MemoryLayout<MIDIPacket>.offset(of: \.data)!).assumingMemoryBound(to: UInt8.self)
                batches.append(Array(UnsafeBufferPointer(start: data, count: Int(packet.pointee.length))))
                packet = UnsafePointer(MIDIPacketNext(packet))
            }
            let time = ProcessInfo.processInfo.systemUptime
            DispatchQueue.main.async {
                guard let self, let id = self.connections.first(where: { $0.value.token == token })?.key else { return }
                for batch in batches {
                    var decoder = self.decoders[id] ?? MIDIStreamDecoder()
                    let messages = decoder.feed(batch); self.decoders[id] = decoder
                    for message in messages { self.onMessage?(id, message, time) }
                }
            }
        }
        guard inputStatus == noErr else {
            MIDIClientDispose(client); client = 0
            throw AudioError.unavailable("CoreMIDI input error \(inputStatus)")
        }
        refresh()
        timer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in self?.refresh() }
    }
    func select(_ ids: Set<Int32>) {
        guard wanted != ids else { return }
        wanted = ids; refresh()
    }
    private func property(_ object: MIDIObjectRef, _ key: CFString) -> String {
        var value: Unmanaged<CFString>?
        guard MIDIObjectGetStringProperty(object, key, &value) == noErr, let value else { return "" }
        return value.takeRetainedValue() as String
    }
    func refresh() {
        guard port != 0 else { return }
        var discovered: [MIDIInput] = []
        for index in 0..<MIDIGetNumberOfSources() {
            let endpoint = MIDIGetSource(index)
            var entity = MIDIEntityRef(); MIDIEndpointGetEntity(endpoint, &entity)
            let name = property(endpoint, kMIDIPropertyDisplayName)
            var isPhysical = entity != 0
            #if TESTING
            isPhysical = isPhysical || allowedVirtualTestSources.contains(name)
            #endif
            // No IAC / virtual inputs; there is no route back into other audio apps.
            guard isPhysical else { continue }
            var uid: Int32 = 0; var offline: Int32 = 0
            guard MIDIObjectGetIntegerProperty(endpoint, kMIDIPropertyUniqueID, &uid) == noErr, uid != 0 else { continue }
            MIDIObjectGetIntegerProperty(endpoint, kMIDIPropertyOffline, &offline)
            discovered.append(MIDIInput(id: uid, name: name.isEmpty ? "MIDI input" : name, endpoint: endpoint, online: offline == 0))
        }
        discovered.sort { $0.name == $1.name ? $0.id < $1.id : $0.name < $1.name }
        let oldConnections = connections.mapValues(\.endpoint)
        let available = Dictionary(discovered.filter { $0.online && (observeAllPhysicalInputs || wanted.contains($0.id)) }.map { ($0.id, $0.endpoint) }, uniquingKeysWith: { first, _ in first })
        for (id, connection) in connections where available[id] != connection.endpoint {
            MIDIPortDisconnectSource(port, connection.endpoint)
            connections.removeValue(forKey: id); decoders.removeValue(forKey: id)
        }
        for (id, endpoint) in available where connections[id] == nil {
            let token = nextToken; nextToken += 1
            let status = MIDIPortConnectSource(port, endpoint, UnsafeMutableRawPointer(bitPattern: token))
            if status == noErr {
                connections[id] = (endpoint, token); decoders[id] = MIDIStreamDecoder()
            } else { onError?("Could not connect MIDI input \(id): \(status)") }
        }
        let changed = oldConnections != connections.mapValues(\.endpoint)
        if changed { onConnectionChange?() }
        if discovered != inputs || changed {
            inputs = discovered; onInputs?(inputs, Set(connections.keys))
        }
    }
    func close() {
        timer?.invalidate(); timer = nil
        for connection in connections.values { MIDIPortDisconnectSource(port, connection.endpoint) }
        connections.removeAll(); decoders.removeAll()
        if port != 0 { MIDIPortDispose(port); port = 0 }
        if client != 0 { MIDIClientDispose(client); client = 0 }
    }
    deinit { close() }
}
