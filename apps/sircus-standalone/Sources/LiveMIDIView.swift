import SwiftUI

private typealias LiveViewState<Value> = SwiftUI.State<Value>

struct LiveMIDIView: View {
    @ObservedObject var model: AppModel
    @LiveViewState private var selected: Int32? = nil
    @LiveViewState private var showMessages = false
    private let accent = Color(red: 0.54, green: 0.96, blue: 0.77)
    private var source: Int32? { selected ?? model.inputs.first(where: { model.connected.contains($0.id) })?.id }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Live device data").font(.headline)
                    Text("Move one ball at a time and watch the numbers. Works with FX off; no tap or assignment needed.")
                        .font(.caption).foregroundColor(.secondary)
                }
                Spacer()
                Button("Connect balls…") { model.openMIDISetup() }
            }
            if model.inputs.isEmpty {
                Text("No physical MIDI inputs found. Connect a ball to see its incoming values here.").foregroundColor(.secondary)
            } else {
                Picker("Watch input", selection: Binding<Int32>(get: { source ?? 0 }, set: { selected = $0 == 0 ? nil : $0 })) {
                    Text("Choose a connected device").tag(Int32(0))
                    if let selected, !model.inputs.contains(where: { $0.id == selected }) { Text("Disconnected [\(selected)]").tag(selected) }
                    ForEach(model.inputs) { input in
                        Text("\(model.inputTitle(input.id))\(model.connected.contains(input.id) ? "" : " · offline")").tag(input.id)
                    }
                }.accessibilityLabel("Live MIDI input")
                if let source {
                    TimelineView(.periodic(from: .now, by: 0.25)) { _ in
                        readings(source, now: ProcessInfo.processInfo.systemUptime)
                    }
                }
            }
        }.padding(20)
            .background(Color(red: 0.105, green: 0.12, blue: 0.18), in: RoundedRectangle(cornerRadius: 16))
            .onAppear { selectFirstIfNeeded() }
            .onChange(of: model.connected) { _ in selectFirstIfNeeded() }
    }

    private func selectFirstIfNeeded() {
        if selected == nil { selected = model.inputs.first(where: { model.connected.contains($0.id) })?.id }
    }

    @ViewBuilder private func readings(_ source: Int32, now: Double) -> some View {
        let state = model.liveMIDI[source] ?? LiveMIDISnapshot()
        let online = model.connected.contains(source)
        let recent = state.latest.map { now - $0.time < 0.5 } ?? false
        HStack(spacing: 18) {
            Circle().fill(online && recent ? accent : Color.gray).frame(width: 9, height: 9)
            Text(!online ? "Disconnected" : state.latest.map { "Last message \(age(now - $0.time))" } ?? "Waiting for MIDI…")
                .font(.caption).foregroundColor(.secondary)
            Spacer()
            Text("\(state.messageCount) messages").monospacedDigit()
            Text("\(state.ccChanges) CC value changes").monospacedDigit().foregroundColor(accent)
        }.font(.caption)
        if !state.sortedControls.isEmpty {
            ScrollView {
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 125), spacing: 10)], spacing: 10) {
                    ForEach(state.sortedControls) { entry in
                        control(entry, now: now)
                    }
                }
            }.frame(height: min(180, CGFloat((state.controls.count + 5) / 6) * 84))
        } else {
            Text("No CC values yet. Move or rotate the connected ball; any controller messages it sends will appear here.")
                .font(.caption).foregroundColor(.secondary)
        }
        if let latest = state.latest {
            Text("Latest: \(latest.message.description)   [\(latest.hex)]")
                .font(.system(size: 11, design: .monospaced)).textSelection(.enabled)
        }
        if let note = state.lastNote {
            Text("Last note: \(note.message.description)").font(.system(size: 11, design: .monospaced)).foregroundColor(.secondary)
        }
        DisclosureGroup(isExpanded: $showMessages) {
            VStack(alignment: .leading, spacing: 4) {
                ForEach(state.recent) { row in
                    Text("#\(row.id)  \(row.hex)  · \(row.message.description)")
                        .font(.system(size: 10, design: .monospaced)).textSelection(.enabled)
                }
            }.padding(.top, 8).frame(maxWidth: .infinity, alignment: .leading)
        } label: { Text("Recent MIDI messages").font(.caption) }
        Text("CC = MIDI controller value, 0–127. These are incoming MIDI values, not calibrated acceleration or gyro readings. Repeated messages can arrive while a ball is still.")
            .font(.caption2).foregroundColor(.secondary)
    }

    private func control(_ entry: MIDIControlValue, now: Double) -> some View {
        let changed = entry.changedAt.map { now - $0 < 0.6 } ?? false
        return VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text("CC \(entry.controller)").font(.system(size: 12, weight: .semibold, design: .monospaced))
                Spacer(); Text("ch \(entry.channel)").font(.caption2).foregroundColor(.secondary)
            }
            Text("\(entry.value)").font(.system(size: 22, weight: .semibold, design: .monospaced)).foregroundColor(changed ? accent : .primary)
            ProgressView(value: Double(entry.value), total: 127).tint(accent)
        }.padding(9).background(accent.opacity(changed ? 0.15 : 0.04), in: RoundedRectangle(cornerRadius: 8))
            .accessibilityElement(children: .combine)
    }

    private func age(_ seconds: Double) -> String {
        seconds < 0.5 ? "just now" : String(format: "%.1f s ago", max(0, seconds))
    }
}
