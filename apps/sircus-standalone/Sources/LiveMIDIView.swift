import SwiftUI

private typealias LiveViewState<Value> = SwiftUI.State<Value>

struct LiveMIDIView: View {
    @ObservedObject var model: AppModel
    @LiveViewState private var selected: Int32? = nil
    @LiveViewState private var showMessages = false
    @LiveViewState private var color: BallColor = .gray
    @LiveViewState private var number = 1
    private let accent = Color(red: 0.54, green: 0.96, blue: 0.77)
    private var source: Int32? { selected ?? model.inputs.first(where: { model.connected.contains($0.id) })?.id }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Connect & label your balls").font(.headline)
                    Text("Move one ball at a time and watch the numbers. Works with FX off; no tap or assignment needed.")
                        .font(.caption).foregroundColor(.secondary)
                }
                Spacer()
                Button("Connect balls…") { model.openMIDISetup() }
            }
            if model.inputs.isEmpty {
                Text("No physical MIDI inputs found. Connect a ball to see its incoming values here.").foregroundColor(.secondary)
            } else {
                Picker("Device", selection: Binding<Int32>(get: { source ?? 0 }, set: { selected = $0 == 0 ? nil : $0; loadLabel() })) {
                    Text("Choose a connected device").tag(Int32(0))
                    if let selected, !model.inputs.contains(where: { $0.id == selected }) { Text("Disconnected [\(selected)]").tag(selected) }
                    ForEach(model.inputs) { input in
                        Text("\(model.inputTitle(input.id))\(model.connected.contains(input.id) ? "" : " · offline")").tag(input.id)
                    }
                }.accessibilityLabel("Live MIDI input")
                if let source {
                    assignment(source)
                    Divider().opacity(0.4)
                    Text("LIVE DEVICE DATA").font(.system(size: 10, weight: .semibold, design: .monospaced)).foregroundColor(.secondary)
                    TimelineView(.periodic(from: .now, by: 0.25)) { _ in
                        readings(source, now: ProcessInfo.processInfo.systemUptime)
                    }
                }
            }
        }.padding(20)
            .background(Color(red: 0.105, green: 0.12, blue: 0.18), in: RoundedRectangle(cornerRadius: 16))
            .onAppear { selectFirstIfNeeded(); loadLabel() }
            .onChange(of: model.connected) { _ in selectFirstIfNeeded() }
    }

    private func selectFirstIfNeeded() {
        if selected == nil { selected = model.inputs.first(where: { model.connected.contains($0.id) })?.id; loadLabel() }
    }

    private func loadLabel() {
        if let source, let ball = model.owner(of: source) { color = ball.color; number = ball.number }
        else { color = .gray; number = firstFreeNumber(.gray) }
    }

    private func firstFreeNumber(_ color: BallColor) -> Int {
        (1...99).first { n in !model.balls.contains { $0.color == color && $0.number == n && $0.sourceID != nil && $0.sourceID != source } } ?? 1
    }

    @ViewBuilder private func assignment(_ source: Int32) -> some View {
        let target = model.balls.first { $0.color == color && $0.number == number }
        let current = model.owner(of: source)
        let occupied = target?.sourceID.map { $0 != source } ?? false
        let unchanged = current?.color == color && current?.number == number
        let label = "\(color.title) \(number)"
        HStack(spacing: 14) {
            Picker("Color", selection: Binding(get: { color }, set: { color = $0; number = firstFreeNumber($0) })) {
                ForEach(BallColor.allCases) { Text($0.title).tag($0) }
            }.frame(maxWidth: 200).accessibilityLabel("Device color")
            Picker("ID", selection: $number) {
                ForEach(1...99, id: \.self) { n in
                    let used = model.balls.contains { $0.color == color && $0.number == n && $0.sourceID != nil && $0.sourceID != source }
                    Text("\(n)\(used ? " · in use" : "")").tag(n).disabled(used)
                }
            }.frame(maxWidth: 120).accessibilityLabel("Device number")
            Spacer()
            Button(unchanged ? "Assigned to \(label)" : current.map { "Move \($0.label) to \(label)" } ?? "Assign \(label)") {
                model.assignInput(source, color: color, number: number)
            }.buttonStyle(.borderedProminent).tint(accent).foregroundColor(.black)
                .disabled(!model.connected.contains(source) || occupied || unchanged || (target == nil && model.balls.count >= BallInventory.maximumCards))
        }
        if occupied {
            Text("\(label) already belongs to another device. Choose another ID.").font(.caption).foregroundColor(.orange)
        } else if let current, !unchanged {
            Text("Saving moves this device from \(current.label) to \(label). \(current.label) will become unassigned.").font(.caption).foregroundColor(.secondary)
        } else {
            Text(unchanged ? "Saved as \(label). Choose its sound below, enable FX, then tap the ball to test." : "Choose the color and number of the ball you just moved, then Assign.")
                .font(.caption).foregroundColor(.secondary)
        }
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
