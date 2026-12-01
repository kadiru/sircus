import SwiftUI
import AppKit

// Explicit property-wrapper alias also builds with CLT SDKs that declare a
// same-named State macro but do not ship the SwiftUI macro compiler plugin.
private typealias ViewState<Value> = SwiftUI.State<Value>

private let ink = Color(red: 0.055, green: 0.065, blue: 0.11)
private let panel = Color(red: 0.105, green: 0.12, blue: 0.18)
private let mint = Color(red: 0.54, green: 0.96, blue: 0.77)
private extension BallColor {
    var tint: Color {
        switch self {
        case .gray: return Color(red: 0.76, green: 0.79, blue: 0.84)
        case .purple: return Color(red: 0.71, green: 0.60, blue: 1)
        case .green: return mint
        case .pink: return Color(red: 1, green: 0.59, blue: 0.78)
        }
    }
}

private struct NumberShortcut: ViewModifier {
    let index: Int
    @ViewBuilder func body(content: Content) -> some View {
        if index < 10 { content.keyboardShortcut(KeyEquivalent(Character(String((index + 1) % 10))), modifiers: []) }
        else { content }
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
}

@main
struct SircusApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) var delegate
    @StateObject private var model = AppModel()
    var body: some Scene {
        Window("Sircus Standalone", id: "main") {
            MainView(model: model)
                .frame(minWidth: 900, minHeight: 660)
                .preferredColorScheme(.dark)
        }
        .defaultSize(width: 1120, height: 820)
        .commands {
            CommandGroup(replacing: .newItem) {}
            CommandMenu("Performance") {
                Button(model.fxEnabled ? "Disable FX" : "Enable FX") { model.setFX(!model.fxEnabled) }
                    .keyboardShortcut("e", modifiers: [.command])
                Button("Audio panic") { model.disable() }.keyboardShortcut(".", modifiers: [.command])
                Button("Audio MIDI Setup…") { model.openMIDISetup() }
            }
        }
    }
}

struct MainView: View {
    @ObservedObject var model: AppModel
    @ViewState private var showMonitor = false
    @ViewState private var showHelp = false
    @ViewState private var focusedBall: UUID? = nil
    var body: some View {
        VStack(spacing: 0) {
            header
            controls
            ScrollView {
                VStack(alignment: .leading, spacing: 22) {
                    LiveMIDIView(model: model)
                    inventory
                    HStack {
                        Text(focusedBall == nil ? "SOUND CARDS" : "SELECTED BALL").font(.system(size: 12, weight: .bold, design: .monospaced)).tracking(2).foregroundColor(.secondary)
                        Spacer()
                        if focusedBall != nil { Button("Show all") { focusedBall = nil } }
                        Button { model.addBall() } label: { Label("Add ball", systemImage: "plus") }.disabled(model.balls.count >= BallInventory.maximumCards)
                    }
                    LazyVGrid(columns: [GridItem(.flexible(), spacing: 18), GridItem(.flexible())], spacing: 18) {
                        ForEach(model.balls.filter { focusedBall == nil || $0.id == focusedBall }) { ball in
                            BallCard(model: model, ball: ball, index: model.balls.firstIndex(where: { $0.id == ball.id }) ?? 0)
                        }
                    }
                    if model.balls.isEmpty {
                        Text("Add a ball to choose its sound. You can test it without a MIDI device.")
                            .foregroundColor(.secondary).padding(30)
                    }
                    HStack(alignment: .top, spacing: 18) {
                        Image(systemName: "hand.tap").font(.title2).foregroundColor(mint)
                        VStack(alignment: .leading, spacing: 5) {
                            Text("A circus in your hands.").font(.headline)
                            Text("Bounce, tap, or drop your ODD Balls by hand. Each mapped tap plays the selected sound; MIDI velocity controls its loudness. Test buttons are synthetic.")
                                .font(.callout).foregroundColor(.secondary).fixedSize(horizontal: false, vertical: true)
                        }
                        Spacer()
                        Button("Connect balls…") { model.openMIDISetup() }
                    }.padding(20).background(panel.opacity(0.5), in: RoundedRectangle(cornerRadius: 16))
                    DisclosureGroup(isExpanded: $showMonitor) {
                        VStack(alignment: .leading, spacing: 5) {
                            HStack {
                                Text("Actual MIDI + labeled test events · CC display limited to 7/sec per input; notes are unfiltered")
                                    .font(.caption).foregroundColor(.secondary)
                                Spacer(); Button("Clear") { model.clearMonitor() }
                            }
                            ScrollView {
                                LazyVStack(alignment: .leading, spacing: 4) {
                                    ForEach(model.events) { line in Text(line.text).font(.system(size: 11, design: .monospaced)).textSelection(.enabled) }
                                }.frame(maxWidth: .infinity, alignment: .leading)
                            }.frame(height: 145)
                        }.padding(.top, 12)
                    } label: { Text("MIDI & event monitor").font(.callout.bold()) }
                }.padding(28)
            }
            HStack {
                Circle().fill(model.fxEnabled ? mint : Color.gray).frame(width: 7, height: 7)
                Text(model.message).font(.caption).lineLimit(2)
                Spacer()
                Text("LOCAL AUDIO · NO ROBOT CONNECTION").font(.system(size: 9, weight: .semibold, design: .monospaced)).foregroundColor(.secondary)
            }.padding(.horizontal, 24).padding(.vertical, 14).background(panel)
        }.background(ink)
        .sheet(isPresented: $showHelp) { help }
        .sheet(isPresented: Binding(get: { model.identification != nil }, set: { if !$0 { model.cancelIdentification() } })) {
            IdentificationView(model: model)
        }
        .onChange(of: model.balls.map(\.id)) { ids in if let focusedBall, !ids.contains(focusedBall) { self.focusedBall = nil } }
    }
    private var inventory: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                VStack(alignment: .leading, spacing: 3) {
                    Text("Your ball set").font(.headline)
                    Text(model.inventorySummary).font(.caption).foregroundColor(.secondary)
                }
                Spacer()
                Text("\(model.balls.filter { $0.sourceID != nil }.count)/\(model.balls.count) assigned · \(model.connected.count) inputs connected").font(.caption).foregroundColor(.secondary)
                Button("Complete 10-ball set") { model.completeInventory() }
            }
            LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 8), count: 5), spacing: 8) {
                ForEach(model.balls) { ball in
                    let tapped = model.lastTap?.sourceID == ball.sourceID && ball.sourceID != nil
                    Button { focusedBall = focusedBall == ball.id ? nil : ball.id } label: {
                        HStack(spacing: 7) {
                            Circle().fill(ball.color.tint).frame(width: 11, height: 11)
                            Text(ball.label).font(.system(size: 12, weight: .semibold))
                            Spacer(minLength: 0)
                            Image(systemName: tapped ? "hand.tap.fill" : ball.sourceID == nil ? "questionmark" : "link")
                                .font(.system(size: 11)).foregroundColor(tapped ? ball.color.tint : .secondary)
                        }.padding(10).background(ball.color.tint.opacity(tapped || focusedBall == ball.id ? 0.19 : 0.05), in: RoundedRectangle(cornerRadius: 9))
                            .overlay(RoundedRectangle(cornerRadius: 9).stroke(ball.color.tint.opacity(tapped || focusedBall == ball.id ? 0.7 : 0.1)))
                    }.buttonStyle(.plain).help("Show \(ball.label)'s sound and identification controls")
                }
            }
            HStack(spacing: 12) {
                Image(systemName: "hand.tap").font(.title2).foregroundColor(model.lastTap.flatMap { model.owner(of: $0.sourceID)?.color.tint } ?? mint)
                VStack(alignment: .leading, spacing: 3) {
                    Text(model.lastTap.map { "Last tap: \(model.owner(of: $0.sourceID)?.label ?? "Unassigned ball")" } ?? "Tap a ball to see its label here")
                        .font(.headline)
                    Text(model.lastTap.map { "\(model.inputTitle($0.sourceID)) · ch \($0.channel), note \($0.note)" } ?? "Choose Identify by tap to connect a color label to a physical ball. FX can stay off.")
                        .font(.caption).foregroundColor(.secondary).lineLimit(2)
                }
                Spacer()
                if let tap = model.lastTap, let ball = model.owner(of: tap.sourceID) {
                    Button("Show \(ball.label)") { focusedBall = ball.id }
                }
                Button("Identify by tap…") {
                    if let id = focusedBall ?? model.balls.first(where: { $0.sourceID == nil })?.id ?? model.balls.first?.id { model.identify(id) }
                }.disabled(model.balls.isEmpty)
            }.padding(15).background(panel, in: RoundedRectangle(cornerRadius: 12))
        }
    }
    private var header: some View {
        HStack(alignment: .center) {
            ZStack {
                RoundedRectangle(cornerRadius: 13).fill(mint).frame(width: 48, height: 48)
                Image(systemName: "sparkles").font(.title).foregroundColor(ink)
            }
            VStack(alignment: .leading, spacing: 2) {
                Text("sircus").font(.system(size: 32, weight: .heavy, design: .rounded))
                Text("STANDALONE / BALL SOUND STUDIO").font(.system(size: 10, weight: .medium, design: .monospaced)).tracking(1.5).foregroundColor(.secondary)
            }
            Spacer()
            Text("Pick a sound. Make a bounce.").font(.callout).foregroundColor(.secondary)
            Button { showHelp = true } label: { Image(systemName: "questionmark.circle").font(.title2) }.buttonStyle(.plain).help("Connection and recording instructions")
        }.padding(.horizontal, 28).padding(.vertical, 22)
    }
    private var controls: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 24) {
                Toggle(isOn: Binding(get: { model.fxEnabled }, set: model.setFX)) {
                    Text(model.fxEnabled ? "FX ON" : "FX OFF").font(.system(.headline, design: .monospaced)).frame(width: 68, alignment: .leading)
                }.toggleStyle(.switch).tint(mint).disabled(!model.audioReady).fixedSize()
                Divider().frame(height: 30)
                Image(systemName: "speaker.wave.2").foregroundColor(.secondary)
                Slider(value: Binding(get: { model.volume }, set: model.setVolume), in: 0...1).tint(mint).frame(maxWidth: 240).accessibilityLabel("Master volume")
                Text("\(Int(model.volume * 100))%").font(.system(.callout, design: .monospaced)).frame(width: 45)
                Spacer()
                Button { model.disable() } label: { Label("Mute all", systemImage: "speaker.slash.fill").padding(.horizontal, 12).padding(.vertical, 5) }
                    .tint(.red).keyboardShortcut(.escape, modifiers: []).help("Immediately stop all app sounds. Audio only.")
            }
            if let error = model.error { Text(error).font(.caption).foregroundColor(.orange).textSelection(.enabled) }
        }.padding(.horizontal, 28).padding(.vertical, 16).background(panel)
    }
    private var help: some View {
        VStack(alignment: .leading, spacing: 18) {
            Text("Ready for a hands-on performance").font(.title2.bold())
            Text("1. Press Connect balls to open Audio MIDI Setup. Choose Window → Show MIDI Studio, then MIDI Studio → Open Bluetooth Configuration. Wake each ODD Ball and connect it separately.")
            Text("2. Choose Identify by tap, select a label such as Purple 1, and tap that physical ball once. Confirm the detected input. Repeat for Gray 1–5, Purple 1–2, Green 1–2 and Pink 1. Identification keeps FX off.")
            Text("3. Tap an assigned ball: its color label lights up even with sound off. Click its label to see its sound card and choose a sound. Enable FX to play. Labels are yours; Bluetooth names are not automatically renamed.")
            Text("No ball yet? Enable FX and use Test bounce or Rapid ×4. Keys 1–9 and 0 test the first ten cards; Escape mutes all audio. Test buttons never identify physical balls.")
            Text("For filming: use your phone to record the balls and the Mac’s speakers. macOS screen recording does not automatically capture this app’s internal audio. This app does not record video or microphone audio.")
            Text("Keep other MIDI instruments or Ghost Booth from monitoring these same inputs during the performance, or they can produce duplicate sounds outside this app’s mute control. This app never routes MIDI to Logic.")
            Text("This is a hand-play instrument. Notes do not establish a board hit, bucket capture, or robot event.").foregroundColor(.secondary)
            HStack { Spacer(); Button("Got it") { showHelp = false }.keyboardShortcut(.defaultAction) }
        }.font(.callout).padding(28).frame(width: 610)
    }
}

struct BallCard: View {
    @ObservedObject var model: AppModel
    let ball: BallSettings
    let index: Int
    @ViewState private var expanded = false
    @ViewState private var pulse = false
    private var color: Color { ball.color.tint }
    private var isConnected: Bool { ball.sourceID.map { model.connected.contains($0) } ?? false }
    private func binding<T>(_ key: WritableKeyPath<BallSettings, T>) -> Binding<T> {
        Binding(get: { ball[keyPath: key] }, set: { value in model.update(ball.id) { $0[keyPath: key] = value } })
    }
    var body: some View {
        VStack(alignment: .leading, spacing: 17) {
            HStack(spacing: 14) {
                ZStack {
                    Circle().fill(color.opacity(0.12)).frame(width: 60, height: 60)
                    Circle().fill(LinearGradient(colors: [color, color.opacity(0.5)], startPoint: .topLeading, endPoint: .bottomTrailing)).frame(width: 37, height: 37)
                    Text("\(ball.number)").font(.system(.headline, design: .rounded)).foregroundColor(ink)
                }.scaleEffect(pulse ? 1.15 : 1)
                    .onChange(of: model.hits[ball.id]) { _ in
                        withAnimation(.easeOut(duration: 0.07)) { pulse = true }
                        DispatchQueue.main.asyncAfter(deadline: .now() + 0.09) { withAnimation(.easeOut(duration: 0.2)) { pulse = false } }
                    }
                    .onChange(of: model.tapCounts[ball.id]) { _ in
                        withAnimation(.easeOut(duration: 0.07)) { pulse = true }
                        DispatchQueue.main.asyncAfter(deadline: .now() + 0.09) { withAnimation(.easeOut(duration: 0.2)) { pulse = false } }
                    }
                VStack(alignment: .leading, spacing: 4) {
                    Text(ball.label).font(.system(size: 20, weight: .bold, design: .rounded))
                    TextField("Nickname (optional)", text: binding(\.name)).textFieldStyle(.plain).font(.caption).accessibilityLabel("\(ball.label) nickname")
                    Text(ball.sourceID == nil ? "UNASSIGNED · identify this ball by tap" : isConnected ? "CONNECTED · \(model.tapCounts[ball.id, default: 0]) taps seen" : "DISCONNECTED · waiting for MIDI")
                        .font(.system(size: 9, weight: .medium, design: .monospaced)).foregroundColor(isConnected ? color : .secondary)
                }
                Spacer(minLength: 0)
                Button { model.removeBall(ball.id) } label: { Image(systemName: "xmark") }.buttonStyle(.plain).foregroundColor(.secondary).help("Remove this ball")
            }
            Button { model.identify(ball.id) } label: { Label("Identify \(ball.label) by tap", systemImage: "hand.tap") }
                .tint(color)
            VStack(alignment: .leading, spacing: 7) {
                Text("SOUND").font(.system(size: 10, weight: .bold, design: .monospaced)).foregroundColor(color).tracking(1)
                Picker("Sound", selection: binding(\.soundID)) {
                    ForEach(model.sounds) { sound in Text("\(sound.family) · \(sound.title)").tag(sound.id) }
                }.labelsHidden().controlSize(.large).accessibilityLabel("\(ball.label) sound")
            }
            Picker("Input", selection: Binding<Int32>(get: { ball.sourceID ?? 0 }, set: { value in model.update(ball.id) { $0.sourceID = value == 0 ? nil : value } })) {
                Text("None — test buttons only").tag(Int32(0))
                if let id = ball.sourceID, !model.inputs.contains(where: { $0.id == id }) { Text("Unavailable input [\(id)]").tag(id) }
                ForEach(model.inputs) { input in
                    Text("\(model.inputTitle(input.id))\(input.online ? "" : " · offline")").tag(input.id)
                        .disabled(model.balls.contains(where: { $0.id != ball.id && $0.sourceID == input.id }))
                }
            }.font(.caption).accessibilityLabel("\(ball.label) MIDI input")
            HStack {
                Image(systemName: ball.muted ? "speaker.slash" : "speaker.wave.1").foregroundColor(.secondary)
                Slider(value: binding(\.gain), in: 0...1).tint(color).accessibilityLabel("\(ball.label) volume")
                Text("\(Int(ball.gain * 100))%").font(.system(.caption, design: .monospaced)).frame(width: 33)
                Toggle("Mute", isOn: binding(\.muted)).toggleStyle(.checkbox).font(.caption)
            }
            HStack(spacing: 10) {
                Button { model.test(ball.id) } label: { Label("Test bounce", systemImage: "play.fill").frame(maxWidth: .infinity).padding(.vertical, 5) }
                    .buttonStyle(.borderedProminent).tint(color).foregroundColor(ink)
                    .modifier(NumberShortcut(index: index))
                Button("Rapid ×4") { model.test(ball.id, rapid: true) }.padding(.vertical, 5)
            }.disabled(!model.fxEnabled || ball.muted)
            DisclosureGroup(isExpanded: $expanded) {
                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        Picker("Color", selection: Binding(get: { ball.color }, set: { model.changeColor(ball.id, to: $0) })) {
                            ForEach(BallColor.allCases) { Text($0.title).tag($0) }
                        }
                        Picker("ID", selection: binding(\.number)) {
                            ForEach((1...99).filter { n in !model.balls.contains(where: { $0.id != ball.id && $0.color == ball.color && $0.number == n }) }, id: \.self) { Text(String($0)).tag($0) }
                        }.frame(maxWidth: 115)
                    }.font(.caption)
                    HStack {
                        Stepper("Ch \(ball.channel)", value: binding(\.channel), in: 1...16)
                        Stepper("Note \(ball.note)", value: binding(\.note), in: 0...127)
                    }.font(.caption)
                    HStack {
                        Button(model.learning == ball.id ? "Cancel learning" : "Learn next tap") { model.learn(ball.id) }.disabled(!isConnected)
                        Text(model.learning == ball.id ? "Tap this ball once…" : "FX turns off while learning").font(.caption2).foregroundColor(.secondary)
                    }
                    Picker("Duplicate filter", selection: binding(\.duplicateWindowMS)) {
                        Text("Off — preserve every bounce").tag(0.0)
                        Text("2 ms identical messages").tag(2.0)
                        Text("5 ms identical messages").tag(5.0)
                        Text("10 ms identical messages").tag(10.0)
                    }.font(.caption)
                    Text(model.lastMIDI[ball.id] ?? "No MIDI messages received for this card yet.").font(.system(size: 10, design: .monospaced)).foregroundColor(.secondary)
                }.padding(.top, 12)
            } label: { Text("Label & tap settings · ch \(ball.channel), note \(ball.note)").font(.caption).foregroundColor(.secondary) }
        }.padding(22).background(panel, in: RoundedRectangle(cornerRadius: 20))
            .overlay(RoundedRectangle(cornerRadius: 20).stroke(color.opacity(model.fxEnabled && !ball.muted ? 0.35 : 0.08), lineWidth: 1))
    }
}

struct IdentificationView: View {
    @ObservedObject var model: AppModel
    var body: some View {
        VStack(alignment: .leading, spacing: 20) {
            HStack {
                Image(systemName: "hand.tap.fill").font(.largeTitle).foregroundColor(mint)
                VStack(alignment: .leading, spacing: 4) {
                    Text("Which ball is this?").font(.title2.bold())
                    Text("SILENT IDENTIFICATION · FX OFF").font(.system(size: 10, weight: .bold, design: .monospaced)).foregroundColor(mint)
                }
            }
            if let session = model.identification, let ball = model.balls.first(where: { $0.id == session.targetID }) {
                Picker("Label this physical ball", selection: Binding(get: { session.targetID }, set: model.identify)) {
                    ForEach(model.balls) { Text($0.label).tag($0.id) }
                }.controlSize(.large)
                Text("Tap \(ball.label) once. Keep the other balls still.").font(.headline).foregroundColor(ball.color.tint)
                if model.connected.isEmpty {
                    Text("No MIDI inputs are connected. Connect the balls in Audio MIDI Setup first, then reopen Identify by tap.").foregroundColor(.orange)
                    Button("Connect balls…") { model.openMIDISetup() }
                } else if session.ambiguous {
                    Text("Taps arrived from more than one input. Nothing was changed. Retry with just one ball.").foregroundColor(.orange)
                } else if let tap = session.candidate {
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Tap detected").font(.headline)
                        Text(model.inputTitle(tap.sourceID)).textSelection(.enabled)
                        Text("Channel \(tap.channel) · note \(tap.note) · velocity \(tap.velocity)").font(.caption).foregroundColor(.secondary)
                        if let owner = model.owner(of: tap.sourceID), owner.id != ball.id {
                            Text("This input currently belongs to \(owner.label). Confirming will move it to \(ball.label), leaving \(owner.label) unassigned.").foregroundColor(.orange)
                        }
                    }.padding(16).frame(maxWidth: .infinity, alignment: .leading).background(panel, in: RoundedRectangle(cornerRadius: 12))
                } else {
                    Text("Listening to all connected physical MIDI inputs…").foregroundColor(.secondary)
                    Text("A tap identifies the input; you choose its color and number. CC movement messages are ignored. Listening ends after 30 seconds.").font(.caption).foregroundColor(.secondary)
                }
                HStack {
                    Button("Cancel") { model.cancelIdentification() }.keyboardShortcut(.cancelAction)
                    Button("Retry tap") { model.identify(ball.id) }
                    Spacer()
                    Button(confirmLabel(session, ball)) { model.confirmIdentification() }
                        .buttonStyle(.borderedProminent).tint(ball.color.tint).foregroundColor(ink)
                        .disabled(session.candidate == nil || session.ambiguous)
                }
            }
        }.padding(28).frame(width: 570).background(ink).preferredColorScheme(.dark)
    }
    private func confirmLabel(_ session: IdentificationSession, _ ball: BallSettings) -> String {
        if let tap = session.candidate, let owner = model.owner(of: tap.sourceID), owner.id != ball.id { return "Move input to \(ball.label)" }
        return "Assign to \(ball.label)"
    }
}
