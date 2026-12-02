// Command-line client for the model server
// (python -m haru_mlx.haru_server). Uses the server's
// default card and the voice given with --voice; on exit it prints the reply
// latency and where it went.

import AVFoundation
import Foundation

struct Options {
    var socket = defaultSocket
    var input: String? = nil
    var output: String? = nil
    var bufferMs = 2.0
    var marginMs = 15.0
    var seconds: Double? = nil
    var voice: String? = nil
    var listDevices = false
    var halfDuplex = true
    var guidance: Double? = nil
    var debug = ProcessInfo.processInfo.environment["FLUXIBRI_DEBUG"] == "1"

    static func parse() -> Options {
        var o = Options()
        var args = CommandLine.arguments.dropFirst().makeIterator()
        while let a = args.next() {
            switch a {
            case "--socket": o.socket = args.next()!
            case "--input": o.input = args.next()!
            case "--output": o.output = args.next()!
            case "--buffer-ms": o.bufferMs = Double(args.next()!)!
            case "--margin-ms": o.marginMs = Double(args.next()!)!
            case "--seconds": o.seconds = Double(args.next()!)!
            case "--voice": o.voice = args.next()!
            case "--list-devices": o.listDevices = true
            case "--half-duplex": o.halfDuplex = true
            case "--full-duplex": o.halfDuplex = false
            case "--guidance": o.guidance = Double(args.next()!)
            case "--debug": o.debug = true
            default:
                print("usage: haru-client [--voice FILE] [--socket PATH] [--input NAME] [--output NAME] "
                    + "[--buffer-ms 2] [--margin-ms 15] [--seconds N] [--list-devices] [--half-duplex|--full-duplex] [--guidance 1.5] [--debug]")
                exit(2)
            }
        }
        return o
    }
}

func fail(_ message: String) -> Never {
    FileHandle.standardError.write((message + "\n").data(using: .utf8)!)
    exit(1)
}

/// The terminal view: what you just said (one wrapped line, prefixed ``du:``),
/// Haru's words of the current turn (wrapped, the last four lines), and one
/// status line with the microphone meter. Redrawn in place.
final class LiveView {
    private let lock = NSLock()
    private var userText = ""
    private var reply = ""
    private var status = ""
    private var drawnLines = 0
    private var closed = false
    /// Set when the user starts a turn: the next ASR result and the next model
    /// reply replace whatever is on screen now.
    private var replaceOnNextUser = false
    private var replaceOnNextReply = false
    private let width = 76  // a fixed wrap width: no terminal size without C varargs
    /// Last lines shown for the Günther reply.
    private let replyMaxLines = 4
    /// Lines shown for ``du:``; longer transcripts are cut with ``...``.
    /// Four lines fit a normal kitchen question without hiding its ending.
    private let userMaxLines = 4
    private let userIndent = "    "
    private let replyIndent = "      "

    func setStatus(_ text: String) {
        lock.lock(); defer { lock.unlock() }
        status = text
        draw()
    }

    func append(_ text: String) {
        lock.lock(); defer { lock.unlock() }
        if replaceOnNextReply { reply = ""; replaceOnNextReply = false }
        reply += text
        if reply.count > 2000 { reply = String(reply.suffix(1000)) }
        draw()
    }

    func setUser(_ text: String) {
        lock.lock(); defer { lock.unlock() }
        if replaceOnNextUser { userText = ""; replaceOnNextUser = false }
        userText = text
        draw()
    }

    /// Write one diagnostic line without corrupting the redrawn block.
    /// A bare print() while the cursor sits inside that block makes the next
    /// redraw repeat the transcript (field log 2026-12-02: one sentence
    /// appeared three times and looked like three ASR turns).
    func log(_ text: String) {
        lock.lock(); defer { lock.unlock() }
        guard !closed else { return }
        let up = drawnLines > 0 ? "\u{1B}[\(drawnLines)A" : ""
        write(up + "\r\u{1B}[J" + text + "\n")
        drawnLines = 0
        draw()
    }

    /// A new user turn: the next ASR result and the next model reply replace
    /// what's on screen now.
    func expectNewTurn() {
        lock.lock(); defer { lock.unlock() }
        replaceOnNextUser = true
        replaceOnNextReply = true
    }

    /// Leaves the last drawn block in place and puts the cursor below it.
    func finish() {
        lock.lock(); defer { lock.unlock() }
        draw()
        write("\n")
        closed = true
    }

    private func draw() {
        guard !closed else { return }
        var lines: [String] = []
        if !userText.isEmpty {
            let wrapped = wrap(userText, margin: userIndent.count)
            let truncated = wrapped.count > userMaxLines
            // Long turns should show their END, not their first 72 chars:
            // that is where a clipped word or an unintended second question
            // becomes visible while Günther is still answering it.
            let shown = Array(wrapped.suffix(userMaxLines))
            lines.append("du:" + userIndent + (truncated ? "… " : "") + shown[0])
            for line in shown.dropFirst() { lines.append(userIndent + line) }
        }
        if reply.contains(where: { !$0.isWhitespace }) {
            let wrapped = wrap(reply, margin: replyIndent.count)
            let shown = Array(wrapped.suffix(replyMaxLines))
            lines.append("günther:" + replyIndent + shown[0])
            for line in shown.dropFirst() { lines.append(replyIndent + line) }
        }
        lines.append(status)
        let up = drawnLines > 0 ? "\u{1B}[\(drawnLines)A" : ""
        write(up + "\r\u{1B}[J" + lines.joined(separator: "\n"))
        drawnLines = lines.count - 1
    }

    /// Wraps `text` so each line is at most ``width`` characters, leaving
    /// ``margin`` characters of slack on every line (the caller prepends the
    /// ``du:`` / ``günther:`` prefix to the first line).
    private func wrap(_ text: String, margin: Int) -> [String] {
        let limit = max(1, width - margin)
        var lines: [String] = []
        for paragraph in text.components(separatedBy: "\n") {
            var line = ""
            for ch in paragraph {
                if line.count >= limit { lines.append(line); line = "" }
                line.append(ch)
            }
            lines.append(line)
        }
        return lines
    }

    private func write(_ text: String) {
        FileHandle.standardOutput.write(text.data(using: .utf8)!)
    }
}

let options = Options.parse()
if options.listDevices {
    for d in audioDevices() {
        print("\(d.name): \(d.inputs) in, \(d.outputs) out, \(Int(d.rate)) Hz")
    }
    exit(0)
}
guard let inDevice = findDevice(options.input, input: true) else { fail("no input device \(options.input ?? "")") }
guard let outDevice = findDevice(options.output, input: false) else { fail("no output device \(options.output ?? "")") }
guard let conn = Connection(path: options.socket) else {
    fail("cannot connect to \(options.socket): start the server first (python -m haru_mlx.guenther)")
}

guard let (assetsKind, _) = conn.readMessage(), assetsKind == Message.assets.rawValue else { fail("no assets") }
// The server's default card; the voice of --voice (a path the server reads).
var start: [String: Any] = [:]
if let voice = options.voice { start["reference_path"] = URL(fileURLWithPath: voice).path }
if let guidance = options.guidance { start["guidance_scale"] = guidance }
if options.halfDuplex { start["speak_first"] = false }
conn.sendJSON(.start, start)
// A wedged model worker leaves the handshake hanging with no output at all;
// say so after 45 s instead of looking dead.
let handshake = DispatchSemaphore(value: 0)
Thread.detachNewThread {
    if handshake.wait(timeout: .now() + 45) == .timedOut {
        FileHandle.standardError.write(("server did not answer within 45 s (stuck?); "
            + "stop it with: pkill -f 'haru_mlx.guenther|haru_mlx.haru_server', then start it again\n").data(using: .utf8)!)
        exit(3)
    }
}
guard var (kind, payload) = conn.readMessage() else { fail("server closed") }
handshake.signal()
// A gated server may announce the power verdict before HELLO.
while kind != Message.hello.rawValue {
    if kind == Message.grant.rawValue {
        FileHandle.standardError.write(("fluxibri: " + grantLine(decodeJSON(payload)) + "\n").data(using: .utf8)!)
    } else if kind == Message.error.rawValue {
        fail("server: \(decodeJSON(payload)["message"] ?? "error")")
    }
    guard let next = conn.readMessage() else { fail("server closed") }
    (kind, payload) = next
}
let hello = decodeJSON(payload)
let frameSamples = hello["frame_samples"] as! Int
let stepMs = hello["step_ms"] as! Double

let audio = DuplexAudio(input: inDevice, output: outDevice, bufferMs: options.bufferMs,
                        marginMs: options.marginMs, frameSamples: frameSamples, stepMs: stepMs,
                        onAudio: { conn.sendAudio($0) })
audio.halfDuplex = options.halfDuplex

let done = DispatchSemaphore(value: 0)
let view = LiveView()
Thread.detachNewThread {
    while let (kind, payload) = conn.readMessage() {
        if kind == Message.frame.rawValue {
            let f = decodeFrame(payload)
            audio.gated = false   // the prompt is done: the model is listening
            audio.receive(index: f.index, pcm: f.pcm, step: f.stepSeconds)
        } else if kind == Message.text.rawValue, !audio.suppressesModel {
            view.append(String(decoding: payload, as: UTF8.self))
        } else if kind == Message.transcript.rawValue {
            view.setUser(String(decoding: payload, as: UTF8.self))
        } else if kind == Message.grant.rawValue {
            view.setStatus(grantLine(decodeJSON(payload)))
        } else if kind == Message.error.rawValue {
            let body = decodeJSON(payload)
            if body["reason"] as? String == "power" {
                let message = body["message"] as? String
                    ?? "Die Sonne reicht nicht mehr. Wir sprechen bald weiter."
                view.setUser("Leistung: " + message)
                speakFarewell(message)
            }
            break
        }
    }
    done.signal()
}

/// One line for the power gate's voice verdict, shown as the status line.
func grantLine(_ note: [String: Any]) -> String {
    switch note["state"] as? String {
    case "granted":
        let minutes = max(1, ((note["seconds_left"] as? Int) ?? 0) / 60)
        return "\u{2600} fluxibri: " + String(minutes) + " min Gesprächszeit"
    case "refused", "revoked":
        return "\u{26a0} fluxibri: " + (note["reason"] as? String ?? "kein \"\u{00dc}berschuss\"")
    default:
        return "fluxibri: \(note["state"] ?? "?")"
    }
}

/// An audible end, whenever the power gate revokes the session mid
/// conversation: the client already displays the text; now it says it.
func speakFarewell(_ text: String) {
    let synthesizer = AVSpeechSynthesizer()
    let finished = DispatchSemaphore(value: 0)
    final class Delegate: NSObject, AVSpeechSynthesizerDelegate {
        let finished: DispatchSemaphore
        init(_ finished: DispatchSemaphore) { self.finished = finished }
        func speechSynthesizer(_ s: AVSpeechSynthesizer, didFinish u: AVSpeechUtterance) {
            finished.signal()
        }
        func speechSynthesizer(_ s: AVSpeechSynthesizer, didCancel u: AVSpeechUtterance) {
            finished.signal()
        }
    }
    let delegate = Delegate(finished)
    synthesizer.delegate = delegate
    let utterance = AVSpeechUtterance(string: text)
    utterance.voice = AVSpeechSynthesisVoice(language: "de-DE")
    synthesizer.speak(utterance)
    withExtendedLifetime(delegate) { _ = finished.wait(timeout: .now() + 8) }
}
// ASR is off the audio thread: pull each finished user turn from DuplexAudio
// and send it to the server as a single 0x04 message. Stops when done fires.
Thread.detachNewThread {
    while done.wait(timeout: .now() + 0.05) == .timedOut {
        while let (_, pcm) = audio.takePendingUserUtterance() {
            pcm.withUnsafeBufferPointer { conn.sendUtterance($0) }
        }
    }
}

do { try audio.start() } catch { fail("\(error)") }
FileHandle.standardError.write("""
    Mikrofon: \(inDevice.name) (\(Int(inDevice.rate)) Hz)
    Ausgabe:  \(outDevice.name) (\(Int(outDevice.rate)) Hz) \
    | Puffer: \(String(format: "%.1f/%.1f", audio.inputBufferMs, audio.outputBufferMs)) ms | Gerätelatenz: \(Int(audio.inLatency * 1000))/\(Int(audio.outLatency * 1000)) ms \
    | Takt: \(Int(stepMs)) ms | Vorlauf: \(Int(audio.lead * 1000)) ms | Reserve: \(Int(audio.marginMs)) ms \
    | Modus: \(options.halfDuplex ? "abwechselnd — du sprichst zuerst, Günther antwortet" : "gleichzeitig — Günther und du"). \
    Jetzt sprechen (Ctrl+C beendet).\n\n
    """.data(using: .utf8)!)
// Status: what the client is doing with the audio right now, redrawn 7 times a second.
Thread.detachNewThread {
    var previous = DuplexAudio.TurnState.listening
    while true {
        let meterLength = min(10, Int(audio.inputLevel * 100))
        let meter = "[" + String(repeating: "#", count: meterLength)
            + String(repeating: "-", count: 10 - meterLength) + "]"
        let turn = audio.turn
        if turn == .user && previous != .user {
            view.expectNewTurn()
            // Evidence over guesswork when debugging: every turn open shows
            // its numbers, so "noise opened a turn" or "my voice did not" is
            // visible. The household default keeps the terminal quiet.
            if options.debug { view.log("trigger: \(audio.triggerSnapshot)") }
        }
        previous = turn
        var label: String
        if !options.halfDuplex {
            label = "gleichzeitig: Günther und du"
        } else {
            switch turn {
            case .listening: label = "bereit: sprich, Günther hört zu"
            case .user: label = "du sprichst"
            case .waiting: label = "du bist still, Günther antwortet"
            case .model: label = "Günther spricht (Mikrofon stumm)"
            }
        }
        view.setStatus("● \(label)   Mikrofon \(meter)")
        Thread.sleep(forTimeInterval: 0.15)
    }
}
signal(SIGINT) { _ in done.signal() }
_ = done.wait(timeout: options.seconds.map { .now() + $0 } ?? .distantFuture)
let r = audio.report()  // before stopping: once the input stops, no more frames come
audio.stop()
conn.close()
view.finish()

if r.frames > 0 {
    print(String(format: "\n[latency] %d frames: user frame end (ADC) -> model reply (DAC) p50 %.0f ms, p95 %.0f ms, min %.0f ms, max %.0f ms | underruns %d, caught up %.0f ms",
                 r.frames, r.p50 * 1000, r.p95 * 1000, r.minimum * 1000, r.maximum * 1000,
                 r.underruns, r.caughtUpMs))
    print("[latency] p50 parts: " + r.parts.map { String(format: "%@ %.1f ms", $0.0, $0.1 * 1000) }
        .joined(separator: ", "))
}
