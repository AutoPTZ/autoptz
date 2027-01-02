import CoreMediaIO
import Foundation

private let duration = CMTime(value: 1, timescale: 30)
// Only the control endpoint exists at startup. It has no capture stream.
private let managerID = UUID(uuidString: "13B61FD0-102C-4E91-AE05-D11000000000")!
private let requestKey = CMIOExtensionProperty(rawValue: "4cc_apcm_glob_0000")

private func streamID(_ id: UUID, _ input: Bool) -> UUID {
    var bytes = id.uuid
    bytes.0 = input ? 0x15 : 0x14
    return UUID(uuid: bytes)
}

private final class VideoStream: NSObject, CMIOExtensionStreamSource {
    unowned let camera: Camera
    let formats: [CMIOExtensionStreamFormat]
    let input: Bool
    var stream: CMIOExtensionStream!
    var writer: CMIOExtensionClient?

    init(_ camera: Camera, input: Bool) {
        self.camera = camera
        self.input = input
        formats = [CMIOExtensionStreamFormat(formatDescription: camera.format,
            maxFrameDuration: duration, minFrameDuration: duration, validFrameDurations: nil)]
        super.init()
        stream = CMIOExtensionStream(localizedName: input ? "AutoPTZ input" : "Video",
            streamID: streamID(camera.id, input), direction: input ? .sink : .source,
            clockType: .hostTime, source: self)
    }

    var availableProperties: Set<CMIOExtensionProperty> {
        var keys: Set<CMIOExtensionProperty> = [.streamActiveFormatIndex, .streamFrameDuration]
        if input { keys.formUnion([.streamSinkBufferQueueSize, .streamSinkBuffersRequiredForStartup]) }
        return keys
    }
    func streamProperties(forProperties properties: Set<CMIOExtensionProperty>) throws -> CMIOExtensionStreamProperties {
        let p = CMIOExtensionStreamProperties(dictionary: [:])
        p.activeFormatIndex = 0
        p.frameDuration = duration
        if input {
            p.sinkBufferQueueSize = 1
            p.sinkBuffersRequiredForStartup = 1
        }
        return p
    }
    func setStreamProperties(_ properties: CMIOExtensionStreamProperties) throws {}
    func authorizedToStartStream(for client: CMIOExtensionClient) -> Bool {
        if !input { return true }
        guard camera.id != managerID, writer == nil else { return false }
        writer = client
        return true
    }
    func startStream() throws {
        if input { camera.writing = true } else { camera.readers += 1 }
        camera.update()
    }
    func stopStream() throws {
        if input {
            writer = nil
            camera.writing = false
            camera.pending = false
            camera.generation &+= 1
            camera.retire?()
        } else { camera.readers = max(0, camera.readers - 1) }
        camera.update()
    }
}

private final class Camera: NSObject, CMIOExtensionDeviceSource {
    let format: CMVideoFormatDescription
    var device: CMIOExtensionDevice!
    var source: VideoStream!
    var sink: VideoStream!
    var readers = 0
    var writing = false
    var pending = false
    var generation = 0
    private var timer: DispatchSourceTimer?
    private var lastFrame: UInt64 = 0
    private var lastBlank: UInt64 = 0
    private var black: CVPixelBuffer?

    let id: UUID
    var request: ((String) throws -> Void)?
    var retire: (() -> Void)?

    init(id: UUID, name: String) throws {
        self.id = id
        var description: CMVideoFormatDescription?
        CMVideoFormatDescriptionCreate(allocator: nil, codecType: kCVPixelFormatType_32BGRA,
            width: 1280, height: 720, extensions: nil, formatDescriptionOut: &description)
        guard let description else { throw CocoaError(.coderInvalidValue) }
        format = description
        super.init()
        device = CMIOExtensionDevice(localizedName: name,
            deviceID: id, legacyDeviceID: nil, source: self)
        if id != managerID {
            source = VideoStream(self, input: false)
            try device.addStream(source.stream)
        }
        sink = VideoStream(self, input: true)
        try device.addStream(sink.stream)
    }
    var availableProperties: Set<CMIOExtensionProperty> {
        var keys: Set<CMIOExtensionProperty> = [.deviceTransportType, .deviceModel]
        if id == managerID { keys.insert(requestKey) }
        return keys
    }
    func deviceProperties(forProperties properties: Set<CMIOExtensionProperty>) throws -> CMIOExtensionDeviceProperties {
        let p = CMIOExtensionDeviceProperties(dictionary: [:])
        p.transportType = 0x76697274 // 'virt'
        p.model = "AutoPTZ"
        if id == managerID && properties.contains(requestKey) {
            p.setPropertyState(CMIOExtensionPropertyState(value: "" as NSString), forProperty: requestKey)
        }
        return p
    }
    func setDeviceProperties(_ properties: CMIOExtensionDeviceProperties) throws {
        if let command = properties.propertiesDictionary[requestKey]?.value as? String {
            try request?(command)
        }
    }

    func invalidate() {
        generation &+= 1
        timer?.cancel()
        timer = nil
        black = nil
        retire = nil
    }

    // No readers means no polling, and the one-entry sink queue backpressures the writer.
    func update() {
        timer?.cancel()
        timer = nil
        if !writing { lastFrame = 0 }
        guard readers > 0 else { black = nil; lastFrame = 0; return }
        let t = DispatchSource.makeTimerSource(queue: .main)
        t.schedule(deadline: .now(), repeating: .nanoseconds(writing ? 8_333_333 : 33_333_333),
                   leeway: .milliseconds(1))
        t.setEventHandler { [weak self] in self?.tick() }
        timer = t
        t.resume()
    }

    private func tick() {
        let now = DispatchTime.now().uptimeNanoseconds
        if now - lastFrame > 400_000_000 && now - lastBlank >= 30_000_000 {
            blank(now)
        }
        guard writing, !pending, let client = sink.writer else { return }
        pending = true
        let epoch = generation
        sink.stream.consumeSampleBuffer(from: client) { [weak self] sample, sequence, flags, _, _ in
            DispatchQueue.main.async {
                guard let self, epoch == self.generation else { return }
                self.pending = false
                guard let sample else { return }
                let time = DispatchTime.now().uptimeNanoseconds
                self.sink.stream.notifyScheduledOutputChanged(CMIOExtensionScheduledOutput(
                    sequenceNumber: sequence, hostTimeInNanoseconds: time))
                // Never replay an old picture after reconnect, or relay mismatched formats.
                let age = CMTimeSubtract(CMClockGetTime(CMClockGetHostTimeClock()),
                                         CMSampleBufferGetPresentationTimeStamp(sample)).seconds
                guard self.readers > 0, age >= -0.01, age < 0.25,
                      let pixel = CMSampleBufferGetImageBuffer(sample),
                      CVPixelBufferGetPixelFormatType(pixel) == kCVPixelFormatType_32BGRA,
                      CVPixelBufferGetWidth(pixel) == 1280, CVPixelBufferGetHeight(pixel) == 720 else { return }
                self.lastFrame = time
                self.source.stream.send(sample, discontinuity: flags, hostTimeInNanoseconds: time)
            }
        }
    }

    private func blank(_ now: UInt64) {
        if black == nil {
            let attrs = [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary
            guard CVPixelBufferCreate(nil, 1280, 720, kCVPixelFormatType_32BGRA, attrs, &black) == 0,
                  let black else { return }
            CVPixelBufferLockBaseAddress(black, [])
            CVPixelBufferGetBaseAddress(black)?.assumingMemoryBound(to: UInt32.self)
                .initialize(repeating: 0xff000000, count: CVPixelBufferGetDataSize(black) / 4)
            CVPixelBufferUnlockBaseAddress(black, [])
        }
        guard let black else { return }
        var timing = CMSampleTimingInfo(duration: duration,
            presentationTimeStamp: CMClockGetTime(CMClockGetHostTimeClock()), decodeTimeStamp: .invalid)
        var sample: CMSampleBuffer?
        CMSampleBufferCreateReadyWithImageBuffer(allocator: nil, imageBuffer: black,
            formatDescription: format, sampleTiming: &timing, sampleBufferOut: &sample)
        if let sample {
            source.stream.send(sample, discontinuity: [], hostTimeInNanoseconds: now)
            lastBlank = now
        }
    }
}

private final class Provider: NSObject, CMIOExtensionProviderSource {
    var provider: CMIOExtensionProvider!
    private var manager: Camera!
    var cameras = [UUID: Camera]()
    override init() {
        super.init()
        provider = CMIOExtensionProvider(source: self, clientQueue: .main)
    }
    func register() throws {
        manager = try Camera(id: managerID, name: "AutoPTZ Control")
        manager.request = { [weak self] command in try self?.request(command) }
        try provider.addDevice(manager.device)
    }

    // A single request registers one stable device. Requests from another
    // worker cannot remove or replace an active sender.
    func request(_ command: String) throws {
        guard command.utf8.count <= 240,
              let separator = command.firstIndex(of: "|"),
              let id = UUID(uuidString: String(command[..<separator])),
              id.uuidString.hasPrefix("13B61FD0-"), id != managerID else {
            throw CocoaError(.coderInvalidValue)
        }
        let label = String(command[command.index(after: separator)...])
        guard !label.isEmpty, label.rangeOfCharacter(from: .controlCharacters) == nil else {
            throw CocoaError(.coderInvalidValue)
        }
        if let existing = cameras[id] {
            guard !existing.writing, existing.sink.writer == nil else {
                throw CocoaError(.fileWriteFileExists)
            }
            if existing.device.localizedName == "AutoPTZ " + label { return }
            try remove(existing)
        }
        // Limit only unclaimed registrations, never the number of active sources.
        guard cameras.values.lazy.filter({ !$0.writing }).prefix(16).count < 16 else {
            throw CocoaError(.fileWriteOutOfSpace)
        }
        let camera = try Camera(id: id, name: "AutoPTZ " + label)
        camera.retire = { [weak self, weak camera] in
            if let camera { self?.expire(camera, after: camera.readers > 0 ? 15 : 0.4) }
        }
        try provider.addDevice(camera.device)
        cameras[id] = camera
        expire(camera, after: 8)
    }

    func remove(_ camera: Camera) throws {
        guard cameras[camera.id] === camera, !camera.writing else { return }
        try provider.removeDevice(camera.device)
        camera.invalidate()
        cameras.removeValue(forKey: camera.id)
    }

    private func expire(_ camera: Camera, after delay: Double) {
        let epoch = camera.generation
        DispatchQueue.main.asyncAfter(deadline: .now() + delay) { [weak self, weak camera] in
            guard let self, let camera, self.cameras[camera.id] === camera,
                  !camera.writing, camera.generation == epoch else { return }
            do { try self.remove(camera) }
            catch { self.expire(camera, after: 3) }
        }
    }

    func check() throws {
        precondition(manager.device.streams.count == 1 && manager.source == nil)
        for n in 1...24 {
            let key = String(format: "13B61FD0-302C-5E91-AE05-D110%08X", n)
            let command = key + "|Studio \(n)"
            let change = CMIOExtensionDeviceProperties(dictionary: [:])
            change.setPropertyState(CMIOExtensionPropertyState(value: command as NSString), forProperty: requestKey)
            try manager.setDeviceProperties(change)
            try manager.setDeviceProperties(change)
            let camera = cameras[UUID(uuidString: key)!]!
            precondition(camera.device.streams.count == 2)
            try camera.sink.startStream()
            try remove(camera)
            precondition(cameras.count == n)
        }
        let oldIDs = Set(cameras.keys)
        for camera in Array(cameras.values) {
            try camera.sink.stopStream()
            try remove(camera)
        }
        precondition(cameras.isEmpty)
        try request(oldIDs.first!.uuidString + "|Renamed")
        precondition(cameras[oldIDs.first!]!.device.localizedName == "AutoPTZ Renamed")
        try remove(cameras.values.first!)
        let uid = oldIDs.first!
        let cmd = uid.uuidString + "|Reconnect"
        try request(cmd)
        let first = cameras[uid]!
        try first.sink.startStream()
        first.readers = 1
        try first.sink.stopStream()
        RunLoop.main.run(until: Date(timeIntervalSinceNow: 0.65))
        try request(cmd)
        precondition(cameras[uid] === first, "An active receiver must survive short sender restarts")
        try first.sink.startStream()
        first.readers = 0
        try first.sink.stopStream()
        RunLoop.main.run(until: Date(timeIntervalSinceNow: 0.65))
        precondition(cameras.isEmpty)
        print("CMIO self-test: 24 on-demand cameras, duplicate requests, isolation, removal and rename passed")
    }
    func connect(to client: CMIOExtensionClient) throws {}
    func disconnect(from client: CMIOExtensionClient) {
        for camera in cameras.values where camera.sink.writer?.clientID == client.clientID {
            try? camera.sink.stopStream()
        }
    }
    var availableProperties: Set<CMIOExtensionProperty> { [.providerManufacturer] }
    func providerProperties(forProperties properties: Set<CMIOExtensionProperty>) throws -> CMIOExtensionProviderProperties {
        let p = CMIOExtensionProviderProperties(dictionary: [:])
        p.manufacturer = "AutoPTZ"
        return p
    }
    func setProviderProperties(_ properties: CMIOExtensionProviderProperties) throws {}
}

private let service = Provider()
try service.register()
if CommandLine.arguments.contains("--check") {
    try service.check()
} else {
    CMIOExtensionProvider.startService(provider: service.provider)
    CFRunLoopRun()
}
