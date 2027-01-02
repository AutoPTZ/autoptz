import Cocoa
import SystemExtensions

@main
final class Host: NSObject, NSApplicationDelegate, OSSystemExtensionRequestDelegate {
    static func main() {
        let app = NSApplication.shared
        let delegate = Host()
        app.setActivationPolicy(.regular)
        app.delegate = delegate
        withExtendedLifetime(delegate) { app.run() }
    }

    private let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 372, height: 148),
                                  styleMask: [.titled, .closable], backing: .buffered, defer: false)
    private let heading = NSTextField(labelWithString: "Checking webcams…")
    private let status = NSTextField(wrappingLabelWithString: "")
    private let action = NSButton(title: "Enable webcams", target: nil, action: #selector(start))
    private let remove = NSButton(title: "Remove…", target: nil, action: #selector(stop))
    private var operation: OSSystemExtensionRequest?
    private var checking = false
    private enum Action: String {
        case enable = "Enable webcams", update = "Update webcams", done = "Done", retry = "Check again"
    }
    private var nextAction: Action = .retry
    private var ready = false
    private var identifier: String { Bundle.main.bundleIdentifier! + ".extension" }

    func applicationDidFinishLaunching(_ notification: Notification) {
        window.title = "AutoPTZ Cameras"
        window.isReleasedWhenClosed = false
        window.center()
        heading.font = .boldSystemFont(ofSize: 17)
        heading.frame = NSRect(x: 20, y: 104, width: 332, height: 25)
        status.textColor = .secondaryLabelColor
        status.frame = NSRect(x: 20, y: 48, width: 332, height: 54)
        status.isSelectable = true
        action.frame = NSRect(x: 202, y: 10, width: 156, height: 32)
        remove.frame = NSRect(x: 12, y: 10, width: 104, height: 32)
        action.keyEquivalent = "\r"
        action.target = self
        remove.target = self
        remove.isHidden = true
        action.isEnabled = false
        for view in [heading, status, action, remove] as [NSView] {
            window.contentView?.addSubview(view)
        }
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        check()
    }

    func applicationDidBecomeActive(_ notification: Notification) {
        if window.isVisible && operation == nil { check() }
    }
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }

    private func check() {
        guard operation == nil else { return }
        checking = true
        submit(.propertiesRequest(forExtensionWithIdentifier: identifier, queue: .main))
    }

    private func submit(_ request: OSSystemExtensionRequest) {
        operation = request
        action.isEnabled = false
        remove.isEnabled = false
        request.delegate = self
        OSSystemExtensionManager.shared.submitRequest(request)
    }

    private func show(_ title: String, _ detail: String, button: Action, enabled: Bool = false) {
        heading.stringValue = title
        status.stringValue = detail
        ready = enabled
        remove.isHidden = !enabled
        remove.isEnabled = enabled
        nextAction = button
        action.title = button.rawValue
        action.isEnabled = true
    }

    func request(_ request: OSSystemExtensionRequest, foundProperties properties: [OSSystemExtensionProperties]) {
        guard request === operation else { return }
        operation = nil
        checking = false
        if let live = properties.first(where: { $0.isEnabled && !$0.isUninstalling }) {
            let version = Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String ?? "0"
            if live.bundleVersion.compare(version, options: .numeric) == .orderedAscending {
                show("Update available", "Updating briefly interrupts all webcam feeds. Reopen your video app afterward.", button: .update)
            } else {
                show("Webcam extension enabled", "In AutoPTZ, choose Outputs → Create webcam. “Sending” means an app is receiving video. After updating, reopen the video app.", button: .done, enabled: true)
            }
        } else if properties.contains(where: { $0.isAwaitingUserApproval }) {
            show("Approval needed", "Allow AutoPTZ Cameras in System Settings under Camera Extensions.", button: .retry)
        } else if properties.contains(where: { $0.isUninstalling }) {
            show("Removal pending", "Restart your Mac to finish removing the extension.", button: .done)
        } else {
            show("Share as a webcam", "Enable once, then choose which cameras to share in AutoPTZ. OBS is optional.", button: .enable)
        }
    }

    @objc private func start() {
        if nextAction == .done { window.close(); return }
        if nextAction == .retry { check(); return }
        guard !ready && operation == nil else { return }
        change(false)
    }

    @objc private func stop() {
        guard ready && operation == nil else { return }
        let alert = NSAlert()
        alert.messageText = "Remove all AutoPTZ webcams?"
        alert.informativeText = "Video stops in every app using these webcams. To stop one feed, turn it off in AutoPTZ instead."
        alert.addButton(withTitle: "Cancel")
        alert.addButton(withTitle: "Remove all")
        alert.beginSheetModal(for: window) { [weak self] response in
            if response == .alertSecondButtonReturn { self?.change(true) }
        }
    }

    private func change(_ deactivate: Bool) {
        guard operation == nil else { return }
        guard Bundle.main.bundlePath.hasPrefix("/Applications/"),
              FileManager.default.fileExists(atPath: Bundle.main.bundlePath + "/Contents/embedded.provisionprofile")
        else {
            show("Install the signed app", "Move AutoPTZ Cameras to Applications and open it there.", button: .done)
            return
        }
        status.stringValue = "Waiting for macOS…"
        submit(deactivate
            ? .deactivationRequest(forExtensionWithIdentifier: identifier, queue: .main)
            : .activationRequest(forExtensionWithIdentifier: identifier, queue: .main))
    }
    func requestNeedsUserApproval(_ request: OSSystemExtensionRequest) {
        status.stringValue = "Allow AutoPTZ Cameras in System Settings. Look under General → Login Items & Extensions → Camera Extensions, or Privacy & Security."
    }
    func request(_ request: OSSystemExtensionRequest, actionForReplacingExtension existing: OSSystemExtensionProperties,
                 withExtension proposed: OSSystemExtensionProperties) -> OSSystemExtensionRequest.ReplacementAction {
        proposed.bundleVersion.compare(existing.bundleVersion, options: .numeric) == .orderedAscending ? .cancel : .replace
    }
    func request(_ request: OSSystemExtensionRequest, didFinishWithResult result: OSSystemExtensionRequest.Result) {
        guard request === operation && !checking else { return }
        operation = nil
        if result == .willCompleteAfterReboot {
            show("Restart required", "Restart your Mac to finish the change.", button: .done)
        } else { check() }
    }
    func request(_ request: OSSystemExtensionRequest, didFailWithError error: Error) {
        guard request === operation else { return }
        operation = nil
        checking = false
        show("Check webcam setup", error.localizedDescription, button: .retry)
    }
}
