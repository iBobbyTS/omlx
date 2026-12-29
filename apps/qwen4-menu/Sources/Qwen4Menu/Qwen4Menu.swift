// SPDX-License-Identifier: Apache-2.0
import AppKit
import SwiftUI

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    let host = ModelHost(repository: URL(fileURLWithPath:
        Bundle.main.object(forInfoDictionaryKey: "Qwen4RepositoryPath") as? String
            ?? FileManager.default.currentDirectoryPath
    ))

    func applicationDidFinishLaunching(_ notification: Notification) {
        Task { await host.perform(.start) }
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard host.running || host.operation != nil else { return .terminateNow }
        Task { sender.reply(toApplicationShouldTerminate: await host.shutdown()) }
        return .terminateLater
    }
}

@main
struct Qwen4Menu: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate

    var body: some Scene {
        MenuBarExtra {
            Panel(host: delegate.host)
        } label: {
            Label("Qwen4 Menu", systemImage: delegate.host.running ? "q.circle.fill" : "q.circle")
        }
        .menuBarExtraStyle(.window)
    }
}
