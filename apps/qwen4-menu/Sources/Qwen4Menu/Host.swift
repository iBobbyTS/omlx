// SPDX-License-Identifier: Apache-2.0
import Foundation
import Observation

@MainActor @Observable
final class ModelHost {
    let library: ModelLibrary
    private let repository: URL
    private let defaults: UserDefaults
    private var process: Process?
    private var output = ""
    private(set) var profile: Profile
    private(set) var service: Service
    private(set) var snapshot: Snapshot?
    private(set) var operation: String?
    private(set) var warning: String?
    private(set) var pending: Profile?
    private var refreshID = 0
    private var quitting = false

    init(repository: URL, defaults: UserDefaults = .standard) {
        library = ModelLibrary(repository: repository, defaults: defaults)
        self.repository = repository
        self.defaults = defaults
        profile = Profile(rawValue: defaults.string(forKey: "profile") ?? "") ?? .performance
        service = Service(port: UInt16(defaults.string(forKey: "port") ?? "") ?? 8000)
    }

    var running: Bool { process != nil }
    var blocked: Bool { operation != nil || snapshot?.busy == true }
    var canUnload: Bool { operation == nil && snapshot?.loaded == true && snapshot?.modelsLoading == 0 }
    var status: String {
        if let operation { return operation }
        guard running else { return "服务已停止" }
        guard let snapshot else { return "等待服务响应" }
        if snapshot.modelsLoading > 0 { return "正在装载模型" }
        if snapshot.busy { return "正在推理" }
        return snapshot.loaded ? "模型已装载" : "等待请求"
    }

    func changePort(_ text: String) {
        guard !running, operation == nil else { return }
        guard let port = UInt16(text), port != 0 else {
            warning = "端口范围为 1 到 65535。"
            return
        }
        warning = nil
        service = Service(port: port)
        defaults.set(String(port), forKey: "port")
    }

    func refresh() async {
        guard operation == nil, let child = process else { return }
        let id = refreshID
        do {
            let state = try await service.status(pid: child.processIdentifier)
            guard id == refreshID, child === process else { return }
            if snapshot != state { snapshot = state }
        } catch {
            guard id == refreshID, child === process, !Task.isCancelled else { return }
            snapshot = nil
        }
    }

    enum Action { case start, stop, load, unload, change(Profile) }

    func perform(_ action: Action) async {
        guard operation == nil, !quitting else { return }
        refreshID += 1
        warning = nil
        operation = "正在检查"
        defer { operation = nil }
        do {
            switch action {
            case .start:
                if process == nil { try await launch() }
            case .stop:
                pending = nil
                if let child = process {
                    if snapshot != nil { try await requireIdle(child) }
                    try await stop(child)
                }
            case .load, .unload:
                guard let child = process else { throw HostError("请先启动服务。") }
                let load = if case .load = action { true } else { false }
                if load { try await requireIdle(child) }
                if !load || snapshot?.loaded != true { try await setLoaded(load, child) }
            case .change(let next):
                guard next != profile else {
                    pending = nil
                    return
                }
                let restart = running
                var restore = false
                if let child = process {
                    let current = try await service.status(pid: child.processIdentifier)
                    guard child === process else { throw HostError("服务已退出。") }
                    snapshot = current
                    if current.busy {
                        queueChange(next)
                        return
                    }
                    restore = current.loaded
                    pending = nil
                    try await stop(child)
                }
                profile = next
                defaults.set(next.rawValue, forKey: "profile")
                if restart {
                    try await launch()
                    if restore, let child = process { try await setLoaded(true, child) }
                }
            }
        } catch {
            warning = error.localizedDescription
        }
    }

    private func queueChange(_ next: Profile) {
        guard pending == nil else { return }
        pending = next
        Task {
            while pending == next, !quitting {
                do { try await Task.sleep(for: .seconds(1)) } catch { return }
                guard pending == next, !quitting, operation == nil else { continue }
                await refresh()
                guard pending == next, !quitting, snapshot?.busy == false else { continue }
                await perform(.change(next))
            }
        }
    }

    private func requireIdle(_ child: Process) async throws {
        let state = try await service.status(pid: child.processIdentifier)
        guard child === process else { throw HostError("服务已退出。") }
        snapshot = state
        if state.busy { throw HostError("正在处理请求，请完成后再操作。") }
    }

    private func setLoaded(_ load: Bool, _ child: Process) async throws {
        operation = load ? "正在装载模型" : "正在卸载模型"
        let state = try await service.setLoaded(load, pid: child.processIdentifier)
        if child === process { snapshot = state }
    }

    private func launch() async throws {
        operation = "正在启动服务"
        let launcher = repository.appending(path: "start.command")
        guard FileManager.default.isExecutableFile(atPath: launcher.path) else {
            throw HostError("找不到 start.command，请在当前 oMLX 仓库重新构建菜单栏应用。")
        }
        await library.inspect()
        guard library.ready else { return }
        let child = Process()
        child.executableURL = launcher
        child.currentDirectoryURL = repository
        child.arguments = ["--mode", profile.rawValue, "--port", String(service.port), "--drain-on-exit"] + library.arguments
        child.standardInput = FileHandle.nullDevice
        let pipe = Pipe()
        child.standardOutput = pipe
        child.standardError = pipe
        output = ""
        let reader = pipe.fileHandleForReading
        reader.readabilityHandler = { [weak self, weak child] handle in
            let bytes = handle.availableData
            if bytes.isEmpty {
                handle.readabilityHandler = nil
                return
            }
            Task { @MainActor in
                guard let self, let child, child === self.process else { return }
                self.output = String((self.output + String(decoding: bytes, as: UTF8.self)).suffix(4096))
            }
        }
        child.terminationHandler = { [weak self] finished in
            Task { @MainActor in
                guard let self, finished === self.process else { return }
                self.clear()
                if self.operation == nil { self.warning = self.exitReason }
            }
        }
        try child.run()
        process = child
        let deadline = ContinuousClock.now + .seconds(60)
        do {
            while child.isRunning {
                do {
                    let state = try await service.status(pid: child.processIdentifier)
                    guard child === process else { break }
                    snapshot = state
                    return
                } catch let error as URLError where [.cannotConnectToHost, .networkConnectionLost, .timedOut].contains(error.code) {
                    if ContinuousClock.now >= deadline { throw HostError("启动超时，请检查本机推理环境。") }
                    try await Task.sleep(for: .milliseconds(300))
                }
            }
            throw HostError(exitReason)
        } catch {
            if child === process { try await stop(child) }
            throw error
        }
    }

    private var exitReason: String {
        if output.contains("Another M4 Max service") { return "已有服务在运行，请先退出原来的启动器。" }
        if output.contains("Address already in use") || output.contains("address already in use") {
            return "端口 \(service.port) 被占用，请更换端口。"
        }
        let detail = output.split(separator: "\n").last.map { String($0.suffix(200)) }
        return detail ?? "服务已退出，请检查仓库和模型路径。"
    }

    private func clear() {
        process = nil
        pending = nil
        snapshot = nil
    }

    private func stop(_ child: Process) async throws {
        operation = "正在停止服务"
        if child.isRunning { child.interrupt() }
        let deadline = ContinuousClock.now + .seconds(90)
        while child.isRunning {
            if ContinuousClock.now >= deadline { throw HostError("服务仍在退出，请稍后再试。") }
            try await Task.sleep(for: .milliseconds(100))
        }
        if child === process { clear() }
    }

    func shutdown() async -> Bool {
        quitting = true
        library.cancel()
        pending = nil
        while operation != nil { try? await Task.sleep(for: .milliseconds(100)) }
        guard let child = process else { return true }
        do {
            try await stop(child)
            return true
        } catch {
            quitting = false
            operation = nil
            warning = error.localizedDescription
            return false
        }
    }
}
