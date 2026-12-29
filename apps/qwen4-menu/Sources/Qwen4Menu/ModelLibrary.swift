// SPDX-License-Identifier: Apache-2.0
import Foundation
import Observation

@MainActor @Observable
final class ModelLibrary {
    private struct Event: Decodable {
        let target: String?
        let draft: String?
        let progress: String?
        let error: String?
    }

    private let repository: URL
    private let defaults: UserDefaults
    private var job: Process?
    private var generation = 0
    private(set) var directory: String
    private(set) var arguments: [String] = []
    private(set) var checking = false
    private(set) var downloading = false
    private(set) var message = "正在检查目录"
    var ready: Bool { !arguments.isEmpty }
    var canDownload: Bool {
        !ready && !checking && !downloading && (directory as NSString).expandingTildeInPath.hasPrefix("/")
    }

    init(repository: URL, defaults: UserDefaults) {
        self.repository = repository
        self.defaults = defaults
        directory = defaults.string(forKey: "modelDirectory") ?? repository.appending(path: ".m4max").path
    }

    func select(_ value: String) {
        guard !downloading else { return }
        directory = value
        defaults.set(value, forKey: "modelDirectory")
        arguments = []
        generation += 1
        let current = generation
        checking = true
        message = "正在检查目录"
        Task {
            try? await Task.sleep(for: .milliseconds(350))
            if current == generation { await inspect() }
        }
    }

    func cancel() {
        generation += 1
        if let job, job.isRunning { job.terminate() }
        job = nil
        checking = false
        downloading = false
        message = "已取消下载"
    }

    func inspect(download: Bool = false) async {
        guard !downloading else { return }
        generation += 1
        let current = generation
        if let job, job.isRunning { job.terminate() }
        checking = !download
        downloading = download
        arguments = []
        message = download ? "正在连接 Hugging Face" : "正在检查目录"
        defer {
            if current == generation {
                checking = false
                downloading = false
                job = nil
            }
        }
        guard (directory as NSString).expandingTildeInPath.hasPrefix("/") else {
            message = "请填写本地绝对路径"
            return
        }
        let process = Process()
        process.executableURL = repository.appending(path: ".venv/bin/python")
        process.currentDirectoryURL = repository
        process.arguments = ["-B", "-u", "-m", "m4max.models"] + (download ? ["--download"] : []) + [directory]
        process.standardInput = FileHandle.nullDevice
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = FileHandle.nullDevice
        job = process
        do {
            try process.run()
            var result: Event?
            for try await line in pipe.fileHandleForReading.bytes.lines {
                guard generation == current else { return }
                let event = try JSONDecoder().decode(Event.self, from: Data(line.utf8))
                if let progress = event.progress { message = "正在下载 " + progress }
                result = event
            }
            guard generation == current else { return }
            if let target = result?.target, let draft = result?.draft {
                arguments = ["--model", target, "--draft", draft]
                message = "模型文件完整"
            } else {
                message = result?.error ?? "检查失败，请确认 Python 环境和网络连接。"
            }
        } catch {
            if generation == current { message = error.localizedDescription }
        }
    }
}
