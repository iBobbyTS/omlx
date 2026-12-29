// SPDX-License-Identifier: Apache-2.0
import XCTest
@testable import Qwen4Menu

@MainActor
final class HostTests: XCTestCase {
    func testPreferencesAndInvalidPort() async throws {
        let suite = UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let host = ModelHost(repository: URL(filePath: "/"), defaults: defaults)
        XCTAssertEqual(host.service.address, "http://127.0.0.1:8000/v1")
        host.changePort("8091")
        host.changePort("65536")
        XCTAssertEqual(host.service.port, 8091)
        await host.perform(.change(.memory))
        let restored = ModelHost(repository: URL(filePath: "/"), defaults: defaults)
        XCTAssertEqual(restored.profile, .memory)
        XCTAssertEqual(restored.service.address, "http://127.0.0.1:8091/v1")
        await restored.perform(.start)
        XCTAssertFalse(restored.running)
        XCTAssertTrue(restored.warning?.contains("start.command") == true)
    }

    func testDirectoryPersistsAndClearingItDisablesStartup() async throws {
        let suite = UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let root = URL(filePath: "/")
        let library = ModelLibrary(repository: root, defaults: defaults)
        library.select("/Volumes/Models/Qwen 4")
        let restored = ModelLibrary(repository: root, defaults: defaults)
        XCTAssertEqual(restored.directory, "/Volumes/Models/Qwen 4")
        restored.select("")
        await restored.inspect()
        XCTAssertFalse(restored.ready)
        XCTAssertFalse(restored.canDownload)
    }

    func testServiceBusyIncludesTheQueueAndModelLoading() {
        for (active, waiting, loading) in [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, 0)] {
            let state = Snapshot(modelsLoading: loading, loadedModels: ["Qwen4"],
                                 activeRequests: active, waitingRequests: waiting, modelMemoryUsed: 1024)
            XCTAssertEqual(state.busy, (active, waiting, loading) != (0, 0, 0))
        }
    }

    func testLocalModelLifecycle() async throws {
        guard let root = ProcessInfo.processInfo.environment["QWEN4_TEST_REPOSITORY"] else {
            throw XCTSkip("Set QWEN4_TEST_REPOSITORY to run against installed Qwen4 weights.")
        }
        let suite = UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let host = ModelHost(repository: URL(filePath: root), defaults: defaults)
        host.changePort("18461")
        await host.perform(.start)
        do {
            try await exercise(host)
        } catch {
            _ = await host.shutdown()
            throw error
        }
        let stopped = await host.shutdown()
        XCTAssertTrue(stopped)
        XCTAssertFalse(host.running)
    }

    private func exercise(_ host: ModelHost) async throws {
        let idle = try XCTUnwrap(host.snapshot, host.warning ?? "Missing status")
        XCTAssertFalse(idle.loaded)
        host.changePort("18462")
        XCTAssertEqual(host.service.port, 18461)
        await host.perform(.load)
        let initial = try XCTUnwrap(host.snapshot)
        XCTAssertTrue(initial.loaded, host.warning ?? "")
        XCTAssertGreaterThan(initial.modelMemoryUsed, 0)
        let address = host.service.address
        let first = Task { try await self.generate(address, tokens: 256) }
        try await waitForInference(host)
        await host.perform(.change(.memory))
        XCTAssertEqual(host.pending, .memory)
        XCTAssertEqual(host.profile, .performance)
        let result = try await first.value
        XCTAssertEqual(result, 256, "Switching modes interrupted the running request")
        try await waitForSwitch(host)
        XCTAssertEqual(host.profile, .memory)
        let memory = try XCTUnwrap(host.snapshot)
        XCTAssertTrue(memory.loaded)
        XCTAssertLessThan(memory.modelMemoryUsed, initial.modelMemoryUsed)
        let second = Task { try await self.generate(address, tokens: 512) }
        try await waitForInference(host)
        await host.perform(.change(.performance))
        XCTAssertEqual(host.pending, .performance)
        await host.perform(.change(.memory))
        XCTAssertNil(host.pending)
        await host.perform(.change(.performance))
        XCTAssertEqual(host.pending, .performance)
        XCTAssertTrue(host.canUnload)
        let started = ContinuousClock.now
        await host.perform(.unload)
        print("Manual unload to confirmed release:", started.duration(to: .now))
        let interrupted = await second.result
        if case let .success(count) = interrupted { XCTAssertLessThan(count, 512) }
        XCTAssertNil(host.warning)
        XCTAssertEqual(host.snapshot?.loaded, false)
        XCTAssertTrue(host.running)
        try await waitForSwitch(host)
        XCTAssertEqual(host.profile, .performance)
        XCTAssertEqual(host.snapshot?.loaded, false)
        XCTAssertEqual(host.snapshot?.modelMemoryUsed, 0)
    }

    private func waitForSwitch(_ host: ModelHost) async throws {
        let deadline = ContinuousClock.now + .seconds(120)
        while host.pending != nil || host.operation != nil {
            guard ContinuousClock.now < deadline else { throw HostError("Switch timeout") }
            try await Task.sleep(for: .milliseconds(100))
        }
        XCTAssertNil(host.warning)
    }

    private func waitForInference(_ host: ModelHost) async throws {
        let deadline = ContinuousClock.now + .seconds(30)
        while ContinuousClock.now < deadline {
            await host.refresh()
            if (host.snapshot?.activeRequests ?? 0) > 0 { return }
            try await Task.sleep(for: .milliseconds(100))
        }
        throw HostError("No active request")
    }

    private func generate(_ address: String, tokens: Int) async throws -> Int {
        var request = URLRequest(url: URL(string: address + "/chat/completions")!, timeoutInterval: 120)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONSerialization.data(withJSONObject: [
            "model": "Qwen4-35B-A3B-oQ4e-mtp",
            "messages": [["role": "user", "content": "逐个写出从1到500的整数，用逗号分隔，不能省略。"]],
            "max_tokens": tokens, "temperature": 0, "enable_thinking": false
        ])
        let (data, response) = try await URLSession.shared.data(for: request)
        let code = (response as! HTTPURLResponse).statusCode
        guard code == 200 else { throw HostError("HTTP \(code)") }
        let object = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        return try XCTUnwrap((object?["usage"] as? [String: Any])?["completion_tokens"] as? Int)
    }
}
