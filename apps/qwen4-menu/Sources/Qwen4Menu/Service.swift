// SPDX-License-Identifier: Apache-2.0
import Foundation

enum Profile: String, CaseIterable {
    case performance, memory
    var title: String { self == .performance ? "高性能" : "低内存" }
}

struct HostError: LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}

struct Snapshot: Decodable, Equatable {
    let modelsLoading: Int
    let loadedModels: [String]
    let activeRequests: Int
    let waitingRequests: Int
    let modelMemoryUsed: Int64

    var loaded: Bool { !loadedModels.isEmpty }
    var busy: Bool { activeRequests + waitingRequests > 0 || modelsLoading > 0 }
}

private final class LoopbackOnly: NSObject, URLSessionTaskDelegate {
    func urlSession(
        _ session: URLSession, task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse, newRequest request: URLRequest,
        completionHandler: @escaping @Sendable (URLRequest?) -> Void
    ) {
        completionHandler(nil)
    }
}

struct Service: Sendable {
    private struct Health: Decodable {
        let pid: Int32
        let defaultModel: String
    }

    private struct Failure: Decodable { let detail: String }

    private static let session: URLSession = {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.httpShouldSetCookies = false
        configuration.urlCache = nil
        configuration.connectionProxyDictionary = [:]
        return URLSession(configuration: configuration, delegate: LoopbackOnly(), delegateQueue: nil)
    }()

    let port: UInt16
    var address: String { "http://127.0.0.1:\(port)/v1" }

    private func send(_ path: String, post: Bool = false) async throws -> Data {
        let url = URL(string: "http://127.0.0.1:\(port)\(path)")!
        var request = URLRequest(url: url, timeoutInterval: post ? 240 : 4)
        request.httpMethod = post ? "POST" : "GET"
        let (data, response) = try await Self.session.data(for: request)
        let code = (response as! HTTPURLResponse).statusCode
        guard (200...299).contains(code) else {
            let detail = try? JSONDecoder().decode(Failure.self, from: data).detail
            throw HostError(detail ?? "服务返回 HTTP \(code)")
        }
        return data
    }

    private func model(pid: Int32) async throws -> String {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let health = try decoder.decode(Health.self, from: await send("/health"))
        guard health.pid == pid else {
            throw HostError("端口 \(port) 已被其他服务占用，请更换端口。")
        }
        return health.defaultModel
    }

    func status(pid: Int32) async throws -> Snapshot {
        let name = try await model(pid: pid)
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let snapshot = try decoder.decode(Snapshot.self, from: await send("/api/status"))
        guard snapshot.loadedModels.allSatisfy({ $0 == name }) else {
            throw HostError("服务返回了其他模型。")
        }
        return snapshot
    }

    func setLoaded(_ loaded: Bool, pid: Int32) async throws -> Snapshot {
        let name = try await model(pid: pid)
        let action = loaded ? "load" : "unload"
        _ = try await send("/v1/models/\(name)/\(action)", post: true)
        let deadline = ContinuousClock.now + .seconds(240)
        repeat {
            let current = try await status(pid: pid)
            if current.loaded == loaded && current.modelsLoading == 0 { return current }
            try await Task.sleep(for: .milliseconds(400))
        } while ContinuousClock.now < deadline
        throw HostError("模型状态还未更新，请稍后查看。")
    }
}
