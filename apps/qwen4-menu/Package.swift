// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "Qwen4Menu",
    platforms: [.macOS(.v14)],
    targets: [
        .executableTarget(name: "Qwen4Menu"),
        .testTarget(name: "Qwen4MenuTests", dependencies: ["Qwen4Menu"])
    ]
)
