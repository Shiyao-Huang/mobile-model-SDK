// swift-tools-version: 5.10
import PackageDescription

let package = Package(
    name: "mobile-model-SDK",
    platforms: [.iOS(.v16), .macOS(.v13)],
    products: [
        .library(name: "MiniCPMCore", targets: ["MiniCPMCore"]),
        .library(name: "MiniCPMOpenAI", targets: ["MiniCPMOpenAI"]),
        .library(name: "MiniCPMAnthropic", targets: ["MiniCPMAnthropic"]),
    ],
    targets: [
        .binaryTarget(name: "llama", path: "Vendor/llama.xcframework"),
        .target(
            name: "MiniCPMBridge",
            dependencies: ["llama"],
            publicHeadersPath: "include"
        ),
        .target(
            name: "MiniCPMCore",
            dependencies: ["MiniCPMBridge", "llama"]
        ),
        .target(
            name: "MiniCPMOpenAI",
            dependencies: ["MiniCPMCore"]
        ),
        .target(
            name: "MiniCPMAnthropic",
            dependencies: ["MiniCPMCore"]
        ),
    ]
)
