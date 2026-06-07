import Foundation

/// MiniCPM inference error types.
public enum MiniCPMError: Error, LocalizedError, Sendable {
    case initializationFailed(String)
    case invalidModelPath
    case imageLoadFailed(String)
    case textAddFailed(String)
    case generationFailed(String)
    case contextNotInitialized
    case generationInProgress
    case noContentToGenerate
    case alreadyInitialized
    case timeout(String)
    case cancelled
    case unknown(String)

    public var errorDescription: String? {
        switch self {
        case .initializationFailed(let msg): return "Initialization failed: \(msg)"
        case .invalidModelPath:              return "Invalid model path"
        case .imageLoadFailed(let msg):      return "Image load failed: \(msg)"
        case .textAddFailed(let msg):        return "Text add failed: \(msg)"
        case .generationFailed(let msg):     return "Generation failed: \(msg)"
        case .contextNotInitialized:         return "Context not initialized"
        case .generationInProgress:          return "Generation already in progress"
        case .noContentToGenerate:           return "No content to generate"
        case .alreadyInitialized:            return "Already initialized"
        case .timeout(let msg):              return "Timeout: \(msg)"
        case .cancelled:                     return "Generation cancelled"
        case .unknown(let msg):              return "Unknown error: \(msg)"
        }
    }
}
