import Foundation

/// Supported MiniCPM model versions.
public enum MiniCPMModelVersion: Int, Sendable {
    case v26 = 26    // MiniCPM-V 2.6 (8B)
    case v40 = 40    // MiniCPM-V 4.0 (4.1B)
    case v46 = 46    // MiniCPM-V 4.6 (1.3B) — default, most edge-friendly
    case v5  = 5     // MiniCPM 5 (1B, text-only)
}

/// Model family — selects the chat-template strategy in the C bridge.
public enum ModelFamily: Int, Sendable {
    /// MiniCPM-V series: hand-rolled ChatML template + <think> injection.
    case minicpm = 0
    /// Generic: render from the GGUF-embedded chat_template
    /// (Gemma 4, and any other model with a built-in template).
    case generic = 1

    /// Convenience alias — Gemma uses the generic GGUF-template path.
    public static let gemma = ModelFamily.generic
}

// MARK: - Unified Message Types

/// Role for a chat message.
public enum ChatRole: String, Sendable {
    case system
    case user
    case assistant
}

/// Content part of a message — supports mixed text, images, video frames, and audio.
public enum MessageContent: Sendable {
    case text(String)
    case image(String)            // local file path
    case video([String])          // ordered local file paths of extracted frames
    case audio(String)            // local file path (wav/mp3/flac) — native STT via Gemma 4A
    case multipart([MessageContent])
}

/// A single chat message in unified format.
/// Both OpenAI and Anthropic adapters convert to this before calling the engine.
public struct ChatMessage: Sendable {
    public let role: ChatRole
    public let content: MessageContent

    public init(role: ChatRole, content: MessageContent) {
        self.role = role
        self.content = content
    }

    public init(role: ChatRole, text: String) {
        self.role = role
        self.content = .text(text)
    }
}
