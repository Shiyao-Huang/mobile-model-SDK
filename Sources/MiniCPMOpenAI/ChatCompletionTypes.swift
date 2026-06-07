import Foundation

// MARK: - Chat Completion Request

public struct ChatCompletionRequest: Codable, Sendable {
    public let model: String
    public let messages: [ChatCompletionMessage]
    public let temperature: Float?
    public let maxTokens: Int?
    public let stream: Bool?

    public init(
        model: String = "minicpm-v-4.6",
        messages: [ChatCompletionMessage],
        temperature: Float? = nil,
        maxTokens: Int? = nil,
        stream: Bool? = nil
    ) {
        self.model = model
        self.messages = messages
        self.temperature = temperature
        self.maxTokens = maxTokens
        self.stream = stream
    }
}

// MARK: - Message Types

public struct ChatCompletionMessage: Codable, Sendable {
    public let role: String
    public let content: MessageContentValue?
    public let name: String?

    public init(role: String, content: MessageContentValue? = nil, name: String? = nil) {
        self.role = role
        self.content = content
        self.name = name
    }

    public init(role: String, text: String) {
        self.role = role
        self.content = .string(text)
        self.name = nil
    }
}

public enum MessageContentValue: Codable, Sendable {
    case string(String)
    case parts([ContentPart])

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let str = try? container.decode(String.self) {
            self = .string(str)
        } else if let parts = try? container.decode([ContentPart].self) {
            self = .parts(parts)
        } else {
            self = .string("")
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .string(let str): try container.encode(str)
        case .parts(let parts): try container.encode(parts)
        }
    }
}

public struct ContentPart: Codable, Sendable {
    public let type: String
    public let text: String?
    public let imageURL: ImageURL?

    public init(type: String, text: String? = nil, imageURL: ImageURL? = nil) {
        self.type = type
        self.text = text
        self.imageURL = imageURL
    }

    public init(text: String) {
        self.type = "text"
        self.text = text
        self.imageURL = nil
    }

    public init(imageURL: String) {
        self.type = "image_url"
        self.text = nil
        self.imageURL = ImageURL(url: imageURL)
    }

    public struct ImageURL: Codable, Sendable {
        public let url: String
    }
}

// MARK: - Chat Completion Response

public struct ChatCompletionResponse: Codable, Sendable {
    public let id: String
    public let object: String
    public let created: Int
    public let model: String
    public let choices: [Choice]
    public let usage: Usage?

    public struct Choice: Codable, Sendable {
        public let index: Int
        public let message: ChatCompletionMessage?
        public let finishReason: String?

        public enum CodingKeys: String, CodingKey {
            case index, message
            case finishReason = "finish_reason"
        }
    }

    public struct Usage: Codable, Sendable {
        public let promptTokens: Int?
        public let completionTokens: Int?
        public let totalTokens: Int?

        public enum CodingKeys: String, CodingKey {
            case promptTokens = "prompt_tokens"
            case completionTokens = "completion_tokens"
            case totalTokens = "total_tokens"
        }
    }
}

// MARK: - Streaming Chunk

public struct ChatCompletionChunk: Codable, Sendable {
    public let id: String
    public let object: String
    public let created: Int
    public let model: String
    public let choices: [ChunkChoice]

    public struct ChunkChoice: Codable, Sendable {
        public let index: Int
        public let delta: Delta
        public let finishReason: String?

        public enum CodingKeys: String, CodingKey {
            case index, delta
            case finishReason = "finish_reason"
        }
    }

    public struct Delta: Codable, Sendable {
        public let role: String?
        public let content: String?
    }
}
