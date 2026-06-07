import Foundation

// MARK: - Messages API Request

public struct MessageRequest: Codable, Sendable {
    public let model: String
    public let messages: [AnthropicMessage]
    public let maxTokens: Int
    public let temperature: Float?
    public let stream: Bool?
    public let system: String?

    public enum CodingKeys: String, CodingKey {
        case model, messages, temperature, stream, system
        case maxTokens = "max_tokens"
    }

    public init(
        model: String = "minicpm-v-4.6",
        messages: [AnthropicMessage],
        maxTokens: Int = 1024,
        temperature: Float? = nil,
        stream: Bool? = nil,
        system: String? = nil
    ) {
        self.model = model
        self.messages = messages
        self.maxTokens = maxTokens
        self.temperature = temperature
        self.stream = stream
        self.system = system
    }
}

// MARK: - Anthropic Message

public struct AnthropicMessage: Codable, Sendable {
    public let role: String
    public let content: AnthropicContent

    public init(role: String, content: AnthropicContent) {
        self.role = role
        self.content = content
    }

    public init(role: String, text: String) {
        self.role = role
        self.content = .string(text)
    }
}

public enum AnthropicContent: Codable, Sendable {
    case string(String)
    case blocks([ContentBlock])

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let str = try? container.decode(String.self) {
            self = .string(str)
        } else if let blocks = try? container.decode([ContentBlock].self) {
            self = .blocks(blocks)
        } else {
            self = .string("")
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .string(let str): try container.encode(str)
        case .blocks(let blocks): try container.encode(blocks)
        }
    }
}

// MARK: - Content Block

public struct ContentBlock: Codable, Sendable {
    public let type: String
    public let text: String?
    public let source: ImageSource?

    public init(type: String, text: String? = nil, source: ImageSource? = nil) {
        self.type = type
        self.text = text
        self.source = source
    }

    public init(text: String) {
        self.type = "text"
        self.text = text
        self.source = nil
    }

    public init(imageSource: ImageSource) {
        self.type = "image"
        self.text = nil
        self.source = imageSource
    }

    public struct ImageSource: Codable, Sendable {
        public let type: String
        public let mediaType: String?
        public let data: String?
        public let url: String?

        public enum CodingKeys: String, CodingKey {
            case type
            case mediaType = "media_type"
            case data, url
        }

        public init(base64: String, mediaType: String = "image/jpeg") {
            self.type = "base64"
            self.mediaType = mediaType
            self.data = base64
            self.url = nil
        }

        public init(url: String) {
            self.type = "url"
            self.mediaType = nil
            self.data = nil
            self.url = url
        }
    }
}

// MARK: - Messages API Response

public struct MessageResponse: Codable, Sendable {
    public let id: String
    public let type: String
    public let role: String
    public let content: [ContentBlock]
    public let model: String
    public let stopReason: String?
    public let usage: ResponseUsage?

    public enum CodingKeys: String, CodingKey {
        case id, type, role, content, model, usage
        case stopReason = "stop_reason"
    }

    public struct ResponseUsage: Codable, Sendable {
        public let inputTokens: Int
        public let outputTokens: Int

        public enum CodingKeys: String, CodingKey {
            case inputTokens = "input_tokens"
            case outputTokens = "output_tokens"
        }
    }
}

// MARK: - Streaming Events

public enum MessageStreamEvent: Codable, Sendable {
    case messageStart(MessageStartEvent)
    case contentBlockStart(ContentBlockStartEvent)
    case contentBlockDelta(ContentBlockDeltaEvent)
    case contentBlockStop(ContentBlockStopEvent)
    case messageDelta(MessageDeltaEvent)
    case messageStop

    public struct MessageStartEvent: Codable, Sendable {
        public let type: String
        public let message: MessageResponse

        public init(message: MessageResponse) {
            self.type = "message_start"
            self.message = message
        }
    }

    public struct ContentBlockStartEvent: Codable, Sendable {
        public let type: String
        public let index: Int
        public let contentBlock: ContentBlock

        public enum CodingKeys: String, CodingKey {
            case type, index
            case contentBlock = "content_block"
        }
    }

    public struct ContentBlockDeltaEvent: Codable, Sendable {
        public let type: String
        public let index: Int
        public let delta: TextDelta

        public struct TextDelta: Codable, Sendable {
            public let type: String
            public let text: String

            public init(text: String) {
                self.type = "text_delta"
                self.text = text
            }
        }
    }

    public struct ContentBlockStopEvent: Codable, Sendable {
        public let type: String
        public let index: Int
    }

    public struct MessageDeltaEvent: Codable, Sendable {
        public let type: String
        public let delta: DeltaStop
        public let usage: MessageResponse.ResponseUsage?

        public struct DeltaStop: Codable, Sendable {
            public let stopReason: String

            public enum CodingKeys: String, CodingKey {
                case stopReason = "stop_reason"
            }
        }
    }
}
