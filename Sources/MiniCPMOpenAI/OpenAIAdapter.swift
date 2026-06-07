import Foundation
import MiniCPMCore

/// OpenAI-compatible adapter for MiniCPM inference.
///
/// Converts OpenAI ChatCompletion requests into MiniCPMEngine calls
/// and returns results in OpenAI format.
public final class MiniCPMOpenAI: @unchecked Sendable {

    private let engine: MiniCPMEngine

    public init(engine: MiniCPMEngine) {
        self.engine = engine
    }

    /// Perform a chat completion, returning a stream of OpenAI-format chunks.
    public func chatCompletion(
        request: ChatCompletionRequest
    ) -> AsyncThrowingStream<ChatCompletionChunk, Error> {
        AsyncThrowingStream { continuation in
            Task {
                let messages = Self.convertMessages(request.messages)
                let stream = engine.generate(messages: messages)

                let id = "chatcmpl-\(UUID().uuidString.prefix(8).lowercased())"
                let created = Int(Date().timeIntervalSince1970)

                // First chunk: role
                let roleChunk = ChatCompletionChunk(
                    id: id,
                    object: "chat.completion.chunk",
                    created: created,
                    model: request.model,
                    choices: [.init(index: 0, delta: .init(role: "assistant", content: nil), finishReason: nil)]
                )
                continuation.yield(roleChunk)

                do {
                    for try await event in stream {
                        switch event {
                        case .textChunk(let text, _):
                            let chunk = ChatCompletionChunk(
                                id: id,
                                object: "chat.completion.chunk",
                                created: created,
                                model: request.model,
                                choices: [.init(index: 0, delta: .init(role: nil, content: text), finishReason: nil)]
                            )
                            continuation.yield(chunk)
                        case .finished:
                            let stopChunk = ChatCompletionChunk(
                                id: id,
                                object: "chat.completion.chunk",
                                created: created,
                                model: request.model,
                                choices: [.init(index: 0, delta: .init(role: nil, content: nil), finishReason: "stop")]
                            )
                            continuation.yield(stopChunk)
                        }
                    }
                } catch {
                    continuation.finish(throwing: error)
                    return
                }

                continuation.finish()
            }
        }
    }

    /// Perform a non-streaming chat completion.
    public func chatCompletionSync(
        request: ChatCompletionRequest
    ) async throws -> ChatCompletionResponse {
        let messages = Self.convertMessages(request.messages)
        let stream = engine.generate(messages: messages)

        var fullText = ""
        for try await event in stream {
            switch event {
            case .textChunk(let text, _):
                fullText += text
            case .finished:
                break
            }
        }

        let id = "chatcmpl-\(UUID().uuidString.prefix(8).lowercased())"
        return ChatCompletionResponse(
            id: id,
            object: "chat.completion",
            created: Int(Date().timeIntervalSince1970),
            model: request.model,
            choices: [.init(
                index: 0,
                message: ChatCompletionMessage(role: "assistant", text: fullText),
                finishReason: "stop"
            )],
            usage: nil
        )
    }

    // MARK: - Conversion

    /// Convert OpenAI messages to unified ChatMessage format.
    internal static func convertMessages(_ messages: [ChatCompletionMessage]) -> [MiniCPMCore.ChatMessage] {
        messages.compactMap { msg -> MiniCPMCore.ChatMessage? in
            guard let content = msg.content else { return nil }

            let role: MiniCPMCore.ChatRole
            switch msg.role {
            case "system": role = .system
            case "assistant": role = .assistant
            default: role = .user
            }

            switch content {
            case .string(let text):
                return MiniCPMCore.ChatMessage(role: role, text: text)
            case .parts(let parts):
                var converted: [MiniCPMCore.MessageContent] = []
                for part in parts {
                    switch part.type {
                    case "text":
                        if let text = part.text {
                            converted.append(.text(text))
                        }
                    case "image_url":
                        if let url = part.imageURL?.url {
                            // Support local file paths
                            if url.hasPrefix("/") || url.hasPrefix("file://") {
                                let path = url.hasPrefix("file://") ? String(url.dropFirst(7)) : url
                                converted.append(.image(path))
                            }
                            // data: URIs need to be saved to a temp file first
                            // (handled by the caller before creating the request)
                        }
                    default:
                        break
                    }
                }
                if converted.count == 1 {
                    return MiniCPMCore.ChatMessage(role: role, content: converted[0])
                }
                return MiniCPMCore.ChatMessage(role: role, content: .multipart(converted))
            }
        }
    }
}
