import Foundation
import MiniCPMCore

/// Anthropic Messages API-compatible adapter for MiniCPM inference.
///
/// Converts Anthropic Messages API requests into MiniCPMEngine calls
/// and returns results in Anthropic format.
public final class MiniCPMAnthropic: @unchecked Sendable {

    private let engine: MiniCPMEngine

    public init(engine: MiniCPMEngine) {
        self.engine = engine
    }

    /// Perform a Messages API call, returning a stream of Anthropic-format events.
    public func messages(
        request: MessageRequest
    ) -> AsyncThrowingStream<MessageStreamEvent, Error> {
        AsyncThrowingStream { continuation in
            Task {
                var allMessages: [MiniCPMCore.ChatMessage] = []

                // System prompt as separate message
                if let system = request.system {
                    allMessages.append(MiniCPMCore.ChatMessage(role: .system, text: system))
                }

                allMessages.append(contentsOf: Self.convertMessages(request.messages))

                let stream = engine.generate(messages: allMessages)
                let msgId = "msg_\(UUID().uuidString.prefix(24).lowercased())"

                // message_start
                continuation.yield(.messageStart(.init(
                    message: MessageResponse(
                        id: msgId,
                        type: "message",
                        role: "assistant",
                        content: [],
                        model: request.model,
                        stopReason: nil,
                        usage: .init(inputTokens: 0, outputTokens: 0)
                    )
                )))

                // content_block_start
                continuation.yield(.contentBlockStart(.init(
                    type: "content_block_start",
                    index: 0,
                    contentBlock: ContentBlock(type: "text", text: "")
                )))

                do {
                    for try await event in stream {
                        switch event {
                        case .textChunk(let text, _):
                            continuation.yield(.contentBlockDelta(.init(
                                type: "content_block_delta",
                                index: 0,
                                delta: .init(text: text)
                            )))
                        case .finished:
                            break
                        }
                    }
                } catch {
                    continuation.finish(throwing: error)
                    return
                }

                // content_block_stop
                continuation.yield(.contentBlockStop(.init(type: "content_block_stop", index: 0)))

                // message_delta + message_stop
                continuation.yield(.messageDelta(.init(
                    type: "message_delta",
                    delta: .init(stopReason: "end_turn"),
                    usage: nil
                )))
                continuation.yield(.messageStop)

                continuation.finish()
            }
        }
    }

    /// Perform a non-streaming Messages API call.
    public func messagesSync(
        request: MessageRequest
    ) async throws -> MessageResponse {
        var allMessages: [MiniCPMCore.ChatMessage] = []

        if let system = request.system {
            allMessages.append(MiniCPMCore.ChatMessage(role: .system, text: system))
        }
        allMessages.append(contentsOf: Self.convertMessages(request.messages))

        let stream = engine.generate(messages: allMessages)

        var fullText = ""
        for try await event in stream {
            switch event {
            case .textChunk(let text, _):
                fullText += text
            case .finished:
                break
            }
        }

        let msgId = "msg_\(UUID().uuidString.prefix(24).lowercased())"
        return MessageResponse(
            id: msgId,
            type: "message",
            role: "assistant",
            content: [ContentBlock(type: "text", text: fullText)],
            model: request.model,
            stopReason: "end_turn",
            usage: .init(inputTokens: 0, outputTokens: 0)
        )
    }

    // MARK: - Conversion

    internal static func convertMessages(_ messages: [AnthropicMessage]) -> [MiniCPMCore.ChatMessage] {
        messages.map { msg in
            let role: MiniCPMCore.ChatRole = msg.role == "assistant" ? .assistant : .user

            switch msg.content {
            case .string(let text):
                return MiniCPMCore.ChatMessage(role: role, text: text)
            case .blocks(let blocks):
                var converted: [MiniCPMCore.MessageContent] = []
                for block in blocks {
                    switch block.type {
                    case "text":
                        if let text = block.text {
                            converted.append(.text(text))
                        }
                    case "image":
                        if let source = block.source {
                            switch source.type {
                            case "base64":
                                // Base64 data needs to be decoded and saved to temp file by the caller
                                // For now, skip if not a file path
                                break
                            case "url":
                                if let url = source.url,
                                   (url.hasPrefix("/") || url.hasPrefix("file://")) {
                                    let path = url.hasPrefix("file://") ? String(url.dropFirst(7)) : url
                                    converted.append(.image(path))
                                }
                            default:
                                break
                            }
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
