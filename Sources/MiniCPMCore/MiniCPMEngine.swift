import Foundation
import MiniCPMBridge

/// The core MiniCPM inference engine.
///
/// Wraps the C bridge (MBMtmd) and exposes a clean async Swift API.
/// Thread-safe: all C calls are dispatched to a background queue.
public final class MiniCPMEngine: @unchecked Sendable {

    // MARK: - State

    private var context: OpaquePointer?
    private var params: MiniCPMParams?
    private var modelVersion: MiniCPMModelVersion = .v46
    private var isInitialized = false
    private var isGenerating = false

    private let queue = DispatchQueue(label: "com.minicpm.engine", qos: .userInitiated)
    private let lock = NSLock()

    // MARK: - Lifecycle

    public init() {}

    deinit {
        if let ctx = context {
            mb_mtmd_free(ctx)
        }
    }

    // MARK: - Initialize

    /// Initialize with a multimodal model (LLM + mmproj).
    public func initialize(params: MiniCPMParams, version: MiniCPMModelVersion = .v46, family: ModelFamily = .minicpm) async throws {
        try lock.protect {
            guard !isInitialized else { throw MiniCPMError.alreadyInitialized }
        }

        guard let mmprojPath = params.mmprojPath else {
            throw MiniCPMError.initializationFailed("mmprojPath required for multimodal init")
        }

        let ctx: OpaquePointer? = await withCheckedContinuation { continuation in
            queue.async {
                var cParams = params.toCParams()
                let result = params.modelPath.withCString { modelCStr in
                    mmprojPath.withCString { mmprojCStr in
                        mb_mtmd_init(modelCStr, mmprojCStr, &cParams)
                    }
                }
                continuation.resume(returning: result)
            }
        }

        guard let ctx else {
            throw MiniCPMError.initializationFailed("Failed to create inference context")
        }

        self.context = ctx
        self.params = params
        self.modelVersion = version
        mb_mtmd_set_model_version(ctx, Int32(version.rawValue))
        mb_mtmd_set_model_family(ctx, Int32(family.rawValue))
        self.isInitialized = true
    }

    /// Initialize with a text-only model (no mmproj).
    public func initializeTextOnly(params: MiniCPMParams, version: MiniCPMModelVersion = .v5, family: ModelFamily = .minicpm) async throws {
        try lock.protect {
            guard !isInitialized else { throw MiniCPMError.alreadyInitialized }
        }

        let ctx: OpaquePointer? = await withCheckedContinuation { continuation in
            queue.async {
                var cParams = params.toCParams()
                let result = params.modelPath.withCString { modelCStr in
                    mb_mtmd_init_text_only(modelCStr, &cParams)
                }
                continuation.resume(returning: result)
            }
        }

        guard let ctx else {
            throw MiniCPMError.initializationFailed("Failed to create text-only context")
        }

        self.context = ctx
        self.params = params
        self.modelVersion = version
        mb_mtmd_set_model_version(ctx, Int32(version.rawValue))
        mb_mtmd_set_model_family(ctx, Int32(family.rawValue))
        self.isInitialized = true
    }

    // MARK: - Generate

    /// Run inference on a list of messages, returning a stream of text chunks.
    ///
    /// The stream ends with `.finished` when generation completes.
    /// Callers can iterate the stream and accumulate text incrementally.
    public func generate(messages: [ChatMessage]) -> AsyncThrowingStream<GenerateEvent, Error> {
        AsyncThrowingStream { continuation in
            Task {
                guard isInitialized, let ctx = self.context else {
                    continuation.finish(throwing: MiniCPMError.contextNotInitialized)
                    return
                }
                guard !self.isGenerating else {
                    continuation.finish(throwing: MiniCPMError.generationInProgress)
                    return
                }

                self.isGenerating = true

                // Clear KV cache for a fresh generation
                _ = mb_mtmd_clean_kv_cache(ctx)

                do {
                    // Prefill all messages
                    for msg in messages {
                        try await self.prefillMessage(ctx, msg)
                    }

                    // Token generation loop
                    var tokenIndex = 0
                    while true {
                        guard self.isGenerating else { break }

                        let cToken: mb_mtmd_token = await withCheckedContinuation { cont in
                            self.queue.async {
                                cont.resume(returning: mb_mtmd_loop(ctx))
                            }
                        }

                        if let tokenPtr = cToken.token {
                            let text = String(cString: tokenPtr)
                            mb_mtmd_string_free(tokenPtr)
                            continuation.yield(.textChunk(text, index: tokenIndex))
                            tokenIndex += 1
                        }

                        if cToken.is_end {
                            continuation.yield(.finished)
                            break
                        }
                    }
                } catch {
                    continuation.finish(throwing: error)
                    self.isGenerating = false
                    return
                }

                self.isGenerating = false
                continuation.finish()
            }
        }
    }

    /// Stop an in-progress generation.
    public func stopGeneration() {
        isGenerating = false
    }

    /// Whether the loaded model supports image input (has a vision projector).
    public var supportsVision: Bool {
        guard let ctx = context else { return false }
        return mb_mtmd_supports_vision(ctx)
    }

    /// Whether the loaded model supports audio input (has an audio projector).
    /// Drives UI: only show the mic button when this is true (e.g. Gemma 4).
    public var supportsAudio: Bool {
        guard let ctx = context else { return false }
        return mb_mtmd_supports_audio(ctx)
    }

    /// Set image max slice count at runtime.
    public func setImageMaxSliceNums(_ n: Int) {
        guard let ctx = context else { return }
        mb_mtmd_set_image_max_slice_nums(ctx, Int32(n))
    }

    /// Release all resources.
    public func reset() {
        isGenerating = false
        if let ctx = context {
            mb_mtmd_free(ctx)
            context = nil
        }
        isInitialized = false
        params = nil
    }

    // MARK: - Private

    private func prefillMessage(_ ctx: OpaquePointer, _ msg: ChatMessage) async throws {
        let role = msg.role.rawValue

        // Collect images, video frames and text. We prefill the WHOLE turn in
        // one call (mb_mtmd_prefill_turn) so image embeddings land inside the
        // chat turn — required for Gemma, and correct for MiniCPM too.
        var imagePaths: [String] = []
        var framePaths: [String] = []
        var audioPaths: [String] = []
        var textPieces: [String] = []

        func collect(_ content: MessageContent) {
            switch content {
            case .text(let t):
                textPieces.append(t)
            case .image(let p):
                imagePaths.append(p)
            case .video(let frames):
                framePaths.append(contentsOf: frames)
            case .audio(let p):
                audioPaths.append(p)
            case .multipart(let parts):
                for p in parts { collect(p) }
            }
        }
        collect(msg.content)

        // Images, video frames and audio are all media for this turn (in order).
        // Images + video frames go before the text (image modality); audio goes
        // after the text — Gemma 4 modality convention, handled in the bridge.
        let imageGroup = imagePaths + framePaths
        let text = textPieces.joined(separator: "\n")

        try await prefillTurn(ctx, text: text, role: role,
                              imagePaths: imageGroup, audioPaths: audioPaths)
    }

    private func prefillTurn(_ ctx: OpaquePointer, text: String, role: String,
                             imagePaths: [String], audioPaths: [String]) async throws {
        let result: Int32 = await withCheckedContinuation { continuation in
            queue.async {
                let cImages = imagePaths.map { strdup($0) }
                let cAudio = audioPaths.map { strdup($0) }
                defer { cImages.forEach { free($0) }; cAudio.forEach { free($0) } }
                var imgArray: [UnsafePointer<CChar>?] = cImages.map { UnsafePointer($0) }
                var audArray: [UnsafePointer<CChar>?] = cAudio.map { UnsafePointer($0) }

                let r = text.withCString { textCStr in
                    role.withCString { roleCStr in
                        imgArray.withUnsafeMutableBufferPointer { ibuf in
                            audArray.withUnsafeMutableBufferPointer { abuf in
                                mb_mtmd_prefill_turn(ctx, textCStr, roleCStr,
                                                     ibuf.baseAddress, Int32(imagePaths.count),
                                                     abuf.baseAddress, Int32(audioPaths.count))
                            }
                        }
                    }
                }
                continuation.resume(returning: r)
            }
        }

        if result != 0 {
            let errorStr = mb_mtmd_get_last_error(ctx)
            let msg = errorStr != nil ? String(cString: errorStr!) : "Unknown prefill turn error"
            throw MiniCPMError.textAddFailed(msg)
        }
    }

    private func prefillText(_ ctx: OpaquePointer, text: String, role: String) async throws {
        let result: Int32 = await withCheckedContinuation { continuation in
            queue.async {
                let r = text.withCString { textCStr in
                    role.withCString { roleCStr in
                        mb_mtmd_prefill_text(ctx, textCStr, roleCStr)
                    }
                }
                continuation.resume(returning: r)
            }
        }

        if result != 0 {
            let errorStr = mb_mtmd_get_last_error(ctx)
            let msg = errorStr != nil ? String(cString: errorStr!) : "Unknown prefill text error"
            throw MiniCPMError.textAddFailed(msg)
        }
    }

    private func prefillImage(_ ctx: OpaquePointer, path: String) async throws {
        let result: Int32 = await withCheckedContinuation { continuation in
            queue.async {
                let r = path.withCString { pathCStr in
                    mb_mtmd_prefill_image(ctx, pathCStr)
                }
                continuation.resume(returning: r)
            }
        }

        if result != 0 {
            let errorStr = mb_mtmd_get_last_error(ctx)
            let msg = errorStr != nil ? String(cString: errorStr!) : "Unknown prefill image error"
            throw MiniCPMError.imageLoadFailed(msg)
        }
    }

    private func prefillFrame(_ ctx: OpaquePointer, path: String) async throws {
        let result: Int32 = await withCheckedContinuation { continuation in
            queue.async {
                let r = path.withCString { pathCStr in
                    mb_mtmd_prefill_frame(ctx, pathCStr)
                }
                continuation.resume(returning: r)
            }
        }

        if result != 0 {
            let errorStr = mb_mtmd_get_last_error(ctx)
            let msg = errorStr != nil ? String(cString: errorStr!) : "Unknown prefill frame error"
            throw MiniCPMError.imageLoadFailed(msg)
        }
    }
}

// MARK: - Generate Event

/// Events emitted during generation.
public enum GenerateEvent: Sendable {
    /// A chunk of generated text.
    case textChunk(String, index: Int)
    /// Generation completed normally.
    case finished
}

// MARK: - NSLock helper

private extension NSLock {
    func protect<T>(_ block: () throws -> T) rethrows -> T {
        lock()
        defer { unlock() }
        return try block()
    }
}
