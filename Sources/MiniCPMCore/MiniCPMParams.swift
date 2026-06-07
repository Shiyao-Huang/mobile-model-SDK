import Foundation
import MiniCPMBridge

/// Inference parameters for MiniCPM engine.
public struct MiniCPMParams: Sendable {

    public let modelPath: String
    public let mmprojPath: String?
    public let nPredict: Int
    public let nCtx: Int
    public let nThreads: Int
    public let temperature: Float
    public let useGPU: Bool
    public let mmprojUseGPU: Bool
    public let warmup: Bool
    public let nUbatch: Int
    public let imageMaxSliceNums: Int
    public let imageMaxTokens: Int

    public init(
        modelPath: String,
        mmprojPath: String? = nil,
        nPredict: Int = 512,
        nCtx: Int = 4096,
        nThreads: Int = 4,
        temperature: Float = 0.7,
        useGPU: Bool = true,
        mmprojUseGPU: Bool = true,
        warmup: Bool = true,
        nUbatch: Int = 0,
        imageMaxSliceNums: Int = -1,
        imageMaxTokens: Int = -1
    ) {
        self.modelPath = modelPath
        self.mmprojPath = mmprojPath
        self.nPredict = nPredict
        self.nCtx = nCtx
        self.nThreads = nThreads
        self.temperature = temperature
        self.useGPU = useGPU
        self.mmprojUseGPU = mmprojUseGPU
        self.warmup = warmup
        self.nUbatch = nUbatch
        self.imageMaxSliceNums = imageMaxSliceNums
        self.imageMaxTokens = imageMaxTokens
    }

    internal func toCParams() -> mb_mtmd_params {
        var params = mb_mtmd_params_default()
        params.n_predict = Int32(nPredict)
        params.n_ctx = Int32(nCtx)
        params.n_ubatch = Int32(nUbatch)
        params.n_threads = Int32(nThreads)
        params.temperature = temperature
        params.use_gpu = useGPU
        params.mmproj_use_gpu = mmprojUseGPU
        params.warmup = warmup
        params.image_max_tokens = Int32(imageMaxTokens)
        params.image_max_slice_nums = Int32(imageMaxSliceNums)
        return params
    }

    public static func recommended(
        modelPath: String,
        mmprojPath: String? = nil
    ) -> MiniCPMParams {
        let tier = DeviceMemoryProbe.currentTier
        return MiniCPMParams(
            modelPath: modelPath,
            mmprojPath: mmprojPath,
            nCtx: tier.recommendedNCtx,
            nUbatch: tier.recommendedUbatch
        )
    }

    /// Low-memory preset for large models on memory-constrained devices
    /// (e.g. Gemma 4 E2B with both vision+audio projectors on iPad mini).
    /// Trims KV cache (nCtx 4096 ≈ 48MB vs 384MB) to lower memory.
    ///
    /// NOTE: nUbatch MUST stay >= a single image's token count. Image encoding
    /// uses non-causal attention which requires `n_ubatch >= n_tokens` in one
    /// batch (llama-context.cpp asserts this). Gemma images produce several
    /// hundred tokens, so 512 is the safe floor — going lower (e.g. 128) crashes
    /// with "non-causal attention requires n_ubatch >= n_tokens".
    public static func lite(
        modelPath: String,
        mmprojPath: String? = nil
    ) -> MiniCPMParams {
        MiniCPMParams(
            modelPath: modelPath,
            mmprojPath: mmprojPath,
            nCtx: 4096,
            warmup: false,
            nUbatch: 512
        )
    }
}
