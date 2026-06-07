# mobile-model-SDK

On-device multimodal LLM inference for iOS & macOS — a single Swift API that runs
small vision/audio language models **fully offline**, with **OpenAI- and
Anthropic-compatible** request formats.

Built on [llama.cpp](https://github.com/ggml-org/llama.cpp) (Metal backend) and
its `mtmd` multimodal stack. Designed to be **model-agnostic**: load any
supported GGUF model and the SDK auto-detects its capabilities (vision / audio)
and applies the correct chat template.

## Supported models

| Model | Text | Vision | Audio | Notes |
|---|---|---|---|---|
| **MiniCPM-V 4.6** (1.3B) | ✅ | ✅ | — | Most edge-friendly; great OCR/UI understanding |
| **Gemma 4 E2B / E4B** | ✅ | ✅ | ✅ | Native on-device speech (STT) via the audio projector |

Adding a new model is usually **zero code** — drop in its GGUF + mmproj and pick
the model family (`.minicpm` for the hand-rolled ChatML path, `.generic` for any
model whose chat template is embedded in the GGUF, e.g. Gemma).

## Features

- 🧠 **On-device** — no network, no API keys, data never leaves the device
- 🖼️ **Vision** — image & multi-image understanding, video frames
- 🎙️ **Audio** — native speech input on models with an audio projector (Gemma 4)
- 🔌 **OpenAI-compatible** — `ChatCompletionRequest` / streaming chunks
- 🔌 **Anthropic-compatible** — Messages API types / streaming events
- 🔍 **Capability auto-detection** — `engine.supportsVision` / `engine.supportsAudio`
  read straight from the loaded mmproj's projectors, so your UI adapts per model
- ⚡ **Streaming** — `AsyncThrowingStream` token-by-token output

## Installation

Swift Package Manager:

```swift
.package(url: "https://github.com/Shiyao-Huang/mobile-model-SDK.git", branch: "main")
```

Then add the products you need: `MiniCPMCore` (engine), `MiniCPMOpenAI`,
`MiniCPMAnthropic`.

> The repo does **not** ship model weights or the compiled `llama.xcframework`
> (too large). See [Setup](#setup) below.

## Setup

### 1. Build `llama.xcframework`

```bash
# Clone the llama.cpp-omni fork the SDK is built against
git clone --depth 1 https://github.com/tc-mb/llama.cpp-omni.git
# Build the iOS xcframework into Vendor/
LLAMA_CPP_SRC=$PWD/llama.cpp-omni \
DEST_DIR=$PWD/Vendor \
MINIMAL_MODE=ios \
./Scripts/build_xcframework.sh
# (set INCLUDE_VOXCPM2=1 to bundle on-device TTS as well)
```

### 2. Download a model (GGUF + mmproj)

- **MiniCPM-V 4.6**: <https://huggingface.co/openbmb/MiniCPM-V-4.6-gguf>
- **Gemma 4 E2B**: <https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF>

## Usage

### Swift API (streaming)

```swift
import MiniCPMCore

let engine = MiniCPMEngine()
try await engine.initialize(
    params: .recommended(modelPath: llmPath, mmprojPath: mmprojPath),
    family: .minicpm            // or .gemma
)

// Capabilities are now known:
if engine.supportsAudio { /* show a mic button */ }

let messages = [
    ChatMessage(role: .user, content: .multipart([
        .image(imagePath),
        .text("What's in this screenshot?")
    ]))
]
for try await event in engine.generate(messages: messages) {
    if case .textChunk(let t, _) = event { print(t, terminator: "") }
}
```

### Native speech (Gemma 4)

```swift
// Record 16kHz mono WAV, then:
let messages = [
    ChatMessage(role: .user, content: .multipart([
        .text("Transcribe and respond to this audio."),
        .audio(wavPath)         // audio goes AFTER text (Gemma modality order)
    ]))
]
```

### OpenAI-compatible

```swift
import MiniCPMOpenAI

let openai = MiniCPMOpenAI(engine: engine)
let req = ChatCompletionRequest(messages: [.init(role: "user", text: "Hello")], stream: true)
for try await chunk in openai.chatCompletion(request: req) {
    print(chunk.choices.first?.delta.content ?? "", terminator: "")
}
```

## Architecture

```
Your App
  ├─ MiniCPMOpenAI      OpenAI ChatCompletion types + adapter
  ├─ MiniCPMAnthropic   Anthropic Messages API types + adapter
  └─ MiniCPMCore        MiniCPMEngine (async streaming, capability detection)
        └─ MiniCPMBridge  pure-C bridge over llama.cpp mtmd
              └─ llama.xcframework  (Metal)
```

Chat templates: MiniCPM uses a hand-rolled ChatML path; everything else
(`.generic`) renders from the GGUF-embedded `chat_template` via
`llama_chat_apply_template`. Image markers are placed before the text and audio
markers after, matching Gemma 4's modality convention. Image + text + audio are
tokenized in a **single** `mtmd_tokenize` call so multimodal embeddings land
inside the chat turn.

## License

Apache-2.0. See [LICENSE](LICENSE).

Built on [llama.cpp](https://github.com/ggml-org/llama.cpp) and the
[llama.cpp-omni](https://github.com/tc-mb/llama.cpp-omni) fork. Model weights are
subject to their own licenses (MiniCPM, Gemma).
