# LLM-Engine

A C++20 project for building a CPU-based large language model (LLM) inference engine.

The project is currently in its model-file loading foundation. It can open a GGUF
file, read its metadata, and locate tensor data. Tokenization, model execution,
and text generation are not implemented yet.

## Project status

### Implemented

- C++20 project setup with CMake.
- Pinned third-party dependencies fetched through CMake FetchContent.
- GGUF file opening and validation.
- Read-only memory mapping of a GGUF file with POSIX `mmap`.
- GGUF metadata parsing through the GGML/GGUF library.
- Metadata accessors for strings, unsigned integers, and floating-point values.
- Tensor lookup by name.
- Tensor information access: dimensions, GGML type, data pointer, and byte size.
- Bounds checking to ensure the final tensor data fits inside the mapped file.
- RAII cleanup for the file mapping and GGUF metadata.

### Not implemented yet

- Hugging Face model loading.
- GGUF conversion.
- Tokenizer implementation.
- Loading model weights into an execution-ready model structure.
- CPU tensor operations and transformer layers.
- KV cache and attention execution.
- Sampling and token generation.
- A functional command-line interface.
- Automated unit and integration tests.

## Repository structure

```text
LLM-Engine/
├── cmake/
│   ├── Dependencies.cmake
│   └── llama-startup.patch
├── include/
│   └── cpuinfer/
│       ├── gguf.hpp
│       └── mapped_bytes.hpp
├── src/
│   ├── gguf.cpp
│   └── main.cpp
├── models/                 # Local model files; not committed
├── build/                  # Generated build files; not committed
├── .gitignore
├── CMakeLists.txt
└── Readme.md
```

## Architecture: current GGUF loading path

```text
GGUF file on disk
      |
      v
GgufFile::Open()
      |
      +--> Open and validate the file
      |
      +--> Map file into memory (mmap)
      |
      +--> Parse GGUF metadata (gguf_init_from_buffer)
      |
      +--> Validate the final tensor's file range
      |
      v
GgufFile
      |
      +--> GetString() / GetUnsigned() / GetFloat()
      |
      +--> FindTensor() / RequireTensor()
      |
      v
GgufTensorInfo
      |
      +--> Tensor dimensions
      +--> GGML data type
      +--> Pointer to tensor bytes
      +--> Tensor size in bytes
```

The GGUF library parses the binary file format. CPUInfer wraps that functionality
and provides a smaller interface for the rest of the engine.

The tensor data pointer refers to bytes in the memory-mapped file. The current
reader does not copy tensor weights into a separate allocation and does not run
inference.

## Requirements

The current GGUF reader uses POSIX APIs such as `mmap`, `fstat`, and
`munmap`. Build this project in Linux or WSL2 with an Ubuntu distribution.

Required tools:

- C++20 compiler (GCC or Clang)
- CMake 3.20 or newer
- Ninja
- Git

On Ubuntu/WSL2, install the build tools with:

```bash
sudo apt update
sudo apt install -y build-essential cmake ninja-build git
```

## Build

Run these commands from the repository root inside WSL2/Linux:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

CMake downloads the pinned third-party dependencies declared in
`cmake/Dependencies.cmake`. The first configure/build therefore needs an
internet connection.

To start from a clean generated build directory:

```bash
rm -rf build
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

## Downloading a Hugging Face model

The following commands download the original Hugging Face model files. They do
not convert the model to GGUF, and the current C++ executable does not load these
files yet.

Create and activate a Python virtual environment if you want to use the Hugging
Face CLI:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -U huggingface_hub
hf download Qwen/Qwen3-0.6B --local-dir models/hf/Qwen3-0.6B
```

Keep downloaded model weights and generated build files out of Git.

## Core components

| Component | Current responsibility |
|---|---|
| GGUF | Binary model-file format containing metadata and tensor weights |
| GGML/GGUF library | Parses GGUF metadata and exposes tensor descriptions |
| `GgufFile` | Opens a GGUF file and provides metadata/tensor lookup methods |
| `MappedBytes` | Owns the read-only memory mapping and unmaps it on destruction |
| `GgufTensorInfo` | Describes a tensor's dimensions, type, data pointer, and size |
| `main.cpp` | Entry point; currently a placeholder |

## Development notes

- Keep the implementation in C++.
- Use CMake as the build system.
- Use `clang-format` for C++ formatting.
- Keep Hugging Face downloads, converted models, and build artifacts out of Git.
- Do not describe a roadmap item as implemented until the code and tests support it.

## Next steps

1. Add tests for GGUF metadata and tensor lookup.
2. Add a small model-inspection command to the CLI.
3. Introduce a model configuration structure populated from GGUF metadata.
4. Implement tokenizer loading and tokenization.
5. Build CPU tensor operations and transformer execution.
6. Add KV-cache management, sampling, and token generation.



#tokenizer
      every alphabet is a new token -> rejected
      every word is a token -> not sufficient as old word based system can reject old word and fit new words making our szie of data gb's

      pieces of wrods -> common word it new token, rare words a few common pieces and small pieces can spill out any text


      who decides the text -> it is done y byte pair encoding written in utf-8

      GPT 2 brought - G with a dot for space and C with a dot for a newline they made a table for this 
      so it is basically a storage trick

      before this BPE runs there is a pre tokenizer regerx by a pttern matching rule like dog. , dog, dog!, dog?
      gpt-2 never mege kinds across kind of characters 

      they use regular expression tokenizer.ggml.pre and we use one token per digit for consisten


## Transformer Architecture: Attention

The attention mechanism allows each token to look at previous tokens and decide which information is important for producing its representation.

The implementation follows the Qwen3-style attention architecture, using RMSNorm, Grouped Query Attention (GQA), QK-Norm, and Rotary Position Embeddings (RoPE).

### Multi-Head Self-Attention (GQA)

For an example token at position 4 (`"is"`), the attention computation works as follows:

```text
Residual stream: "is" → 1,024 dimensions
             |
             v
          RMSNorm
             |
       +-----+-----+
       |     |     |
       Q     K     V
    2,048  1,024 1,024
       |     |     |
    16 heads 8 heads 8 heads
    × 128    × 128   × 128
       |     |
    QK-Norm  QK-Norm
       |     |
      RoPE   RoPE
       |     |
       +-----+-----+
             |
       Attention scores
             |
       Scaling + Mask
             |
          Softmax
             |
       Weighted sum of V
             |
       Concatenate heads
             |
       Output projection
        2,048 → 1,024
             |
       Residual addition
```

### 1. Input Normalisation

The input residual stream contains a 1,024-dimensional representation of the current token.

RMSNorm normalises the vector before passing it to the attention projections.

### 2. Query, Key and Value Projections

The normalised input is projected into three separate representations:

| Projection | Dimensions | Head configuration |
|---|---:|---|
| Query (Q) | 2,048 | 16 × 128 |
| Key (K) | 1,024 | 8 × 128 |
| Value (V) | 1,024 | 8 × 128 |

This architecture uses Grouped Query Attention (GQA).

There are 16 query heads but only 8 key/value heads. Each KV head is shared by two query heads.

### 3. QK-Norm and RoPE

Query and key vectors pass through QK-Norm to control their magnitude.

RoPE (Rotary Position Embeddings) applies positional information to query and key vectors.

The value vectors do not pass through either operation.

### 4. Attention Score Calculation

Each query head calculates its similarity with the corresponding key head across the available tokens.

For position 4, the token can attend to tokens at positions 0, 1, 2, 3 and 4.

The attention scores are calculated using scaled dot-product attention:

```math
Scores = \\frac{QK^T}{\\sqrt{d_k}}
```

Since each head has 128 dimensions:

```math
\\frac{1}{\\sqrt{128}} \\approx 0.0884
```

The scores are scaled before applying softmax.

### 5. Softmax

Softmax converts the attention scores into probabilities that sum to 1.

The process:

1. Calculate the exponential of each score.
2. Divide each exponential by the sum of all exponentials.

For example:

```text
Attention probabilities:

[0.000, 0.001, 0.084, 0.840, 0.075]
```

The higher the probability, the more attention the current token gives to that position.

### 6. Weighted Sum of Values

Each attention probability is multiplied by its corresponding value vector.

```math
Output = AttentionWeights \\times V
```

The five value vectors (128 dimensions each) are combined into one weighted representation per query head.

This is where information from different tokens gets mixed.

### 7. Concatenation and Output Projection

The outputs of all 16 query heads are concatenated:

```text
16 heads × 128 dimensions = 2,048 dimensions
```

The concatenated representation passes through the output projection (`attn_output`):

```text
2,048 → 1,024 dimensions
```

This brings the attention output back to the original residual stream dimension.

### 8. Residual Connection

The attention output is added to the original input residual stream:

```math
Output = Input + AttentionOutput
```

This preserves the original token representation while incorporating information gathered from other tokens.

### KV Cache and Autoregressive Generation

During inference, when a new token arrives, previously computed keys and values can be reused through the KV cache.

For example, when position 5 arrives, the engine can reuse the keys and values from positions 0–4 rather than recomputing them.

The new token's query is calculated, and attention is performed over the cached keys and values plus the new token's own key and value.

This avoids repeatedly calculating the same K and V projections during autoregressive generation.