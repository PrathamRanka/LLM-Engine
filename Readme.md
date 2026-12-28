
## Architecture

```text
cpuinfer/
│
├── cmake/
│
├── include/
│   └── cpuinfer/
│       ├── model.hpp
│       ├── tokenizer.hpp
│       └── inference.hpp
│
├── src/
│   ├── models/
│   │   ├── hf/                 # Original models downloaded from Hugging Face
│   │   └── gguf/               # Converted models consumed by our program
│   │
│   ├── model.cpp
│   ├── tokenizer.cpp
│   └── inference.cpp
│
└── CMakeLists.txt
```

## Model Loading & Inference Pipeline

```text
Hugging Face Model
       │
       ▼
   GGUF Format
       │
       ▼
      GGML
       │
       ├── Tensor Names
       ├── Tensor Shapes
       ├── Tensor Offsets
       └── Tensor Data
       │
       ▼
    llama.cpp
       │
       ├── Model Loading
       │
       ├── Tokenizer
       │      │
       │      ▼
       │   Input Text
       │      │
       │      ▼
       │   Token IDs
       │
       └── Inference
              │
              ▼
          Logits
              │
              ▼
         Next Token
              │
              ▼
        Generated Text
```

## CLI Usage

Load a model by passing its GGUF file path:

```bash
./cpuinfer --model path/to/model.gguf
```

Example:

```bash
./cpuinfer --model models/gguf/tinyllama.gguf
```

## Core Responsibilities

| Component | Responsibility |
|---|---|
| GGUF | Model metadata and tensor storage |
| GGML | Tensor representation and computation primitives |
| llama.cpp | Reference for model loading and tokenizer implementation |
| Tokenizer | Converts input text into token IDs |
| CPUInfer | Implements CPU-based model inference |
| CLI | Accepts model paths and runtime arguments |
```
