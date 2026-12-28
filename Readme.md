
# LLM-Engine

A CPU-based LLM inference engine built from scratch in C++.

## Architecture

```text
LLM-Engine/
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
│   │   └── gguf/               # Converted GGUF models
│   │
│   ├── model.cpp
│   ├── tokenizer.cpp
│   └── inference.cpp
│
├── .venv/                      # Python virtual environment (not committed)
├── .gitignore
└── CMakeLists.txt
```

## Environment Setup

### 1. Create Python Virtual Environment

```powershell
py -m venv .venv
```

### 2. Activate Virtual Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install Hugging Face Hub

```powershell
python -m pip install --upgrade pip
python -m pip install -U huggingface_hub
```

### 4. Download Hugging Face Model

```powershell
hf download Qwen/Qwen3-0.6B --local-dir models/hf/Qwen3-0.6B
```

## Model Loading & Inference Pipeline

```text
Hugging Face Model
       │
       ▼
   GGUF Conversion
       │
       ▼
      GGUF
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
   CPUInfer Engine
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

```powershell
.\build\cpuinfer.exe --model models/gguf/Qwen3-0.6B.gguf
```

## Core Responsibilities

| Component | Responsibility |
|---|---|
| GGUF | Model metadata and tensor storage |
| GGML | Tensor representation and computation primitives |
| CPUInfer | Model loading and CPU inference |
| Tokenizer | Converts input text into token IDs |
| Inference Engine | Executes model operations and generates tokens |
| CLI | Accepts model paths and runtime arguments |

## Development Guidelines

- Implement the inference engine in C++.
- Use CMake as the build system.
- Keep downloaded Hugging Face models separate from converted GGUF models.
- Keep `.venv`, build artifacts and model weights out of Git.
- Use Prettier for Markdown and configuration formatting.
- Use clang-format for C++ formatting.


##byte formula general ->  row major(r*row_length + c) * 4

column manjor -> c*3 + r

c,c++,gguf uses row major

tensorrs layout -> [1024, 151936]{
    which means 151936 rows and 1024 words in each row
}



