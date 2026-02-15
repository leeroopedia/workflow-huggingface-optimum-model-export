# Hugging Face Optimum Model Export

> Export pretrained Hugging Face models to optimized inference formats (ONNX, OpenVINO, TFLite) using the Optimum exporters framework.

## Overview

### What is this?

This workflow provides a structured, step-by-step process for converting pretrained models from PyTorch into optimized formats suitable for production deployment. It wraps the Hugging Face [Optimum](https://github.com/huggingface/optimum) exporters framework, breaking the export process into clear, composable stages: task resolution, configuration construction, model loading, decomposition, dummy input generation, and output validation.

### Why use this?

Deploying ML models in production often requires converting them from their training format (PyTorch) into runtime-optimized formats like ONNX. This conversion involves several steps that are easy to get wrong: identifying the correct task and input/output signatures, handling multi-component models (encoder-decoder, diffusion pipelines), generating properly shaped dummy inputs for tracing, and validating that the exported model produces numerically correct outputs. This workflow codifies that process so each step is explicit and verifiable.

### When to use this?

Use this workflow when moving a pretrained Hugging Face model from research/training to a production inference environment that requires:

- **ONNX Runtime** for cross-platform CPU/GPU inference
- **OpenVINO** for Intel hardware acceleration (CPUs, VPUs, iGPUs)
- **TFLite** for mobile and edge deployment
- **TensorRT** (via ONNX) for NVIDIA GPU optimization

**Example use cases:**

- Exporting a BERT text classifier to ONNX for serving via Triton Inference Server
- Converting a Stable Diffusion pipeline to ONNX for deployment on diverse hardware
- Preparing a T5 encoder-decoder model for OpenVINO inference on Intel CPUs
- Exporting a ViT image classifier to TFLite for on-device mobile inference

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 2.1+
- An internet connection (for downloading models from the Hugging Face Hub)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-huggingface-optimum-model-export.git
cd workflow-huggingface-optimum-model-export
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run the full export workflow for a BERT model
python scripts/export_model.py --model bert-base-uncased --format onnx

# Specify a task explicitly
python scripts/export_model.py --model t5-small --task text2text-generation --format onnx

# List supported models and tasks
python scripts/list_supported_models.py --format onnx

# List tasks for a specific model type
python scripts/list_supported_models.py --model-type bert
```

---

## Project Structure

```
workflow-huggingface-optimum-model-export/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml                  # Default export parameters
├── src/
│   ├── __init__.py
│   ├── task_manager/                 # Step 1: Task & model resolution
│   │   ├── __init__.py
│   │   └── resolver.py               # TasksManager wrapper for task inference
│   ├── export_config/                # Step 2: Export config construction
│   │   ├── __init__.py
│   │   └── constructor.py            # Builds backend-specific ExporterConfig
│   ├── model_loading/                # Step 3: Model loading & preparation
│   │   ├── __init__.py
│   │   └── loader.py                 # Loads models, applies config overrides
│   ├── decomposition/                # Step 4: Multi-component model splitting
│   │   ├── __init__.py
│   │   └── splitter.py               # Encoder-decoder & diffusion decomposition
│   ├── dummy_inputs/                 # Step 5: Dummy input generation
│   │   ├── __init__.py
│   │   └── generator.py              # Architecture-specific input generation
│   └── validation/                   # Step 6: Export validation
│       ├── __init__.py
│       └── validator.py              # Numerical output comparison
├── scripts/
│   ├── export_model.py               # Main export entry point
│   ├── list_supported_models.py      # Query supported models/tasks
│   └── validate_export.py            # Validate exported vs original model
└── tests/
    ├── __init__.py
    └── test_validation.py            # Unit tests for validation logic
```

**Why this structure?** Each directory under `src/` maps directly to one of the six workflow steps documented in the Optimum export pipeline. This makes it straightforward to understand, modify, or extend any individual step without touching the others. The `scripts/` directory provides clear entry points, and `config/` centralizes parameters.

---

## Configuration

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model` | HuggingFace model ID or local path | (required) |
| `--task` | ML task (auto-detected if omitted) | `null` |
| `--format` | Export format: `onnx` or `tflite` | `onnx` |
| `--output` | Output directory | `./exported_model` |
| `--library` | Model library: `transformers`, `diffusers`, `timm`, `sentence_transformers` | auto |
| `--int-dtype` | Integer precision: `int64`, `int32`, `int8` | `int64` |
| `--float-dtype` | Float precision: `fp32`, `fp16`, `bf16` | `fp32` |
| `--device` | Device for model loading | `cpu` |
| `--token` | HuggingFace auth token for private models | `null` |
| `--cache-dir` | Model cache directory | HF default |

You can also set defaults in `config/default.yaml`.

---

## Detailed Usage

### Step-by-Step Guide

The export workflow follows six sequential steps:

**1. Task and Model Resolution**
The workflow identifies which ML task the model performs (e.g., text-classification, image-classification, text-generation). This maps the model to the correct AutoModel class and determines the expected input/output signatures. Supports 30+ tasks across NLP, vision, audio, and multimodal domains.

**2. Export Configuration Construction**
A backend-specific export configuration is built for the resolved model type and task. This configuration defines input/output tensor specifications, dynamic axes for variable-length inputs, the dummy input generator classes to use, and absolute tolerance thresholds for validation.

**3. Model Loading and Preparation**
The pretrained model is loaded from the Hub or a local directory, placed in eval mode, and any config overrides are applied (e.g., disabling `use_cache` for clean export tracing).

**4. Model Decomposition (if needed)**
Multi-component models are split into individually exportable submodels:
- **Encoder-decoder** (T5, BART): encoder + decoder + decoder-with-past
- **Diffusion pipelines** (Stable Diffusion): text_encoder + unet + vae_encoder + vae_decoder
- **Single-component models** skip this step

**5. Dummy Input Generation and Tracing**
Architecture-specific dummy inputs are generated for each component. These inputs drive the model tracing process, producing the computational graph in the target format.

**6. Export Validation**
The exported model's outputs are compared against the original PyTorch model using per-tensor absolute tolerance thresholds. Mismatches in output names, shapes, or values are reported.

### Advanced Options

```bash
# Export with float16 precision
python scripts/export_model.py --model bert-base-uncased --float-dtype fp16

# Export a private model
python scripts/export_model.py --model my-org/private-model --token hf_xxxxx

# Validate an already-exported model
python scripts/validate_export.py --model bert-base-uncased --exported-dir ./exported_model

# Use a specific cache directory
python scripts/export_model.py --model bert-base-uncased --cache-dir /data/hf_cache
```

### Performing the Actual ONNX Export

This workflow prepares and validates the export pipeline. To produce the actual ONNX files, use the Optimum CLI:

```bash
# Install the ONNX exporter
pip install optimum[exporters]

# Export to ONNX
optimum-cli export onnx --model bert-base-uncased ./exported_model/
```

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

The codebase uses type hints throughout and follows standard Python conventions. Each module includes docstrings with Args/Returns documentation.

---

## References

- [Hugging Face Optimum](https://github.com/huggingface/optimum) - Source implementation
- [Optimum Documentation](https://huggingface.co/docs/optimum) - Official docs
- [ONNX Runtime](https://onnxruntime.ai/) - ONNX inference engine
- [OpenVINO](https://docs.openvino.ai/) - Intel inference toolkit

---

## License

Apache License 2.0 - See the [Hugging Face Optimum license](https://github.com/huggingface/optimum/blob/main/LICENSE) for details.
