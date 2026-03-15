# Docling PDF Processing Scripts for DGX Spark

Scripts for converting PDFs to Markdown using [Docling](https://github.com/docling-project/docling) on NVIDIA DGX Spark (Dell Pro Max GB10) with GPU acceleration.

Supports two modes:
- **Standard** — Layout detection + OCR (CPU-based, fast)
- **VLM** — IBM Granite Docling 258M vision-language model (GPU-based, best quality for scans/complex layouts)

## Prerequisites

- NVIDIA DGX Spark or Dell Pro Max GB10 (ARM64 Grace Hopper)
- Python 3.10+
- Docker (for VLM mode)
- `jq` (for argument passing)

## Quick Start

### Standard Mode

Best for clean digital PDFs:

```bash
./scripts/docling-process.sh --output output/ input_pdfs/
```

### VLM Mode

Best for scanned documents, complex layouts, or handwritten content:

```bash
# 1. Start the vLLM server (if not already running)
./scripts/vllm-docling.sh

# 2. Wait for it to load (watch for "Uvicorn running")
docker logs -f vllm-docling  # Ctrl+C when ready

# 3. Process PDFs with VLM
./scripts/docling-process.sh --vlm --output output/ input_pdfs/
```

---

## Scripts

### docling-process.sh

```bash
./scripts/docling-process.sh [OPTIONS] <input.pdf|directory>
```

| Option | Description |
|--------|-------------|
| `--vlm` | Use VLM pipeline (requires vLLM server running) |
| `--url URL` | Custom VLM endpoint URL |
| `--output DIR` | Output directory for markdown files (default: same as input) |

**Examples:**

```bash
# Process all PDFs in a directory
./scripts/docling-process.sh --output output/ input_pdfs/

# Process a single PDF
./scripts/docling-process.sh --output output/ input_pdfs/my-document.pdf

# Process with VLM for best quality
./scripts/docling-process.sh --vlm --output output/ input_pdfs/

# Custom VLM endpoint
./scripts/docling-process.sh --vlm --url http://remote-server:8002/v1/chat/completions input_pdfs/
```

**Environment variables:**

| Variable | Default | Description |
|----------|---------|-------------|
| `OUTPUT_DIR` | *(same as input)* | Override output directory |
| `DOCLING_VLM_URL` | `http://localhost:8002/v1/chat/completions` | VLM endpoint |
| `DOCLING_BATCH_SIZE` | `64` | Batch size for GPU processing |
| `DOCLING_CONCURRENCY` | `16` | VLM concurrent requests |
| `DOCLING_VENV` | `~/.venv/docling` | Virtual environment location |

**Output:**

- Markdown files are created in the output directory with the same base name as the PDF
- A `processing_manifest.json` file is created with metadata about each processed file

### vllm-docling.sh

```bash
./scripts/vllm-docling.sh          # Start the server
./scripts/vllm-docling.sh stop     # Stop the server
```

| Setting | Value |
|---------|-------|
| Port | 8002 |
| Model | ibm-granite/granite-docling-258M |
| GPU Memory | ~5% (~1-2GB) |
| Container Name | vllm-docling |

**Environment variables:**

| Variable | Default | Description |
|----------|---------|-------------|
| `VLLM_DOCLING_PORT` | `8002` | Server port |
| `VLLM_DOCLING_GPU_UTIL` | `0.05` | GPU memory fraction |
| `VLLM_IMAGE` | `nvcr.io/nvidia/vllm:26.01-py3` | Docker image |
| `HF_TOKEN` | *(none)* | Hugging Face token |

---

## When to Use Each Mode

### Standard Mode

Use for:
- Clean digital PDFs (not scanned)
- Well-formatted documents
- Simple layouts

Performance: ~2-3 minutes per file (CPU-based)

### VLM Mode

Use for:
- Scanned documents
- Complex layouts (multi-column, mixed content)
- Documents with handwriting
- Poor quality PDFs

Performance: ~3-4 minutes per file (GPU-based, 80-90% GPU usage)

---

## First Run

On first run, `docling-process.sh` will automatically:
1. Create a Python virtual environment at `~/.venv/docling`
2. Install PyTorch with CUDA support
3. Install Docling

This takes a few minutes but only happens once.

---

## Troubleshooting

### "CUDA out of memory" or nvrtc errors

The scripts force CPU mode for PDF rasterization to avoid CUDA JIT compilation issues on the DGX Spark's ARM64 architecture. If you see CUDA errors, ensure you're using the latest version of the scripts.

### VLM returns empty results

1. Check the vLLM server is running: `docker ps | grep vllm-docling`
2. Check the server health: `curl http://localhost:8002/health`
3. Check the server logs: `docker logs vllm-docling`

### "externally-managed-environment" pip error

The scripts use an isolated virtual environment (`~/.venv/docling`) to avoid this issue. If you still encounter it, ensure you're running the script directly rather than from within another venv.

### vLLM server won't start (max_model_len error)

The script sets `--max-model-len 8192` which matches the Granite Docling model's maximum context.

---

## Known Issues

### Docling Bug #2868

The VLM pipeline includes a workaround for [Docling issue #2868](https://github.com/docling-project/docling/issues/2868). The DOCTAGS response format doesn't parse correctly with vLLM, so MARKDOWN format is used instead, with post-processing to strip `<loc_X>` coordinate tags.

---

## License

MIT
