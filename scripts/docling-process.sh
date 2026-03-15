#!/usr/bin/env bash
# docling-process.sh — Process PDFs with Docling + Granite VLM on DGX Spark
#
# Converts PDFs to Markdown using Docling with GPU acceleration.
# Optionally uses the Granite Docling VLM for highest quality extraction.
#
# Usage:
#   ./scripts/docling-process.sh input.pdf                    # Single file
#   ./scripts/docling-process.sh /path/to/pdfs/               # Directory
#   ./scripts/docling-process.sh --vlm input.pdf              # Use VLM pipeline (best quality)
#   ./scripts/docling-process.sh --vlm --url http://... dir/  # Custom VLM endpoint
#
# Modes:
#   Standard (default): Uses layout detection + OCR, ~6x faster than CPU
#   VLM (--vlm):        Uses Granite Docling 258M for best table/structure extraction
#                       Requires: ./scripts/vllm-docling.sh running on port 8002
#
# Output:
#   Creates .md files alongside input PDFs (or in OUTPUT_DIR if set)
#
# Environment variables:
#   OUTPUT_DIR=/path/to/output    Override output directory
#   DOCLING_VLM_URL=http://...    VLM endpoint (default: http://localhost:8002/v1/chat/completions)
#   DOCLING_BATCH_SIZE=64         Batch size for GPU processing
#   DOCLING_CONCURRENCY=16        VLM concurrent requests
#   DOCLING_VENV=~/.venv/docling  Virtual environment location

set -euo pipefail

# --- Defaults ---
USE_VLM=false
VLM_URL="${DOCLING_VLM_URL:-http://localhost:8002/v1/chat/completions}"
BATCH_SIZE="${DOCLING_BATCH_SIZE:-64}"
CONCURRENCY="${DOCLING_CONCURRENCY:-16}"
OUTPUT_DIR="${OUTPUT_DIR:-}"
VENV_DIR="${DOCLING_VENV:-$HOME/.venv/docling}"

# --- Parse arguments ---
INPUTS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --vlm)
      USE_VLM=true
      shift
      ;;
    --url)
      VLM_URL="$2"
      USE_VLM=true
      shift 2
      ;;
    --output|-o)
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --help|-h)
      echo "Usage: $0 [--vlm] [--url URL] [--output DIR] <input.pdf|directory>"
      echo ""
      echo "Options:"
      echo "  --vlm         Use Granite Docling VLM for best quality (requires vllm-docling.sh)"
      echo "  --url URL     Custom VLM endpoint URL"
      echo "  --output DIR  Output directory (default: same as input)"
      echo ""
      echo "Examples:"
      echo "  $0 document.pdf"
      echo "  $0 --vlm /path/to/pdfs/"
      echo "  $0 --vlm --output /data/output ~/pdfs/"
      exit 0
      ;;
    *)
      INPUTS+=("$1")
      shift
      ;;
  esac
done

if [ ${#INPUTS[@]} -eq 0 ]; then
  echo "Error: No input files or directories specified."
  echo "Usage: $0 [--vlm] <input.pdf|directory>"
  exit 1
fi

# --- Setup virtual environment ---
setup_venv() {
  if [ ! -d "$VENV_DIR" ]; then
    echo "Creating virtual environment at $VENV_DIR..."
    python3 -m venv "$VENV_DIR"
  fi

  # Activate venv
  source "$VENV_DIR/bin/activate"

  # Check if docling is installed in venv
  if ! python -c "import docling" 2>/dev/null; then
    echo "Installing Docling (this may take a few minutes on first run)..."
    pip install --upgrade pip --quiet
    # Install PyTorch with CUDA support first
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 --quiet
    # Then install docling
    pip install docling --quiet
    echo "Docling installed successfully."
  fi
}

# --- Check dependencies ---
if ! command -v python3 &>/dev/null; then
  echo "Error: python3 not found"
  exit 1
fi

# Setup and activate virtual environment
setup_venv

# If using VLM, check if server is running
if [ "$USE_VLM" = true ]; then
  VLM_HOST=$(echo "$VLM_URL" | sed -E 's|https?://([^:/]+).*|\1|')
  VLM_PORT=$(echo "$VLM_URL" | sed -E 's|.*:([0-9]+).*|\1|')
  if ! curl -s "http://${VLM_HOST}:${VLM_PORT}/health" >/dev/null 2>&1; then
    echo "Warning: VLM server not responding at $VLM_URL"
    echo "Start it with: ./scripts/vllm-docling.sh"
    echo ""
    read -p "Continue without VLM (standard pipeline)? [y/N] " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
      exit 1
    fi
    USE_VLM=false
  fi
fi

# --- Generate Python processing script ---
SCRIPT_FILE=$(mktemp /tmp/docling_process_XXXXXX.py)

cat > "$SCRIPT_FILE" << 'PYTHON_SCRIPT'
#!/usr/bin/env python3
"""
Docling PDF processor for DGX Spark.
Supports both standard pipeline (fast) and VLM pipeline (best quality).
"""
import os
import sys
import json
from pathlib import Path
from datetime import datetime

# Configuration from environment (except INPUTS which comes from argv)
USE_VLM = os.environ.get("USE_VLM", "false").lower() == "true"
VLM_URL = os.environ.get("VLM_URL", "http://localhost:8002/v1/chat/completions")
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "64"))
CONCURRENCY = int(os.environ.get("CONCURRENCY", "16"))
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "")

# Get INPUTS from command line argument
INPUTS_RAW = sys.argv[1] if len(sys.argv) > 1 else "[]"
INPUTS = json.loads(INPUTS_RAW)

def process_with_standard_pipeline(input_path: Path, output_path: Path):
    """Standard Docling pipeline - CPU mode to avoid CUDA JIT issues on ARM64."""
    import os
    # Force CPU to avoid nvrtc CUDA JIT compilation issues on Grace Hopper
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    from docling.document_converter import DocumentConverter

    converter = DocumentConverter()

    result = converter.convert(str(input_path))
    markdown = result.document.export_to_markdown()

    output_path.write_text(markdown, encoding="utf-8")
    return len(markdown)

def process_with_vlm_pipeline(input_path: Path, output_path: Path):
    """VLM pipeline using Granite Docling for best quality extraction.

    Note: Due to a known Docling bug (#2868), DOCTAGS response format doesn't
    parse correctly when using vLLM. We use MARKDOWN format and post-process
    to strip the <loc_X> coordinate tags.
    """
    import os
    import re
    # Force CPU for PDF rasterization to avoid nvrtc issues, VLM calls go to vLLM server
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import VlmPipelineOptions
    from docling.datamodel.pipeline_options_vlm_model import ApiVlmOptions, ResponseFormat
    from docling.pipeline.vlm_pipeline import VlmPipeline
    from docling.datamodel.settings import settings

    # Configure for VLM endpoint
    settings.perf.page_batch_size = BATCH_SIZE

    # Use MARKDOWN format - DOCTAGS parsing is broken with vLLM (Docling issue #2868)
    vlm_options = ApiVlmOptions(
        url=VLM_URL,
        params=dict(
            model="granite-docling-258M",
            max_tokens=4096,
        ),
        prompt="Convert this page to markdown.",
        timeout=300,
        scale=1.0,
        response_format=ResponseFormat.MARKDOWN,
    )

    # Create pipeline options
    pipeline_options = VlmPipelineOptions(
        vlm_options=vlm_options,
        enable_remote_services=True,
    )

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_cls=VlmPipeline,
                pipeline_options=pipeline_options,
            ),
        }
    )

    result = converter.convert(str(input_path))
    markdown = result.document.export_to_markdown()

    # Post-process: strip <loc_X> coordinate tags that Granite Docling outputs
    # These tags look like: <loc_21><loc_153><loc_255><loc_208>
    # Or HTML-escaped: &lt;loc_21&gt; or &lt;loc\_21&gt;
    markdown = re.sub(r'<loc_\d+>', '', markdown)
    markdown = re.sub(r'&lt;loc_\d+&gt;', '', markdown)
    markdown = re.sub(r'&lt;loc\\_\d+&gt;', '', markdown)

    # Clean up multiple spaces and blank lines
    markdown = re.sub(r'  +', ' ', markdown)
    markdown = re.sub(r'^ +', '', markdown, flags=re.MULTILINE)
    markdown = re.sub(r'\n{3,}', '\n\n', markdown)
    markdown = markdown.strip()

    output_path.write_text(markdown, encoding="utf-8")
    return len(markdown)

def get_output_path(input_path: Path) -> Path:
    """Determine output path for a given input file."""
    if OUTPUT_DIR:
        output_dir = Path(OUTPUT_DIR)
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir / f"{input_path.stem}.md"
    else:
        return input_path.with_suffix(".md")

def collect_pdf_files(inputs: list) -> list:
    """Collect all PDF files from inputs (files and directories)."""
    pdf_files = []
    for input_path in inputs:
        # Strip trailing slashes
        input_path = input_path.rstrip('/')
        path = Path(input_path)
        if path.is_file() and path.suffix.lower() == ".pdf":
            pdf_files.append(path)
        elif path.is_dir():
            pdf_files.extend(path.glob("**/*.pdf"))
        else:
            print(f"Warning: Skipping {input_path} (not a PDF file or directory)")
    return sorted(set(pdf_files))

def main():
    pdf_files = collect_pdf_files(INPUTS)

    if not pdf_files:
        print("No PDF files found to process.")
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"  Docling PDF Processor")
    print(f"{'='*60}")
    print(f"  Mode:      {'VLM (Granite Docling 258M)' if USE_VLM else 'Standard (GPU accelerated)'}")
    print(f"  Files:     {len(pdf_files)}")
    if USE_VLM:
        print(f"  VLM URL:   {VLM_URL}")
        print(f"  Batch:     {BATCH_SIZE}")
    print(f"{'='*60}\n")

    process_fn = process_with_vlm_pipeline if USE_VLM else process_with_standard_pipeline

    results = []
    for i, pdf_path in enumerate(pdf_files, 1):
        output_path = get_output_path(pdf_path)
        print(f"[{i}/{len(pdf_files)}] Processing: {pdf_path.name}")

        try:
            start_time = datetime.now()
            char_count = process_fn(pdf_path, output_path)
            elapsed = (datetime.now() - start_time).total_seconds()

            print(f"         -> {output_path.name} ({char_count:,} chars, {elapsed:.1f}s)")
            results.append({
                "input": str(pdf_path),
                "output": str(output_path),
                "chars": char_count,
                "seconds": elapsed,
                "status": "success"
            })
        except Exception as e:
            print(f"         ERROR: {e}")
            results.append({
                "input": str(pdf_path),
                "output": str(output_path),
                "status": "error",
                "error": str(e)
            })

    # Summary
    successful = [r for r in results if r["status"] == "success"]
    failed = [r for r in results if r["status"] == "error"]

    print(f"\n{'='*60}")
    print(f"  Complete: {len(successful)} succeeded, {len(failed)} failed")
    if successful:
        total_chars = sum(r["chars"] for r in successful)
        total_time = sum(r["seconds"] for r in successful)
        print(f"  Total:    {total_chars:,} characters in {total_time:.1f}s")
    print(f"{'='*60}\n")

    # Write manifest
    if OUTPUT_DIR:
        manifest_path = Path(OUTPUT_DIR) / "processing_manifest.json"
    else:
        manifest_path = Path(INPUTS[0]).parent / "processing_manifest.json" if Path(INPUTS[0]).is_dir() else Path(INPUTS[0]).with_name("processing_manifest.json")

    with open(manifest_path, "w") as f:
        json.dump({
            "processed_at": datetime.now().isoformat(),
            "mode": "vlm" if USE_VLM else "standard",
            "files": results
        }, f, indent=2)
    print(f"Manifest written to: {manifest_path}")

    sys.exit(1 if failed else 0)

if __name__ == "__main__":
    main()
PYTHON_SCRIPT

# --- Run processing ---
echo ""
echo "Starting Docling processor..."
echo ""

# Convert relative paths to absolute paths
ABSOLUTE_INPUTS=()
for input in "${INPUTS[@]}"; do
  if [[ "$input" = /* ]]; then
    ABSOLUTE_INPUTS+=("$input")
  else
    ABSOLUTE_INPUTS+=("$(pwd)/$input")
  fi
done

# Convert OUTPUT_DIR to absolute if set and relative
if [ -n "$OUTPUT_DIR" ] && [[ "$OUTPUT_DIR" != /* ]]; then
  OUTPUT_DIR="$(pwd)/$OUTPUT_DIR"
fi

export USE_VLM="$USE_VLM"
export VLM_URL="$VLM_URL"
export BATCH_SIZE="$BATCH_SIZE"
export CONCURRENCY="$CONCURRENCY"
export OUTPUT_DIR="$OUTPUT_DIR"

# Create compact JSON (no newlines) for the INPUTS array
INPUTS_JSON=$(printf '%s\n' "${ABSOLUTE_INPUTS[@]}" | jq -R . | jq -sc .)

# Use the venv python explicitly, pass INPUTS as argument
"$VENV_DIR/bin/python" "$SCRIPT_FILE" "$INPUTS_JSON" 2>&1
EXIT_CODE=$?

rm -f "$SCRIPT_FILE"
exit $EXIT_CODE
