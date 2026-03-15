#!/usr/bin/env bash
# vllm-docling.sh — Start VLLM server for Granite Docling 258M on DGX Spark
#
# Serves IBM's Granite Docling VLM for high-quality PDF/document conversion.
# Designed to run alongside other LLM servers (different port).
#
# Usage:
#   ./scripts/vllm-docling.sh              # Start Granite Docling server on port 8002
#   ./scripts/vllm-docling.sh stop         # Stop the server
#
# Environment variables (override defaults):
#   VLLM_DOCLING_PORT=8002      Server port (default: 8002)
#   VLLM_DOCLING_GPU_UTIL=0.05  GPU memory utilization (model is only 258M params)
#   VLLM_IMAGE=nvcr.io/nvidia/vllm:26.01-py3  Docker image
#   HF_TOKEN=...                Hugging Face token (if needed)
#
# Memory footprint:
#   Granite Docling 258M uses ~1-2GB VRAM in bfloat16
#   Safe to run alongside other models with 0.05 GPU utilization
#
# Integration with Docling:
#   Once running, configure Docling to use this endpoint:
#     vlm_options = VlmPipelineOptions(
#         enable_remote_services=True,
#         vlm_options={
#             "url": "http://localhost:8002/v1/chat/completions",
#             "params": {"model": "granite-docling-258M", "max_tokens": 8192},
#         }
#     )

set -euo pipefail

# --- Configuration ---
PORT="${VLLM_DOCLING_PORT:-8002}"
GPU_UTIL="${VLLM_DOCLING_GPU_UTIL:-0.05}"
IMAGE="${VLLM_IMAGE:-nvcr.io/nvidia/vllm:26.01-py3}"
CONTAINER_NAME="vllm-docling"
MODEL="ibm-granite/granite-docling-258M"

# --- Handle stop command ---
if [ "${1:-}" = "stop" ]; then
  if docker ps -q --filter "name=$CONTAINER_NAME" | grep -q .; then
    echo "Stopping container: $CONTAINER_NAME"
    docker stop "$CONTAINER_NAME" && docker rm "$CONTAINER_NAME"
    echo "Stopped."
  else
    echo "Container $CONTAINER_NAME is not running."
  fi
  exit 0
fi

# --- Stop existing container if running ---
if docker ps -q --filter "name=$CONTAINER_NAME" | grep -q .; then
  echo "Stopping existing container: $CONTAINER_NAME"
  docker stop "$CONTAINER_NAME" && docker rm "$CONTAINER_NAME"
fi

# Also clean up stopped containers with same name
if docker ps -aq --filter "name=$CONTAINER_NAME" | grep -q .; then
  docker rm "$CONTAINER_NAME" 2>/dev/null || true
fi

# --- Start VLLM server ---
echo ""
echo "========================================"
echo "  VLLM Docling Server — DGX Spark"
echo "========================================"
echo "  Model:    $MODEL"
echo "  Port:     $PORT"
echo "  GPU util: $GPU_UTIL (~1-2GB for 258M model)"
echo "========================================"
echo ""

docker run -d \
  --name "$CONTAINER_NAME" \
  --gpus all \
  -p "${PORT}:8000" \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  ${HF_TOKEN:+-e "HF_TOKEN=$HF_TOKEN"} \
  -e "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True" \
  "$IMAGE" \
  vllm serve "$MODEL" \
    --revision untied \
    --host 0.0.0.0 \
    --port 8000 \
    --served-model-name "granite-docling-258M" \
    --gpu-memory-utilization "$GPU_UTIL" \
    --max-model-len 8192 \
    --max-num-seqs 64 \
    --trust-remote-code

echo "Container started: $CONTAINER_NAME"
echo ""
echo "Waiting for model to load (1-2 min for 258M model)..."
echo "  Logs:   docker logs -f $CONTAINER_NAME"
echo "  Health: curl http://localhost:${PORT}/health"
echo "  Models: curl http://localhost:${PORT}/v1/models"
echo ""
echo "Once ready, run the docling processor:"
echo "  ./scripts/docling-process.sh /path/to/pdfs"
echo ""
echo "Or use Docling Python API with VLM endpoint:"
echo "  DOCLING_VLM_URL=http://localhost:${PORT}/v1/chat/completions python process_docs.py"
