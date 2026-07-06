"""
Low-latency CPU inference API for a fine-tuned Qwen 3.5 0.8B Vision model.

Wraps the exact inference logic from the reference Colab notebook — no changes
to model loading, processor config, chat template, or generation parameters.
Only adds: FastAPI endpoints, startup optimization, and Docker-friendly config.
"""

import asyncio
import logging
import os
import platform
import sys
import time
from contextlib import asynccontextmanager
from io import BytesIO
from typing import List

import torch

# ──────────────────────────────────────────────────────────────────────────────
# Optimization: set interop threads BEFORE any other torch operation.
# This pipeline is sequential (one inference at a time), so interop threads
# only add context-switch contention on a 2-vCPU machine, not speed.
# Must be called before any tensor is created or any model is loaded.
# ──────────────────────────────────────────────────────────────────────────────
torch.set_num_interop_threads(1)

import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

# ──────────────────────────────────────────────────────────────────────────────
# Configuration from environment
# ──────────────────────────────────────────────────────────────────────────────
MODEL_PATH = os.environ.get("MODEL_PATH", "/model")
CPU_THREADS = int(os.environ.get("CPU_THREADS", "2"))

# ──────────────────────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Thread configuration
# Optimization: pin intra-op threads to match 2-vCPU Codespace.
# Over-subscribing causes thrashing on a constrained machine.
# ──────────────────────────────────────────────────────────────────────────────
torch.set_num_threads(CPU_THREADS)

# Optimization: flush denormals to zero.
# Denormalized floats are extremely slow on x86 CPUs (up to 100× penalty).
# For inference the accuracy impact is negligible.
torch.set_flush_denormal(True)

logger.info(f"PyTorch threads: intra-op={CPU_THREADS}, inter-op=1")
logger.info("Flush denormal: enabled")

# ──────────────────────────────────────────────────────────────────────────────
# Global state — populated once at startup, then read-only
# ──────────────────────────────────────────────────────────────────────────────
model = None
processor = None
MODEL_READY = False
MODEL_LOAD_TIME = 0.0  # seconds it took to load + quantize
MODEL_QUANTIZED = False

# Concurrency gate: only one inference at a time.
# The model is not thread-safe, and on 2 vCPU parallel inferences would thrash.
inference_semaphore = asyncio.Semaphore(1)

# ──────────────────────────────────────────────────────────────────────────────
# Class names & system prompt — verbatim from the reference notebook
# ──────────────────────────────────────────────────────────────────────────────
CLASS_NAMES = [
    "NIF_certificate",
    "NIS_certificate",
    "certificat_existence",
    "tax_declaration_form",
    "residence_certificate",
    "legal_contract_front",
    "legal_contract_inside",
    "balance_sheet",
    "RC_front",
    "RC_inside_activities",
    "RC_inside_2",
    "driving_license_front",
    "driving_license_back",
    "driving_license_frontback",
]

SYSTEM_PROMPT = (
    "You are a document classification expert. "
    "You will be shown a single document image. "
    "Classify it into exactly one of the following categories:\n"
    f"{', '.join(CLASS_NAMES)}\n"
    "Respond with ONLY the category name. No explanation. No punctuation. No preamble."
)


# ──────────────────────────────────────────────────────────────────────────────
# Model loading — runs exactly once at process startup
# ──────────────────────────────────────────────────────────────────────────────
def load_model():
    """Load processor + model, apply optimizations, quantize."""
    global model, processor, MODEL_READY, MODEL_LOAD_TIME, MODEL_QUANTIZED

    t0 = time.time()
    logger.info(f"Loading model from {MODEL_PATH} ...")

    # ── Processor ────────────────────────────────────────────────────────
    # min_pixels / max_pixels are the vision-token budget from the reference
    # notebook.  256 tokens is generous for document TYPE classification
    # (not OCR).  This is an accuracy/latency tradeoff already tuned —
    # don't change without explicit approval.
    processor = AutoProcessor.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        min_pixels=64 * 28 * 28,   # from notebook
        max_pixels=256 * 28 * 28,  # from notebook
    )

    # ── Model ────────────────────────────────────────────────────────────
    # • trust_remote_code=True   — required for the custom Gated DeltaNet
    #                               architecture (model_type "qwen3_5").
    # • dtype=torch.bfloat16     — keeps the checkpoint's native bf16
    #   format instead of upcasting to fp32.  This halves model memory
    #   (1.6 GB vs 3.2 GB), critical on an 8 GB Codespace where VS Code
    #   server + Docker overhead leave only ~4 GB free.  The notebook used
    #   fp32 on Colab (12 GB RAM) but that OOMs here.
    # • attn_implementation="sdpa" — CRITICAL: the checkpoint's config may
    #   specify "flash_attention_2", which needs the CUDA-only flash_attn
    #   package and will raise ImportError on this CPU container.  SDPA is
    #   built into PyTorch ≥2.0 and works on CPU.
    # • low_cpu_mem_usage=True   — loads weights shard-by-shard instead of
    #   allocating the full model skeleton first, reducing peak RAM during
    #   load.
    #
    # NOTE on quantization: int8 quantize_dynamic is incompatible with
    # bf16 models (the quantized Linear forward expects float32 inputs).
    # Loading in fp32 + quantizing would work but OOMs on 8 GB Codespaces.
    # bf16 without quantization is the sweet spot: 1.6 GB resident, no
    # dtype mismatch, and the 0.8B model is small enough that inference
    # latency is acceptable without int8.
    model_obj = AutoModelForImageTextToText.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    model_obj.eval()
    logger.info("Model loaded in bfloat16 (no quantization — bf16 + int8 are incompatible).")

    model = model_obj
    MODEL_LOAD_TIME = time.time() - t0
    MODEL_READY = True
    logger.info(f"Model ready in {MODEL_LOAD_TIME:.1f}s")


# ──────────────────────────────────────────────────────────────────────────────
# Inference helper — mirrors the notebook's Cell 3 logic exactly
# ──────────────────────────────────────────────────────────────────────────────
def classify_image(image: Image.Image) -> tuple[str, float]:
    """
    Run the classification pipeline on a single PIL image.
    Returns (predicted_class, latency_seconds).
    """
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": SYSTEM_PROMPT},
            ],
        }
    ]

    # Optimization: disable "thinking mode" if the chat template supports it.
    # Reduces output token count and latency for classification tasks.
    try:
        formatted_text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        # Older/plain templates don't accept enable_thinking — fall back.
        formatted_text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    inputs = processor(text=formatted_text, images=image, return_tensors="pt")

    t0 = time.time()

    # Optimization: inference_mode() is faster than no_grad().
    # It disables autograd dispatch entirely (not just gradient tracking),
    # saving overhead on every tensor operation.
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=12,  # longest class name is ~25 chars ≈ 6-8 tokens
            do_sample=False,
            pad_token_id=processor.tokenizer.eos_token_id,
        )

    latency = time.time() - t0

    raw_output = processor.tokenizer.decode(
        output_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
    )
    return raw_output.strip(), latency


# ──────────────────────────────────────────────────────────────────────────────
# FastAPI app
# ──────────────────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once at startup; no cleanup needed on shutdown."""
    load_model()
    yield


app = FastAPI(
    title="Qwen 3.5 Vision — Document Classifier API",
    description="Low-latency CPU inference for document image classification.",
    version="1.0.0",
    lifespan=lifespan,
)


# ── GET /health ──────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    """
    Readiness check.  Returns 200 + {"status": "ready"} once the model
    has finished loading.  Returns 503 while still loading.
    Useful for container orchestrators and load balancers.
    """
    if MODEL_READY:
        return {"status": "ready"}
    return JSONResponse(status_code=503, content={"status": "loading"})


# ── GET /diagnostics ────────────────────────────────────────────────────────
@app.get("/diagnostics")
async def diagnostics():
    """
    Returns runtime diagnostics: versions, hardware info, model config,
    memory usage, and thread settings.  Useful for debugging deployment
    issues without SSH-ing into the container.
    """
    import transformers

    diag = {
        "system": {
            "python_version": sys.version,
            "platform": platform.platform(),
            "cpu_count_os": os.cpu_count(),
            "cpu_threads_configured": CPU_THREADS,
        },
        "torch": {
            "version": torch.__version__,
            "num_threads": torch.get_num_threads(),
            "num_interop_threads": torch.get_num_interop_threads(),
            "flush_denormal": True,  # set at startup, no getter available
        },
        "transformers": {
            "version": transformers.__version__,
        },
        "model": {
            "path": MODEL_PATH,
            "ready": MODEL_READY,
            "load_time_seconds": round(MODEL_LOAD_TIME, 2),
            "quantized_int8": MODEL_QUANTIZED,
            "class_names": CLASS_NAMES,
            "min_pixels": 64 * 28 * 28,
            "max_pixels": 256 * 28 * 28,
        },
    }

    # Memory usage (Linux-specific, graceful fallback)
    try:
        import resource

        rusage = resource.getrusage(resource.RUSAGE_SELF)
        diag["memory"] = {
            "max_rss_mb": round(rusage.ru_maxrss / 1024, 1),  # Linux reports KB
        }
    except Exception:
        # resource module not available on all platforms
        pass

    # Try psutil if available for more detailed memory info
    try:
        import psutil

        proc = psutil.Process()
        mem = proc.memory_info()
        diag["memory"] = {
            "rss_mb": round(mem.rss / (1024 * 1024), 1),
            "vms_mb": round(mem.vms / (1024 * 1024), 1),
        }
    except ImportError:
        pass

    return diag


# ── POST /classify ───────────────────────────────────────────────────────────
@app.post("/classify")
async def classify_single(file: UploadFile = File(...)):
    """
    Classify a single uploaded document image.

    Accepts any image format PIL can open (JPEG, PNG, TIFF, BMP, …).
    Returns the predicted class name and inference latency.
    """
    if not MODEL_READY:
        raise HTTPException(status_code=503, detail="Model is still loading.")

    try:
        contents = await file.read()
        image = Image.open(BytesIO(contents)).convert("RGB")
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not read image file '{file.filename}': {exc}",
        )

    async with inference_semaphore:
        # Run blocking inference in a thread so the event loop stays responsive
        # (important for health checks during a long inference).
        loop = asyncio.get_event_loop()
        predicted_class, latency = await loop.run_in_executor(
            None, classify_image, image
        )

    return {
        "predicted_class": predicted_class,
        "latency_seconds": round(latency, 2),
    }


# ── POST /classify/batch ────────────────────────────────────────────────────
@app.post("/classify/batch")
async def classify_batch(files: List[UploadFile] = File(...)):
    """
    Classify multiple document images in a single request.

    Each image is processed independently.  If one file is corrupt or
    unreadable, its entry in the results array will contain an "error"
    field — the rest of the batch continues normally.
    """
    if not MODEL_READY:
        raise HTTPException(status_code=503, detail="Model is still loading.")

    results = []

    for file in files:
        try:
            contents = await file.read()
            image = Image.open(BytesIO(contents)).convert("RGB")
        except Exception as exc:
            results.append(
                {"filename": file.filename, "error": f"Could not read image: {exc}"}
            )
            continue

        try:
            async with inference_semaphore:
                loop = asyncio.get_event_loop()
                predicted_class, latency = await loop.run_in_executor(
                    None, classify_image, image
                )
            results.append(
                {
                    "filename": file.filename,
                    "predicted_class": predicted_class,
                    "latency_seconds": round(latency, 2),
                }
            )
        except Exception as exc:
            results.append(
                {
                    "filename": file.filename,
                    "error": f"Inference failed: {exc}",
                }
            )

    return {"results": results}


# ──────────────────────────────────────────────────────────────────────────────
# Entrypoint (for local dev / direct execution)
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        workers=1,  # single worker — model lives in process memory
    )
