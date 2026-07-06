# Qwen 3.5 0.8B Vision — Document Classifier API

Low-latency CPU inference API for a fine-tuned **Qwen 3.5 0.8B Vision** model.  
Designed specifically for **GitHub Codespaces free tier** (2 vCPU, 8 GB RAM).

---

## Prerequisites

| Requirement | Details |
|---|---|
| **GitHub Codespace** | Default machine type (2-core, 8 GB RAM) |
| **Docker** | Pre-installed in Codespaces |
| **Model checkpoint** | The `merged_bf16` folder uploaded to the Codespace filesystem |

### Upload the model checkpoint

Upload or clone your `merged_bf16` checkpoint folder into the Codespace.  
For example, place it at `/workspaces/model/merged_bf16/`.

The folder should contain at minimum: `config.json`, `*.safetensors` (or `*.bin`), `tokenizer.json`, `preprocessor_config.json`, etc.

---

## Build the Docker image

```bash
docker build -t qwen-classifier .
```

Build takes ~3-5 minutes on a Codespace (the CPU-only PyTorch wheel is ~300 MB).

---

## Run the container

```bash
docker run -d \
  --name classifier \
  -p 8000:8000 \
  -v /workspaces/model/merged_bf16:/model:ro \
  -e MODEL_PATH=/model \
  -e CPU_THREADS=2 \
  qwen-classifier
```

| Flag | Purpose |
|---|---|
| `-p 8000:8000` | Forward port 8000 (Codespaces will auto-detect and offer to open it) |
| `-v ...:/model:ro` | Mount the model checkpoint read-only into the container |
| `-e MODEL_PATH=/model` | Tell the app where the model lives (default is `/model`) |
| `-e CPU_THREADS=2` | Match the 2-vCPU Codespace (default is `2`) |

### Port forwarding in Codespaces

Codespaces should auto-detect port `8000`. If not:
1. Open the **Ports** tab in VS Code.
2. Click **Forward a Port** → enter `8000`.
3. Set visibility to **Public** if you want to test from outside.

---

## API Endpoints

### `GET /health` — Readiness check

```bash
curl http://localhost:8000/health
```

**Response (model ready):**
```json
{"status": "ready"}
```

**Response (still loading):**  
HTTP 503 + `{"status": "loading"}`

> **Tip:** Poll this endpoint after starting the container. The model takes ~20-40s to load + quantize.

---

### `GET /diagnostics` — Runtime diagnostics

```bash
curl http://localhost:8000/diagnostics
```

Returns system info, PyTorch/transformers versions, thread configuration, memory usage, model load time, and quantization status. Useful for debugging without SSH.

**Example response:**
```json
{
  "system": {
    "python_version": "3.11.x ...",
    "platform": "Linux-...",
    "cpu_count_os": 2,
    "cpu_threads_configured": 2
  },
  "torch": {
    "version": "2.x.x+cpu",
    "num_threads": 2,
    "num_interop_threads": 1,
    "flush_denormal": true
  },
  "transformers": {
    "version": "5.5.1"
  },
  "model": {
    "path": "/model",
    "ready": true,
    "load_time_seconds": 25.3,
    "quantized_int8": true,
    "class_names": ["NIF_certificate", "..."],
    "min_pixels": 50176,
    "max_pixels": 200704
  }
}
```

---

### `POST /classify` — Single image classification

```bash
curl -X POST http://localhost:8000/classify \
  -F "file=@/path/to/document.jpg"
```

**Response:**
```json
{
  "predicted_class": "NIF_certificate",
  "latency_seconds": 12.34
}
```

**Error (bad file):**  
HTTP 400 + `{"detail": "Could not read image file 'broken.txt': ..."}`

---

### `POST /classify/batch` — Batch classification

```bash
curl -X POST http://localhost:8000/classify/batch \
  -F "files=@/path/to/doc1.jpg" \
  -F "files=@/path/to/doc2.png" \
  -F "files=@/path/to/not_an_image.txt"
```

**Response:**
```json
{
  "results": [
    {
      "filename": "doc1.jpg",
      "predicted_class": "NIF_certificate",
      "latency_seconds": 11.20
    },
    {
      "filename": "doc2.png",
      "predicted_class": "RC_front",
      "latency_seconds": 10.85
    },
    {
      "filename": "not_an_image.txt",
      "error": "Could not read image: cannot identify image file ..."
    }
  ]
}
```

> One bad file does **not** fail the entire batch. Each file gets its own result or error.

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `MODEL_PATH` | `/model` | Path to the model checkpoint inside the container |
| `CPU_THREADS` | `2` | Number of PyTorch intra-op threads (match your vCPU count) |

---

## Expected Performance

| Metric | Value |
|---|---|
| **Model load + quantize** | ~20-40s |
| **Single image inference** | ~10-17s |
| **Peak memory (after quantization)** | ~4-5 GB |
| **Container idle memory** | ~2-3 GB |
| **Docker image size** | ~1.5-2 GB |

---

## Supported Document Classes

| # | Class Name |
|---|---|
| 1 | `NIF_certificate` |
| 2 | `NIS_certificate` |
| 3 | `certificat_existence` |
| 4 | `tax_declaration_form` |
| 5 | `residence_certificate` |
| 6 | `legal_contract_front` |
| 7 | `legal_contract_inside` |
| 8 | `balance_sheet` |
| 9 | `RC_front` |
| 10 | `RC_inside_activities` |
| 11 | `RC_inside_2` |
| 12 | `driving_license_front` |
| 13 | `driving_license_back` |
| 14 | `driving_license_frontback` |

---

## Troubleshooting

### "flash-linear-attention / causal-conv1d not installed" warning
**Expected and harmless.** These are CUDA/Triton-only fast-path kernels for the Gated DeltaNet layers. On CPU, PyTorch falls back to a slower pure-Python path automatically. Do **not** install GPU packages to "fix" this.

### Model fails to load with "unrecognized architecture"
Check that `transformers==5.5.1` is installed. The `qwen3_5` model type doesn't exist before transformers 5.x. Run `pip show transformers` inside the container to verify.

### Container killed (OOM)
Ensure you're using the CPU-only PyTorch wheel (check `torch.__version__` for `+cpu` suffix). The CUDA wheel pulls in ~2 GB of GPU libraries that serve no purpose here and waste RAM.

### Slow first request after startup
The first inference is always slightly slower due to JIT compilation of SDPA kernels. Subsequent requests will be faster.

---

## Architecture Notes

- **Single worker / single inference at a time**: The model is not thread-safe and the 2-vCPU machine would thrash with parallel inferences. An `asyncio.Semaphore(1)` gates concurrent requests.
- **`torch.inference_mode()`** instead of `torch.no_grad()`: Disables autograd dispatch entirely, not just gradient tracking, for lower per-op overhead.
- **`torch.set_num_interop_threads(1)`**: Called before any other torch op. Inter-op parallelism only adds contention for this sequential pipeline.
- **Dynamic int8 quantization**: Applied post-load to all `nn.Linear` layers. Reduces memory ~50% and improves inference speed via int8 GEMM. Safe for eval-only usage.
