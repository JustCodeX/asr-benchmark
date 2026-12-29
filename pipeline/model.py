import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

DEFAULT_MODEL = "grikdotnet/parakeet-tdt-0.6b-fp16"
DEFAULT_LANGUAGE = "de"
DEFAULT_NUM_SPEAKERS: Optional[int] = None

MODEL_CONFIGS: Dict[str, Dict[str, Any]] = {
    "parakeet-tdt-0.6b-v3": {
        "hf_id": "nemo-parakeet-tdt-0.6b-v3",
        "quantization": "int8",
        "description": "INT8 (fastest)",
    },
    "istupakov/parakeet-tdt-0.6b-v3-onnx": {
        "hf_id": "istupakov/parakeet-tdt-0.6b-v3-onnx",
        "quantization": None,
        "description": "FP32",
    },
    "grikdotnet/parakeet-tdt-0.6b-fp16": {
        "hf_id": "grikdotnet/parakeet-tdt-0.6b-fp16",
        "quantization": "fp16",
        "description": "FP16",
    },
}

_TORCH_THREADS_CONFIGURED = False


@contextmanager
def _configure_hf_cache() -> Any:
    model_cache_dir = Path(__file__).resolve().parent.parent / "models"
    cache_overrides = {
        "HF_HOME": model_cache_dir.as_posix(),
        "HF_HUB_CACHE": model_cache_dir.as_posix(),
        "HF_HUB_DISABLE_SYMLINKS_WARNING": "true",
    }
    previous_values = {}

    for key, value in cache_overrides.items():
        if key in os.environ:
            previous_values[key] = os.environ[key]
        else:
            previous_values[key] = None
            os.environ[key] = value

    try:
        yield
    finally:
        for key, previous_value in previous_values.items():
            if previous_value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous_value


def _compute_thread_count() -> int:
    return max(1, (os.cpu_count() or 1) // 2)


def _configure_torch_threads() -> None:
    global _TORCH_THREADS_CONFIGURED
    if _TORCH_THREADS_CONFIGURED:
        return
    thread_count = _compute_thread_count()
    torch.set_num_threads(thread_count)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    _TORCH_THREADS_CONFIGURED = True


def _get_providers() -> List[str]:
    import onnxruntime as ort
    available = ort.get_available_providers()
    providers: List[str] = []
    if "TensorrtExecutionProvider" in available:
        providers.append("TensorrtExecutionProvider")
    if "CUDAExecutionProvider" in available:
        providers.append("CUDAExecutionProvider")
    providers.append("CPUExecutionProvider")
    return providers


def _build_session_options(intra_op_threads: Optional[int] = None) -> Any:
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = intra_op_threads or _compute_thread_count()
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return options


def get_model(model_name: str = DEFAULT_MODEL) -> Any:
    _configure_torch_threads()
    if model_name not in MODEL_CONFIGS:
        model_name = DEFAULT_MODEL

    cfg = MODEL_CONFIGS[model_name]
    print(f"Loading ASR model {model_name}...")
    with _configure_hf_cache():
        import onnx_asr

        return onnx_asr.load_model(
            cfg["hf_id"],
            quantization=cfg["quantization"],
            providers=_get_providers(),
            sess_options=_build_session_options(),
        ).with_timestamps()


def get_cached_model(model_name: str = DEFAULT_MODEL) -> Any:
    return get_model(model_name)
