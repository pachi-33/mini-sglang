import functools
import json
import os
from typing import Any

from huggingface_hub import hf_hub_download, snapshot_download
from tqdm.asyncio import tqdm
from transformers import AutoConfig, AutoTokenizer, PretrainedConfig, PreTrainedTokenizerBase

class DisabledTqdm(tqdm):
    def __init__(self, *args, **kwargs):
        kwargs.pop("name", None)
        kwargs["disable"] = True
        super().__init__(*args, **kwargs)


def load_tokenizer(model_path: str) -> PreTrainedTokenizerBase:
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
    except ValueError:
        # Qwen3.5/3.6 tokenizer_config.json declares `tokenizer_class:
        # TokenizersBackend`, which the installed transformers (<4.58) does not
        # know. The tokenizer is still a standard BPE fast tokenizer, so load it
        # via Qwen2TokenizerFast instead.
        from transformers import Qwen2TokenizerFast

        tokenizer = Qwen2TokenizerFast.from_pretrained(model_path)
    # Some Mistral models store chat_template in a separate JSON file
    if not getattr(tokenizer, "chat_template", None):
        try:
            path = hf_hub_download(repo_id=model_path, filename="chat_template.json")
            with open(path, "r", encoding="utf-8") as f:
                tokenizer.chat_template = json.load(f)["chat_template"]
        except Exception:
            pass
    return tokenizer


def _config_from_dict(d: dict) -> PretrainedConfig:
    """Build a generic PretrainedConfig from a raw config.json dict.
    Used when the installed transformers does not recognize the model_type
    (e.g. qwen3_5_text). Nested text/vision configs are converted so
    ModelConfig.from_hf can unwrap them."""
    d = dict(d)
    for key in ("text_config", "vision_config"):
        if isinstance(d.get(key), dict):
            d[key] = _config_from_dict(d[key])
    return PretrainedConfig(**d)


@functools.cache
def _load_hf_config(model_path: str) -> Any:
    try:
        return AutoConfig.from_pretrained(model_path)
    except Exception:
        if os.path.isdir(model_path):
            config_path = os.path.join(model_path, "config.json")
            if os.path.exists(config_path):
                with open(config_path, "r", encoding="utf-8") as f:
                    return _config_from_dict(json.load(f))
        raise


def cached_load_hf_config(model_path: str) -> PretrainedConfig:
    config = _load_hf_config(model_path)
    # fresh copy so callers don't mutate the functools.cache'd instance.
    # NOTE: not `type(config)(**config.to_dict())` — to_dict() drops model_type
    # and flattens nested configs, which breaks qwen3_5_text unwrapping.
    import copy

    return copy.deepcopy(config)


def download_hf_weight(model_path: str) -> str:
    if os.path.isdir(model_path):
        return model_path
    try:
        return snapshot_download(
            model_path,
            allow_patterns=["*.safetensors"],
            tqdm_class=DisabledTqdm,
        )
    except Exception as e:
        raise ValueError(
            f"Model path '{model_path}' is neither a local directory nor a valid model ID: {e}"
        )