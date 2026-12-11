import json
from pathlib import Path


def download(model, root, offline=False):
    from huggingface_hub import snapshot_download

    args = dict(
        repo_id=model["id"],
        revision=model["revision"],
        cache_dir=root / "models",
        allow_patterns=[
            "*.json",
            "*.jinja",
            "*.py",
            "*.txt",
            "*.model",
            "*.safetensors",
            "*.tiktoken",
        ],
    )
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        path = Path(snapshot_download(**args, local_files_only=True))
        verify_snapshot(path, model)
        return path
    except (FileNotFoundError, LocalEntryNotFoundError):
        if offline:
            raise
    path = Path(snapshot_download(**args))
    verify_snapshot(path, model)
    return path


def verify_snapshot(path, model):
    metadata = json.loads((path / "config.json").read_text())
    if model["architecture"] not in metadata["architectures"]:
        raise ValueError(f"Unexpected checkpoint architecture in {path}")
    index = json.loads((path / "model.safetensors.index.json").read_text())
    required = set(index["weight_map"].values()) | {
        "tokenizer.json",
        "tokenizer_config.json",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
        "chat_template.jinja",
    }
    if model["family"] == "molmo":
        required.update(
            {
                "configuration_molmo2.py",
                "modeling_molmo2.py",
                "processing_molmo2.py",
                "image_processing_molmo2.py",
                "video_processing_molmo2.py",
                "processor_config.json",
            }
        )
    missing = [f for f in required if not (path / f).is_file()]
    if missing:
        raise FileNotFoundError(f"Incomplete release {model['revision']}: {missing}")
    shards = set(index["weight_map"].values())
    if sum((path / shard).stat().st_size for shard in shards) != model["weight_bytes"]:
        raise ValueError(f"Unexpected total shard size for {model['id']} at {path}")
    processor = json.loads((path / "preprocessor_config.json").read_text())
    expected = {
        "qwen": "Qwen3VLProcessor",
        "internvl": "InternVLProcessor",
        "molmo": "Molmo2Processor",
    }[model["family"]]
    if processor.get("processor_class") != expected:
        raise ValueError(f"Expected processor {expected} at {path}")


def load_model(model, path, device_map=None, processor_path=None):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    kwargs = {"trust_remote_code": model["family"] == "molmo", "local_files_only": True}
    processor = AutoProcessor.from_pretrained(str(processor_path or path), **kwargs)
    network = AutoModelForImageTextToText.from_pretrained(
        str(path), dtype=torch.bfloat16, device_map=device_map, **kwargs
    )
    if type(network).__name__ != model["architecture"]:
        raise ValueError(f"Unexpected loaded class {type(network)}")
    return network, processor


def projection_name(name, family):
    if family == "molmo":
        return ".transformer.blocks." in name and name.endswith(
            (".self_attn.att_proj", ".self_attn.attn_out")
        )
    if "language_model." not in name:
        return False
    module, _, leaf = name.rpartition(".")
    if module.endswith(".self_attn"):
        return leaf in {"q_proj", "k_proj", "v_proj", "o_proj"}
    return module.endswith(".linear_attn") and leaf in {
        "in_proj_qkv",
        "in_proj_z",
        "in_proj_a",
        "in_proj_b",
        "out_proj",
    }


def attention_projections(model, family):
    from torch.nn import Linear

    targets = [
        name
        for name, layer in model.named_modules()
        if isinstance(layer, Linear) and projection_name(name, family)
    ]
    if not targets:
        raise ValueError(f"No language attention projections found for {family}")
    return targets
