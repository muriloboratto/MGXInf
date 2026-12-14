"""Resolution and local validation of model checkpoints."""

import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / ".mgxinf"
MODEL_NAME = "Qwen2.5-0.5B-Instruct"
MODEL_REPO = f"Qwen/{MODEL_NAME}"
MODEL_ALIAS = "qwen-0.5b"
HF_ID = re.compile(r"[\w][\w.-]*(?:/[\w][\w.-]*)?\Z", re.ASCII)


def read_json(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def registered_models():
    registry = STATE / "models.json"
    return read_json(registry) if registry.is_file() else {}


def checkpoint_path(path):
    if not path.is_dir() or not (path / "config.json").is_file():
        raise ValueError(f"Local checkpoint has no config.json at {path}. Check its path or run bash install.sh.")
    return str(path.resolve())


def resolve_model(value):
    if not isinstance(value, str) or not value:
        raise ValueError("Specify --model or run bash install.sh to configure the default.")
    registry = registered_models()
    if value in (MODEL_NAME, MODEL_ALIAS):
        target = registry.get(MODEL_ALIAS, {}).get("path", ROOT / "models" / MODEL_NAME)
        return checkpoint_path(Path(target))
    if value in registry:
        return checkpoint_path(Path(registry[value]["path"]))
    for model in registry.values():
        if value == model.get("repository"):
            return checkpoint_path(Path(model["path"]))
    path = Path(value).expanduser()
    if path.exists() or path.is_symlink() or path.is_absolute() or value.startswith((".", "~")):
        return checkpoint_path(path)
    if not HF_ID.fullmatch(value) or ".." in value:
        raise ValueError(f"Model {value!r} is neither a local checkpoint nor a Hugging Face identifier.")
    return value


def validate_default(path):
    from safetensors import safe_open
    from tokenizers import Tokenizer

    path = Path(checkpoint_path(path))
    config = read_json(path / "config.json")
    if config.get("model_type") != "qwen2" or "Qwen2ForCausalLM" not in config.get("architectures", []):
        raise ValueError(f"Expected a Qwen2 causal LM checkpoint at {path}")
    artifacts = {"hidden_size": 896, "num_hidden_layers": 24, "vocab_size": 151936}
    if any(config.get(key) != value for key, value in artifacts.items()):
        raise ValueError(f"Unexpected Qwen2.5-0.5B architecture at {path}")
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    if not tokenizer.encode("MGXInf").ids or tokenizer.get_vocab_size() > config["vocab_size"]:
        raise ValueError(f"Invalid or incompatible tokenizer at {path}")
    index = path / "model.safetensors.index.json"
    if index.is_file():
        weights = read_json(index)["weight_map"]
    else:
        weights = {"model.embed_tokens.weight": "model.safetensors"}
    if not weights:
        raise ValueError(f"Checkpoint weight index is empty at {path}")
    for name in set(weights.values()):
        if Path(name).name != name:
            raise ValueError(f"Weight index has a non-local shard name at {path}")
        with safe_open(str(path / name), framework="np") as shard:
            if not shard.keys():
                raise ValueError(f"Empty weights shard {name}")
            if shard.metadata() is not None and shard.metadata().get("format") not in (None, "pt"):
                raise ValueError(f"Unexpected weights format in {name}")
            if weights.get("model.embed_tokens.weight") == name:
                shape = shard.get_slice("model.embed_tokens.weight").get_shape()
                if shape != [config["vocab_size"], config["hidden_size"]]:
                    raise ValueError(f"Invalid embedding dimensions in {name}")
    return path
