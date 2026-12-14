"""Provision the default model and verify the installed source interfaces."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mgxinf.models import MODEL_ALIAS, MODEL_NAME, MODEL_REPO, ROOT, STATE, validate_default


def write_if_changed(path, content):
    if path.is_file() and path.read_text() == content:
        return
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        handle.write(content)
    os.replace(handle.name, path)


def provision_model():
    canonical = ROOT / "models" / MODEL_NAME
    canonical.parent.mkdir(exist_ok=True)
    for path in (canonical, ROOT / "model" / MODEL_NAME, Path("/model") / MODEL_NAME, Path("/models") / MODEL_NAME):
        if not path.exists() and not path.is_symlink():
            continue
        try:
            model = validate_default(path)
        except Exception as exc:
            if path == canonical:
                raise RuntimeError(f"Existing checkpoint at {canonical} failed validation: {exc}") from exc
            print(f"Skipping invalid checkpoint {path}: {exc}", file=sys.stderr)
            continue
        if path != canonical:
            canonical.symlink_to(model, target_is_directory=True)
        print(f"Model: reused {model}")
        return model

    from huggingface_hub import snapshot_download

    staging = canonical.parent / f".{MODEL_NAME}.partial"
    print(f"Model: downloading {MODEL_REPO}", flush=True)
    snapshot_download(repo_id=MODEL_REPO, local_dir=staging, allow_patterns=[
        "*.json", "*.safetensors", "merges.txt", "vocab.json", "LICENSE", "README.md",
    ])
    validate_default(staging)
    staging.rename(canonical)
    return canonical.resolve()


def main():
    STATE.mkdir(exist_ok=True)
    model = provision_model()
    registry_path = STATE / "models.json"
    registry = json.loads(registry_path.read_text()) if registry_path.exists() else {}
    registry[MODEL_ALIAS] = {"path": str(model), "repository": MODEL_REPO, "status": "validated"}
    write_if_changed(registry_path, json.dumps(registry, indent=2) + "\n")
    defaults = STATE / "defaults.json"
    if not defaults.exists():
        shutil.copyfile(ROOT / "configs" / "experiments" / "quick.json", defaults)
    write_if_changed(STATE / "runtime-python", sys.executable + "\n")
    (ROOT / "mgxinf").chmod((ROOT / "mgxinf").stat().st_mode | 0o111)
    launcher = str(ROOT / "mgxinf")
    with TemporaryDirectory(prefix="mgxinf-install-") as output:
        subprocess.run([launcher, "benchmark", "--print-config"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        subprocess.run([launcher, "benchmark", "--config", "configs/experiments/synthetic-smoke.json",
                        "--output", output], cwd=ROOT, check=True)
    print("Installation smoke: default configuration and synthetic benchmark passed.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.exit(f"MGXInf installation: {exc}")
