#!/usr/bin/env bash
set -e
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
caller_python=$(command -v python || true)
source "$root/scripts/runtime.sh"
mgxinf_environment
cd "$root"

if [[ $(uname -s) != Linux ]]; then
    echo 'MGXInf: the managed vLLM installer requires Linux with NVIDIA GPU support. The Python client can run an attached benchmark on other systems.' >&2
    exit 1
fi
mkdir -p .mgxinf
exec 9>.mgxinf/install.lock
flock 9
if [[ $MGXINF_SITE == sdumont-v100 ]]; then
    runtime="$root/.venv-vllm085/bin/python"
    packages=(vllm==0.8.5 transformers==4.51.3 'setuptools<81')
else
    runtime="$root/.venv-mgxinf/bin/python"
    packages=(vllm==0.11.0)
fi
if [[ ! -x $runtime ]]; then
    python3 -c 'import sys; assert sys.version_info >= (3, 10), "MGXInf requires Python 3.10 or newer"'
    python3 -m venv "${runtime%/bin/python}"
fi
version=${packages[0]#*==}
if "$runtime" -c 'from importlib.metadata import version; import sys; sys.exit(version("vllm") != sys.argv[1])' "$version" 2>/dev/null &&
   "$runtime" -m pip check &&
   [[ -x ${runtime%python}vllm ]]; then
    echo "Dependencies: reused vLLM $version at $runtime"
else
    "$runtime" -m pip install --only-binary=:all: "${packages[@]}"
    if [[ ! -x ${runtime%python}vllm ]]; then
        "$runtime" -m pip install --only-binary=:all: --force-reinstall --no-deps "${packages[0]}"
    fi
    "$runtime" -m pip check
fi
if [[ ! -x ${runtime%python}vllm ]]; then
    echo 'MGXInf: vLLM did not install a runnable command in the virtual environment.' >&2
    exit 1
fi
"$runtime" "$root/scripts/install_model.py"

if [[ -z $caller_python ]]; then
    echo 'The current shell has no python command. Use ./mgxinf or python3 benchmark.py.'
fi
echo 'MGXInf installation complete. Run ./mgxinf doctor or ./mgxinf benchmark.'
