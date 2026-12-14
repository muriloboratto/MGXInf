# Installation

Run `bash install.sh` on Linux from the MGXInf checkout. The installer checks the local virtual environment and dependency metadata, acquires and validates the default Qwen2.5-0.5B-Instruct checkpoint if needed, writes local configuration under `.mgxinf/`, and exercises a synthetic benchmark. Model files remain under `models/` unless a matching site checkpoint is reused through a symbolic link. A fresh shell can run `./mgxinf doctor`, `./mgxinf models`, and `./mgxinf benchmark --print-config` immediately.

On SDumont I the installer loads `python/3.10.16_sequana`, clears the module-provided `PYTHONPATH`, and uses `.venv-vllm085`. The launcher configures the vLLM V0 engine for Volta. On other Linux hosts the default installer uses vLLM 0.11.0 in `.venv-mgxinf`. Check the driver and CUDA requirements for the selected release. [Volta vLLM guidance](https://github.com/vllm-project/production-stack/blob/main/tutorials/25-v100-legacy-gpu-deployment.md) · [vLLM 0.11 CUDA requirements](https://docs.vllm.ai/en/v0.11.0/getting_started/installation/gpu.html)

The front-end can prepare the installation and resolve configurations. Run managed inference only from an authorized GPU compute session with the requested CUDA devices visible. The Python launcher can bootstrap from a shell that provides an older `python3` command. A shell that lacks `python` can use `./mgxinf` or `python3 benchmark.py`.

For development or an attached vLLM server, the Python client itself uses the standard library. Use Python 3.10 or newer.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest
```
