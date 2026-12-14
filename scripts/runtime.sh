#!/usr/bin/env bash
# Shared site setup for installation and both source entry points.
mgxinf_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
mgxinf_site() {
    local host
    host=$(hostname -s)
    case "$host" in
        sdumont2nd*|sdumont[4-7]) echo sdumont2nd ;;
        sdumont*) echo sdumont-v100 ;;
        *) echo generic ;;
    esac
}
mgxinf_environment() {
    MGXINF_SITE=$(mgxinf_site)
    export MGXINF_SITE
    if [[ $MGXINF_SITE == sdumont* ]]; then
        if ! command -v module >/dev/null; then
            if [[ -r /etc/profile.d/lmod.sh ]]; then
                source /etc/profile.d/lmod.sh
            elif [[ -r /etc/profile.d/modules.sh ]]; then
                source /etc/profile.d/modules.sh
            fi
        fi
        if [[ $MGXINF_SITE == sdumont-v100 ]]; then
            if ! command -v module >/dev/null || ! module load python/3.10.16_sequana; then
                echo 'MGXInf: could not load python/3.10.16_sequana on SDumont.' >&2
                return 1
            fi
            export VLLM_USE_V1=0
        fi
        unset PYTHONPATH
    fi
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    if command -v python >/dev/null; then
        export MGXINF_CALLER_PYTHON=available
    else
        export MGXINF_CALLER_PYTHON=missing
    fi
    mgxinf_environment || exit 1
    runtime_file="$mgxinf_root/.mgxinf/runtime-python"
    if [[ -r $runtime_file ]]; then
        IFS= read -r interpreter < "$runtime_file"
    else
        interpreter=$(command -v python3 || command -v python)
    fi
    if [[ ! -x $interpreter ]]; then
        echo 'MGXInf: Python runtime unavailable. Run bash install.sh in the project root.' >&2
        exit 1
    fi
    if [[ -r $runtime_file ]]; then
        export VIRTUAL_ENV="$(dirname -- "$(dirname -- "$interpreter")")"
        export PATH="$(dirname -- "$interpreter"):$PATH"
        export VLLM_NO_USAGE_STATS=1
    fi
    export MGXINF_RUNTIME_READY="$interpreter"
    exec "$interpreter" "$mgxinf_root/benchmark.py" "$@"
fi
