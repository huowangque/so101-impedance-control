#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export MUJOCO_GL="${MUJOCO_GL:-egl}" OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python_bin="${SO101_PYTHON:-python3}"

if [ "$#" -eq 0 ]; then
    set -- verify
fi
case "$1" in
    test)
        shift
        export PYTHONPATH="$PWD/controller${PYTHONPATH:+:$PYTHONPATH}"
        exec "$python_bin" -B -m unittest discover -s tests "$@"
        ;;
    *)
        exec "$python_bin" -B -u controller/station_run37.py "$@"
        ;;
esac
