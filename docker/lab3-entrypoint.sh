#!/usr/bin/env bash
set -e
umask 0002
export VIRTUAL_ENV=/opt/isaaclab-venv
export PATH="$VIRTUAL_ENV/bin:$PATH"
export ISAAC_PATH=/isaac-sim CARB_APP_PATH=/isaac-sim/kit EXP_PATH=/isaac-sim/apps
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
source /isaac-sim/setup_python_env.sh
# Kit PhysX and the standalone OpenUSD wheel cannot share a process.
usd=(/isaac-sim/extscache/omni.usd.libs-*)
[[ ${#usd[@]} == 1 && -f "${usd[0]}/bin/libusd_tf.so" ]] || exit 2
export LD_LIBRARY_PATH="${usd[0]}/bin:$LD_LIBRARY_PATH"
export PYTHONPATH="/work:/work/rl_games:/work/.lab3/python:${usd[0]}:$VIRTUAL_ENV/lib/python3.12/site-packages:$PYTHONPATH"
exec "$@"
