#!/bin/zsh
# run_guarded_any.sh LOG script.py args...  -> like run_guarded.sh, for any script in this directory
log=$1; shift
export OMP_NUM_THREADS=4 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4 PYTHONUNBUFFERED=1
nice ../.venv/bin/python "$@" > $log 2> ${log%.log}.err &
pid=$!
${WATCHDOG:-./watchdog.sh} $pid &
wait $pid; echo "exit $? $(sysctl -n vm.swapusage)" >> $log
