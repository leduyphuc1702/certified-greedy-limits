#!/bin/zsh
# watchdog_coop.sh PID -> guards a long MPS job. Pauses PID (SIGSTOP) while another heavy MPS job
# (pattern $OTHER) runs, so the two never compute at the same time. Kills PID if
#   its own footprint (incl. GPU memory) > $FP_MAX MB, or free memory < $FREE_MIN (15) %, or
#   swap grows > $SWAP_MAX (6000) MB within one 10-minute window while PID runs, or the boot volume has < 8 GB.
# Logs footprint, swap and free memory every minute to mem_monitor.log.
pid=$1
OTHER=${OTHER:-"experiments/e[0-9]+.*\.py"}
FP_MAX=${FP_MAX:-9000}
swapnow() { sysctl -n vm.swapusage | awk '{gsub("M","",$6); print int($6)}' }
fpnow() { footprint -p $pid 2>/dev/null | awk '/Footprint:/ {for (i=1;i<NF;i++) if ($i=="Footprint:") {v=$(i+1); u=$(i+2)}; if (u=="GB") v*=1024; if (u=="KB") v/=1024; print int(v); exit}' }
swap0=$(swapnow); paused=0; n=0
while kill -0 $pid 2>/dev/null; do
  free=$(memory_pressure | awk '/free percentage/ {gsub("%","",$NF); print $NF}')
  swap=$(swapnow)
  disk=$(df -g /System/Volumes/VM | awk 'NR==2 {print $4}')
  fp=$(fpnow); fp=${fp:-0}
  grow=$((swap - swap0)); [ $paused -eq 1 ] && grow=0
  if [ "$free" -lt ${FREE_MIN:-15} ] || [ $grow -gt ${SWAP_MAX:-6000} ] || [ "$disk" -lt 8 ] || [ "$fp" -gt $FP_MAX ]; then
    echo "$(date) watchdog kill $pid: free=${free}% swap=${swap}M (window start ${swap0}M) disk=${disk}G fp=${fp}M paused=$paused" >> watchdog.log
    kill -CONT $pid; kill $pid; sleep 3; kill -9 $pid 2>/dev/null  # wait-ok: grace period before SIGKILL
    break
  fi
  if pgrep -f "$OTHER" >/dev/null; then
    if [ $paused -eq 0 ]; then kill -STOP $pid; paused=1; echo "$(date) pause $pid (other job)" >> watchdog.log; fi
  elif [ $paused -eq 1 ]; then
    kill -CONT $pid; paused=0; swap0=$(swapnow); echo "$(date) resume $pid, swap ${swap0}M" >> watchdog.log
  fi
  n=$((n + 1))
  [ $((n % 30)) -eq 0 ] && echo "$(date +%H:%M:%S) pid=$pid fp=${fp}M swap=${swap}M free=${free}% disk=${disk}G paused=$paused" >> mem_monitor.log
  [ $((n % 300)) -eq 0 ] && swap0=$swap
  sleep 2  # wait-ok: watchdog sampling interval
done
