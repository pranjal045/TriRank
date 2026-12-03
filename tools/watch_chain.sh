#!/bin/bash
# usage: watch_chain.sh <final_jobid> <log_glob> [poll_s=600]
# Exits on: NEW Traceback/FAILED/OutOfMemoryError/Killed lines in ~/ace/logs/<log_glob> (vs. start), final job gone on 2
# consecutive polls, or ssh failing 15 times. Appends to ace2/watchlogs/chain_<jobid>.log.
J=$1; G=$2; POLL=${3:-600}
LOG="$(cd "$(dirname "$0")/.." && pwd)/watchlogs/chain_$J.log"; exec > >(tee -a "$LOG") 2>&1
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 ${HPC_HOST:-hpc}"; base=""; gone=0; fail=0
echo "=== watch_chain start $(date '+%F %T') final=$J logs=$G"
while true; do
  OUT=$($SSH "cd ~/ace; echo OK; echo st=\$(/opt/pbs/bin/qstat $J 2>/dev/null | tail -1 | awk '{print \$5}'); echo err=\$(cat logs/$G 2>/dev/null | grep -cE 'Traceback|FAILED|OutOfMemoryError| Killed'); echo last=\$(tail -1 logs/progress.txt)" 2>/dev/null)
  if ! echo "$OUT" | grep -q '^OK'; then fail=$((fail+1)); echo "$(date +%H:%M) ssh failed ($fail)"; [ $fail -ge 15 ] && { echo "REASON: SSHDOWN"; break; }; sleep $POLL; continue; fi
  fail=0; st=$(echo "$OUT" | sed -n 's/^st=//p'); err=$(echo "$OUT" | sed -n 's/^err=//p'); last=$(echo "$OUT" | sed -n 's/^last=//p')
  [ -z "$base" ] && base=$err
  echo "$(date +%H:%M) final=${st:-NONE} errors=$err (base $base) | $last"
  [ "$err" -gt "$base" ] && { echo "REASON: ERROR"; $SSH "cd ~/ace; grep -hE -B2 -A8 'Traceback|FAILED|OutOfMemoryError' logs/$G | tail -40"; break; }
  if [ -z "$st" ]; then gone=$((gone+1)); [ $gone -ge 2 ] && { echo "REASON: ENDED"; break; }; else gone=0; fi
  sleep $POLL
done
$SSH "grep -E 'r12_|clean_data' ~/ace/logs/progress.txt | tail -12; /opt/pbs/bin/qstat -u \$USER"
echo "=== watch_chain end $(date '+%F %T')"
