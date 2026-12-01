#!/bin/bash
# usage: watch_stage.sh <pbs_jobid> <stage_name> <dataset> [poll_s=120] [max_polls=0(unlimited)] [tolerate=0]
# tolerate=1: new errors are reported loudly (NEW-ERRORS line + excerpt) but do not stop the watch
#            (use only when a follow-up fix-up job is already queued to redo the failed items).
# Exits (and prints why) on the FIRST of:
#   ERROR   NEW (vs. start) FAILED/Traceback/OutOfMemory/Killed line in the stage logs (.log/.tr*/.an*/.a2*) or the live PBS spool (.OU)
#   ENDED   PBS reports the job finished/absent on 2 consecutive polls (avoids transient qstat blips)
#   SSHDOWN ssh failed on 15 consecutive polls
#   MAXPOLL max_polls reached (testing)
# Then prints progress.txt lines for the stage, result counts, error excerpts, and eval_corr.
# Everything is also appended to ace2/watchlogs/<stage>.log (durable; /tmp may be cleaned).
JOB=$1; ST=$2; DS=$3; POLL=${4:-120}; MAX=${5:-0}; TOL=${6:-0}
LOG="$(cd "$(dirname "$0")/.." && pwd)/watchlogs/$ST.log"
exec > >(tee -a "$LOG") 2>&1
echo "=== watcher start $(date '+%F %T') job=$JOB stage=$ST ds=$DS"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 ${HPC_HOST:-hpc}"
PY='~/.local/share/mamba/envs/ood/bin/python'
gone=0; sshfail=0; i=0; REASON=""; BASE=""
while true; do
  i=$((i+1))
  OUT=$($SSH "cd ~/ace; echo OK;
    s=\$(/opt/pbs/bin/qstat -f $JOB 2>/dev/null | awk '/job_state/{print \$3}'); echo state=\${s:-NONE};
    echo err=\$(cat logs/$ST.log logs/$ST.tr* logs/$ST.an* logs/$ST.a2* /var/spool/pbs/spool/$JOB.OU 2>/dev/null | grep -cE 'FAILED|Traceback|OutOfMemoryError| Killed ');
    echo res=\$(ls results/train | grep -c ^${DS}__)/\$(ls results/metrics | grep -c ^${DS}__)/\$(ls results/metrics2 | grep -c ^${DS}__)/\$(ls results/metrics3 2>/dev/null | grep -c ^${DS}__)/\$(ls results/metrics4 2>/dev/null | grep -c ^${DS}__)/\$(ls results/metrics5 2>/dev/null | grep -c ^${DS}__) m5all=\$(ls results/metrics5 2>/dev/null | wc -l);
    echo last=\$(grep \"$ST\" logs/progress.txt 2>/dev/null | tail -1)" 2>/dev/null)
  if ! echo "$OUT" | grep -q '^OK'; then
    sshfail=$((sshfail+1)); echo "$(date +%H:%M) ssh failed ($sshfail)"
    [ $sshfail -ge 15 ] && { REASON="SSHDOWN"; break; }
    sleep $POLL; continue
  fi
  sshfail=0
  S=$(echo "$OUT" | sed -n 's/^state=//p'); E=$(echo "$OUT" | sed -n 's/^err=//p')
  R=$(echo "$OUT" | sed -n 's/^res=//p'); LAST=$(echo "$OUT" | sed -n 's/^last=//p')
  echo "$(date +%H:%M) job=$S train/m/m2/m3/m4/m5[$DS]=$R errors=$E | $LAST"
  [ -z "$BASE" ] && BASE=${E:-0} && echo "(baseline errors already in logs: $BASE; only NEW ones trigger)"
  if [ "${E:-0}" -gt "$BASE" ]; then
    if [ "$TOL" = 1 ]; then
      echo "NEW-ERRORS: $((E-BASE)) (tolerated; fix-up queued):"
      $SSH "cd ~/ace; grep -hE '^FAILED| Killed ' logs/$ST.tr* logs/$ST.an* logs/$ST.a2* /var/spool/pbs/spool/$JOB.OU 2>/dev/null | cut -c1-160 | tail -n $(( (E-BASE+1)/2 ))" 2>/dev/null
      BASE=$E
    else REASON="ERROR ($((E-BASE)) new error lines in $ST logs)"; break; fi
  fi
  if [ "$S" = "NONE" ] || [ "$S" = "F" ]; then gone=$((gone+1)); else gone=0; fi
  [ $gone -ge 2 ] && { REASON="ENDED (job $JOB finished)"; break; }
  [ "$MAX" -gt 0 ] && [ $i -ge "$MAX" ] && { REASON="MAXPOLL"; break; }
  sleep $POLL
done
echo "REASON: $REASON"
$SSH "cd ~/ace; echo '--- progress'; grep '$ST' logs/progress.txt | tail -8;
  echo '--- errors (first 6)'; grep -hE 'FAILED|OutOfMemoryError| Killed ' logs/$ST.log logs/$ST.tr* logs/$ST.an* logs/$ST.a2* 2>/dev/null | cut -c1-220 | head -6;
  echo '--- per-target counts (train/metrics/metrics2/metrics3)';
  for t in \$(ls results/train | grep ^${DS}__ | cut -d_ -f3- | sed 's/__.*//' | sort -u); do
    echo \"\$t \$(ls results/train | grep -c ^${DS}__\${t}__)/\$(ls results/metrics | grep -c ^${DS}__\${t}__)/\$(ls results/metrics2 | grep -c ^${DS}__\${t}__)/\$(ls results/metrics3 2>/dev/null | grep -c ^${DS}__\${t}__)\"; done;
  echo '--- queue'; /opt/pbs/bin/qstat -u $USER | grep master" 2>&1
echo "=== watcher end $(date '+%F %T')"
