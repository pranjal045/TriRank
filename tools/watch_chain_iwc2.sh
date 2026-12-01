#!/bin/bash
# Sequential tolerant watchers for the Phase 6 fresh-test chain (one per stage, real stage names for log matching).
cd "$(dirname "$0")/.."
bash tools/watch_stage.sh 44752.master s23_iwc2_prep iwildcam2 600 0 1
bash tools/watch_stage.sh 44753.master s24_iwc2_train iwildcam2 600 0 1
bash tools/watch_stage.sh 44754.master s25_iwc2_loso 'iwildcam2_x[^_]*' 600 0 1
bash tools/watch_stage.sh 44755.master s26_iwc2_eval iwildcam2 120 0 1
ssh ${HPC_HOST:-hpc} 'cat ~/ace/results/phase6_iwildcam2_test.txt 2>/dev/null'
