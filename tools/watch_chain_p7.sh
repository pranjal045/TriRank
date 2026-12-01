#!/bin/bash
# Phase 7 GPU chain (re-submitted 24 Nov 10:40). Usage: watch_chain_p7.sh <stage 1..6>; watches that stage.
# DS patterns use '.*' because domain names contain '_' (art_painting) and spaces (Real World).
cd "$(dirname "$0")/.."
case $1 in
 1) bash tools/watch_stage.sh 44847.master s27_loso_pacs_s0 'pacs_x.*' 900 0 1 ;;
 2) bash tools/watch_stage.sh 44855.master s27_loso_camelyon_s0 'camelyon_x.*' 900 0 1 ;;
 3) bash tools/watch_stage.sh 44856.master s29_iwc2_seed1 'iwildcam2' 900 0 1
    bash tools/watch_stage.sh 44865.master s27_loso_iwildcam2_s1 'iwildcam2_x.*' 900 0 1 ;;
3b) bash tools/watch_stage.sh 44865.master s27_loso_iwildcam2_s1 'iwildcam2_x.*' 900 0 1 ;;
 4) bash tools/watch_stage.sh 44866.master s27_loso_officehome_s0 'officehome_x.*' 900 0 1 ;;
 5) bash tools/watch_stage.sh 44867.master s27_loso_domainnet_s0 'domainnet_x.*' 900 0 1 ;;
 6) bash tools/watch_stage.sh 44868.master s27_loso_fmow_s0 'fmow_x.*' 900 0 1 ;;
esac
