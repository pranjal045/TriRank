#!/bin/bash
# Single-MIG pipeline (NITJ HPC policy: one MIG per user). Stages are chained with
# depend=afterany so only ONE job uses the GPU at a time; each stage runs <=2 workers.
MIG=${MIG_UUID:?set MIG_UUID to the GPU/MIG UUID}
J=$HOME/ace/jobs; mkdir -p $J
hdr() { cat <<H
#!/bin/bash
#PBS -N $1
#PBS -l select=1:ncpus=8:mem=32gb
#PBS -l walltime=$2
#PBS -j oe
#PBS -o $HOME/ace/logs/$1.log
cd $HOME/ace/code
export CUDA_VISIBLE_DEVICES=$MIG
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$HOME/.local/share/mamba/envs/ood/bin/python
L=$HOME/ace/logs/$1
step() { echo "\$(date '+%F %T') \$*" >> $HOME/ace/logs/progress.txt; }
H
}
# train(dataset target armsA armsB) ; an(dataset target extra) ; an2(dataset target)
body_train() { cat <<B
step "$1 start train $2/$3"
\$PY train.py --dataset $2 --targets $3 --archs $4 --regs none dropout > \$L.trA 2>&1 &
\$PY train.py --dataset $2 --targets $3 --archs $5 --regs none dropout > \$L.trB 2>&1 &
wait
B
}
body_an() { cat <<B
step "$1 start analyze $2/$3"
for S in 0 1; do \$PY analyze.py --dataset $2 $4 --filter "__$3__" --shard \$S --nshards 2 >> \$L.an\$S 2>&1 & done; wait
step "$1 start analyze2 $2/$3"
for S in 0 1; do \$PY analyze2.py --dataset $2 --filter "__$3__" --shard \$S --nshards 2 >> \$L.a2\$S 2>&1 & done; wait
B
}
PA="resnet34 vit_base vit_clip"; PB="efficientnet_b0 convnext_tiny deit_small"
OA="resnet18 resnet50 vit_base vit_clip deit_small"; OB="mobilenetv2 vit_small resnet34 efficientnet_b0 convnext_tiny"
{ hdr s1_pacs 10:00:00; body_an s1_pacs pacs photo ""; body_train s1_pacs pacs sketch "$PA" "$PB"; body_an s1_pacs pacs sketch ""; echo 'step "s1_pacs done"'; } > $J/s1_pacs.pbs
{ hdr s2_ohAC 16:00:00; body_an s2_ohAC officehome Art "--K 60"; body_an s2_ohAC officehome Clipart "--K 60"; echo 'step "s2_ohAC done"'; } > $J/s2_ohAC.pbs
for T in Product Real_World; do N=s3_$T; [ $T = Real_World ] && N=s4_$T
{ hdr $N 20:00:00; body_train $N officehome $T "$OA" "$OB"; body_an $N officehome $T "--K 60"; echo "step \"$N done\""; } > $J/$N.pbs; done
cd $J
a=$(/opt/pbs/bin/qsub s1_pacs.pbs); echo $a
b=$(/opt/pbs/bin/qsub -W depend=afterany:$a s2_ohAC.pbs); echo $b
c=$(/opt/pbs/bin/qsub -W depend=afterany:$b s3_Product.pbs); echo $c
d=$(/opt/pbs/bin/qsub -W depend=afterany:$c s4_Real_World.pbs); echo $d
grep -ho "MIG-[0-9a-f-]*" $J/*.pbs | sort | uniq -c
