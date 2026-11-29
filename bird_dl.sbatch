#!/bin/bash
#SBATCH -J bird-dl
#SBATCH -A class_cse57382398fall2026
#SBATCH -p public
#SBATCH -q class
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 0-04:00
#SBATCH -o slurm.%j.out
#SBATCH -e slurm.%j.err

mkdir -p /scratch/$USER/bird && cd /scratch/$USER/bird
wget -c https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip && unzip -n dev.zip
wget -c https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip && unzip -n train.zip
