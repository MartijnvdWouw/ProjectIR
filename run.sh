#!/bin/bash -e
#SBATCH --job-name=trqa-rerank_vllm4bit
#SBATCH --output=slurm-%j.out
#SBATCH --partition=csedu
#SBATCH --account=csedui00041
#SBATCH --qos=csedu-normal
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=31G
#SBATCH --time=12:00:00

ME=/vol/csedu-nobackup/course/I00041_informationretrieval/users/tphilipsen
export JAVA_HOME=$(dirname $(dirname $(readlink -f $(which java))))
export VLLM_WORKER_MULTIPROC_METHOD=spawn

source $ME/searchr1-env-4bit/bin/activate

export HF_HOME=$ME/cache/hf
export XDG_CACHE_HOME=$ME/cache
export OPENAI_API_KEY=dummy

echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi

cd $ME
python -u ${1:-run.py}