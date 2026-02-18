#!/bin/bash -x
#SBATCH --nodes=2
#SBATCH --gpus-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=48
#SBATCH --job-name=vllm_server
#SBATCH --account=westai0066
#SBATCH --partition=dc-hwai
## SBATCH --account=synthlaion
## SBATCH --partition=dc-gpu-devel
#SBATCH --time=2:00:00
#SBATCH --output=/p/project1/laionize/marianna/open_models/srun-output/%x_%j.out


bash /p/project1/laionize/marianna/open_models/local-deployment/vllm_server.sh