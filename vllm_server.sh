#!/bin/bash -x

ml purge

ulimit -c 0

source dot.env
export PATH=$PATH:~/.local/bin

export NUM_NODES=${SLURM_JOB_NUM_NODES:-1}
export NUM_GPUS_PER_NODE=4
export NUM_GPUS=$((NUM_NODES * NUM_GPUS_PER_NODE))


export GLOO_SOCKET_IFNAME="ib0"
export NCCL_SOCKET_IFNAME="ib0"
# export NCCL_DEBUG=INFO
# export PYTHONFAULTHANDLER=1
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
# export GLOO_USE_IPV6=0
# export NCCL_SOCKET_FAMILY=AF_INET
# export VLLM_ALLREDUCE_USE_SYMM_MEM=0
# export HF_HUB_DISABLE_SYMLINKS_WARNING=1
# export SAFETENSORS_FAST_GPU=1

# export VLLM_LOGGING_LEVEL=DEBUG
# export VLLM_TRACE_FUNCTION=1

HOME_DEPLOYMENT="/p/project1/laionize/marianna/open_models/local-deployment"
cd $HOME_DEPLOYMENT


# ============================================================================
export DCFT_SCRATCH="/p/scratch/ccstdl/marianna/dcft_scratch"
mkdir -p $DCFT_SCRATCH
export VLLM_CACHE_ROOT=${DCFT_SCRATCH}/vllm
export VLLM_CONFIG_ROOT=${DCFT_SCRATCH}/vllm_config
export TRITON_DUMP_DIR=${DCFT_SCRATCH}/triton_dump_dir
export TRITON_OVERRIDE_DIR=${DCFT_SCRATCH}/triton_override_dir
export TRITON_CACHE_DIR=/tmp/triton_cache_dir
export FLASHINFER_WORKSPACE_BASE=${DCFT_SCRATCH}/flashinfer_cache
mkdir -p $VLLM_CACHE_ROOT $VLLM_CONFIG_ROOT $TRITON_DUMP_DIR $TRITON_OVERRIDE_DIR $FLASHINFER_WORKSPACE_BASE


# MODEL_DIR=/p/data1/mmlaion/shared/models/Qwen/Qwen3-8B
# MODEL_DIR="/p/data1/mmlaion/shared/models/moonshotai/Kimi-K2.5"
MODEL_DIR="/p/data1/mmlaion/shared/models/Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8"
# MODEL_DIR="/p/data1/cstdl/shared/models/Qwen/Qwen3-Coder-30B-A3B-Instruct"

# APPTAINER_IMAGE_PATH=/p/scratch/ccstdl/marianna/containers/vllm-openai_15.sif

export CONDA_ENV="/p/project1/ccstdl/envs/marianna/py3.12"
export SHARED_MINICONDA="/p/project1/ccstdl/nezhurina1/miniconda/miniconda"
# source ${SHARED_MINICONDA}/bin/activate ${CONDA_ENV}

export SHARED_MAMBA_ENV="/p/project1/ccstdl/shared/jitsev1_dc-hwai_shared/mamba/base_exp_vllm"
export SHARED_ENV="/p/project1/ccstdl/shared/jitsev1_dc-hwai_shared/envs/mamba_exp_vllm"

source ${SHARED_MAMBA_ENV}/bin/activate ${SHARED_ENV}

INTERNET_AVAILABLE=0  # Set to 0 if internet is not available, 1 otherwise
if ping -c 1 google.com &> /dev/null; then
    INTERNET_AVAILABLE=1
fi


MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_ADDR="${MASTER_ADDR}i"
export MASTER_ADDR_IP=$(nslookup $MASTER_ADDR | grep 'Address' | tail -n1 | awk '{print $2}')



CMD_PREFIX=""
# if internet is not available, set up proxy tunnel
if [ "$INTERNET_AVAILABLE" -eq 0 ]; then
    echo "Setting up proxy tunnel..."
    CMD_PREFIX=$(bash start_proxy_tunnel.sh)
fi

APPTAINER_ARG=""
if [ -n "$APPTAINER_IMAGE_PATH" ]; then
    APPTAINER_ARG="apptainer exec \
    --bind /p/project1:/p/project1 \
    --bind /p/data1:/p/data1 \
    --nv $APPTAINER_IMAGE_PATH"
    echo "Using Apptainer image at $APPTAINER_IMAGE_PATH"
    CMD_PREFIX="$CMD_PREFIX $APPTAINER_ARG"
fi


echo CMD_PREFIX: $CMD_PREFIX

bash start_ray_cluster.sh "$APPTAINER_ARG"

$CMD_PREFIX bash -c "curl http://ifconfig.me/ip"


$APPTAINER_ARG ray status
export VLLM_MOE_USE_DEEP_GEMM=0
export VLLM_USE_DEEP_GEMM=0

SERVER_CMD="$APPTAINER_ARG vllm serve $MODEL_DIR \
    --host $MASTER_ADDR_IP \
    --port 8080 \
    --gpu-memory-utilization 0.9 \
    --trust-remote-code \
    --distributed-executor-backend ray \
    --max-model-len 128000 \
    -tp ${NUM_GPUS_PER_NODE} \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder \
    -pp ${NUM_NODES} 
    "

#  --enable-auto-tool-choice --tool-call-parser kimi_k2 \
#     --mm-encoder-tp-mode data \
#     --reasoning-parser kimi_k2 \
    # --hf-overrides '{\"rope_parameters\":{\"rope_type\":\"yarn\",\"factor\":4,\"original_max_position_embeddings\":32768}}' \
echo "Starting vLLM server with command:"
echo "$SERVER_CMD"
LOG_PATH=vllm_server.log 
nodes=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
nodes_array=($nodes)

export head_node=${nodes_array[0]}
echo head_node: $head_node
head_node_i="${head_node}i"
head_node_ip=$(nslookup $head_node_i | grep 'Address' | tail -n1 | awk '{print $2}')
echo head_node_ip: $head_node_ip



# srun --overlap --nodes=1 -w $head_node --gres=gpu:4 bash -c "$SERVER_CMD" 2>&1 | tee $LOG_PATH &
srun -w $head_node --cpus-per-task=48 --overlap --nodes=1 --ntasks=1 --gres=gpu:4  --export=ALL,VLLM_HOST_IP=$head_node_ip \
    bash -c "$SERVER_CMD" 2>&1 | tee $LOG_PATH &




curl_cmd="curl http://$head_node_ip:8080/v1/models"

WAIT_TIME=3600
TIMEOUT=30
echo "Waiting up to $WAIT_TIME seconds for the vLLM server to start..."
elapsed=0
while ! $curl_cmd &> /dev/null; do
    sleep $TIMEOUT
    elapsed=$((elapsed + TIMEOUT))
    echo "Elapsed time: $elapsed seconds"
    if [ $elapsed -ge $WAIT_TIME ]; then
        echo "vLLM server did not start within $WAIT_TIME seconds. Exiting."
        exit 1
    fi
done

bash -c "$CMD_PREFIX ~/rathole/rathole -c ~/rathole/client.toml"
