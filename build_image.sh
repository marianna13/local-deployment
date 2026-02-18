export APPTAINER_CACHEDIR=/p/scratch/ccstdl/marianna/apptainer_cache
export APPTAINER_TMPDIR=/p/scratch/ccstdl/marianna/apptainer_tmp

mkdir -p $APPTAINER_CACHEDIR
mkdir -p $APPTAINER_TMPDIR

CONTAINERS_DIR=/p/scratch/ccstdl/marianna/containers/
mkdir -p $CONTAINERS_DIR
cd $CONTAINERS_DIR

ml purge

# DEF_FILE=/p/project1/ccstdl/marianna/ot/def-files/evalchemy.def
IMAGE_PATH=$CONTAINERS_DIR/vllm-openai_15.sif
DOCKER_ID="docker://vllm/vllm-openai:latest"
apptainer build --force $IMAGE_PATH /p/project1/laionize/marianna/open_models/local-deployment/vllm.def 