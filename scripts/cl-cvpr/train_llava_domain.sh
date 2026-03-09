#!/bin/bash

TOTAL_NODES=4
MASTER_ADDR=localhost
OFFSET_RANK=0
GPUS_PER_NODE=4
CURRENT_RANK=$((SLURM_PROCID + OFFSET_RANK))
MASTER_PORT=2010
INIT_METHOD="tcp://${MASTER_ADDR}:${MASTER_PORT}"


################## VICUNA ##################
##### Base model and data config #####
PROMPT_VERSION=v1
MODEL_VERSION="vicuna-7b-v1.5"

if [[ "${MODEL_VERSION}" == "vicuna-13b-v1.5" ]]; then
  PROJECTOR_PATH=checkpoints/pretrained/mm_projector_vicuna_13b_v1.5.bin
  #PRETRAINED_DIR=checkpoints/pretrained/lmsys/vicuna-13b-v1.5
  PRETRAINED_DIR=checkpoints/pretrained/llava/llava-v1.6-vicuna-13b
elif [[ "${MODEL_VERSION}" == "vicuna-7b-v1.5" ]]; then
  PROJECTOR_PATH=checkpoints/pretrained/mm_projector_vicuna_7b_v1.5.bin
  #PRETRAINED_DIR=checkpoints/pretrained/lmsys/vicuna-7b-v1.5
  PRETRAINED_DIR=checkpoints/pretrained/llava/llava-v1.6-vicuna-7b
else
  echo Unknown model ${MODEL_VERSION}
  exit
fi


CLIP_DIR=openai/clip-vit-large-patch14-336
ROOT_DATA_DIR=/path/to/DPO-MLLM-CL
IMAGE_DIR=${ROOT_DATA_DIR}/images/
VISION_MODEL_VERSION="openai/clip-vit-large-patch14-336"


#### Learning Config ####
#LORA_RANK=256
BATCH_SIZE=4
ACC_STEPS=1
EPOCHS=1
OUTPUT_DIR_PREFIX=./checkpoints/MLLM-Domain-v1-new/llava_${MODEL_VERSION}_FULL_${EPOCHS}epochs
MODEL_MAX_LENGTH=8192

TASK_COUNT=0

if [[ "${HOSTNAME}" == "c3905" || "${HOSTNAME}" == c3906 ]]; then
  export NCCL_P2P_DISABLE=1
fi

##### Inceasemental Task #####
for TASK in RS Med AD Sci Fin;
do
  TASK_COUNT=$((TASK_COUNT+1))
  DATA_PATH=${ROOT_DATA_DIR}/${TASK}/dpo_train.json
  OUTPUT_DIR=${OUTPUT_DIR_PREFIX}_Task${TASK_COUNT}_${TASK}
  MASTER_PORT=$((MASTER_PORT+1))
  IMAGE_DIR=${ROOT_DATA_DIR}/${TASK}
  #load pretrained model for continual learning
  PREV_OUTPUT_DIR=checkpoints/pretrained/llava/llava-v1.6-vicuna-7b
  RUN_NAME=$(basename ${OUTPUT_DIR})
  if [[ ${TASK_COUNT} == "1" ]]; then
    OPTS="--model_name_or_path ${PRETRAINED_DIR}"
    #OPTS="${OPTS} --previous_task_model_path ${PREV_OUTPUT_DIR}"
    OPTS="${OPTS} --from_pretrained_model ${PREV_OUTPUT_DIR}"
  else
    OPTS="--model_name_or_path ${PRETRAINED_DIR}"
    #OPTS="${OPTS} --previous_task_model_path ${PREV_OUTPUT_DIR}"
    OPTS="${OPTS} --from_pretrained_model ${PREV_OUTPUT_DIR}"
  fi
  #OPTS="${OPTS} --lora_enable True --lora_r ${LORA_RANK} --lora_alpha 256 "

  MODEL_BASE=${PRETRAINED_DIR}

  torchrun --nnodes=${TOTAL_NODES} --nproc-per-node=${GPUS_PER_NODE} --master-port=${MASTER_PORT} \
      --master-addr ${MASTER_ADDR} --node-rank=${CURRENT_RANK} \
      llava/train/train_mem.py \
        --deepspeed scripts/zero3.json \
        --model_name_or_path ${MODEL_BASE} \
        --from_pretrained_model ${PREV_OUTPUT_DIR} \
        --version ${PROMPT_VERSION} \
        --data_path=${DATA_PATH} \
        --image_folder ${IMAGE_DIR} \
        --pretrain_mm_mlp_adapter=${PROJECTOR_PATH} \
        --mm_tunable_parts="mm_vision_tower,mm_mlp_adapter,mm_language_model" \
        --mm_vision_tower_lr=2e-6 \
        --vision_tower ${VISION_MODEL_VERSION} \
        --mm_projector_type mlp2x_gelu \
        --mm_vision_select_layer -2 \
        --mm_use_im_start_end False \
        --mm_use_im_patch_token False \
        --group_by_modality_length True \
        --image_aspect_ratio anyres \
        --image_grid_pinpoints "[(336, 672), (672, 336), (672, 672), (1008, 336), (336, 1008)]" \
        --mm_patch_merge_type spatial_unpad \
        --bf16 True \
        --run_name ${RUN_NAME} \
        --output_dir ${OUTPUT_DIR} \
        --num_train_epochs ${EPOCHS} \
        --per_device_train_batch_size ${BATCH_SIZE} \
        --per_device_eval_batch_size 1 \
        --gradient_accumulation_steps ${ACC_STEPS} \
        --evaluation_strategy "no" \
        --save_strategy "steps" \
        --save_steps 100 \
        --save_total_limit 2 \
        --learning_rate 1e-5 \
        --weight_decay 0. \
        --warmup_ratio 0.03 \
        --lr_scheduler_type "cosine" \
        --logging_steps 1 \
        --tf32 True \
        --model_max_length ${MODEL_MAX_LENGTH} \
        --gradient_checkpointing True \
        --dataloader_num_workers 16 \
        --lazy_preprocess True \
        --report_to none \
        --torch_compile True \
        --torch_compile_backend "inductor" \
        --dataloader_drop_last True \
        --attn_implementation flash_attention_2

  PREV_OUTPUT_DIR=${OUTPUT_DIR}
done
