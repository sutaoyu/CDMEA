gpu_id='0'
dataset='FB15K_DB15K'
# ratio: 0.2 0.5 0.8
ratio=0.2
seed=2023
bsize=1000
epoch=200
lr=0.0005

if [[ "$dataset" == *"FB"* ]]; then
    dataset_dir='mmkb-datasets'
else
    dataset_dir='DBP15K'
fi

echo "Running with dataset=${dataset}, ratio=${ratio}"
head_name=${dataset}
file_name=${head_name}_bsize${bsize}_${ratio}
echo ${file_name}

CUDA_VISIBLE_DEVICES=${gpu_id} python3 -u src/run.py \
    --file_dir data/${dataset_dir}/${dataset} \
    --pred_name ${file_name} \
    --rate ${ratio} \
    --lr ${lr} \
    --epochs ${epoch} \
    --hidden_units "300,300,300" \
    --check_point 50  \
    --bsize ${bsize} \
    --il \
    --il_start 50 \
    --il_stop 250 \
    --semi_learn_step 5 \
    --cf_beta 0.2 \
    --use_CDI \
    --csls \
    --csls_k 3 \
    --seed ${seed} \
    --tau 0.1 \
    --structure_encoder "RRGAT-gphimg" \
    --gph_no_proxy \
    --fusion_id 10 \
    --img_dim 300 \
    --attr_dim 300 \
    --name_dim 300 \
    --char_dim 300 \
    --accumulation_steps 1 \
    --w_name \
    --w_char  > logs/${file_name}.log
