# envs
1. benchmark_csgo.py

pip install torch torchvision torchmetrics[image] transformers pillow numpy tqdm scipy

git clone https://github.com/ragor114/PyTorch-Frechet-Video-Distance.git third_party/PyTorch-Frechet-Video-Distance
cp -r third_party/PyTorch-Frechet-Video-Distance/fvd_metric ./fvd_metric



# exp



## exp0
MASTER_ADDR=127.0.0.1 MASTER_PORT=29505 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1

**train_csgo.py**
1. ```      CUDA_VISIBLE_DEVICES=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29505 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp0.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp0 --num_train_epochs 10 --per_device_train_batch_size 32 --per_device_eval_batch_size 32 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 10 --save_total_limit 1 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 16 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True     ```
2. debug ```      CUDA_VISIBLE_DEVICES=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29505 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp0.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp0_debug --num_train_epochs 1 --per_device_train_batch_size 2 --per_device_eval_batch_size 4 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 20 --save_total_limit 1 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 16 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True     ```

**eval_csgo.py**
``    CUDA_VISIBLE_DEVICES=1 python eval_csgo.py --csgo_config csgo_configs/test/exp0.yaml    ``



## exp0_1
MASTER_ADDR=127.0.0.1 MASTER_PORT=29505 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1

**train_csgo.py**
```      CUDA_VISIBLE_DEVICES=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29505 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp0_1.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp0_1 --num_train_epochs 100 --per_device_train_batch_size 32 --per_device_eval_batch_size 32 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 1000 --save_total_limit 1 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 16 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True     ```

**eval_csgo.py**
``    CUDA_VISIBLE_DEVICES=1 python eval_csgo.py --csgo_config csgo_configs/test/exp0_1.yaml    ``



## exp1
MASTER_ADDR=127.0.0.1 MASTER_PORT=29505 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1

- dust2

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=1 python train_csgo.py --csgo_config csgo_configs/exp1.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp1 --num_train_epochs 100 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 5000 --save_total_limit 1 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 16 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```

**eval_csgo.py**
``    CUDA_VISIBLE_DEVICES=1 python eval_csgo.py --csgo_config csgo_configs/test/exp1.yaml    ``



## exp2
MASTER_ADDR=127.0.0.1 MASTER_PORT=29505 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1

- 3maps

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=1 python train_csgo.py --csgo_config csgo_configs/exp2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp2 --num_train_epochs 100 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 5000 --save_total_limit 2 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 16 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```

**eval_csgo.py**
``    CUDA_VISIBLE_DEVICES=1 python eval_csgo.py --csgo_config csgo_configs/test/exp2.yaml      ``
**continuous gen**
``    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp2_1.yaml        ``
**frames to video**
``    python frames_to_video.py --img_dir outputs_eval/exp2_1/test_20260103_220021/gen_imgs/de_dust2 --gt_dir data/preprocessed_data/de_dust2/imgs --output_dir outputs_eval/exp2_1/test_20260103_220021/gen_compared_videos/de_dust2 --max_duration 10        ``
``    python frames_to_video.py --img_dir outputs_eval/exp2_1/test_20260103_220021/gen_imgs/de_nuke --gt_dir data/preprocessed_data/de_nuke/imgs --output_dir outputs_eval/exp2_1/test_20260103_220021/gen_compared_videos/de_nuke --max_duration 10        ``
``    python frames_to_video.py --img_dir outputs_eval/exp2_1/test_20260103_220021/gen_imgs/de_ancient --gt_dir data/preprocessed_data/de_ancient/imgs --output_dir outputs_eval/exp2_1/test_20260103_220021/gen_compared_videos/de_ancient --max_duration 10        ``
**benchmark_csgo.py**
``      python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp2_1/test_20260103_220021/gen_imgs/de_dust2 --all --batch_size 8       ``
``      python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp2_1/test_20260103_220021/gen_imgs/de_nuke --all --batch_size 8      ``
``      python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp2_1/test_20260103_220021/gen_imgs/de_ancient --all --batch_size 8       ``

### exp2_2
- exp2

- bs 128
- is_aciton_dit_vae_small_init: True
- logger + wandb => Trainer
- is_lora
- img_size=224
- use_pi05_action_dit=True
- is_loc_aux_loss: False
- is_multi_task_balanced: False； task_mix_ratio: 0.0； 这两个参数达到只训练gen的目的

```     CUDA_VISIBLE_DEVICES=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29503 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp2_2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp2_2 --num_train_epochs 50 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 1000 --save_total_limit 2 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --lora_r 16      ```
**eval_csgo.py** 67: 3000 23400
``    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp2_2_gen.yaml      ``
**eval_csgo.py** 67: 3000 23400
``    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp2_2_gen.yaml      ``
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp2_2_gen/test_20260322_230512/gen_imgs/de_dust2 --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp2_2_gen/test_20260322_230512/gen_imgs/de_nuke --all --batch_size 8      ``
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp2_2_gen/test_20260322_230512/gen_imgs/de_ancient --all --batch_size 8       ``
**continuous gen** 67: 3000 23400
``    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp2_2_gen_conti.yaml        ``
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp2_2_gen_conti/test_20260322_230513/gen_imgs/de_dust2 --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp2_2_gen_conti/test_20260322_230513/gen_imgs/de_nuke --all --batch_size 8      ``
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp2_2_gen_conti/test_20260322_230513/gen_imgs/de_ancient --all --batch_size 8       ``

### exp2_3
- exp2
- bs 128
- is_aciton_dit_vae_small_init: True
- logger + wandb => Trainer
- is_lora
- use_pi05_action_dit=True
- is_loc_aux_loss: False
- is_multi_task_balanced: False； task_mix_ratio: 0.0； 这两个参数达到只训练gen的目的

- img_size=448
- epoch=100

```     CUDA_VISIBLE_DEVICES=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29503 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp2_3.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp2_3 --num_train_epochs 100 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 8000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --lora_r 16      ```
**eval_csgo.py** 67: 46800
    ```        CUDA_VISIBLE_DEVICES=1 python eval_csgo.py --csgo_config csgo_configs/test/exp2_3_gen.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp2_3_gen/test_20260329_173633/gen_imgs/de_dust2 --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp2_3_gen/test_20260329_173633/gen_imgs/de_nuke --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp2_3_gen/test_20260329_173633/gen_imgs/de_ancient --all --batch_size 8       ``
**continuous gen** 67: 46800
    ```        CUDA_VISIBLE_DEVICES=1 python eval_csgo.py --csgo_config csgo_configs/test/exp2_3_gen_conti.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp2_3_gen_conti/test_20260329_173638/gen_imgs/de_dust2 --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp2_3_gen_conti/test_20260329_173638/gen_imgs/de_nuke --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp2_3_gen_conti/test_20260329_173638/gen_imgs/de_ancient --all --batch_size 8       ``
    **frames to video**
    ``    python frames_to_video.py --img_dir outputs_eval/exp2_3_gen_conti/test_20260329_173638/gen_imgs/de_dust2 --gt_dir data/preprocessed_data/de_dust2/imgs --output_dir outputs_eval/exp2_3_gen_conti/test_20260329_173638/gen_compared_videos/de_dust2 --max_duration 10        ``
    ``    python frames_to_video.py --img_dir outputs_eval/exp2_3_gen_conti/test_20260329_173638/gen_imgs/de_nuke --gt_dir data/preprocessed_data/de_nuke/imgs --output_dir outputs_eval/exp2_3_gen_conti/test_20260329_173638/gen_compared_videos/de_nuke --max_duration 10        ``
    ``    python frames_to_video.py --img_dir outputs_eval/exp2_3_gen_conti/test_20260329_173638/gen_imgs/de_ancient --gt_dir data/preprocessed_data/de_ancient/imgs --output_dir outputs_eval/exp2_3_gen_conti/test_20260329_173638/gen_compared_videos/de_ancient --max_duration 10        ``




## exp3_1
MASTER_ADDR=127.0.0.1 MASTER_PORT=29505 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1

- Unified Multi-Task UniLIP (Localization + Generation)

- ~~Debugging: Unified_UniLIP without Localization~~
- dust2
- debug_num_train_data=5000

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29505 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp3_1.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp3_1 --num_train_epochs 100 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 1000 --save_total_limit 1 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --action_dit_layer 3       ```
**eval_csgo.py**
``    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp3_1.yaml      ``
**eval_csgo_loc.py**
``    python eval_csgo_loc.py --csgo_config csgo_configs/test/exp3_1_loc.yaml      ``
**continuous gen todo**
**frames to video todo**
**benchmark_csgo.py todo**
``      python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp3_1/test_20260109_013431/gen_imgs/de_dust2 --all --batch_size 8       ``



## exp3
MASTER_ADDR=127.0.0.1 MASTER_PORT=29505 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1

- 3maps
- Unified Multi-Task UniLIP (Localization + Generation)

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=1 python train_csgo.py --csgo_config csgo_configs/exp3.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp3 --num_train_epochs 100 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 5000 --save_total_limit 1 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --action_dit_layer 3       ```
**eval_csgo.py**
``    CUDA_VISIBLE_DEVICES=1 python eval_csgo.py --csgo_config csgo_configs/test/exp3.yaml      ``
**eval_csgo_loc.py**
``    CUDA_VISIBLE_DEVICES=1 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp3_loc.yaml      ``
**benchmark_csgo.py**
``      python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp3/test_20260114_190325/gen_imgs/de_dust2 --all --batch_size 8       ``
``      python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp3/test_20260114_190325/gen_imgs/de_nuke --all --batch_size 8      ``
``      python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp3/test_20260114_190325/gen_imgs/de_ancient --all --batch_size 8       ``



## exp4_1
MASTER_ADDR=127.0.0.1 MASTER_PORT=29505 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1

- Unified Multi-Task UniLIP (Localization + Generation)
- is_action_dit_dense_timestep: True

- dust2
- debug_num_train_data=5000

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29504 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4_1.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_1 --num_train_epochs 100 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 1 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --action_dit_layer 3       ```
**eval_csgo.py** 7800
``    CUDA_VISIBLE_DEVICES=1 python eval_csgo.py --csgo_config csgo_configs/test/exp4_1.yaml      ``
**eval_csgo_loc.py** 7800
``    CUDA_VISIBLE_DEVICES=1 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_1_loc.yaml      ``
**benchmark_csgo.py todo**
``      python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp4_1/test_20260114_203910/gen_imgs/de_dust2 --all --batch_size 8       ``



## exp4
MASTER_ADDR=127.0.0.1 MASTER_PORT=29505 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1

- Unified Multi-Task UniLIP (Localization + Generation)
- is_action_dit_dense_timestep: True

- 3maps
- 修复loc_head bug前step=5000
- 修复loc_head bug后重新跑 at fst

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29504 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4 --num_train_epochs 100 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 5000 --save_total_limit 1 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --action_dit_layer 3       ```
```     CUDA_VISIBLE_DEVICES=0,1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29504 RANK=0 LOCAL_RANK=0 WORLD_SIZE=2 python train_csgo.py --csgo_config csgo_configs/exp4.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4 --num_train_epochs 100 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 5000 --save_total_limit 1 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --action_dit_layer 3       ```
```     CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 train_csgo.py --csgo_config csgo_configs/exp4.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4 --num_train_epochs 100 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 5000 --save_total_limit 1 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --action_dit_layer 3       ```
**eval_csgo.py** 5000
``    CUDA_VISIBLE_DEVICES=1 python eval_csgo.py --csgo_config csgo_configs/test/exp4.yaml      ``
**eval_csgo_loc.py** 5000
``    CUDA_VISIBLE_DEVICES=1 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_loc.yaml      ``
**benchmark_csgo.py**
``      python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp4/test_20260115_233837/gen_imgs/de_dust2 --all --batch_size 8       ``
``      python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp4/test_20260115_233837/gen_imgs/de_nuke --all --batch_size 8      ``
``      python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp4/test_20260115_233837/gen_imgs/de_ancient --all --batch_size 8       ``





## exp4_2
MASTER_ADDR=127.0.0.1 MASTER_PORT=29505 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1

- Unified Multi-Task UniLIP (Localization + Generation)
- is_action_dit_dense_timestep: True
- 修复loc_head bug前step=5000
- 修复loc_head bug后重新跑 at fst

- dust2
- 仅定位任务；task_mix_ratio = 1.0

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29504 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4_2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_2 --num_train_epochs 50 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 1 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --action_dit_layer 3       ```
**eval_csgo_loc.py** 8000 15600
``    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_2_loc.yaml      ``



## exp4_3~6
MASTER_ADDR=127.0.0.1 MASTER_PORT=29505 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1

- Unified Multi-Task UniLIP (Localization + Generation)
- is_action_dit_dense_timestep: True
- 修复loc_head bug前step=5000
- 修复loc_head bug后重新跑 at fst
- dust2
- 仅定位任务；task_mix_ratio = 1.0

- 增加action_dit_norm
- 修改hidden_states的zero_padding
- 修改pos_id拼接后的继承

**20260201实验小结**
- 目前exp4_3 exp4_4等仅微调lr、norm、hidden_states的方法与exp4_2无异，diffusion预测都集中在0.5左右(Z和pitch由于label大多集中在0.5，所以显得预测准确，实际results.json中也是都在0.5不能覆盖样本实际不在0.5的情况)。
- 等同于**没有获取到fps的condition**，仅在map上最小化normed(0~1)的均值。
- exp4_5和exp4_6等初始化了新的action_dit_projector，导致diffusion预测更加粗放，5D loc的MSE全都更大(xy上千error, pitch几百，z和yaw几十)；
- 这说明**fps的condition依旧没有生效**，**且初始化的action_dit_projector没有正确训练**导致预测随机性更大。

**20260202已修复小结**
- eval和generate_action2代码导致prompt中的<Image> token未正确的替换为UniLIP的256*<IMAGE_CONTEXT> token，使得fps和map的embeds没有拼接到hidden_states上。
- 虽然这与aciton_dit_norm、zero_padding、pos_id继承、action_dit_projector没有关系，但还是保持新增的这两个模块作为新的baseline进行exp8实验训练。
- 其次这个问题的修复也与balanceddataset没有关系，但为了优化显存提高训练速度，同样把balanceddataset作为baseline进行exp8实验训练。

**train_csgo.py**
- exp4_3_lr1e-4
```     CUDA_VISIBLE_DEVICES=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29504 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4_3.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_3 --num_train_epochs 50 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 1 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --action_dit_layer 3       ```
**eval_csgo_loc.py** 65:8000 1e-4
``    CUDA_VISIBLE_DEVICES=1 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_3_loc_65_1e-4.yaml      ``
- exp4_3_lr5e-5
```     CUDA_VISIBLE_DEVICES=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29503 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4_3.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_3 --num_train_epochs 50 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 1 --learning_rate 5e-5 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --action_dit_layer 3       ```
**eval_csgo_loc.py** fst:4000 5e-5
``    CUDA_VISIBLE_DEVICES=1 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_3_loc_fst_5e-5.yaml      ``
- exp4_4_lr5e-5
```     CUDA_VISIBLE_DEVICES=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29503 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4_4.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_4 --num_train_epochs 50 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 1 --learning_rate 5e-5 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --action_dit_layer 3       ```
**eval_csgo_loc.py** 21:24000
``    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_4_loc.yaml      ``
**eval_csgo_loc.py** fst:8000 12000
``    CUDA_VISIBLE_DEVICES=1 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_4_loc.yaml      ``
**eval_csgo_loc.py** 65:8000
``    CUDA_VISIBLE_DEVICES=1 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_4_loc.yaml      ``
注意在下面加入exp7之后，如果配置balancedataset(is_multi_task_balanced=True)，则仅定位任务的配置(task_mix_ratio = 1.0)将失效，强制同一个batch内loc和gen样本数量均衡
- exp4_5_lr1e-4_locditproj + exp7
```     CUDA_VISIBLE_DEVICES=3 MASTER_ADDR=127.0.0.1 MASTER_PORT=29502 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4_5.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_5 --num_train_epochs 50 --per_device_train_batch_size 32 --per_device_eval_batch_size 32 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 1 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --action_dit_layer 3       ``` 保存路径写错了，21上训练exp4_5但是ckpt在exp4_4
**eval_csgo_loc.py** fst:8000
``    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_5_loc.yaml      ``
- exp4_5_1_lr1e-4_locditproj + exp7 \wo balancedataset
```     CUDA_VISIBLE_DEVICES=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29502 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4_5_1.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_5_1 --num_train_epochs 50 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 1 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --action_dit_layer 3       ```
**eval_csgo_loc.py** 78:15600
``    CUDA_VISIBLE_DEVICES=1 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_5_1_loc.yaml      ``
- exp4_6_lr1e-4_locditproj_locditly6 + exp7
```     CUDA_VISIBLE_DEVICES=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29504 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4_6.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_6 --num_train_epochs 50 --per_device_train_batch_size 32 --per_device_eval_batch_size 32 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 1 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --action_dit_layer 6       ```
**eval_csgo_loc.py** 65:16000
``    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_6_loc_65.yaml      ``
**eval_csgo_loc.py** 67:31250
``    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_6_loc_67.yaml      ``
- exp4_6_1_lr1e-4_locditproj_locditly6 + exp7  \wo balancedataset
```     CUDA_VISIBLE_DEVICES=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29504 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4_6_1.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_6_1 --num_train_epochs 50 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 1 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --action_dit_layer 6       ```
**eval_csgo_loc.py** 65:15600
``    CUDA_VISIBLE_DEVICES=1 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_6_1_loc.yaml      ``
- exp4_7_lr1e-4_loclrnq **todo** + exp7
```     CUDA_VISIBLE_DEVICES=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29504 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4_6.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_6 --num_train_epochs 50 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 1 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --action_dit_layer 3       ```



### exp4_5_2
- exp4_5_1_lr1e-4_locditproj + exp7 \wo balancedataset

- 3maps
- lr 1e-4
- action_dit_projector_lr: 0.0005

```     CUDA_VISIBLE_DEVICES=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29504 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4_5_2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_5_2 --num_train_epochs 20 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 1 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --action_dit_layer 3       ```
**debug**
```     CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port=29504 train_csgo.py --csgo_config csgo_configs/exp4_5_2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_5_2_2cuda --num_train_epochs 50 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 1 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --action_dit_layer 3       ```
**eval_csgo_loc.py** 67:18740 lr 1e-4
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_5_2_loc.yaml      ```



### exp4_5_3
- exp4_5_1_lr1e-4_locditproj + exp7 \wo balancedataset
- 3maps

- lr 1e-4 #5e-4 #1e-3
- action_dit_projector_lr: 0.001
- bs 64

```     CUDA_VISIBLE_DEVICES=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29503 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4_5_3.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_5_3 --num_train_epochs 20 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 1 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --action_dit_layer 3       ```
**eval_csgo_loc.py** 78:8000 lr 1e-3 masked_loc_loss: 0.853434 eval乱猜
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_5_3_loc.yaml      ```
**eval_csgo_loc.py** 67:8000 lr 5e-4 masked_loc_loss: 1.118271 eval乱猜
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_5_3_loc.yaml      ```
**eval_csgo_loc.py** 67:8000 lr 1e-4masked_loc_loss: 0.013299 eval
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_5_3_loc.yaml      ```

### exp4_6_2
- exp4_5_1_lr1e-4_locditproj + exp7 \wo balancedataset
- 3maps
- lr 1e-4 #1e-3
- action_dit_projector_lr: 0.001
- bs 64 #128

- action_dit_layer 6

```     CUDA_VISIBLE_DEVICES=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29504 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4_6_2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_6_2 --num_train_epochs 50 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 1 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --action_dit_layer 6       ```
**eval_csgo_loc.py** 67:4000 bs 128 lr 1e-3 masked_loc_loss: 0.933967 eval
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_6_2_loc.yaml      ```
**eval_csgo_loc.py** 67:46850 bs 64 lr 1e-4 masked_loc_loss:  eval
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_6_2_loc.yaml      ```

### exp4_6_3
- exp4_5_1_lr1e-4_locditproj + exp7 \wo balancedataset
- 3maps
- lr 1e-4 #1e-3
- action_dit_projector_lr: 0.0005
- bs 32

- action_dit_layer 24

```     CUDA_VISIBLE_DEVICES=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29504 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4_6_3.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_6_3 --num_train_epochs 50 --per_device_train_batch_size 32 --per_device_eval_batch_size 32 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 1 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --action_dit_layer 24       ```
**eval_csgo_loc.py** 67:22000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_6_3_loc.yaml      ```

## exp4_10
- exp4_5_2

- is_aciton_dit_vae_small_init: True

```     CUDA_VISIBLE_DEVICES=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29503 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4_10.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_10 --num_train_epochs 20 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 1 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --action_dit_layer 3       ```
**eval_csgo_loc.py** 67:18740
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_10_loc.yaml      ```

## exp4_11
- exp4_6_3
- action_dit_layer 24

- bs 128
- is_aciton_dit_vae_small_init: True
- logger + wandb => Trainer
- is_lora
- img_size=224

```     CUDA_VISIBLE_DEVICES=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29504 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4_11.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_11 --num_train_epochs 50 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 1 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm True --action_dit_layer 24 --lora_r 16      ```
**eval_csgo_loc.py** 67:23400
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_11_loc.yaml      ```

## exp4_12*

### exp4_12
- exp4_6_3
<!-- - action_dit_layer 24 -->
- bs 128
- is_aciton_dit_vae_small_init: True
- logger + wandb => Trainer
- is_lora
- img_size=224

- use_pi05_action_dit=True

```     CUDA_VISIBLE_DEVICES=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29502 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4_12.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_12 --num_train_epochs 50 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 1000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --lora_r 16      ```
**eval_csgo_loc.py** 65: step=6000 67: 8000 10000 12000 23450
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_12_loc.yaml      ```

### exp4_12_1
- exp4_6_3
<!-- - action_dit_layer 24 -->
- bs 128
- is_aciton_dit_vae_small_init: True
- logger + wandb => Trainer
- is_lora
- img_size=224

- use_pi05_action_dit=True
- fix_vit False
- fix_llm False

```     CUDA_VISIBLE_DEVICES=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29504 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4_12_1.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_12_1 --num_train_epochs 50 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 --gradient_accumulation_steps 2 --eval_strategy "no" --save_strategy "steps" --save_steps 1000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm False --fix_vit False --lora_r 16      ```
**eval_csgo_loc.py** 67: step=2000 3000 4000 21000 23450 修复eval_loc加载权重bug:23450
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_12_1_loc.yaml      ```

### exp4_12_6
- exp4_6_3
<!-- - action_dit_layer 24 -->
- bs 128
- is_aciton_dit_vae_small_init: True
- logger + wandb => Trainer
- use_pi05_action_dit=True

- img_size=224
- fix_vit True
- fix_llm True
- is_lora False

```     CUDA_VISIBLE_DEVICES=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29503 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4_12_6.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_12_6 --num_train_epochs 50 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 --gradient_accumulation_steps 2 --eval_strategy "no" --save_strategy "steps" --save_steps 1000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm True --fix_vit True      ```
**eval_csgo_loc.py** 67: 23450
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_12_6_loc.yaml      ```

### exp4_12_7
- exp4_6_3
<!-- - action_dit_layer 24 -->
- bs 128
- is_aciton_dit_vae_small_init: True
- logger + wandb => Trainer
- use_pi05_action_dit=True

- img_size=224
- fix_vit False
- fix_llm False
- is_lora False

```     CUDA_VISIBLE_DEVICES=2 MASTER_ADDR=127.0.0.1 MASTER_PORT=29502 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4_12_7.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_12_7 --num_train_epochs 50 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 8000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm False --fix_vit False      ```
**eval_csgo_loc.py** 67:23450 修复eval_loc加载权重bug:23450 修复eval_loc加载权重bug，fst未cp RMSAdaNorm，需要在本地重新训练：8000 23400
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_12_7_loc.yaml      ```

### exp4_12_2
- exp4_6_3
<!-- - action_dit_layer 24 -->
- bs 128
- is_aciton_dit_vae_small_init: True
- logger + wandb => Trainer
- use_pi05_action_dit=True

- img_size=448
- is_lora: False

```     CUDA_VISIBLE_DEVICES=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29506 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4_12_2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_12_2 --num_train_epochs 50 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 8000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm True --fix_vit True     ```
**eval_csgo_loc.py** 67: 23450 再推理一次23450
```    CUDA_VISIBLE_DEVICES=1 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_12_2_loc.yaml      ```

### exp4_12_4
- exp4_6_3
<!-- - action_dit_layer 24 -->
- bs 128
- is_aciton_dit_vae_small_init: True
- logger + wandb => Trainer
- use_pi05_action_dit=True

- img_size=448
- fix_llm: False
- fix_vit: False
- is_lora: False

```     CUDA_VISIBLE_DEVICES=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29507 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4_12_4.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_12_4 --num_train_epochs 50 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 8000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm False --fix_vit False     ```
**eval_csgo_loc.py** fst h800: 23400 修复eval_loc加载权重bug，fst未cp RMSAdaNorm，需要在本地重新训练：8000 23400
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_12_4_loc.yaml      ```

### exp4_12_5
- exp4_6_3
<!-- - action_dit_layer 24 -->
- bs 128
- is_aciton_dit_vae_small_init: True
- logger + wandb => Trainer
- use_pi05_action_dit=True

- img_size=448
- fix_llm: True
- fix_vit: True
- is_lora: True

```     CUDA_VISIBLE_DEVICES=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29508 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4_12_5.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_12_5 --num_train_epochs 50 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 8000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm True --fix_vit True --lora_r 16     ```
**eval_csgo_loc.py** fst a100: 16000 23400 修复eval_loc加载权重bug，fst未cp RMSAdaNorm，需要在本地重新训练：16000 23400
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_12_5_loc.yaml      ```

### exp4_12_3
- exp4_6_3
<!-- - action_dit_layer 24 -->
- bs 128
- is_aciton_dit_vae_small_init: True
- logger + wandb => Trainer
- use_pi05_action_dit=True

- img_size=448
- fix_llm: False
- fix_vit: False
- is_lora: True

```     CUDA_VISIBLE_DEVICES=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29507 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4_12_3.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_12_3 --num_train_epochs 50 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 --gradient_accumulation_steps 2 --eval_strategy "no" --save_strategy "steps" --save_steps 6000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm False --fix_vit False --lora_r 16     ```
**eval_csgo_loc.py** 67: 23450 修复eval_loc加载权重bug： 23450
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_12_3_loc.yaml      ```



## exp4_13*

### exp4_13
- exp4_6_3
<!-- - action_dit_layer 24 -->
- bs 128
- is_aciton_dit_vae_small_init: True
- logger + wandb => Trainer
- img_size=224

- use_pi05_action_dit=False
- action_dit_projector_lr: 1e-3 #vit_regression_head和action_dit_projector共用同一个lr
- use_vit_regression_head:  True
- is_lora: False # 只训练head，所以无lora


```     CUDA_VISIBLE_DEVICES=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29504 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4_13.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_13 --num_train_epochs 50 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 --gradient_accumulation_steps 2 --eval_strategy "no" --save_strategy "steps" --save_steps 6000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm True --fix_vit True      ```
**eval_csgo_loc.py**67: step=2000 3000 4000 6000 23450 lr=1e-3: 6000 12000 18000 23450
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_13_loc.yaml      ```

### exp4_13_1
- exp4_6_3
<!-- - action_dit_layer 24 -->
- bs 128
- is_aciton_dit_vae_small_init: True
- logger + wandb => Trainer
- img_size=224

- use_pi05_action_dit=False
- action_dit_projector_lr: 1e-3
- use_vit_regression_head:  True
- fix_vit: False
- is_lora: True # vit使用lora，head直接训

```     CUDA_VISIBLE_DEVICES=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29505 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4_13_1.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_13_1 --num_train_epochs 50 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 --gradient_accumulation_steps 2 --eval_strategy "no" --save_strategy "steps" --save_steps 6000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm True --fix_vit False --lora_r 16      ```
**eval_csgo_loc.py**67: step=2000 3000 4000 6000 23450 lr=1e-3: 23450
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_13_1_loc.yaml      ```

### exp4_13_1_1
- exp4_6_3
<!-- - action_dit_layer 24 -->
- bs 128
- is_aciton_dit_vae_small_init: True
- logger + wandb => Trainer
- img_size=224
- use_pi05_action_dit=False
- action_dit_projector_lr: 1e-3
- use_vit_regression_head:  True
- fix_vit: False

- is_lora: False

```     CUDA_VISIBLE_DEVICES=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29508 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4_13_1_1.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_13_1_1 --num_train_epochs 50 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 --gradient_accumulation_steps 2 --eval_strategy "no" --save_strategy "steps" --save_steps 6000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm True --fix_vit False      ```
**eval_csgo_loc.py**67: step=23450
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_13_1_1_loc.yaml      ```

### exp4_13_2
- exp4_6_3
<!-- - action_dit_layer 24 -->
- bs 128
- is_aciton_dit_vae_small_init: True
- logger + wandb => Trainer
- img_size=224
- use_pi05_action_dit=False
- action_dit_projector_lr: 5e-4 #vit_regression_head和action_dit_projector共用同一个lr
- is_lora: False # 只训练head，所以无lora

- use_vit_regression_head: False #两种head只能二选一
- use_vit_cls_regression_head: True

```     CUDA_VISIBLE_DEVICES=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29502 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4_13_2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_13_2 --num_train_epochs 50 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 --gradient_accumulation_steps 2 --eval_strategy "no" --save_strategy "steps" --save_steps 1000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm True --fix_vit True      ```
**eval_csgo_loc.py**67: step=23450
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_13_2_loc.yaml      ```

### exp4_13_3
- exp4_6_3
<!-- - action_dit_layer 24 -->
- bs 128
- is_aciton_dit_vae_small_init: True
- logger + wandb => Trainer
- img_size=224
- use_pi05_action_dit=False
- action_dit_projector_lr: 5e-4
- fix_vit: False
- is_lora: True # vit使用lora，head直接训

- use_vit_regression_head: False #两种head只能二选一
- use_vit_cls_regression_head: True

```     CUDA_VISIBLE_DEVICES=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29503 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4_13_3.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_13_3 --num_train_epochs 50 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 --gradient_accumulation_steps 2 --eval_strategy "no" --save_strategy "steps" --save_steps 1000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm True --fix_vit False --lora_r 16      ```
**eval_csgo_loc.py**67: 23450
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_13_3_loc.yaml      ```

### exp4_13_3_1
- exp4_6_3
<!-- - action_dit_layer 24 -->
- bs 128
- is_aciton_dit_vae_small_init: True
- logger + wandb => Trainer
- img_size=224
- use_pi05_action_dit=False
- action_dit_projector_lr: 5e-4
- fix_vit: False
- use_vit_regression_head: False #两种head只能二选一
- use_vit_cls_regression_head: True

- is_lora: False

```     CUDA_VISIBLE_DEVICES=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29509 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4_13_3_1.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_13_3_1 --num_train_epochs 50 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 --gradient_accumulation_steps 2 --eval_strategy "no" --save_strategy "steps" --save_steps 6000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm True --fix_vit False      ```
**eval_csgo_loc.py**67:
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_13_3_1_loc.yaml      ```


### exp4_13_4
- exp4_6_3
<!-- - action_dit_layer 24 -->
- bs 128
- is_aciton_dit_vae_small_init: True
- logger + wandb => Trainer
- action_dit_projector_lr: 5e-4

- use_pi05_action_dit=False
- use_vit_regression_head: False
- use_vit_cls_regression_head: False
- use_codex_vit_regression_head: True
- loc_use_circular_loss: True (loc_xy_loss_weight: 1.0 loc_z_loss_weight: 1.0 loc_angle_loss_weight: 2.0)
- img_size=224
- fix_vit: False
- is_lora: True

```     CUDA_VISIBLE_DEVICES=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29506 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4_13_4.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_13_4 --num_train_epochs 50 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 --gradient_accumulation_steps 2 --eval_strategy "no" --save_strategy "steps" --save_steps 8000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm True --fix_vit False --lora_r 16      ```
**eval_csgo_loc.py** 65: 8000 67: 23450 修复eval_loc加载权重bug： 23450
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_13_4_loc.yaml      ```

#### exp4_13_4_1
- exp4_6_3
<!-- - action_dit_layer 24 -->
- bs 128
- is_aciton_dit_vae_small_init: True
- logger + wandb => Trainer


- use_pi05_action_dit=False
- use_vit_regression_head: False
- use_vit_cls_regression_head: False
- use_codex_vit_regression_head: True
- loc_use_circular_loss: True (loc_xy_loss_weight: 1.0 loc_z_loss_weight: 1.0 loc_angle_loss_weight: 2.0)
- img_size=224
- fix_vit: False
- is_lora: True

- action_dit_projector_lr: 1e-4
- lr=5e-5
- alpha_loc=1
- action_dit_projector_lr: 1e-4
- lr=5e-5
- alpha_loc=1

```     CUDA_VISIBLE_DEVICES=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29506 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4_13_4_1.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_13_4_1 --num_train_epochs 50 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 8000 --save_total_limit 3 --learning_rate 5e-5 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm True --fix_vit False --lora_r 16      ```
**eval_csgo_loc.py**65: 23450 调整超参: 23400
```    CUDA_VISIBLE_DEVICES=1 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_13_4_1_loc.yaml      ```

### exp4_13_5
- exp4_6_3
<!-- - action_dit_layer 24 -->
- bs 128
- is_aciton_dit_vae_small_init: True
- logger + wandb => Trainer
- action_dit_projector_lr: 5e-4

- use_pi05_action_dit=False
- use_vit_regression_head: False
- use_vit_cls_regression_head: False
- use_codex_vit_regression_head: True
- loc_use_circular_loss: True (loc_xy_loss_weight: 1.0 loc_z_loss_weight: 1.0 loc_angle_loss_weight: 2.0)
- img_size=224
- fix_vit: False
- is_lora: False

```     CUDA_VISIBLE_DEVICES=5 MASTER_ADDR=127.0.0.1 MASTER_PORT=29508 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4_13_5.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_13_5 --num_train_epochs 50 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 8000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm True --fix_vit False      ```
**eval_csgo_loc.py** fst h800 23400 修复eval_loc加载权重bug: 23400
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_13_5_loc.yaml      ```

#### exp4_13_5_1
- exp4_6_3
<!-- - action_dit_layer 24 -->
- bs 128
- is_aciton_dit_vae_small_init: True
- logger + wandb => Trainer

- use_pi05_action_dit=False
- use_vit_regression_head: False
- use_vit_cls_regression_head: False
- use_codex_vit_regression_head: True
- loc_use_circular_loss: True (loc_xy_loss_weight: 1.0 loc_z_loss_weight: 1.0 loc_angle_loss_weight: 2.0)
- img_size=224
- fix_vit: False
- is_lora: False

- action_dit_projector_lr: 1e-4
- lr=5e-5
- alpha_loc=1

```     CUDA_VISIBLE_DEVICES=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29508 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4_13_5_1.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_13_5_1 --num_train_epochs 50 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 8000 --save_total_limit 3 --learning_rate 5e-5 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm True --fix_vit False      ```
**eval_csgo_loc.py**65: 23450 调整超参： 23400
```    CUDA_VISIBLE_DEVICES=1 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_13_5_1_loc.yaml      ```

### exp4_13_6
- exp4_6_3
<!-- - action_dit_layer 24 -->
- bs 128
- is_aciton_dit_vae_small_init: True
- logger + wandb => Trainer
- action_dit_projector_lr: 5e-4

- use_pi05_action_dit=False
- use_vit_regression_head: False
- use_vit_cls_regression_head: False
- use_codex_vit_regression_head: True
- loc_use_circular_loss: True (loc_xy_loss_weight: 1.0 loc_z_loss_weight: 1.0 loc_angle_loss_weight: 2.0)
- img_size=448
- fix_vit: False
- is_lora: True

```     CUDA_VISIBLE_DEVICES=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29509 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4_13_6.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_13_6 --num_train_epochs 50 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 --gradient_accumulation_steps 2 --eval_strategy "no" --save_strategy "steps" --save_steps 8000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm True --fix_vit False --lora_r 16      ```
**eval_csgo_loc.py**  65: 8000 修复eval_loc加载权重bug： 23450
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_13_6_loc.yaml      ```

#### exp4_13_6_1
- exp4_6_3
<!-- - action_dit_layer 24 -->
- bs 128
- is_aciton_dit_vae_small_init: True
- logger + wandb => Trainer

- use_pi05_action_dit=False
- use_vit_regression_head: False
- use_vit_cls_regression_head: False
- use_codex_vit_regression_head: True
- loc_use_circular_loss: True (loc_xy_loss_weight: 1.0 loc_z_loss_weight: 1.0 loc_angle_loss_weight: 2.0)
- img_size=448
- fix_vit: False
- is_lora: True

- action_dit_projector_lr: 1e-4
- lr=5e-5
- alpha_loc=1

```     CUDA_VISIBLE_DEVICES=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29509 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4_13_6_1.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_13_6_1 --num_train_epochs 50 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 8000 --save_total_limit 3 --learning_rate 5e-5 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm True --fix_vit False --lora_r 16      ```
**eval_csgo_loc.py**  调整超参： 8000 23400
```    CUDA_VISIBLE_DEVICES=1 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_13_6_1_loc.yaml      ```

### exp4_13_7
- exp4_6_3
<!-- - action_dit_layer 24 -->
- bs 128
- is_aciton_dit_vae_small_init: True
- logger + wandb => Trainer
- action_dit_projector_lr: 5e-4

- use_pi05_action_dit=False
- use_vit_regression_head: False
- use_vit_cls_regression_head: False
- use_codex_vit_regression_head: True
- loc_use_circular_loss: True (loc_xy_loss_weight: 1.0 loc_z_loss_weight: 1.0 loc_angle_loss_weight: 2.0)
- img_size=448
- fix_vit: False
- is_lora: False

```     CUDA_VISIBLE_DEVICES=2 MASTER_ADDR=127.0.0.1 MASTER_PORT=29509 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4_13_7.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_13_7 --num_train_epochs 50 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 8000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm True --fix_vit False      ```
**eval_csgo_loc.py** fst a100: 16000 23400 修复eval_loc加载权重bug：23400
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_13_7_loc.yaml      ```

#### exp4_13_7_1
- exp4_6_3
<!-- - action_dit_layer 24 -->
- bs 128
- is_aciton_dit_vae_small_init: True
- logger + wandb => Trainer
- action_dit_projector_lr: 5e-4

- use_pi05_action_dit=False
- use_vit_regression_head: False
- use_vit_cls_regression_head: False
- use_codex_vit_regression_head: True
- loc_use_circular_loss: True (loc_xy_loss_weight: 1.0 loc_z_loss_weight: 1.0 loc_angle_loss_weight: 2.0)
- img_size=448
- fix_vit: False
- is_lora: False

- action_dit_projector_lr: 1e-4
- lr=5e-5
- alpha_loc=1

```     CUDA_VISIBLE_DEVICES=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29505 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4_13_7_1.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_13_7_1 --num_train_epochs 50 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 8000 --save_total_limit 3 --learning_rate 5e-5 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm True --fix_vit False      ```
**eval_csgo_loc.py** 调整超参： 8000 23400
```    CUDA_VISIBLE_DEVICES=1 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_13_7_1_loc.yaml      ```

### exp4_13_8
- exp4_6_3
<!-- - action_dit_layer 24 -->
- bs 128
- is_aciton_dit_vae_small_init: True
- logger + wandb => Trainer

- use_pi05_action_dit=False
- use_vit_regression_head: False
- use_vit_cls_regression_head: False
- use_codex_vit_regression_head: True
- loc_use_circular_loss: True (loc_xy_loss_weight: 1.0 loc_z_loss_weight: 1.0 loc_angle_loss_weight: 2.0)


- is_lora: False
- img_size=224
- fix_vit: True
- alpha_loc=1
- action_dit_projector_lr: 5e-4
- is_aciton_dit_vae_small_init: False

```     CUDA_VISIBLE_DEVICES=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29505 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4_13_8.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_13_8 --num_train_epochs 50 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 --gradient_accumulation_steps 2 --eval_strategy "no" --save_strategy "steps" --save_steps 8000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm True --fix_vit True      ```
**eval_csgo_loc.py**67: 23450
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_13_8_loc.yaml      ```

### exp4_13_9
- exp4_6_3
<!-- - action_dit_layer 24 -->
- bs 128
- is_aciton_dit_vae_small_init: True
- logger + wandb => Trainer

- use_pi05_action_dit=False
- use_vit_regression_head: False
- use_vit_cls_regression_head: False
- use_codex_vit_regression_head: True
- loc_use_circular_loss: True (loc_xy_loss_weight: 1.0 loc_z_loss_weight: 1.0 loc_angle_loss_weight: 2.0)

- is_lora: False
- img_size=448
- fix_vit: True
- alpha_loc=1
- action_dit_projector_lr: 5e-4
- is_aciton_dit_vae_small_init: False

```     CUDA_VISIBLE_DEVICES=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29507 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp4_13_9.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp4_13_9 --num_train_epochs 50 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 --gradient_accumulation_steps 2 --eval_strategy "no" --save_strategy "steps" --save_steps 8000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm True --fix_vit True      ```
**eval_csgo_loc.py**67: 8000 23450
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp4_13_9_loc.yaml      ```




## exp5_1_debug
copy from exp5_1, debug loc_branch

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29500 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp5_1_debug.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp5_1_debug --num_train_epochs 100 --per_device_train_batch_size 8 --per_device_eval_batch_size 8 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 1000 --save_total_limit 1 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --action_dit_layer 3       ```



## exp5_1
MASTER_ADDR=127.0.0.1 MASTER_PORT=29505 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1

- Unified Multi-Task UniLIP (Localization + Generation)
- is_action_dit_dense_timestep: True

- dust2
- debug_num_train_data=10000
- is_loc_aux_loss
- 修复了loc_head中对action_dit_forward_with_adarmscond输出的hidden_state在整个序列上计算MSELoss的bug；正确的做法是，只计算seq+1位置的action state

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29500 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp5_1.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp5_1 --num_train_epochs 100 --per_device_train_batch_size 32 --per_device_eval_batch_size 32 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 1000 --save_total_limit 1 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --action_dit_layer 3       ```
**eval_csgo.py** 4000 7800
``    CUDA_VISIBLE_DEVICES=1 python eval_csgo.py --csgo_config csgo_configs/test/exp5_1.yaml      ``
**eval_csgo_loc.py** 4000 7800
``    CUDA_VISIBLE_DEVICES=1 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp5_1_loc.yaml      ``
**benchmark_csgo.py todo**
``      python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp5_1/test_20260116_132239/gen_imgs/de_dust2 --all --batch_size 8       ``



## exp5
MASTER_ADDR=127.0.0.1 MASTER_PORT=29505 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1

- Unified Multi-Task UniLIP (Localization + Generation)
- is_action_dit_dense_timestep: True
- 修复loc_head bug，详细说明见exp5_1

- 3maps
- is_loc_aux_loss

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29504 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp5.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp5 --num_train_epochs 100 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 5000 --save_total_limit 1 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --action_dit_layer 3       ```
**eval_csgo.py** step=5000 60000
``    CUDA_VISIBLE_DEVICES=1 python eval_csgo.py --csgo_config csgo_configs/test/exp5.yaml      ``
    **benchmark_csgo.py todo**
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp5/test_20260124_232313/gen_imgs/de_dust2 --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp5/test_20260124_232313/gen_imgs/de_nuke --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp5/test_20260124_232313/gen_imgs/de_ancient --all --batch_size 8       ``
**continuous gen** step=65000
``    CUDA_VISIBLE_DEVICES=1 python eval_csgo.py --csgo_config csgo_configs/test/exp5_conti.yaml      ``
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp5_conti/test_20260125_172550/gen_imgs/de_dust2 --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp5_conti/test_20260125_172550/gen_imgs/de_nuke --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp5_conti/test_20260125_172550/gen_imgs/de_ancient --all --batch_size 8       ``
    **frames to video**
    ``    python frames_to_video.py --img_dir outputs_eval/exp5_conti/test_20260125_172550/gen_imgs/de_dust2 --gt_dir data/preprocessed_data/de_dust2/imgs --output_dir outputs_eval/exp5_conti/test_20260125_172550/gen_compared_videos/de_dust2 --max_duration 10        ``
    ``    python frames_to_video.py --img_dir outputs_eval/exp5_conti/test_20260125_172550/gen_imgs/de_nuke --gt_dir data/preprocessed_data/de_nuke/imgs --output_dir outputs_eval/exp5_conti/test_20260125_172550/gen_compared_videos/de_nuke --max_duration 10        ``
    ``    python frames_to_video.py --img_dir outputs_eval/exp5_conti/test_20260125_172550/gen_imgs/de_ancient --gt_dir data/preprocessed_data/de_ancient/imgs --output_dir outputs_eval/exp5_conti/test_20260125_172550/gen_compared_videos/de_ancient --max_duration 10        ``
**eval_csgo_loc.py** step=5000 60000 80000 90000
``    CUDA_VISIBLE_DEVICES=1 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp5_loc.yaml      ``



## exp6
MASTER_ADDR=127.0.0.1 MASTER_PORT=29505 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1

- Unified Multi-Task UniLIP (Localization + Generation)
- is_action_dit_dense_timestep: True
- 修复loc_head bug，详细说明见exp5_1
- 3maps
- is_loc_aux_loss

- is_lora_llm_backbone: True

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29504 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp6.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp6 --num_train_epochs 100 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 5000 --save_total_limit 1 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --action_dit_layer 3       ```


## exp7
**改造完成后整合进入其他exp运行**
- Action_Dit：增加gradient_checkpointing
- MultiTaskUniLIP代码：增加按照loc/gen切分数据进入branch的功能，节省显存
- MultiTaskDataset代码：增加loc/gen均衡采样的代码 **需单独配置yaml参数 is_multi_task_balanced: True**

    Batch Size 设置： 在 TrainingArguments 中，per_device_train_batch_size 代表的是 Sampler 采样的次数。如果设置 BS=64，实际上 Collator 会收到 64 个列表，展平后变成 128 个样本。
    Epoch 长度： 由于每个索引现在产生 2 个样本，实际上每个 Epoch 模型见到的数据量翻倍了。这是符合预期的多任务训练行为。
    建议：
        将原本的 BS 减半 (例如设为 64)，这样最终进入模型的 Batch Size 依然是 128 (64 Loc + 64 Gen)。
        如果 BS 减半， Epoch 相比单任务训练翻倍，那模型见到的数据量和之前一致，但是迭代次数会翻倍
        如果将 BS 不变，Epoch 不变， 那模型见到的数据量和迭代次数都和之前一致，但是需要显存翻倍（假设gen和loc所需显存一样）



## exp8
**exp5 + exp7 + exp4_5_1/exp4_6_1**
- 已在exp4_5_1和exp4_6_1修复了eval和generate_action2代码导致的定位推理结果都等于0.5的问题
**exp5**
- Unified Multi-Task UniLIP (Localization + Generation)
- is_action_dit_dense_timestep: True
- 修复loc_head bug，详细说明见exp5_1
- 3maps
- is_loc_aux_loss
**exp7**
- Action_Dit：增加gradient_checkpointing
- MultiTaskUniLIP代码：增加按照loc/gen切分数据进入branch的功能，节省显存
- MultiTaskDataset代码：增加loc/gen均衡采样的代码。需单独配置yaml参数 is_multi_task_balanced: True，且会令参数task_mix_ratio用于控制定位/生成数据比例的功能失效
**exp4_5_1**
- 增加action_dit_norm
- 修改hidden_states的zero_padding
- 修改pos_id拼接后的继承
- is_action_dit_projector: True
**exp4_6_1暂不使用**
- action_dit_layer: 6 #仅exp4_6_1，在启动命令中实现

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29504 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp8.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp8 --num_train_epochs 100 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 1 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --action_dit_layer 3       ```
**eval_csgo_loc.py** step=10000 40000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp8_loc.yaml      ```
**eval_csgo.py** step=12000 40000
``    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp8_gen.yaml      ``
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp8_gen/test_20260209_161159/gen_imgs/de_dust2 --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp8_gen/test_20260209_161159/gen_imgs/de_nuke --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp8_gen/test_20260209_161159/gen_imgs/de_ancient --all --batch_size 8       ``
**continuous gen**  step=16000 40000
``    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp8_gen_conti.yaml      ``
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp8_gen_conti/test_20260209_161230/gen_imgs/de_dust2 --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp8_gen_conti/test_20260209_161230/gen_imgs/de_nuke --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp8_gen_conti/test_20260209_161230/gen_imgs/de_ancient --all --batch_size 8       ``
    **frames to video**
    ``    python frames_to_video.py --img_dir outputs_eval/exp8_gen_conti/test_20260209_161230/gen_imgs/de_dust2 --gt_dir data/preprocessed_data/de_dust2/imgs --output_dir outputs_eval/exp8_gen_conti/test_20260209_161230/gen_compared_videos/de_dust2 --max_duration 10        ``
    ``    python frames_to_video.py --img_dir outputs_eval/exp8_gen_conti/test_20260209_161230/gen_imgs/de_nuke --gt_dir data/preprocessed_data/de_nuke/imgs --output_dir outputs_eval/exp8_gen_conti/test_20260209_161230/gen_compared_videos/de_nuke --max_duration 10        ``
    ``    python frames_to_video.py --img_dir outputs_eval/exp8_gen_conti/test_20260209_161230/gen_imgs/de_ancient --gt_dir data/preprocessed_data/de_ancient/imgs --output_dir outputs_eval/exp8_gen_conti/test_20260209_161230/gen_compared_videos/de_ancient --max_duration 10        ``



## exp8_1
- epoch 50
- lr 1e-4 #5e-4
- alpha_loc_aux_loss: 0.1
- alpha_loc_loss: 2

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port=29504 train_csgo.py --csgo_config csgo_configs/exp8_1.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp8_1 --num_train_epochs 50 --per_device_train_batch_size 32 --per_device_eval_batch_size 32 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 1 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --action_dit_layer 3       ```
**eval_csgo_loc.py**
step=6000(5e-4 alpha_loc_loss: 10, masked_loc_loss: 1.229501, eval结果不收敛)
    ``    CUDA_VISIBLE_DEVICES=1 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp8_1_loc.yaml      ``
step=6000(5e-4 alpha_loc_loss: 5, masked_loc_loss: 1.663208, eval结果稍好但仍不收敛)
    ``    CUDA_VISIBLE_DEVICES=1 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp8_1_loc.yaml      ``
step=(1e-4 alpha_loc_loss: 2, masked_loc_loss:, eval结果) running~
    ``    CUDA_VISIBLE_DEVICES=1 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp8_1_loc.yaml      ``



## exp9
**exp8 + autodl**
- 在autodl上多卡训练exp8
**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master_port=29504 train_csgo.py --csgo_config csgo_configs/exp9.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp9 --num_train_epochs 100 --per_device_train_batch_size 112 --per_device_eval_batch_size 112 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 1 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 8 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --action_dit_layer 3       ```
**eval_csgo_loc.py** step=2000
```    CUDA_VISIBLE_DEVICES=1 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp9_loc.yaml      ```
**eval_csgo.py** step=2000
``    CUDA_VISIBLE_DEVICES=1 python eval_csgo.py --csgo_config csgo_configs/test/exp9_gen.yaml      ``
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp9_gen/test_20260205_234138/gen_imgs/de_dust2 --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp9_gen/test_20260205_234138/gen_imgs/de_nuke --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp9_gen/test_20260205_234138/gen_imgs/de_ancient --all --batch_size 8       ``
**continuous gen**  step=2000
``    CUDA_VISIBLE_DEVICES=1 python eval_csgo.py --csgo_config csgo_configs/test/exp9_gen_conti.yaml      ``
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp9_gen_conti/test_20260205_234140/gen_imgs/de_dust2 --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp9_gen_conti/test_20260205_234140/gen_imgs/de_nuke --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp9_gen_conti/test_20260205_234140/gen_imgs/de_ancient --all --batch_size 8       ``
    **frames to video**
    ``    python frames_to_video.py --img_dir outputs_eval/exp9_gen_conti/test_20260205_234140/gen_imgs/de_dust2 --gt_dir data/preprocessed_data/de_dust2/imgs --output_dir outputs_eval/exp9_gen_conti/test_20260205_234140/gen_compared_videos/de_dust2 --max_duration 10        ``
    ``    python frames_to_video.py --img_dir outputs_eval/exp9_gen_conti/test_20260205_234140/gen_imgs/de_nuke --gt_dir data/preprocessed_data/de_nuke/imgs --output_dir outputs_eval/exp9_gen_conti/test_20260205_234140/gen_compared_videos/de_nuke --max_duration 10        ``
    ``    python frames_to_video.py --img_dir outputs_eval/exp9_gen_conti/test_20260205_234140/gen_imgs/de_ancient --gt_dir data/preprocessed_data/de_ancient/imgs --output_dir outputs_eval/exp9_gen_conti/test_20260205_234140/gen_compared_videos/de_ancient --max_duration 10        ``



## exp10
- cp from exp8
- action_dit_projector_lr: 0.0005
- action_dit_layer 6
- is_aciton_dit_vae_small_init: True
- alpha_loc_aux_loss: 0.1
- alpha_loc_loss: 2

- logger + wandb => Trainer
- lora=16
**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 --master_port=29505 train_csgo.py --csgo_config csgo_configs/exp10.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp10 --num_train_epochs 100 --per_device_train_batch_size 2 --per_device_eval_batch_size 2 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 1000 --save_total_limit 1 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --action_dit_layer 6 --lora_r 16    ```



## exp10_1
- cp from exp8
- action_dit_projector_lr: 0.0005
- is_aciton_dit_vae_small_init: True
- alpha_loc_aux_loss: 0.1
- alpha_loc_loss: 2
- logger + wandb => Trainer
- lora=16

- action_dit_layer 3
- img_size=224

**train_csgo.py**
单卡
```     CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 --master_port=29504 train_csgo.py --csgo_config csgo_configs/exp10_1.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp10_1 --num_train_epochs 100 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 1000 --save_total_limit 1 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --action_dit_layer 3 --lora_r 16    ```
多卡，resume时需配合修改yaml实现单卡resume至多卡
```     CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port=29504 train_csgo.py --csgo_config csgo_configs/exp10_1.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp10_1 --num_train_epochs 100 --per_device_train_batch_size 256 --per_device_eval_batch_size 256 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 1000 --save_total_limit 1 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 1 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --action_dit_layer 3 --lora_r 16    ```
**eval_csgo_loc.py** step=14000
```    CUDA_VISIBLE_DEVICES=1 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp10_1_loc.yaml      ```
**eval_csgo.py** step=14000
```    CUDA_VISIBLE_DEVICES=1 python eval_csgo.py --csgo_config csgo_configs/test/exp10_1_gen.yaml      ```
    **benchmark_csgo.py**
**continuous gen**  step=14000
```    CUDA_VISIBLE_DEVICES=1 python eval_csgo.py --csgo_config csgo_configs/test/exp10_1_gen_conti.yaml      ```
    **benchmark_csgo.py**
    **frames to video**



## exp10_2
- cp from exp10_1
- action_dit_projector_lr: 0.0005
- is_aciton_dit_vae_small_init: True
<!-- - alpha_loc_aux_loss: 0.1 -->
- alpha_loc_loss: 2
- logger + wandb => Trainer
- lora=16
- action_dit_layer 3
- img_size=224

- is_loc_aux_loss: False

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 --master_port=29504 train_csgo.py --csgo_config csgo_configs/exp10_2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp10_2 --num_train_epochs 100 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 1000 --save_total_limit 1 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --action_dit_layer 3 --lora_r 16    ```



## exp11
- cp from exp8
- action_dit_projector_lr: 0.0005
- is_aciton_dit_vae_small_init: True
- alpha_loc_aux_loss: 0.1
- alpha_loc_loss: 2
- logger + wandb => Trainer
- lora=16
<!-- - action_dit_layer 3 -->
- img_size=224

- use_pi05_action_dit=True
- bs=128; grad_accum=2

像openpi一样，需要把自己实现的带AdaRMS的NORM代码复制到transformers中进行替换
**~~cp -r unilip/openpi_src/models_pytorch/transformers_replace/* /home/jiahao/miniconda3/envs/UniLIP/lib/python3.11/site-packages/transformers/~~**
**cp -r unilip/openpi_src/models_pytorch/transformers_4573_replace/gemma/* /home/jiahao/miniconda3/envs/UniLIP/lib/python3.11/site-packages/transformers/models/gemma/**

~~也可以使用下述脚本执行：~~
~~**python setup_transformers.py**~~
~~**grep "cond_dim" $(python -c "import transformers, os; print(os.path.join(os.path.dirname(transformers.__file__), 'models/gemma/modeling_gemma.py'))")**~~
~~并且需要降级transfomers版本到openpi使用的4.53.2。~~
~~降级后--deepspeed deepspeed_scripts/zero0.json会报错，改为直接在代码中显式写死这个参数。~~
恢复4.57.3版本，直接在该版本上覆盖replace的代码。

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29505 train_csgo.py --csgo_config csgo_configs/exp11.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp11 --num_train_epochs 100 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 4 --eval_strategy "no" --save_strategy "steps" --save_steps 1000 --save_total_limit 2 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 2 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --lora_r 16    ```
**eval_csgo_loc.py** 67: step=3000 4000 5000 误删ckpt重新训练65: 5000 11700
```    CUDA_VISIBLE_DEVICES=1 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp11_loc.yaml      ```
**eval_csgo.py** 67: step=3000 5000 误删ckpt重新训练65: 11700
```    CUDA_VISIBLE_DEVICES=1 python eval_csgo.py --csgo_config csgo_configs/test/exp11_gen.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp11_gen/test_20260331_163844/gen_imgs/de_dust2 --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp11_gen/test_20260331_163844/gen_imgs/de_nuke --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp11_gen/test_20260331_163844/gen_imgs/de_ancient --all --batch_size 8       ``
**continuous gen**  67: step=3000 5000 误删ckpt重新训练65: 11700
```    CUDA_VISIBLE_DEVICES=1 python eval_csgo.py --csgo_config csgo_configs/test/exp11_gen_conti.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp11_gen_conti/test_20260331_163847/gen_imgs/de_dust2 --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp11_gen_conti/test_20260331_163847/gen_imgs/de_nuke --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp11_gen_conti/test_20260331_163847/gen_imgs/de_ancient --all --batch_size 8       ``
    **frames to video**



## exp13
- cp from exp11
- action_dit_projector_lr: 0.0005
- is_aciton_dit_vae_small_init: True
- alpha_loc_aux_loss: 0.1
- alpha_loc_loss: 2
- logger + wandb => Trainer
- lora=16
<!-- - action_dit_layer 3 -->
- img_size=224
- use_pi05_action_dit=True
- bs=128; grad_accum=2

- is_loc_aux_loss: False

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29505 train_csgo.py --csgo_config csgo_configs/exp13.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp13 --num_train_epochs 100 --per_device_train_batch_size 512 --per_device_eval_batch_size 512 --gradient_accumulation_steps 2 --eval_strategy "no" --save_strategy "steps" --save_steps 1000 --save_total_limit 1 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --lora_r 16    ```
**eval_csgo_loc.py** 65: step=4000  67：9000 11700
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp13_loc.yaml      ```
**eval_csgo.py** 67:
```    CUDA_VISIBLE_DEVICES=1 python eval_csgo.py --csgo_config csgo_configs/test/exp13_gen.yaml      ```
    **benchmark_csgo.py**
**continuous gen**  67:
```    CUDA_VISIBLE_DEVICES=1 python eval_csgo.py --csgo_config csgo_configs/test/exp13_gen_conti.yaml      ```
    **benchmark_csgo.py**
    **frames to video**





## exp16
- fork from exp2
- resume_ckpt_path: "outputs/csgo_1b/exp2/checkpoint-46800/model.safetensors"

- use_external_loc_model: True
- external_loc_use_circular_loss: True
- external_loc_repo_root: "csgosquare"
- external_loc_config_path: "configs_reg_newdata/exp5_2.yaml"
- external_loc_checkpoint_path: "checkpoints_reg_newdata/exp5_2/20251227_091745/current_model.pth"
- img_size: 224
- is_lora: False
- alpha_loc_aux_loss: 1000
- 仅gen数据

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=3 torchrun --nproc_per_node=1 --master_port=29510 train_csgo.py --csgo_config csgo_configs/exp16.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp16 --num_train_epochs 10 --per_device_train_batch_size 8 --per_device_eval_batch_size 8 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 1000 --save_total_limit 2 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 16 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```
**eval_csgo_loc.py**
**eval_csgo.py** fst step=1000 4690
``    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp16_gen.yaml      ``
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp16_gen/test_20260329_174845/gen_imgs/de_dust2 --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp16_gen/test_20260329_174845/gen_imgs/de_nuke --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp16_gen/test_20260329_174845/gen_imgs/de_ancient --all --batch_size 8       ``
**continuous gen** fst step=4690
```        CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp16_gen_conti.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp16_gen_conti/test_20260330_152302/gen_imgs/de_dust2 --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp16_gen_conti/test_20260330_152302/gen_imgs/de_nuke --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp16_gen_conti/test_20260330_152302/gen_imgs/de_ancient --all --batch_size 8       ``
    **frames to video**

### exp16_1
- fork from exp2
- resume_ckpt_path: "outputs/csgo_1b/exp2/checkpoint-46800/model.safetensors"
- use_external_loc_model: True
- external_loc_use_circular_loss: True
- external_loc_repo_root: "csgosquare"
- external_loc_config_path: "configs_reg_newdata/exp5_2.yaml"
- external_loc_checkpoint_path: "checkpoints_reg_newdata/exp5_2/20251227_091745/current_model.pth"
- img_size: 224
- is_lora: False
- alpha_loc_aux_loss: 1000
- 仅gen数据

- compare to exp16
- is_loc_aux_loss: False

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29511 train_csgo.py --csgo_config csgo_configs/exp16_1.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp16_1 --num_train_epochs 10 --per_device_train_batch_size 8 --per_device_eval_batch_size 8 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 1000 --save_total_limit 2 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 16 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```
**eval_csgo_loc.py**
**eval_csgo.py** fst step=1000 4690
``    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp16_1_gen.yaml      ``
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp16_1_gen/test_20260329_174903/gen_imgs/de_dust2 --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp16_1_gen/test_20260329_174903/gen_imgs/de_nuke --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp16_1_gen/test_20260329_174903/gen_imgs/de_ancient --all --batch_size 8       ``
**continuous gen** fst step=4690
```        CUDA_VISIBLE_DEVICES=1 python eval_csgo.py --csgo_config csgo_configs/test/exp16_1_gen_conti.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp16_1_gen_conti/test_20260330_152325/gen_imgs/de_dust2 --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp16_1_gen_conti/test_20260330_152325/gen_imgs/de_nuke --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp16_1_gen_conti/test_20260330_152325/gen_imgs/de_ancient --all --batch_size 8       ``
    **frames to video**
    ``    python frames_to_video.py --img_dir outputs_eval/exp16_1_gen_conti/test_20260330_152325/gen_imgs/de_dust2 --gt_dir data/preprocessed_data/de_dust2/imgs --output_dir outputs_eval/exp16_1_gen_conti/test_20260330_152325/gen_compared_videos/de_dust2 --max_duration 10        ``
    ``    python frames_to_video.py --img_dir outputs_eval/exp16_1_gen_conti/test_20260330_152325/gen_imgs/de_nuke --gt_dir data/preprocessed_data/de_nuke/imgs --output_dir outputs_eval/exp16_1_gen_conti/test_20260330_152325/gen_compared_videos/de_nuke --max_duration 10        ``
    ``    python frames_to_video.py --img_dir outputs_eval/exp16_1_gen_conti/test_20260330_152325/gen_imgs/de_ancient --gt_dir data/preprocessed_data/de_ancient/imgs --output_dir outputs_eval/exp16_1_gen_conti/test_20260330_152325/gen_compared_videos/de_ancient --max_duration 10        ``

### exp16_2
- fork from exp2
- resume_ckpt_path: "outputs/csgo_1b/exp2/checkpoint-46800/model.safetensors"
- use_external_loc_model: True
- external_loc_use_circular_loss: True
- external_loc_repo_root: "csgosquare"
- external_loc_config_path: "configs_reg_newdata/exp5_2.yaml"
- external_loc_checkpoint_path: "checkpoints_reg_newdata/exp5_2/20251227_091745/current_model.pth"
- img_size: 224
- is_lora: False
- 仅gen数据

- exp16调参
- is_loc_aux_loss: True
- alpha_loc_aux_loss: 100

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 --master_port=29511 train_csgo.py --csgo_config csgo_configs/exp16_2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp16_2 --num_train_epochs 10 --per_device_train_batch_size 8 --per_device_eval_batch_size 8 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 1000 --save_total_limit 2 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 16 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```
**eval_csgo.py** fst step=4690
``    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp16_2_gen.yaml      ``
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp16_2_gen/test_20260401_214653/gen_imgs/de_dust2 --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp16_2_gen/test_20260401_214653/gen_imgs/de_nuke --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp16_2_gen/test_20260401_214653/gen_imgs/de_ancient --all --batch_size 8       ``
**continuous gen** fst step=4690
```        CUDA_VISIBLE_DEVICES=1 python eval_csgo.py --csgo_config csgo_configs/test/exp16_2_gen_conti.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp16_2_gen_conti/test_20260401_214707/gen_imgs/de_dust2 --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp16_2_gen_conti/test_20260401_214707/gen_imgs/de_nuke --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp16_2_gen_conti/test_20260401_214707/gen_imgs/de_ancient --all --batch_size 8       ``
    **frames to video**
    ``    python frames_to_video.py --img_dir outputs_eval/exp16_2_gen_conti/test_20260401_214707/gen_imgs/de_dust2 --gt_dir data/preprocessed_data/de_dust2/imgs --output_dir outputs_eval/exp16_2_gen_conti/test_20260401_214707/gen_compared_videos/de_dust2 --max_duration 10        ``
    ``    python frames_to_video.py --img_dir outputs_eval/exp16_2_gen_conti/test_20260401_214707/gen_imgs/de_nuke --gt_dir data/preprocessed_data/de_nuke/imgs --output_dir outputs_eval/exp16_2_gen_conti/test_20260401_214707/gen_compared_videos/de_nuke --max_duration 10        ``
    ``    python frames_to_video.py --img_dir outputs_eval/exp16_2_gen_conti/test_20260401_214707/gen_imgs/de_ancient --gt_dir data/preprocessed_data/de_ancient/imgs --output_dir outputs_eval/exp16_2_gen_conti/test_20260401_214707/gen_compared_videos/de_ancient --max_duration 10        ``

### exp16_3
- fork from exp2
- resume_ckpt_path: "outputs/csgo_1b/exp2/checkpoint-46800/model.safetensors"
- use_external_loc_model: True
- external_loc_use_circular_loss: True
- external_loc_repo_root: "csgosquare"
- external_loc_config_path: "configs_reg_newdata/exp5_2.yaml"
- external_loc_checkpoint_path: "checkpoints_reg_newdata/exp5_2/20251227_091745/current_model.pth"
- img_size: 224
- is_lora: False
- 仅gen数据

- exp16调参
- is_loc_aux_loss: True
- alpha_loc_aux_loss: 10

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 --master_port=29511 train_csgo.py --csgo_config csgo_configs/exp16_3.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp16_3 --num_train_epochs 10 --per_device_train_batch_size 8 --per_device_eval_batch_size 8 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 1000 --save_total_limit 2 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 16 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```
**eval_csgo.py** fst step=4690
``    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp16_3_gen.yaml      ``
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp16_3_gen/test_20260401_214730/gen_imgs/de_dust2 --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp16_3_gen/test_20260401_214730/gen_imgs/de_nuke --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp16_3_gen/test_20260401_214730/gen_imgs/de_ancient --all --batch_size 8       ``
**continuous gen** fst step=4690
```        CUDA_VISIBLE_DEVICES=1 python eval_csgo.py --csgo_config csgo_configs/test/exp16_3_gen_conti.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp16_3_gen_conti/test_20260401_214905/gen_imgs/de_dust2 --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp16_3_gen_conti/test_20260401_214905/gen_imgs/de_nuke --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp16_3_gen_conti/test_20260401_214905/gen_imgs/de_ancient --all --batch_size 8       ``
    **frames to video**
    ``    python frames_to_video.py --img_dir outputs_eval/exp16_3_gen_conti/test_20260401_214905/gen_imgs/de_dust2 --gt_dir data/preprocessed_data/de_dust2/imgs --output_dir outputs_eval/exp16_3_gen_conti/test_20260401_214905/gen_compared_videos/de_dust2 --max_duration 10        ``
    ``    python frames_to_video.py --img_dir outputs_eval/exp16_3_gen_conti/test_20260401_214905/gen_imgs/de_nuke --gt_dir data/preprocessed_data/de_nuke/imgs --output_dir outputs_eval/exp16_3_gen_conti/test_20260401_214905/gen_compared_videos/de_nuke --max_duration 10        ``
    ``    python frames_to_video.py --img_dir outputs_eval/exp16_3_gen_conti/test_20260401_214905/gen_imgs/de_ancient --gt_dir data/preprocessed_data/de_ancient/imgs --output_dir outputs_eval/exp16_3_gen_conti/test_20260401_214905/gen_compared_videos/de_ancient --max_duration 10        ``

### exp16_4
- fork from exp2
- resume_ckpt_path: "outputs/csgo_1b/exp2/checkpoint-46800/model.safetensors"
- use_external_loc_model: True
- external_loc_use_circular_loss: True
- external_loc_repo_root: "csgosquare"
- external_loc_config_path: "configs_reg_newdata/exp5_2.yaml"
- external_loc_checkpoint_path: "checkpoints_reg_newdata/exp5_2/20251227_091745/current_model.pth"
- img_size: 224
- is_lora: False
- 仅gen数据

- exp16调参
- is_loc_aux_loss: True
- alpha_loc_aux_loss: 1

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=2 torchrun --nproc_per_node=1 --master_port=29512 train_csgo.py --csgo_config csgo_configs/exp16_4.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp16_4 --num_train_epochs 10 --per_device_train_batch_size 8 --per_device_eval_batch_size 8 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 1000 --save_total_limit 2 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 16 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```
**eval_csgo.py** fst step=4690
``    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp16_4_gen.yaml      ``
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp16_4_gen/test_20260401_214830/gen_imgs/de_dust2 --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp16_4_gen/test_20260401_214830/gen_imgs/de_nuke --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp16_4_gen/test_20260401_214830/gen_imgs/de_ancient --all --batch_size 8       ``
**continuous gen** fst step=4690
```        CUDA_VISIBLE_DEVICES=1 python eval_csgo.py --csgo_config csgo_configs/test/exp16_4_gen_conti.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp16_4_gen_conti/test_20260401_214827/gen_imgs/de_dust2 --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp16_4_gen_conti/test_20260401_214827/gen_imgs/de_nuke --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp16_4_gen_conti/test_20260401_214827/gen_imgs/de_ancient --all --batch_size 8       ``
    **frames to video**
    ``    python frames_to_video.py --img_dir outputs_eval/exp16_4_gen_conti/test_20260401_214827/gen_imgs/de_dust2 --gt_dir data/preprocessed_data/de_dust2/imgs --output_dir outputs_eval/exp16_4_gen_conti/test_20260401_214827/gen_compared_videos/de_dust2 --max_duration 10        ``
    ``    python frames_to_video.py --img_dir outputs_eval/exp16_4_gen_conti/test_20260401_214827/gen_imgs/de_nuke --gt_dir data/preprocessed_data/de_nuke/imgs --output_dir outputs_eval/exp16_4_gen_conti/test_20260401_214827/gen_compared_videos/de_nuke --max_duration 10        ``
    ``    python frames_to_video.py --img_dir outputs_eval/exp16_4_gen_conti/test_20260401_214827/gen_imgs/de_ancient --gt_dir data/preprocessed_data/de_ancient/imgs --output_dir outputs_eval/exp16_4_gen_conti/test_20260401_214827/gen_compared_videos/de_ancient --max_duration 10        ``



## exp14

### exp14_loc
- 约等于 exp4_12_2 + 无lora + 30 epoch
- 仅 loc 数据
- img_size: 448
- is_lora: False
- use_pi05_action_dit: True
- is_action_dit_dense_timestep: True
- is_action_dit_projector: True
- action_dit_projector_lr: 0.0005
- action_dit_lr: 0.0001
- is_aciton_dit_vae_small_init: False

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=2 MASTER_ADDR=127.0.0.1 MASTER_PORT=29519 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp14_loc.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp14_loc --num_train_epochs 30 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 4000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm True --fix_vit True     ```
**eval_csgo_loc.py** fst: step=4000 14040 8000对比exp17_2
```    CUDA_VISIBLE_DEVICES=1 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp14_loc.yaml      ```


### exp14_gen
- 约等于 exp2_3 + 无LoRA + 30 epoch
- 仅 gen 数据
- img_size: 448
- is_lora: False
- use_pi05_action_dit: True
- is_action_dit_dense_timestep: True
- is_action_dit_projector: True
- action_dit_projector_lr: 0.0005
- action_dit_lr: 0.0001
- is_aciton_dit_vae_small_init: False

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29518 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp14_gen.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp14_gen --num_train_epochs 30 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 4000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True      ```
**eval_csgo.py** fst step=4000 8000对比exp17_2 14040
``    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp14_gen.yaml      ``
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp14_gen/test_20260403_230025/gen_imgs/de_dust2 --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp14_gen/test_20260403_230025/gen_imgs/de_nuke --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp14_gen/test_20260403_230025/gen_imgs/de_ancient --all --batch_size 8       ``
**continuous gen** fst step=4000 8000对比exp17_2 14040
```   CUDA_VISIBLE_DEVICES=1 python eval_csgo.py --csgo_config csgo_configs/test/exp14_gen_conti.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp14_gen_conti/test_20260403_230033/gen_imgs/de_dust2 --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp14_gen_conti/test_20260403_230033/gen_imgs/de_nuke --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp14_gen_conti/test_20260403_230033/gen_imgs/de_ancient --all --batch_size 8       ``
    **frames to video** 14040：test_20260403_230033    8000：test_20260404_141243
    ``    python frames_to_video.py --img_dir outputs_eval/exp14_gen_conti/test_20260404_141243/gen_imgs/de_dust2 --gt_dir data/preprocessed_data/de_dust2/imgs --output_dir outputs_eval/exp14_gen_conti/test_20260404_141243/gen_compared_videos/de_dust2 --max_duration 10        ``
    ``    python frames_to_video.py --img_dir outputs_eval/exp14_gen_conti/test_20260404_141243/gen_imgs/de_nuke --gt_dir data/preprocessed_data/de_nuke/imgs --output_dir outputs_eval/exp14_gen_conti/test_20260404_141243/gen_compared_videos/de_nuke --max_duration 10        ``
    ``    python frames_to_video.py --img_dir outputs_eval/exp14_gen_conti/test_20260404_141243/gen_imgs/de_ancient --gt_dir data/preprocessed_data/de_ancient/imgs --output_dir outputs_eval/exp14_gen_conti/test_20260404_141243/gen_compared_videos/de_ancient --max_duration 10        ``


### exp14_dust2_loc
- exp14_loc

- dust2
- epoch=50
**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=4 MASTER_ADDR=127.0.0.1 MASTER_PORT=29519 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp14_dust2_loc.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp14_dust2_loc --num_train_epochs 50 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 4000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm True --fix_vit True     ```
**eval_csgo_loc.py** step=7800 4000
```    CUDA_VISIBLE_DEVICES=1 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp14_dust2_loc.yaml      ```


### exp14_dust2_gen
- exp14_gen

- dust2
- epoch=50

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=4 MASTER_ADDR=127.0.0.1 MASTER_PORT=29518 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp14_dust2_gen.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp14_dust2_gen --num_train_epochs 50 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 4000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True      ```
**eval_csgo.py** step=7800 4000
``    CUDA_VISIBLE_DEVICES=1 python eval_csgo.py --csgo_config csgo_configs/test/exp14_dust2_gen.yaml      ``
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp14_dust2_gen/test_20260417_012300/gen_imgs/de_dust2 --all --batch_size 8       ``
    **benchmark_csgo_v1.py after eval_csgo.py** step=7800 test_20260417_012300 4000 test_20260414_001035
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp14_dust2_gen/test_20260414_001035/gen_imgs/de_dust2 --batch_size 8 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2       ``
**continuous gen** step=7800 4000
```   CUDA_VISIBLE_DEVICES=1 python eval_csgo.py --csgo_config csgo_configs/test/exp14_dust2_gen_conti.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp14_dust2_gen_conti/test_20260417_012259/gen_imgs/de_dust2 --all --batch_size 8       ``
    **benchmark_csgo_v1_conti.py after eval_csgo.py** step=7800 test_20260417_012259 4000 test_20260414_001039
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp14_dust2_gen_conti/test_20260414_001039/gen_imgs/de_dust2 --batch_size 8 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2 --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224       ``


### exp14_1_loc
- exp14_loc

- epoch=100

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29518 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp14_1_loc.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp14_1_loc --num_train_epochs 100 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 4000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True      ```
**eval_csgo_loc.py** step=
```    CUDA_VISIBLE_DEVICES=1 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp14_1_loc.yaml      ```


### exp14_1_gen
- exp14_gen

- epoch=100

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29518 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp14_1_gen.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp14_1_gen --num_train_epochs 100 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 4000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True      ```
**eval_csgo.py** fst step=4000 8000 12000 20000 46800 36000 28000
``    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp14_1_gen.yaml      ``
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp14_1_gen/test_20260415_135216/gen_imgs/de_dust2 --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp14_1_gen/test_20260415_135216/gen_imgs/de_nuke --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp14_1_gen/test_20260415_135216/gen_imgs/de_ancient --all --batch_size 8       ``
**continuous gen** fst step=4000 8000 12000 20000 46800 36000 28000
```   CUDA_VISIBLE_DEVICES=1 python eval_csgo.py --csgo_config csgo_configs/test/exp14_1_gen_conti.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp14_1_gen_conti/test_20260415_165319/gen_imgs/de_dust2 --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp14_1_gen_conti/test_20260415_165319/gen_imgs/de_nuke --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp14_1_gen_conti/test_20260415_165319/gen_imgs/de_ancient --all --batch_size 8       ``
    **frames to video**
    ``    python frames_to_video.py --img_dir outputs_eval/exp14_1_gen_conti/test_20260411_153404/gen_imgs/de_dust2 --gt_dir data/preprocessed_data/de_dust2/imgs --output_dir outputs_eval/exp14_1_gen_conti/test_20260411_153404/gen_compared_videos/de_dust2 --max_duration 10        ``
    ``    python frames_to_video.py --img_dir outputs_eval/exp14_1_gen_conti/test_20260411_153404/gen_imgs/de_nuke --gt_dir data/preprocessed_data/de_nuke/imgs --output_dir outputs_eval/exp14_1_gen_conti/test_20260411_153404/gen_compared_videos/de_nuke --max_duration 10        ``
    ``    python frames_to_video.py --img_dir outputs_eval/exp14_1_gen_conti/test_20260411_153404/gen_imgs/de_ancient --gt_dir data/preprocessed_data/de_ancient/imgs --output_dir outputs_eval/exp14_1_gen_conti/test_20260411_153404/gen_compared_videos/de_ancient --max_duration 10        ``
**eval_csgo.py** : step=
``` python eval_csgo.py --csgo_config csgo_configs/test/exp17_7_dust2_gen.yaml ```
    **benchmark_csgo_v1.py after eval_csgo.py**
    ```  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_7_dust2_gen/test_20260615_182251/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2  ```
**continuous gen** : step=
``` python eval_csgo.py --csgo_config csgo_configs/test/exp17_7_dust2_gen_conti.yaml ```
    **benchmark_csgo_v1_conti.py after eval_csgo.py**
    ```  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_7_dust2_gen_conti/test_20260615_182254/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2 --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224  ```

### exp14_1_dust2_gen
- exp14_1_gen

- dust2

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=4 MASTER_ADDR=127.0.0.1 MASTER_PORT=29518 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python train_csgo.py --csgo_config csgo_configs/exp14_1_dust2_gen.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp14_1_dust2_gen --num_train_epochs 100 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 4000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True      ```
**eval_csgo.py** step=15600
``    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp14_1_dust2_gen.yaml      ``
  **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp14_1_dust2_gen/test_20260414_183840/gen_imgs/de_dust2 --all --batch_size 8       ``
    **benchmark_csgo_v1.py after eval_csgo.py** step=15600
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp14_1_dust2_gen/test_20260414_183840/gen_imgs/de_dust2 --batch_size 8 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2       ``
**continuous gen** step=15600
```   CUDA_VISIBLE_DEVICES=1 python eval_csgo.py --csgo_config csgo_configs/test/exp14_1_dust2_gen_conti.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp14_1_dust2_gen_conti/test_20260414_183844/gen_imgs/de_dust2 --all --batch_size 8       ``
    **benchmark_csgo_v1_conti.py after eval_csgo.py** step=15600
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp14_1_dust2_gen_conti/test_20260414_183844/gen_imgs/de_dust2 --batch_size 8 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2 --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224       ``


## exp15
- exp16-style training objective
- loc head from exp4_12_2 pretrain_path: "outputs/csgo_1b/exp4_12_2/checkpoint-23450/model.safetensors"
- gen head from exp2 resume_ckpt_path: "outputs/csgo_1b/exp2/checkpoint-46800/model.safetensors"
- is_multi_task_balanced: False
- task_mix_ratio: 0.0; only gen samples
- alpha_loc_loss: 0.0
- is_loc_aux_loss: True
- alpha_loc_aux_loss: 100
- use_pi05_action_dit: True
- is_action_dit_dense_timestep: True
- is_action_dit_projector: True
- action_dit_projector_lr: 0.0005
- is_aciton_dit_vae_small_init: False
- img_size: 448
- is_lora: False

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29512 train_csgo.py --csgo_config csgo_configs/exp15.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp15 --num_train_epochs 10 --per_device_train_batch_size 8 --per_device_eval_batch_size 8 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --pretrain_path outputs/csgo_1b/exp4_12_2/checkpoint-23400/model.safetensors       ```
**eval_csgo.py** fst: step=4690
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp15_gen.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp15_gen/test_20260407_182115/gen_imgs/de_dust2 --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp15_gen/test_20260407_182115/gen_imgs/de_nuke --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp15_gen/test_20260407_182115/gen_imgs/de_ancient --all --batch_size 8       ``
**continuous gen**  fst: step=4690
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp15_gen_conti.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp15_gen_conti/test_20260407_182118/gen_imgs/de_dust2 --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp15_gen_conti/test_20260407_182118/gen_imgs/de_nuke --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp15_gen_conti/test_20260407_182118/gen_imgs/de_ancient --all --batch_size 8       ``
    **frames to video**
    ``    python frames_to_video.py --img_dir outputs_eval/exp15_gen_conti/test_20260407_182118/gen_imgs/de_dust2 --gt_dir data/preprocessed_data/de_dust2/imgs --output_dir outputs_eval/exp15_gen_conti/test_20260407_182118/gen_compared_videos/de_dust2 --max_duration 10        ``
    ``    python frames_to_video.py --img_dir outputs_eval/exp15_gen_conti/test_20260407_182118/gen_imgs/de_nuke --gt_dir data/preprocessed_data/de_nuke/imgs --output_dir outputs_eval/exp15_gen_conti/test_20260407_182118/gen_compared_videos/de_nuke --max_duration 10        ``
    ``    python frames_to_video.py --img_dir outputs_eval/exp15_gen_conti/test_20260407_182118/gen_imgs/de_ancient --gt_dir data/preprocessed_data/de_ancient/imgs --output_dir outputs_eval/exp15_gen_conti/test_20260407_182118/gen_compared_videos/de_ancient --max_duration 10        ``


### exp15_1
- exp11-style joint loc/gen training
- loc head from exp4_12_2 pretrain_path: "outputs/csgo_1b/exp4_12_2/checkpoint-23450/model.safetensors"
- gen head from exp2 resume_ckpt_path: "outputs/csgo_1b/exp2/checkpoint-46800/model.safetensors"
- is_multi_task_balanced: True
- alpha_loc_loss: 2
- is_loc_aux_loss: True
- alpha_loc_aux_loss: 100
- use_pi05_action_dit: True
- is_action_dit_dense_timestep: True
- is_action_dit_projector: True
- action_dit_projector_lr: 0.0005
- is_aciton_dit_vae_small_init: False
- img_size: 448
- is_lora: False

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=4 torchrun --nproc_per_node=1 --master_port=29513 train_csgo.py --csgo_config csgo_configs/exp15_1.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp15_1 --num_train_epochs 10 --per_device_train_batch_size 8 --per_device_eval_batch_size 8 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --pretrain_path outputs/csgo_1b/exp4_12_2/checkpoint-23400/model.safetensors       ```
**eval_csgo_loc.py** fst: step=4690
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp15_1_loc.yaml      ```
**eval_csgo.py** fst: step=4690
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp15_1_gen.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp15_1_gen/test_20260408_164146/gen_imgs/de_dust2 --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp15_1_gen/test_20260408_164146/gen_imgs/de_nuke --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp15_1_gen/test_20260408_164146/gen_imgs/de_ancient --all --batch_size 8       ``
**continuous gen**  fst: step=4690
```    CUDA_VISIBLE_DEVICES=1 python eval_csgo.py --csgo_config csgo_configs/test/exp15_1_gen_conti.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp15_1_gen_conti/test_20260408_164151/gen_imgs/de_dust2 --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp15_1_gen_conti/test_20260408_164151/gen_imgs/de_nuke --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp15_1_gen_conti/test_20260408_164151/gen_imgs/de_ancient --all --batch_size 8       ``
    **frames to video**
    ``    python frames_to_video.py --img_dir outputs_eval/exp15_1_gen_conti/test_20260408_164151/gen_imgs/de_dust2 --gt_dir data/preprocessed_data/de_dust2/imgs --output_dir outputs_eval/exp15_1_gen_conti/test_20260408_164151/gen_compared_videos/de_dust2 --max_duration 10        ``
    ``    python frames_to_video.py --img_dir outputs_eval/exp15_1_gen_conti/test_20260408_164151/gen_imgs/de_nuke --gt_dir data/preprocessed_data/de_nuke/imgs --output_dir outputs_eval/exp15_1_gen_conti/test_20260408_164151/gen_compared_videos/de_nuke --max_duration 10        ``
    ``    python frames_to_video.py --img_dir outputs_eval/exp15_1_gen_conti/test_20260408_164151/gen_imgs/de_ancient --gt_dir data/preprocessed_data/de_ancient/imgs --output_dir outputs_eval/exp15_1_gen_conti/test_20260408_164151/gen_compared_videos/de_ancient --max_duration 10        ``

### exp15_2
- dynamic alpha of exp15
- loc head from exp4_12_2 pretrain_path: "outputs/csgo_1b/exp4_12_2/checkpoint-23450/model.safetensors"
- gen head from exp2 resume_ckpt_path: "outputs/csgo_1b/exp2/checkpoint-46800/model.safetensors"
- is_multi_task_balanced: False
- task_mix_ratio: 0.0; only gen samples
- alpha_loc_loss: 0.0
- is_loc_aux_loss: True
- alpha_loc_aux schedule steps: [0, 500, 2000, 4500]
- alpha_loc_aux schedule values: [0.0, 10.0, 50.0, 100.0]
- use_pi05_action_dit: True
- is_action_dit_dense_timestep: True
- is_action_dit_projector: True
- action_dit_projector_lr: 0.0005
- is_aciton_dit_vae_small_init: False
- img_size: 448
- is_lora: False

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29515 train_csgo.py --csgo_config csgo_configs/exp15_2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp15_2 --num_train_epochs 10 --per_device_train_batch_size 8 --per_device_eval_batch_size 8 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --pretrain_path outputs/csgo_1b/exp4_12_2/checkpoint-23400/model.safetensors       ```
**eval_csgo.py** fst: step=2000 4690
```    CUDA_VISIBLE_DEVICES=1 python eval_csgo.py --csgo_config csgo_configs/test/exp15_2_gen.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp15_2_gen/test_20260404_142249/gen_imgs/de_dust2 --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp15_2_gen/test_20260404_142249/gen_imgs/de_nuke --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp15_2_gen/test_20260404_142249/gen_imgs/de_ancient --all --batch_size 8       ``
**continuous gen**  fst: step=2000 4690
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp15_2_gen_conti.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp15_2_gen_conti/test_20260404_142259/gen_imgs/de_dust2 --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp15_2_gen_conti/test_20260404_142259/gen_imgs/de_nuke --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp15_2_gen_conti/test_20260404_142259/gen_imgs/de_ancient --all --batch_size 8       ``
    **frames to video**
    ``    python frames_to_video.py --img_dir outputs_eval/exp15_2_gen_conti/test_20260404_142259/gen_imgs/de_dust2 --gt_dir data/preprocessed_data/de_dust2/imgs --output_dir outputs_eval/exp15_2_gen_conti/test_20260404_142259/gen_compared_videos/de_dust2 --max_duration 10        ``
    ``    python frames_to_video.py --img_dir outputs_eval/exp15_2_gen_conti/test_20260404_142259/gen_imgs/de_nuke --gt_dir data/preprocessed_data/de_nuke/imgs --output_dir outputs_eval/exp15_2_gen_conti/test_20260404_142259/gen_compared_videos/de_nuke --max_duration 10        ``
    ``    python frames_to_video.py --img_dir outputs_eval/exp15_2_gen_conti/test_20260404_142259/gen_imgs/de_ancient --gt_dir data/preprocessed_data/de_ancient/imgs --output_dir outputs_eval/exp15_2_gen_conti/test_20260404_142259/gen_compared_videos/de_ancient --max_duration 10        ``

### exp15_3
- dynamic alpha of exp15_1
- loc head from exp4_12_2 pretrain_path: "outputs/csgo_1b/exp4_12_2/checkpoint-23450/model.safetensors"
- gen head from exp2 resume_ckpt_path: "outputs/csgo_1b/exp2/checkpoint-46800/model.safetensors"
- is_multi_task_balanced: True
- alpha_loc_loss: 2
- is_loc_aux_loss: True
- alpha_loc_aux schedule steps: [0, 500, 2000, 4500]
- alpha_loc_aux schedule values: [0.0, 20.0, 100.0, 200.0]
- use_pi05_action_dit: True
- is_action_dit_dense_timestep: True
- is_action_dit_projector: True
- action_dit_projector_lr: 0.0005
- is_aciton_dit_vae_small_init: False
- img_size: 448
- is_lora: False

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=4 torchrun --nproc_per_node=1 --master_port=29516 train_csgo.py --csgo_config csgo_configs/exp15_3.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp15_3 --num_train_epochs 10 --per_device_train_batch_size 8 --per_device_eval_batch_size 8 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --pretrain_path outputs/csgo_1b/exp4_12_2/checkpoint-23400/model.safetensors       ```
**eval_csgo_loc.py** fst: step=4690
```    CUDA_VISIBLE_DEVICES=1 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp15_3_loc.yaml      ```
**eval_csgo.py** fst: step=4690
```    CUDA_VISIBLE_DEVICES=1 python eval_csgo.py --csgo_config csgo_configs/test/exp15_3_gen.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp15_3_gen/test_20260407_182233/gen_imgs/de_dust2 --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp15_3_gen/test_20260407_182233/gen_imgs/de_nuke --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp15_3_gen/test_20260407_182233/gen_imgs/de_ancient --all --batch_size 8       ``
**continuous gen**  fst: step=4690
```    CUDA_VISIBLE_DEVICES=1 python eval_csgo.py --csgo_config csgo_configs/test/exp15_3_gen_conti.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp15_3_gen_conti/test_20260407_182238/gen_imgs/de_dust2 --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp15_3_gen_conti/test_20260407_182238/gen_imgs/de_nuke --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp15_3_gen_conti/test_20260407_182238/gen_imgs/de_ancient --all --batch_size 8       ``
    **frames to video**
    ``    python frames_to_video.py --img_dir outputs_eval/exp15_3_gen_conti/test_20260407_182238/gen_imgs/de_dust2 --gt_dir data/preprocessed_data/de_dust2/imgs --output_dir outputs_eval/exp15_3_gen_conti/test_20260407_182238/gen_compared_videos/de_dust2 --max_duration 10        ``
    ``    python frames_to_video.py --img_dir outputs_eval/exp15_3_gen_conti/test_20260407_182238/gen_imgs/de_nuke --gt_dir data/preprocessed_data/de_nuke/imgs --output_dir outputs_eval/exp15_3_gen_conti/test_20260407_182238/gen_compared_videos/de_nuke --max_duration 10        ``
    ``    python frames_to_video.py --img_dir outputs_eval/exp15_3_gen_conti/test_20260407_182238/gen_imgs/de_ancient --gt_dir data/preprocessed_data/de_ancient/imgs --output_dir outputs_eval/exp15_3_gen_conti/test_20260407_182238/gen_compared_videos/de_ancient --max_duration 10        ``



## exp17
- joint loc/gen train from UniLIP-1B
- is_multi_task_balanced: True
- alpha_loc_loss: 2
- is_loc_aux_loss=True
- alpha_loc_aux_loss=0.1
- use_pi05_action_dit: True
- is_action_dit_dense_timestep: True
- is_action_dit_projector: True
- action_dit_projector_lr: 0.0005
- is_aciton_dit_vae_small_init: False
- img_size: 448
- is_lora: False

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29514 train_csgo.py --csgo_config csgo_configs/exp17.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp17 --num_train_epochs 100 --per_device_train_batch_size 8 --per_device_eval_batch_size 8 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 4000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```

### exp17_1
- dynamic alpha of exp17
- joint loc/gen train from scratch UniLIP-1B
- is_multi_task_balanced: True
- alpha_loc_loss: 2
- is_loc_aux_loss: True
- alpha_loc_aux schedule steps: [0, 3000, 4000, 5000, 10000]
- alpha_loc_aux schedule values: [0.0, 1.0, 2.0, 5.0, 10.0]
- use_pi05_action_dit: True
- is_action_dit_dense_timestep: True
- is_action_dit_projector: True
- action_dit_projector_lr: 0.0005
- is_aciton_dit_vae_small_init: False
- img_size: 448
- is_lora: False

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29517 train_csgo.py --csgo_config csgo_configs/exp17_1.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp17_1 --num_train_epochs 100 --per_device_train_batch_size 8 --per_device_eval_batch_size 8 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 4000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```

### exp17_2
- exp17_1 + dynamic alpha_loc schedule + new loc lr grouping
- joint loc/gen train from scratch UniLIP-1B
- is_multi_task_balanced: True
- alpha_loc_loss: 2
- alpha_loc schedule steps: [0, 10000, 18000, 28000]
- alpha_loc schedule values: [2.0, 5.0, 10.0, 20.0]
- is_loc_aux_loss: True
- alpha_loc_aux schedule steps: [0, 3000, 4000, 5000, 10000]
- alpha_loc_aux schedule values: [0.0, 1.0, 2.0, 5.0, 10.0]
- use_pi05_action_dit: True
- is_action_dit_dense_timestep: True
- is_action_dit_projector: True
- action_dit_projector_lr: 0.0005
- action_dit_lr: 0.0001
- is_aciton_dit_vae_small_init: False
- img_size: 448
- is_lora: False

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 --master_port=29520 train_csgo.py --csgo_config csgo_configs/exp17_2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp17_2 --num_train_epochs 100 --per_device_train_batch_size 8 --per_device_eval_batch_size 8 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 4000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```
**eval_csgo_loc.py** 67: step=4000 8000对比exp14 12000 20000 28000 36000
```    CUDA_VISIBLE_DEVICES=1 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp17_2_loc.yaml      ```
**eval_csgo.py** 67: step=4000 8000对比exp14 12000 20000 28000 36000
```    CUDA_VISIBLE_DEVICES=1 python eval_csgo.py --csgo_config csgo_configs/test/exp17_2_gen.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_2_gen/test_20260417_144932/gen_imgs/de_dust2 --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp17_2_gen/test_20260417_144932/gen_imgs/de_nuke --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp17_2_gen/test_20260417_144932/gen_imgs/de_ancient --all --batch_size 8       ``
**continuous gen**  67: step=4000 8000对比exp14 12000 20000 28000 36000
```    CUDA_VISIBLE_DEVICES=1 python eval_csgo.py --csgo_config csgo_configs/test/exp17_2_gen_conti.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_2_gen_conti/test_20260417_144930/gen_imgs/de_dust2 --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp17_2_gen_conti/test_20260417_144930/gen_imgs/de_nuke --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=1 python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp17_2_gen_conti/test_20260417_144930/gen_imgs/de_ancient --all --batch_size 8       ``
    **frames to video**
    ``    python frames_to_video.py --img_dir outputs_eval/exp17_2_gen_conti/test_20260411_153010/gen_imgs/de_dust2 --gt_dir data/preprocessed_data/de_dust2/imgs --output_dir outputs_eval/exp17_2_gen_conti/test_20260411_153010/gen_compared_videos/de_dust2 --max_duration 10        ``
    ``    python frames_to_video.py --img_dir outputs_eval/exp17_2_gen_conti/test_20260411_153010/gen_imgs/de_nuke --gt_dir data/preprocessed_data/de_nuke/imgs --output_dir outputs_eval/exp17_2_gen_conti/test_20260411_153010/gen_compared_videos/de_nuke --max_duration 10        ``
    ``    python frames_to_video.py --img_dir outputs_eval/exp17_2_gen_conti/test_20260411_153010/gen_imgs/de_ancient --gt_dir data/preprocessed_data/de_ancient/imgs --output_dir outputs_eval/exp17_2_gen_conti/test_20260411_153010/gen_compared_videos/de_ancient --max_duration 10        ``

### exp17_2_dust2
- exp17_2

- dust2

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29520 train_csgo.py --csgo_config csgo_configs/exp17_2_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp17_2_dust2 --num_train_epochs 100 --per_device_train_batch_size 8 --per_device_eval_batch_size 8 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 4000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```
**eval_csgo_loc.py** 67: step=4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp17_2_dust2_loc.yaml      ```
**eval_csgo.py** 67: step=4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp17_2_dust2_gen.yaml      ```
    **benchmark_csgo_v1.py after eval_csgo.py** step=8000 test_20260417_013924 4000 test_20260416_202350
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_2_dust2_gen/test_20260416_202350/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2       ``
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_2_dust2_gen/test_20260417_013924/gen_imgs/de_dust2 --all --batch_size 8       ``
**continuous gen**  67: step=4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp17_2_dust2_gen_conti.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_2_dust2_gen_conti/test_20260417_125804/gen_imgs/de_dust2 --all --batch_size 8       ``
    **benchmark_csgo_v1_conti.py after eval_csgo.py** step=8000 test_20260417_125804 4000 test_20260416_202352
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_2_dust2_gen_conti/test_20260416_202352/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2 --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224       ``

### exp17_2_1_dust2
- exp17_2_dust2

- 根据日志中loc_aux_loss和gen_loss的大小调整alpha_loc_aux
- alpha_loc_aux_schedule_steps: [0, 30000]
- alpha_loc_aux_schedule_values: [0.0, 10.0]

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29520 train_csgo.py --csgo_config csgo_configs/exp17_2_1_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp17_2_1_dust2 --num_train_epochs 100 --per_device_train_batch_size 8 --per_device_eval_batch_size 8 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 4000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```
**eval_csgo_loc.py**
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp17_2_1_dust2_loc.yaml      ```
**eval_csgo.py**
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp17_2_1_dust2_gen.yaml      ```
    **benchmark_csgo_v1.py after eval_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_2_1_dust2_gen/test_20260416_202350/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2       ``
**continuous gen**
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp17_2_1_dust2_gen_conti.yaml      ```
    **benchmark_csgo_v1_conti.py after eval_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_2_1_dust2_gen_conti/test_20260416_202352/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2 --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224       ``

### exp17_2_2_dust2
- exp17_2_dust2

- 根据日志中loc_aux_loss和gen_loss的大小调整alpha_loc_aux
- alpha_loc_aux_schedule_steps: [0, 6000]
- alpha_loc_aux_schedule_values: [0.0, 2.0]

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29521 train_csgo.py --csgo_config csgo_configs/exp17_2_2_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp17_2_2_dust2 --num_train_epochs 100 --per_device_train_batch_size 8 --per_device_eval_batch_size 8 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```
**eval_csgo_loc.py** 4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp17_2_2_dust2_loc.yaml      ```
**eval_csgo.py** 4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp17_2_2_dust2_gen.yaml      ```
    **benchmark_csgo_v1.py after eval_csgo.py** 4000 8000
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_2_2_dust2_gen/test_20260510_153020/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2       ``
**continuous gen** 4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp17_2_2_dust2_gen_conti.yaml      ```
    **benchmark_csgo_v1_conti.py after eval_csgo.py** 4000 8000
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_2_2_dust2_gen_conti/test_20260510_152449/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2 --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224       ``



### exp19_dust2
- exp17_2_dust2 + aux_loc step-level periodic gate
- base: `exp17_2_dust2`
- alpha_loc schedule steps: [0, 28000]
- alpha_loc schedule values: [2.0, 40.0]
- is_loc_aux_loss: True
- alpha_loc_aux schedule steps: [0, 2000, 10000]
- alpha_loc_aux schedule values: [0.0, 0.0, 10.0]
- is_loc_aux_step_gate: True
- loc_aux_gate_cycle_steps: 300
- loc_aux_gate_on_steps: 100
- loc_aux_gate_start_step: 0
- current code behavior:
  - effective alpha is `scheduled_alpha_loc_aux * periodic_gate`
  - when effective alpha is zero, `forward_for_aux_loc_loss()` is skipped
  - when effective alpha is zero and there is no `loc_repa_loss`, `pred_pixels_input` decode is also skipped
- purpose: test whether periodic aux supervision can reduce negative transfer to generation while keeping localization assistance
- dust2

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29532 train_csgo.py --csgo_config csgo_configs/exp19_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp19_dust2 --num_train_epochs 100 --per_device_train_batch_size 8 --per_device_eval_batch_size 8 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```
**eval_csgo_loc.py** : step=4000 8000
```    CUDA_VISIBLE_DEVICES=1 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp19_dust2_loc.yaml      ```
**eval_csgo_v1.py** : step=4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_v1.py --csgo_config csgo_configs/test/exp19_dust2_gen.yaml      ```
    **eval_csgo.py**
    ```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp19_dust2_gen.yaml      ```
    **benchmark_csgo.py** step=4000 8000
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp19_dust2_gen/test_20260428_231625/gen_imgs/de_dust2 --all --batch_size 8       ``
**eval_csgo_v1_conti.py** : step=4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_v1_conti.py --csgo_config csgo_configs/test/exp19_dust2_gen_conti.yaml      ```
    **continuous gen**
    ```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp19_dust2_gen_conti.yaml      ```
    **benchmark_csgo.py** step=4000 8000
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp19_dust2_gen_conti/test_20260428_231638/gen_imgs/de_dust2 --all --batch_size 8       ``
    **benchmark_csgo_v1_conti.py after eval_csgo.py** 8000 test_20260428_231638
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp19_dust2_gen_conti/test_20260428_231638/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2 --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224       ``
    **frames to video**
    ``    python frames_to_video.py --img_dir outputs_eval/exp19_dust2_gen_conti/test_/gen_imgs/de_dust2 --gt_dir data/preprocessed_data/de_dust2/imgs --output_dir outputs_eval/exp19_dust2_gen_conti/test_/gen_compared_videos/de_dust2 --max_duration 10        ``

### exp20_dust2
- exp17_2_dust2 + noisy loc distribution matching
- base: `exp17_2_dust2`
- is_noisy_loc_loss: True
- noisy_loc_ratio: 0.3
- noisy_loc_image_source: `latent_space`
- noisy_loc_sigma_sampling: `gen_matched`
- noisy_loc_weight_type: `linear_1m_sigma`
- design:
  - 在 batch 内随机抽样 loc 子集
  - 将对应 loc FPS 图像编码到 target latent 空间
  - 使用和生成分支一致的 sigma/timestep 采样加噪
  - decode 回 pixel space 替换 noisy loc 子集
  - 仅对 noisy 子集覆盖 `1 - sigma` 权重
- purpose: 让定位头也在带噪输入分布上学习，以减少 `loc_aux_loss` 路径和定位主任务之间的输入分布偏差
- dust2

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29533 train_csgo.py --csgo_config csgo_configs/exp20_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp20_dust2 --num_train_epochs 100 --per_device_train_batch_size 8 --per_device_eval_batch_size 8 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```
**eval_csgo_loc.py** : step=4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp20_dust2_loc.yaml      ```
**eval_csgo_v1.py** : step=4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_v1.py --csgo_config csgo_configs/test/exp20_dust2_gen.yaml      ```
**eval_csgo.py**
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp20_dust2_gen.yaml      ```
    **benchmark_csgo.py** 4000 8000
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp20_dust2_gen/test_20260427_185056/gen_imgs/de_dust2 --all --batch_size 8       ``
    **benchmark_csgo_v1.py after eval_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp20_dust2_gen/test_<timestamp>/gen_imgs/de_dust2 --batch_size 8 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2       ``
**eval_csgo_v1_conti.py** : step=4000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_v1_conti.py --csgo_config csgo_configs/test/exp20_dust2_gen_conti.yaml      ```
**continuous gen**  : step=8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp20_dust2_gen_conti.yaml      ```
    **benchmark_csgo.py** 4000 8000
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp20_dust2_gen_conti/test_20260427_212243/gen_imgs/de_dust2 --all --batch_size 8       ``
    **benchmark_csgo_v1_conti.py after eval_csgo.py** 4000 test_20260427_185106 8000 test_20260427_212243
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp20_dust2_gen_conti/test_20260427_212243/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2 --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224       ``
    **frames to video**
    ``    python frames_to_video.py --img_dir outputs_eval/exp20_dust2_gen_conti/test_/gen_imgs/de_dust2 --gt_dir data/preprocessed_data/de_dust2/imgs --output_dir outputs_eval/exp20_dust2_gen_conti/test_/gen_compared_videos/de_dust2 --max_duration 10        ``

### exp21_dust2
- exp17_2_dust2 + stochastic generalized EM-inspired aux-loc
- base: `exp17_2_dust2`
- is_loc_aux_loss: True
- is_aux_loc_em_loss: True
- aux_loc_em_num_samples: 2
- aux_loc_em_weight_mode: `softmax_loss`
- aux_loc_em_candidate_tau: 1.0
- aux_loc_em_backward_mode: `weighted_all`
- aux_loc_em_share_loc_noise: True
- design:
  - 对同一个 gen 样本构造 K=2 个 `x0_hat` candidate
  - 冻结 loc evaluator 后分别计算 candidate-level aux loc loss
  - 使用 `softmax(- stopgrad(loc_loss_k) / tau)` 得到 detached responsibility
  - 使用 `weighted_all`，即两个 candidate 的 `loc_loss_k` 都参与反向传播，但各自梯度按 detached responsibility 加权
- purpose: 验证 multi-sample latent expectation 是否能降低单个 `x0_hat` aux-loc 的高方差问题
- dust2

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29534 train_csgo.py --csgo_config csgo_configs/exp21_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp21_dust2 --num_train_epochs 100 --per_device_train_batch_size 4 --per_device_eval_batch_size 4 --gradient_accumulation_steps 32 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```
**eval_csgo_loc.py** step=4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp21_dust2_loc.yaml      ```
**eval_csgo_v1.py**
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_v1.py --csgo_config csgo_configs/test/exp21_dust2_gen.yaml      ```
    **eval_csgo.py**  step=4000 test_20260505_155210 8000 test_20260505_230713
    ```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp21_dust2_gen.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp21_dust2_gen/test_<timestamp>/gen_imgs/de_dust2 --all --batch_size 8       ``
    **benchmark_csgo_v1.py after eval_csgo.py** step=4000 test_20260505_155210 8000 test_20260505_230713
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp21_dust2_gen/test_20260505_230713/gen_imgs/de_dust2 --batch_size 8 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2       ``
**eval_csgo_v1_conti.py**
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_v1_conti.py --csgo_config csgo_configs/test/exp21_dust2_gen_conti.yaml      ```
    **continuous gen** step=4000 test_20260505_155214 8000 test_20260505_230715
    ```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp21_dust2_gen_conti.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp21_dust2_gen_conti/test_<timestamp>/gen_imgs/de_dust2 --all --batch_size 8       ``
    **benchmark_csgo_v1_conti.py after eval_csgo.py** step=4000 test_20260505_155214 8000 test_20260505_230715
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp21_dust2_gen_conti/test_20260505_230715/gen_imgs/de_dust2 --batch_size 8 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2 --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224       ``
    **frames to video**
    ``    python frames_to_video.py --img_dir outputs_eval/exp21_dust2_gen_conti/test_<timestamp>/gen_imgs/de_dust2 --gt_dir data/preprocessed_data/de_dust2/imgs --output_dir outputs_eval/exp21_dust2_gen_conti/test_<timestamp>/gen_compared_videos/de_dust2 --max_duration 10        ``

### exp22_dust2
- exp17_2_dust2 + uncertainty-weighted residual consistency aux-loc
- base: `exp17_2_dust2`
- is_loc_aux_loss: True
- is_aux_loc_uncertainty_loss: True
- aux_loc_unc_num_samples: 2
- aux_loc_unc_metric: `residual_l1_normed`
- aux_loc_unc_tau: 1.0
- aux_loc_unc_min_weight: 0.05
- aux_loc_unc_share_loc_noise: True
- aux_loc_unc_eps: 1.0e-6
- design:
  - 对同一个 gen 样本构造 K=2 个 `x0_hat` candidate
  - 两个 candidate 共享 loc-side `loc_time/loc_noise/x_t/u_t`
  - 用两个 candidate 的 loc velocity residual disagreement 计算样本级 `w_unc`
  - 最终 aux loss 为 `stopgrad(w_unc) * mean_k(loc_loss_k)`，不做 candidate-level responsibility selection
- purpose: 验证只抑制多次 gen-side 采样不一致样本，是否比 `exp21_dust2` 的 candidate-level EM-style weighting 更稳定
- dust2

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=0,2 torchrun --nproc_per_node=2 --master_port=29535 train_csgo.py --csgo_config csgo_configs/exp22_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp22_dust2 --num_train_epochs 100 --per_device_train_batch_size 4 --per_device_eval_batch_size 4 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```
**eval_csgo_loc.py** : step=4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp22_dust2_loc.yaml      ```
**eval_csgo_v1.py** : step=4000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_v1.py --csgo_config csgo_configs/test/exp22_dust2_gen.yaml      ```
    **eval_csgo.py** : 8000
    ```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp22_dust2_gen.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp22_dust2_gen/test_<timestamp>/gen_imgs/de_dust2 --all --batch_size 8       ``
    **benchmark_csgo_v1.py after eval_csgo.py** 8000
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp22_dust2_gen/test_20260505_154615/gen_imgs/de_dust2 --batch_size 8 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2       ``
**eval_csgo_v1_conti.py** : step=4000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_v1_conti.py --csgo_config csgo_configs/test/exp22_dust2_gen_conti.yaml      ```
    **continuous gen** 8000
    ```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp22_dust2_gen_conti.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp22_dust2_gen_conti/test_<timestamp>/gen_imgs/de_dust2 --all --batch_size 8       ``
    **benchmark_csgo_v1_conti.py after eval_csgo.py** 8000
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp22_dust2_gen_conti/test_20260505_154616/gen_imgs/de_dust2 --batch_size 8 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2 --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224       ``
    **frames to video**
    ``    python frames_to_video.py --img_dir outputs_eval/exp22_dust2_gen_conti/test_<timestamp>/gen_imgs/de_dust2 --gt_dir data/preprocessed_data/de_dust2/imgs --output_dir outputs_eval/exp22_dust2_gen_conti/test_<timestamp>/gen_compared_videos/de_dust2 --max_duration 10        ``

### exp23_dust2
- exp17_2_dust2 + combined EM-responsibility and uncertainty-gated aux-loc
- base: `exp17_2_dust2`
- is_loc_aux_loss: True
- is_aux_loc_combined_em_unc_loss: True
- aux_loc_combined_num_samples: 2
- aux_loc_combined_candidate_tau: 1.0
- aux_loc_combined_unc_metric: `residual_l1_normed`
- aux_loc_combined_unc_tau: 1.0
- aux_loc_combined_unc_min_weight: 0.05
- aux_loc_combined_share_loc_noise: True
- aux_loc_combined_unc_eps: 1.0e-6
- design:
  - 对同一个 gen 样本构造 K=2 个 `x0_hat` candidate
  - 两个 candidate 共享 loc-side `loc_time/loc_noise/x_t/u_t`
  - 使用 `softmax(- stopgrad(loc_loss_k) / tau_candidate)` 得到 candidate-level `q_k`
  - 使用 residual disagreement 得到 sample-level `w_unc`
  - 最终 aux loss 为 `stopgrad(w_unc) * sum_k(stopgrad(q_k) * loc_loss_k)`
- purpose: 验证 candidate-level responsibility 与 sample-level uncertainty gating 是否互补
- dust2

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29536 train_csgo.py --csgo_config csgo_configs/exp23_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp23_dust2 --num_train_epochs 100 --per_device_train_batch_size 4 --per_device_eval_batch_size 4 --gradient_accumulation_steps 32 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```
**eval_csgo_loc.py** : step=8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp23_dust2_loc.yaml      ```
**eval_csgo_v1.py**
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_v1.py --csgo_config csgo_configs/test/exp23_dust2_gen.yaml      ```
    **eval_csgo.py** : step=8000
    ```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp23_dust2_gen.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp23_dust2_gen/test_<timestamp>/gen_imgs/de_dust2 --all --batch_size 8       ``
    **benchmark_csgo_v1.py after eval_csgo.py** 8000 test_20260506_144159
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp23_dust2_gen/test_20260506_144159/gen_imgs/de_dust2 --batch_size 8 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2       ``
**eval_csgo_v1_conti.py**
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_v1_conti.py --csgo_config csgo_configs/test/exp23_dust2_gen_conti.yaml      ```
    **continuous gen** : step=8000
    ```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp23_dust2_gen_conti.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp23_dust2_gen_conti/test_<timestamp>/gen_imgs/de_dust2 --all --batch_size 8       ``
    **benchmark_csgo_v1_conti.py after eval_csgo.py** 8000 test_20260506_144158
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp23_dust2_gen_conti/test_20260506_144158/gen_imgs/de_dust2 --batch_size 8 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2 --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224       ``
    **frames to video**
    ``    python frames_to_video.py --img_dir outputs_eval/exp23_dust2_gen_conti/test_<timestamp>/gen_imgs/de_dust2 --gt_dir data/preprocessed_data/de_dust2/imgs --output_dir outputs_eval/exp23_dust2_gen_conti/test_<timestamp>/gen_compared_videos/de_dust2 --max_duration 10        ``

### exp17_3
- exp17_2

- train_mm_projector_only: True
- mm_projector_lr: 1.0e-5

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29520 train_csgo.py --csgo_config csgo_configs/exp17_3.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp17_3 --num_train_epochs 100 --per_device_train_batch_size 8 --per_device_eval_batch_size 8 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 4000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```
**eval_csgo_loc.py** 67: step=4000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp17_3_loc.yaml      ```
**eval_csgo.py** 67: step=4000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp17_3_gen.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_3_gen/test_20260408_163009/gen_imgs/de_dust2 --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp17_3_gen/test_20260408_163009/gen_imgs/de_nuke --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp17_3_gen/test_20260408_163009/gen_imgs/de_ancient --all --batch_size 8       ``
**continuous gen**  67: step=4000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp17_3_gen_conti.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_3_gen_conti/test_20260408_163010/gen_imgs/de_dust2 --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp17_3_gen_conti/test_20260408_163010/gen_imgs/de_nuke --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp17_3_gen_conti/test_20260408_163010/gen_imgs/de_ancient --all --batch_size 8       ``
    **frames to video**
    ``    python frames_to_video.py --img_dir outputs_eval/exp17_3_gen_conti/test_20260408_163010/gen_imgs/de_dust2 --gt_dir data/preprocessed_data/de_dust2/imgs --output_dir outputs_eval/exp17_3_gen_conti/test_20260408_163010/gen_compared_videos/de_dust2 --max_duration 10        ``
    ``    python frames_to_video.py --img_dir outputs_eval/exp17_3_gen_conti/test_20260408_163010/gen_imgs/de_nuke --gt_dir data/preprocessed_data/de_nuke/imgs --output_dir outputs_eval/exp17_3_gen_conti/test_20260408_163010/gen_compared_videos/de_nuke --max_duration 10        ``
    ``    python frames_to_video.py --img_dir outputs_eval/exp17_3_gen_conti/test_20260408_163010/gen_imgs/de_ancient --gt_dir data/preprocessed_data/de_ancient/imgs --output_dir outputs_eval/exp17_3_gen_conti/test_20260408_163010/gen_compared_videos/de_ancient --max_duration 10        ``


### exp17_4
- exp17_2

- train_shared_llm_tail_only: True
- shared_llm_tail_num_layers: 2
- shared_llm_tail_lr: 1.0e-5

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29522 train_csgo.py --csgo_config csgo_configs/exp17_4.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp17_4 --num_train_epochs 100 --per_device_train_batch_size 8 --per_device_eval_batch_size 8 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```
**eval_csgo_loc.py** : step=
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp17_4_loc.yaml      ```
**eval_csgo.py** : step=
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp17_4_gen.yaml      ```
    **benchmark_csgo.py**
**continuous gen**  : step=
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp17_4_gen_conti.yaml      ```
    **benchmark_csgo.py**
    **frames to video**

### exp17_4_dust2
- exp17_4

- dust2

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=3 torchrun --nproc_per_node=1 --master_port=29522 train_csgo.py --csgo_config csgo_configs/exp17_4_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp17_4_dust2 --num_train_epochs 100 --per_device_train_batch_size 8 --per_device_eval_batch_size 8 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```
**eval_csgo_loc.py** : step=4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp17_4_dust2_loc.yaml      ```
**eval_csgo.py** : step=4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp17_4_dust2_gen.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_4_dust2_gen/test_20260420_222815/gen_imgs/de_dust2 --all --batch_size 8       ``
**continuous gen**  : step=4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp17_4_dust2_gen_conti.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_4_dust2_gen_conti/test_20260420_222819/gen_imgs/de_dust2 --all --batch_size 8       ``
    **frames to video**

### exp17_4_1_dust2
- exp17_4_dust2

- llm.layers[-6:]

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29522 train_csgo.py --csgo_config csgo_configs/exp17_4_1_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp17_4_1_dust2 --num_train_epochs 100 --per_device_train_batch_size 8 --per_device_eval_batch_size 8 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```
**eval_csgo_loc.py** 67: step=2000 4000 8000    65: 8000 4000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp17_4_1_dust2_loc.yaml      ```
**eval_csgo_v1.py** 67: step=8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_v1.py --csgo_config csgo_configs/test/exp17_4_1_dust2_gen.yaml      ```
    **eval_csgo.py** 67: step=2000 4000     65: 8000 4000
    ```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp17_4_1_dust2_gen.yaml      ```
    **benchmark_csgo_v1.py after eval_csgo.py**  67:4000     65: 8000 test_20260429_193200 4000 test_20260430_144005
        ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_4_1_dust2_gen/test_20260430_144005/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2       ``
    **benchmark_csgo.py** 67: 4000 8000     65: 8000 test_20260429_193200 4000 test_20260430_144005
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_4_1_dust2_gen/test_20260430_144005/gen_imgs/de_dust2 --all --batch_size 8       ``
**eval_csgo_v1_conti.py** 67: step=8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_v1_conti.py --csgo_config csgo_configs/test/exp17_4_1_dust2_gen_conti.yaml      ```
    **continuous gen**  67: step=2000 4000    65: 8000 4000
    ```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp17_4_1_dust2_gen_conti.yaml      ```
    **benchmark_csgo_v1_conti.py after eval_csgo.py** 67: 4000 test_20260423_220729 8000 test_20260427_180108     65:8000 test_20260429_193201 4000 test_20260430_144007
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_4_1_dust2_gen_conti/test_20260430_144007/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2 --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224       ``
    **benchmark_csgo.py** 67: 4000 8000     65:8000 test_20260429_193201 4000 test_20260430_144007
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_4_1_dust2_gen_conti/test_20260430_144007/gen_imgs/de_dust2 --all --batch_size 8       ``
    **frames to video**

### exp17_5_dust2
- exp17_2_dust2 + independent loc-aware REPA loss
- teacher: exp14_dust2_loc checkpoint-7800
- student feature: current loc_aux path after action_dit_projector, FPS prefix tokens only
- is_loc_repa_loss: True
- alpha_loc_repa_loss: 0.1
- loc_repa_feature_type: action_prefix_tokens
- loc_repa_loss_type: cosine
- loc_repa_timestep_weight: linear_1m_sigma
- dust2

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 --master_port=29523 train_csgo.py --csgo_config csgo_configs/exp17_5_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp17_5_dust2 --num_train_epochs 100 --per_device_train_batch_size 8 --per_device_eval_batch_size 8 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```
**eval_csgo_loc.py** : step=2000 4000 6000 8000
```    CUDA_VISIBLE_DEVICES=1 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp17_5_dust2_loc.yaml      ```
**eval_csgo.py** : step=2000 4000 6000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp17_5_dust2_gen.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_5_dust2_gen/test_20260420_161211/gen_imgs/de_dust2 --all --batch_size 8       ``
**continuous gen**  : step=2000 4000 6000 8000
```    CUDA_VISIBLE_DEVICES=1 python eval_csgo.py --csgo_config csgo_configs/test/exp17_5_dust2_gen_conti.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_5_dust2_gen_conti/test_20260420_161236/gen_imgs/de_dust2 --all --batch_size 8       ``
    **frames to video**
    ``    python frames_to_video.py --img_dir outputs_eval/exp17_5_dust2_gen_conti/test_/gen_imgs/de_dust2 --gt_dir data/preprocessed_data/de_dust2/imgs --output_dir outputs_eval/exp17_5_dust2_gen_conti/test_/gen_compared_videos/de_dust2 --max_duration 10        ``

### exp17_6_dust2
- exp17_5_dust2 + train_shared_llm_tail_only
- teacher: exp14_dust2_loc checkpoint-7800
- student feature: current loc_aux path after action_dit_projector, FPS prefix tokens only
- is_loc_repa_loss: True
- alpha_loc_repa_loss: 0.1
- loc_repa_feature_type: action_prefix_tokens
- loc_repa_loss_type: cosine
- loc_repa_timestep_weight: linear_1m_sigma
- train_shared_llm_tail_only: True
- shared_llm_tail_num_layers: 2
- shared_llm_tail_lr: 1.0e-5
- dust2

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29524 train_csgo.py --csgo_config csgo_configs/exp17_6_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp17_6_dust2 --num_train_epochs 100 --per_device_train_batch_size 8 --per_device_eval_batch_size 8 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```
**eval_csgo_loc.py** : step=2000 4000 8000 6000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp17_6_dust2_loc.yaml      ```
**eval_csgo.py** : step=2000 4000 8000 6000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp17_6_dust2_gen.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_6_dust2_gen/test_20260420_161122/gen_imgs/de_dust2 --all --batch_size 8       ``
**continuous gen**  : step=2000 4000 8000 6000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp17_6_dust2_gen_conti.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_6_dust2_gen_conti/test_20260420_161123/gen_imgs/de_dust2 --all --batch_size 8       ``
    **frames to video**
    ``    python frames_to_video.py --img_dir outputs_eval/exp17_6_dust2_gen_conti/test_/gen_imgs/de_dust2 --gt_dir data/preprocessed_data/de_dust2/imgs --output_dir outputs_eval/exp17_6_dust2_gen_conti/test_/gen_compared_videos/de_dust2 --max_duration 10        ``

### exp17_6_1_dust2
- exp17_6_dust2 + deeper shared LLM tail
- teacher: exp14_dust2_loc checkpoint-7800
- student feature: current loc_aux path after action_dit_projector, FPS prefix tokens only
- is_loc_repa_loss: True
- alpha_loc_repa_loss: 0.1
- loc_repa_feature_type: action_prefix_tokens
- loc_repa_loss_type: cosine
- loc_repa_timestep_weight: linear_1m_sigma
- train_shared_llm_tail_only: True
- shared_llm_tail_num_layers: 6
- shared_llm_tail_lr: 1.0e-5
- purpose: compare 6-layer shared tail full finetune against exp17_6_dust2 2-layer shared tail
- dust2

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29525 train_csgo.py --csgo_config csgo_configs/exp17_6_1_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp17_6_1_dust2 --num_train_epochs 100 --per_device_train_batch_size 8 --per_device_eval_batch_size 8 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```
**eval_csgo_loc.py** : step=4000 2000 6000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp17_6_1_dust2_loc.yaml      ```
**eval_csgo.py** : step=4000 2000 6000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp17_6_1_dust2_gen.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_6_1_dust2_gen/test_20260423_140416/gen_imgs/de_dust2 --all --batch_size 8       ``
**continuous gen**  : step=4000 2000 6000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp17_6_1_dust2_gen_conti.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_6_1_dust2_gen_conti/test_20260423_140417/gen_imgs/de_dust2 --all --batch_size 8       ``
    **frames to video**
    ``    python frames_to_video.py --img_dir outputs_eval/exp17_6_1_dust2_gen_conti/test_/gen_imgs/de_dust2 --gt_dir data/preprocessed_data/de_dust2/imgs --output_dir outputs_eval/exp17_6_1_dust2_gen_conti/test_/gen_compared_videos/de_dust2 --max_duration 10        ``

### exp17_6_2_dust2 todo
- exp17_6_dust2 + 12-layer shared LLM tail with lora_only
- teacher: exp14_dust2_loc checkpoint-7800
- student feature: current loc_aux path after action_dit_projector, FPS prefix tokens only
- is_loc_repa_loss: True
- alpha_loc_repa_loss: 0.1
- loc_repa_feature_type: action_prefix_tokens
- loc_repa_loss_type: cosine
- loc_repa_timestep_weight: linear_1m_sigma
- train_shared_llm_tail_only: True
- shared_llm_tail_num_layers: 12
- shared_llm_tail_lr: 1.0e-5
- shared_llm_tail_lora_enabled: True
- shared_llm_tail_lora_mode: lora_only
- shared_llm_tail_lora_r: 16
- shared_llm_tail_lora_alpha: 32
- shared_llm_tail_lora_dropout: 0.05
- shared_llm_tail_lora_lr: 1.0e-4
- purpose: resource-constrained deeper shared tail alternative; not a pure 6-layer vs 12-layer depth comparison
- dust2

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29526 train_csgo.py --csgo_config csgo_configs/exp17_6_2_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp17_6_2_dust2 --num_train_epochs 100 --per_device_train_batch_size 8 --per_device_eval_batch_size 8 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```
**eval_csgo_loc.py** : step=
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp17_6_2_dust2_loc.yaml      ```
**eval_csgo.py** : step=
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp17_6_2_dust2_gen.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_6_2_dust2_gen/test_/gen_imgs/de_dust2 --all --batch_size 8       ``
**continuous gen**  : step=
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp17_6_2_dust2_gen_conti.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_6_2_dust2_gen_conti/test_/gen_imgs/de_dust2 --all --batch_size 8       ``
    **frames to video**
    ``    python frames_to_video.py --img_dir outputs_eval/exp17_6_2_dust2_gen_conti/test_/gen_imgs/de_dust2 --gt_dir data/preprocessed_data/de_dust2/imgs --output_dir outputs_eval/exp17_6_2_dust2_gen_conti/test_/gen_compared_videos/de_dust2 --max_duration 10        ``

### exp17_7_dust2
- exp17_2_dust2 + traditional REPA
- teacher: DINOv2 base on clean target image
- teacher input size: 224
- student feature: Sana DiT block index 6 hidden states
- align type: patch_wise
- repa projector: three-layer MLP with SiLU
- repa_detach_condition: True
- is_repa_loss: True
- alpha_repa_loss: 0.5
- is_loc_aux_loss: False
- purpose: verify the standard REPA main branch before aux_loc / teacher / shared-tail ablations
- dust2

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 --master_port=29527 train_csgo.py --csgo_config csgo_configs/exp17_7_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp17_7_dust2 --num_train_epochs 100 --per_device_train_batch_size 8 --per_device_eval_batch_size 8 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```
**eval_csgo_loc.py** : step=4000 2000 6000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp17_7_dust2_loc.yaml      ```
**eval_csgo.py** : step=4000 2000 6000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp17_7_dust2_gen.yaml      ```
    **benchmark_csgo.py** 4000 2000 6000 8000
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_7_dust2_gen/test_20260423_220713/gen_imgs/de_dust2 --all --batch_size 8       ``
**continuous gen**  : step=4000 2000 6000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp17_7_dust2_gen_conti.yaml      ```
    **benchmark_csgo.py** 4000 2000 6000 8000
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_7_dust2_gen_conti/test_20260423_140351/gen_imgs/de_dust2 --all --batch_size 8       ``
    **frames to video**
    ``    python frames_to_video.py --img_dir outputs_eval/exp17_7_dust2_gen_conti/test_/gen_imgs/de_dust2 --gt_dir data/preprocessed_data/de_dust2/imgs --output_dir outputs_eval/exp17_7_dust2_gen_conti/test_/gen_compared_videos/de_dust2 --max_duration 10        ``
**eval_csgo.py** : step=8000 4000
``` python eval_csgo.py --csgo_config csgo_configs/test/exp17_7_dust2_gen.yaml ```
    **benchmark_csgo_v1.py after eval_csgo.py** 8000 4000
    ```  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_7_dust2_gen/test_20260615_182251/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2  ```
**continuous gen** : step=8000 4000
``` python eval_csgo.py --csgo_config csgo_configs/test/exp17_7_dust2_gen_conti.yaml ```
    **benchmark_csgo_v1_conti.py after eval_csgo.py** 8000 4000
    ```  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_7_dust2_gen_conti/test_20260615_182254/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2 --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224  ```

### exp17_8_dust2
- exp17_7_dust2 + aux_loc
- teacher: DINOv2 base on clean target image
- teacher input size: 224
- student feature: Sana DiT block index 6 hidden states
- align type: patch_wise
- repa projector: three-layer MLP with SiLU
- repa_detach_condition: True
- is_repa_loss: True
- alpha_repa_loss: 0.5
- is_loc_aux_loss: True
- purpose: test whether traditional REPA and aux_loc are complementary
- dust2

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 --master_port=29528 train_csgo.py --csgo_config csgo_configs/exp17_8_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp17_8_dust2 --num_train_epochs 100 --per_device_train_batch_size 8 --per_device_eval_batch_size 8 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```
**eval_csgo_loc.py** : step=
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp17_8_dust2_loc.yaml      ```
**eval_csgo.py** : step=
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp17_8_dust2_gen.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_8_dust2_gen/test_/gen_imgs/de_dust2 --all --batch_size 8       ``
**continuous gen**  : step=
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp17_8_dust2_gen_conti.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_8_dust2_gen_conti/test_/gen_imgs/de_dust2 --all --batch_size 8       ``
    **frames to video**
    ``    python frames_to_video.py --img_dir outputs_eval/exp17_8_dust2_gen_conti/test_/gen_imgs/de_dust2 --gt_dir data/preprocessed_data/de_dust2/imgs --output_dir outputs_eval/exp17_8_dust2_gen_conti/test_/gen_compared_videos/de_dust2 --max_duration 10        ``

### exp17_9_dust2
- exp17_2_dust2 + traditional REPA
- teacher: frozen UniLIP vision branch on clean target image
- teacher path: vision_tower + multi_modal_projector copied from current UniLIP model
- teacher input size: 448
- teacher hidden size: 896
- student feature: Sana DiT block index 8 hidden states
- align type: patch_wise
- repa projector: three-layer MLP with SiLU
- repa_detach_condition: True
- is_repa_loss: True
- alpha_repa_loss: 0.5
- is_loc_aux_loss: False
- purpose: verify whether domain-specific UniLIP vision teacher is stronger than DINOv2 for traditional REPA
- dust2

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29529 train_csgo.py --csgo_config csgo_configs/exp17_9_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp17_9_dust2 --num_train_epochs 100 --per_device_train_batch_size 8 --per_device_eval_batch_size 8 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```
**eval_csgo_loc.py** : step=4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp17_9_dust2_loc.yaml      ```
**eval_csgo.py** : step=4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp17_9_dust2_gen.yaml      ```
    **benchmark_csgo.py** 4000 8000
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_9_dust2_gen/test_20260430_234303/gen_imgs/de_dust2 --all --batch_size 8       ``
    **benchmark_csgo_v1.py after eval_csgo.py**  4000 8000
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_9_dust2_gen/test_20260430_234303/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2       ``
**continuous gen**  : step=4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp17_9_dust2_gen_conti.yaml      ```
    **benchmark_csgo.py** 4000 8000
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_9_dust2_gen_conti/test_20260430_234306/gen_imgs/de_dust2 --all --batch_size 8       ``
    **benchmark_csgo_v1_conti.py after eval_csgo.py** 4000 8000
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_9_dust2_gen_conti/test_20260430_234306/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2 --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224       ``
    **frames to video**
    ``    python frames_to_video.py --img_dir outputs_eval/exp17_9_dust2_gen_conti/test_/gen_imgs/de_dust2 --gt_dir data/preprocessed_data/de_dust2/imgs --output_dir outputs_eval/exp17_9_dust2_gen_conti/test_/gen_compared_videos/de_dust2 --max_duration 10        ``

### exp17_10_dust2
- exp17_9_dust2 + aux_loc
- teacher: frozen UniLIP vision branch on clean target image
- teacher path: vision_tower + multi_modal_projector copied from current UniLIP model
- teacher input size: 448
- teacher hidden size: 896
- student feature: Sana DiT block index 8 hidden states
- align type: patch_wise
- repa projector: three-layer MLP with SiLU
- repa_detach_condition: True
- is_repa_loss: True
- alpha_repa_loss: 0.5
- is_loc_aux_loss: True
- purpose: test whether UniLIP vision teacher and aux_loc are complementary in traditional REPA
- dust2

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 --master_port=29530 train_csgo.py --csgo_config csgo_configs/exp17_10_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp17_10_dust2 --num_train_epochs 100 --per_device_train_batch_size 8 --per_device_eval_batch_size 8 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```
**eval_csgo_loc.py** : step=
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp17_10_dust2_loc.yaml      ```
**eval_csgo.py** : step=
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp17_10_dust2_gen.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_10_dust2_gen/test_/gen_imgs/de_dust2 --all --batch_size 8       ``
**continuous gen**  : step=
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp17_10_dust2_gen_conti.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_10_dust2_gen_conti/test_/gen_imgs/de_dust2 --all --batch_size 8       ``
    **frames to video**
    ``    python frames_to_video.py --img_dir outputs_eval/exp17_10_dust2_gen_conti/test_/gen_imgs/de_dust2 --gt_dir data/preprocessed_data/de_dust2/imgs --output_dir outputs_eval/exp17_10_dust2_gen_conti/test_/gen_compared_videos/de_dust2 --max_duration 10        ``

### exp17_11_dust2
- exp17_2_dust2 + iREPA baseline
- teacher: DINOv2 base on clean target image
- teacher input size: 224
- teacher hidden size: 768
- student feature: Sana DiT block index 8 hidden states
- align type: patch_wise
- repa projector: conv + spatial norm
- repa_projector_type: `conv_spatialnorm`
- repa_use_spatial_norm: True
- repa_conv_kernel_size: 3
- repa_spatial_norm_gamma: 1.0
- repa_detach_condition: True
- is_repa_loss: True
- alpha_repa_loss: 0.5
- is_loc_aux_loss: False
- purpose: verify whether iREPA can directly replace classical REPA as the main method
- dust2

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29531 train_csgo.py --csgo_config csgo_configs/exp17_11_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp17_11_dust2 --num_train_epochs 100 --per_device_train_batch_size 8 --per_device_eval_batch_size 8 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```
**eval_csgo_loc.py** : step=4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp17_11_dust2_loc.yaml      ```
**eval_csgo.py** : step=4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp17_11_dust2_gen.yaml      ```
    **benchmark_csgo.py** 4000 8000
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_11_dust2_gen/test_20260430_234301/gen_imgs/de_dust2 --all --batch_size 8       ``
    **benchmark_csgo_v1.py after eval_csgo.py**  4000 8000
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_11_dust2_gen/test_20260430_234301/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2       ``
**continuous gen**  : step=4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp17_11_dust2_gen_conti.yaml      ```
    **benchmark_csgo.py** 4000 8000
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_11_dust2_gen_conti/test_20260430_234300/gen_imgs/de_dust2 --all --batch_size 8       ``
    **benchmark_csgo_v1_conti.py after eval_csgo.py** 4000 8000
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp17_11_dust2_gen_conti/test_20260430_234300/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2 --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224       ``
    **frames to video**
    ``    python frames_to_video.py --img_dir outputs_eval/exp17_11_dust2_gen_conti/test_/gen_imgs/de_dust2 --gt_dir data/preprocessed_data/de_dust2/imgs --output_dir outputs_eval/exp17_11_dust2_gen_conti/test_/gen_compared_videos/de_dust2 --max_duration 10        ``

### exp18
- exp17_2 + warm-start joint training
- base & loc_head init from exp14_loc checkpoint-14040
- gen_head init from exp14_gen checkpoint-14040
- is_multi_task_balanced: True
- alpha_loc_loss: 2
- alpha_loc schedule steps: [0, 10000, 18000, 28000]
- alpha_loc schedule values: [2.0, 5.0, 10.0, 20.0]
- is_loc_aux_loss: True
- alpha_loc_aux schedule steps: [0, 3000, 4000, 5000, 10000]
- alpha_loc_aux schedule values: [0.0, 1.0, 2.0, 5.0, 10.0]
- use_pi05_action_dit: True
- is_action_dit_dense_timestep: True
- is_action_dit_projector: True
- action_dit_projector_lr: 0.0005
- action_dit_lr: 0.0001
- img_size: 448
- is_lora: False
- joint stage train epochs=70

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29521 train_csgo.py --csgo_config csgo_configs/exp18.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp18 --num_train_epochs 70 --per_device_train_batch_size 8 --per_device_eval_batch_size 8 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 4000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```
**eval_csgo_loc.py** 4000 8000 12000 16000 20000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp18_loc.yaml      ```
**eval_csgo.py** 4000 8000 12000  16000 20000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp18_gen.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp18_gen/test_20260413_235240/gen_imgs/de_dust2 --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp18_gen/test_20260413_235240/gen_imgs/de_nuke --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp18_gen/test_20260413_235240/gen_imgs/de_ancient --all --batch_size 8       ``
**continuous gen** 4000 8000 12000 16000 20000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp18_gen_conti.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp18_gen_conti/test_20260413_235244/gen_imgs/de_dust2 --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp18_gen_conti/test_20260413_235244/gen_imgs/de_nuke --all --batch_size 8       ``
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp18_gen_conti/test_20260413_235244/gen_imgs/de_ancient --all --batch_size 8       ``
    **frames to video**
    ``    python frames_to_video.py --img_dir outputs_eval/exp18_gen_conti/test_20260411_152913/gen_imgs/de_dust2 --gt_dir data/preprocessed_data/de_dust2/imgs --output_dir outputs_eval/exp18_gen_conti/test_20260411_152913/gen_compared_videos/de_dust2 --max_duration 10        ``
    ``    python frames_to_video.py --img_dir outputs_eval/exp18_gen_conti/test_20260411_152913/gen_imgs/de_nuke --gt_dir data/preprocessed_data/de_nuke/imgs --output_dir outputs_eval/exp18_gen_conti/test_20260411_152913/gen_compared_videos/de_nuke --max_duration 10        ``
    ``    python frames_to_video.py --img_dir outputs_eval/exp18_gen_conti/test_20260411_152913/gen_imgs/de_ancient --gt_dir data/preprocessed_data/de_ancient/imgs --output_dir outputs_eval/exp18_gen_conti/test_20260411_152913/gen_compared_videos/de_ancient --max_duration 10        ``

### exp18_dust2
- exp18

- dust2

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 --master_port=29521 train_csgo.py --csgo_config csgo_configs/exp18_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp18_dust2 --num_train_epochs 70 --per_device_train_batch_size 8 --per_device_eval_batch_size 8 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 4000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```
**eval_csgo_loc.py** : step=4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp18_dust2_loc.yaml      ```
**eval_csgo.py** : step=4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp18_dust2_gen.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp18_dust2_gen/test_20260421_001714/gen_imgs/de_dust2 --all --batch_size 8       ``
**continuous gen**  : step=4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp18_dust2_gen_conti.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp18_dust2_gen_conti/test_20260421_001719/gen_imgs/de_dust2 --all --batch_size 8       ``
    **frames to video**
    ``    python frames_to_video.py --img_dir outputs_eval/exp18_dust2_gen_conti/test_20260417_012752/gen_imgs/de_dust2 --gt_dir data/preprocessed_data/de_dust2/imgs --output_dir outputs_eval/exp18_dust2_gen_conti/test_20260417_012752/gen_compared_videos/de_dust2 --max_duration 10        ``

### exp18_1_dust2
- exp18_dust2

- gen_init = exp14_1_dust2_gen/checkpoint-8000
- lr = 5e-5
- action_dit_projector_lr: 0.0001
- action_dit_lr: 0.00005

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 --master_port=29521 train_csgo.py --csgo_config csgo_configs/exp18_1_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp18_1_dust2 --num_train_epochs 70 --per_device_train_batch_size 8 --per_device_eval_batch_size 8 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 3 --learning_rate 5e-5 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```
**eval_csgo_loc.py** : step=4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp18_1_dust2_loc.yaml      ```
**eval_csgo.py** : step=4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp18_1_dust2_gen.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp18_1_dust2_gen/test_20260426_155110/gen_imgs/de_dust2 --all --batch_size 8       ``
**continuous gen**  : step=4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp18_1_dust2_gen_conti.yaml      ```
    **benchmark_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp18_1_dust2_gen_conti/test_20260426_155111/gen_imgs/de_dust2 --all --batch_size 8       ``
    **frames to video**

## exp24_dust2
- exp17_7_dust2 checkpoint-8000 warm-start
- 224 input + short instruction
- traditional REPA retained from exp17_7_dust2
- teacher: DINOv2 base on clean target image
- teacher input size: 224
- teacher hidden size: 768
- student feature: Sana DiT block index 6 hidden states
- align type: patch_wise
- repa projector: three-layer MLP with SiLU
- repa_detach_condition: True
- is_repa_loss: True
- alpha_repa_loss: 0.5
- combined aux_loc from exp23_dust2
- is_aux_loc_combined_em_unc_loss: True
- aux_loc_combined_num_samples: 2
- aux_loc_combined_candidate_tau: 1.0
- aux_loc_combined_unc_tau: 1.0
- aux_loc_combined_unc_min_weight: 0.05
- is_loc_aux_loss: True
- alpha_loc_aux schedule steps: [0, 3000, 4000, 5000, 10000]
- alpha_loc_aux schedule values: [0.0, 1.0, 2.0, 5.0, 10.0]
- alpha_loc schedule steps: [0, 10000, 18000, 28000]
- alpha_loc schedule values: [2.0, 5.0, 10.0, 20.0]
- img_size: 224
- use_short_instruction: True
- resume_ckpt_path: outputs/csgo_1b/exp17_7_dust2/checkpoint-8000/model.safetensors
- purpose: continue the traditional REPA mainline with 224 inputs, short prompts, and exp23 combined aux_loc
- dust2

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=0,2 torchrun --nproc_per_node=2 --master_port=29532 train_csgo.py --csgo_config csgo_configs/exp24_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp24_dust2 --num_train_epochs 100 --per_device_train_batch_size 4 --per_device_eval_batch_size 4 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 1000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```
**eval_csgo_loc.py** : step=4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp24_dust2_loc.yaml      ```
**eval_csgo.py** : step=4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp24_dust2_gen.yaml      ```
    **benchmark_csgo_v1.py after eval_csgo.py** 4000 8000
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp24_dust2_gen/test_20260512_220224/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2       ``
**continuous gen**  : step=4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp24_dust2_gen_conti.yaml      ```
    **benchmark_csgo_v1_conti.py after eval_csgo.py** 4000 8000
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp24_dust2_gen_conti/test_20260512_220229/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2 --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224       ``

## exp25_dust2
- exp24_dust2 + bidirectional alternating auxiliary consistency
- keep all exp24_dust2 losses and REPA settings
- keep combined aux_loc from exp23_dust2
- new aux_gen_loss:
  - loc branch predicts loc_x0_hat pose
  - loc_x0_hat is injected into gen condition through a differentiable pose_token_mlp (这里有个风险点，用两层mlp替代整个llm+connector有些夸大了，应该是替换输入llm之前的input_embeds更合理)
  - gen head computes a generation flow loss
  - gen head is frozen on this path, so aux_gen_loss updates only loc head
- alternating auxiliary schedule:
  - even step: aux_loc on, aux_gen off
  - odd step: aux_loc off, aux_gen on
- alpha_gen_aux schedule steps: [0, 3000, 4000, 5000, 10000]
- alpha_gen_aux schedule values: [0.0, 1.0, 2.0, 5.0, 10.0]
- aux_gen_pose_condition_type: pose_token_mlp
- aux_gen_pose_condition_mode: delta_from_gt
- aux_gen_freeze_gen_head: True
- aux_gen_update_scope: loc_head_only
- aux_gen_pose_projector_trainable: False
- aux_gen_pose_injection_scale: 1.0
- purpose: test whether loc->gen reverse auxiliary supervision improves localization-side learning while alternating with gen->loc aux_loc to avoid same-step auxiliary conflict
- dust2

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29533 train_csgo.py --csgo_config csgo_configs/exp25_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp25_dust2 --num_train_epochs 100 --per_device_train_batch_size 4 --per_device_eval_batch_size 4 --gradient_accumulation_steps 32 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```
**eval_csgo_loc.py** : step=4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp25_dust2_loc.yaml      ```
**eval_csgo.py** : step=4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp25_dust2_gen.yaml      ```
    **benchmark_csgo_v1.py after eval_csgo.py** 4000 8000
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp25_dust2_gen/test_20260512_163656/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2       ``
**continuous gen**  : step=4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp25_dust2_gen_conti.yaml      ```
    **benchmark_csgo_v1_conti.py after eval_csgo.py** 4000 8000
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp25_dust2_gen_conti/test_20260512_163659/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2 --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224       ``

## exp26_dust2
- exp17_2_2_dust2 as the base
- add exp23_dust2 combined aux-loc loss
- combined aux-loc = EM-inspired candidate responsibility + uncertainty-gated residual consistency
- is_aux_loc_combined_em_unc_loss: True
- aux_loc_combined_num_samples: 2
- aux_loc_combined_candidate_tau: 1.0
- aux_loc_combined_unc_metric: `residual_l1_normed`
- aux_loc_combined_unc_tau: 1.0
- aux_loc_combined_unc_min_weight: 0.05
- aux_loc_combined_share_loc_noise: True
- aux_loc_combined_unc_eps: 1.0e-6
- keep exp17_2_2 delayed aux-loc schedule
- alpha_loc_aux schedule steps: [0, 6000]
- alpha_loc_aux schedule values: [0.0, 2.0]
- img_size: 224
- use_short_instruction: True
- start from original UniLIP-1B weights
- no resume_ckpt_path / base_init_ckpt_path / gen_init_ckpt_path / loc_init_ckpt_path
- no REPA
- no aux_gen
- purpose: clean control for 224 input + short prompt + combined aux-loc without exp24/25 warm-start, REPA, or aux_gen confounds
- dust2

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29534 train_csgo.py --csgo_config csgo_configs/exp26_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp26_dust2 --num_train_epochs 100 --per_device_train_batch_size 4 --per_device_eval_batch_size 4 --gradient_accumulation_steps 32 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```
**eval_csgo_loc.py** : step=4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp26_dust2_loc.yaml      ```
**eval_csgo.py** : step=4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp26_dust2_gen.yaml      ```
    **benchmark_csgo_v1.py after eval_csgo.py** 8000 4000
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp26_dust2_gen/test_20260515_131220/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2       ``
**continuous gen**  : step=4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp26_dust2_gen_conti.yaml      ```
    **benchmark_csgo_v1_conti.py after eval_csgo.py** 8000 4000
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp26_dust2_gen_conti/test_20260515_131224/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2 --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224       ``

## exp26_1_dust2
- exp26_dust2 + low-noise-only aux-loc timestep gate
- keep exp26_dust2 combined aux-loc loss
- combined aux-loc = EM-inspired candidate responsibility + uncertainty-gated residual consistency
- is_aux_loc_combined_em_unc_loss: True
- aux_loc_combined_num_samples: 2
- aux_loc_combined_candidate_tau: 1.0
- aux_loc_combined_unc_metric: `residual_l1_normed`
- aux_loc_combined_unc_tau: 1.0
- aux_loc_combined_unc_min_weight: 0.05
- aux_loc_combined_share_loc_noise: True
- aux_loc_combined_unc_eps: 1.0e-6
- aux_loc_timestep_weight_type: `low_noise_only`
- aux_loc_low_noise_sigma_max: 0.45
- aux_loc_timestep_weight_renorm: `active_mean`
- effect: remove the old continuous `1-sigma` aux-loc weighting and only keep candidates with `sigma <= 0.45`
- if no candidate is active for a sample, that sample contributes zero aux-loc loss and is excluded from active mean
- keep exp26 delayed aux-loc schedule
- alpha_loc_aux schedule steps: [0, 6000]
- alpha_loc_aux schedule values: [0.0, 2.0]
- img_size: 224
- use_short_instruction: True
- start from original UniLIP-1B weights
- no resume_ckpt_path / base_init_ckpt_path / gen_init_ckpt_path / loc_init_ckpt_path
- no REPA
- no aux_gen
- purpose: test whether pose-level aux_loc should only supervise generation when the generated image is already in a low-noise, near-clean timestep
- dust2

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29539 train_csgo.py --csgo_config csgo_configs/exp26_1_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp26_1_dust2 --num_train_epochs 100 --per_device_train_batch_size 4 --per_device_eval_batch_size 4 --gradient_accumulation_steps 32 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```
**eval_csgo_loc.py** : step=4000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp26_1_dust2_loc.yaml      ```
**eval_csgo.py** : step=4000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp26_1_dust2_gen.yaml      ```
    **benchmark_csgo_v1.py after eval_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp26_1_dust2_gen/test_20260521_003159/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2       ``
**continuous gen**  : step=4000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp26_1_dust2_gen_conti.yaml      ```
    **benchmark_csgo_v1_conti.py after eval_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp26_1_dust2_gen_conti/test_20260521_003201/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2 --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224       ``

## exp26_2_dust2
- exp26_dust2 + exponential low-noise-biased aux-loc timestep weighting
- keep exp26_dust2 combined aux-loc loss
- combined aux-loc = EM-inspired candidate responsibility + uncertainty-gated residual consistency
- is_aux_loc_combined_em_unc_loss: True
- aux_loc_combined_num_samples: 2
- aux_loc_combined_candidate_tau: 1.0
- aux_loc_combined_unc_metric: `residual_l1_normed`
- aux_loc_combined_unc_tau: 1.0
- aux_loc_combined_unc_min_weight: 0.05
- aux_loc_combined_share_loc_noise: True
- aux_loc_combined_unc_eps: 1.0e-6
- aux_loc_timestep_weight_type: `exp_sigma`
- aux_loc_exp_weight_lambda: 5.0
- aux_loc_timestep_weight_renorm: `none`
- effect: replace the old `1-sigma` aux-loc weighting with `exp(-5*sigma)`, keeping all candidates active but strongly downweighting high-noise timesteps
- keep exp26 delayed aux-loc schedule
- alpha_loc_aux schedule steps: [0, 6000]
- alpha_loc_aux schedule values: [0.0, 2.0]
- img_size: 224
- use_short_instruction: True
- start from original UniLIP-1B weights
- no resume_ckpt_path / base_init_ckpt_path / gen_init_ckpt_path / loc_init_ckpt_path
- no REPA
- no aux_gen
- purpose: test whether a continuous low-noise bias keeps useful weak high-noise supervision while avoiding the hard gate sparsity of exp26_1_dust2
- dust2

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29540 train_csgo.py --csgo_config csgo_configs/exp26_2_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp26_2_dust2 --num_train_epochs 100 --per_device_train_batch_size 4 --per_device_eval_batch_size 4 --gradient_accumulation_steps 32 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```
**eval_csgo_loc.py** : step=4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp26_2_dust2_loc.yaml      ```
**eval_csgo.py** : step=4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp26_2_dust2_gen.yaml      ```
    **benchmark_csgo_v1.py after eval_csgo.py** 8000 4000
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp26_2_dust2_gen/test_20260527_121501/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2       ``
**continuous gen**  : step=4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp26_2_dust2_gen_conti.yaml      ```
    **benchmark_csgo_v1_conti.py after eval_csgo.py** 8000 4000
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp26_2_dust2_gen_conti/test_20260527_121501/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2 --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224       ``

## exp27_dust2
- exp26_dust2 - aux_loc_loss + current-loc-head perceptual feature alignment
- close aux_loc_loss and combined aux-loc
- is_loc_aux_loss: False
- is_aux_loc_combined_em_unc_loss: False
- only use loc perception loss as the generation-side auxiliary signal
- teacher/student: current training loc_head
- teacher side is detached
- feature source: action_dit_projector FPS patch tokens
- loss type: smooth_l1
- attention weighting: False, reserved for exp27_1_dust2
- EMA teacher config is reserved but disabled
- alpha_loc_perception schedule steps: [0, 1999, 2000]
- alpha_loc_perception schedule values: [0.0, 0.0, 0.1]
- effect: step < 2000 disabled; step >= 2000 alpha=0.1
- keep exp26 img_size=224 and use_short_instruction=True
- no REPA
- no aux_gen
- purpose: verify whether feature-level perceptual alignment alone can replace pose-level aux_loc on the exp26 clean 224 + short-prompt baseline
- dust2

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=0,2 torchrun --nproc_per_node=2 --master_port=29535 train_csgo.py --csgo_config csgo_configs/exp27_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp27_dust2 --num_train_epochs 100 --per_device_train_batch_size 4 --per_device_eval_batch_size 4 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```
**eval_csgo_loc.py** : step=
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp27_dust2_loc.yaml      ```
**eval_csgo.py** : step=
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp27_dust2_gen.yaml      ```
    **benchmark_csgo_v1.py after eval_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp27_dust2_gen/test_<timestamp>/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2       ``
**continuous gen**  : step=
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp27_dust2_gen_conti.yaml      ```
    **benchmark_csgo_v1_conti.py after eval_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp27_dust2_gen_conti/test_<timestamp>/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2 --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224       ``

## exp27_1_dust2
- exp27_dust2 + action_dit attention-weighted current-loc-head perceptual loss
- close aux_loc_loss and combined aux-loc
- is_loc_aux_loss: False
- is_aux_loc_combined_em_unc_loss: False
- teacher/student: current training loc_head
- feature source: action_dit_projector FPS patch tokens
- loss type: smooth_l1
- attention weighting: True
- final attention scheme: teacher_gt + last layer + mean heads + mean_one + detach + loc_sampled
- action token construction: sample loc time/noise on gt_fps path, x_t = t * noise + (1 - t) * gt_action
- attention extraction: action token -> und patch tokens from the last action_dit self-attention layer
- implementation choice: lightweight wrapper, not hook
- alpha_loc_perception schedule steps: [0, 1999, 2000]
- alpha_loc_perception schedule values: [0.0, 0.0, 0.1]
- effect: step < 2000 disabled; step >= 2000 alpha=0.1
- keep exp26 img_size=224 and use_short_instruction=True
- no REPA
- no aux_gen
- purpose: test whether action_dit attention can focus patch-level loc perceptual supervision while keeping loss scale comparable to exp27 via mean_one normalization
- dust2

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=0,2 torchrun --nproc_per_node=2 --master_port=29536 train_csgo.py --csgo_config csgo_configs/exp27_1_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp27_1_dust2 --num_train_epochs 100 --per_device_train_batch_size 4 --per_device_eval_batch_size 4 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```
**eval_csgo_loc.py** : step=4000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp27_1_dust2_loc.yaml      ```
**eval_csgo.py** : step=4000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp27_1_dust2_gen.yaml      ```
    **benchmark_csgo_v1.py after eval_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp27_1_dust2_gen/test_20260515_134033/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2       ``
**continuous gen**  : step=4000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp27_1_dust2_gen_conti.yaml      ```
    **benchmark_csgo_v1_conti.py after eval_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp27_1_dust2_gen_conti/test_20260515_134040/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2 --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224       ``

## exp27_2_dust2
- exp27_dust2 + shallow vision_tower feature perceptual alignment
- close aux_loc_loss and combined aux-loc
- is_loc_aux_loss: False
- is_aux_loc_combined_em_unc_loss: False
- only use loc perception loss as the generation-side auxiliary signal
- teacher/student: current model vision_tower image features
- teacher side is detached
- feature source: vision_tower FPS patch tokens
- student feature: get_image_features(pred_pixels_input), shape [B, 256, D_llm]
- teacher feature: get_image_features(gen_image), shape [B, 256, D_llm]
- loss type: smooth_l1
- attention weighting: False
- EMA teacher config is reserved but disabled
- alpha_loc_perception schedule steps: [0, 1999, 2000]
- alpha_loc_perception schedule values: [0.0, 0.0, 0.1]
- effect: step < 2000 disabled; step >= 2000 alpha=0.1
- keep exp26 img_size=224 and use_short_instruction=True
- no REPA
- no aux_gen
- purpose: verify whether shallower vision_tower patch feature alignment can provide useful generation-side loc perceptual supervision without action_dit attention weighting
- dust2

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29537 train_csgo.py --csgo_config csgo_configs/exp27_2_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp27_2_dust2 --num_train_epochs 100 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```
**eval_csgo_loc.py** : step=
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp27_2_dust2_loc.yaml      ```
**eval_csgo.py** : step=
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp27_2_dust2_gen.yaml      ```
    **benchmark_csgo_v1.py after eval_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp27_2_dust2_gen/test_<timestamp>/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2       ``
**continuous gen**  : step=
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp27_2_dust2_gen_conti.yaml      ```
    **benchmark_csgo_v1_conti.py after eval_csgo.py**
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp27_2_dust2_gen_conti/test_<timestamp>/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2 --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224       ``

## exp27_3_dust2
- exp27_2_dust2 + teacher_gt action_dit attention-weighted vision_tower perceptual alignment
- close aux_loc_loss and combined aux-loc
- is_loc_aux_loss: False
- is_aux_loc_combined_em_unc_loss: False
- only use loc perception loss as the generation-side auxiliary signal
- teacher/student: current model vision_tower image features
- teacher side is detached
- feature source: vision_tower FPS patch tokens
- student feature: get_image_features(pred_pixels_input), shape [B, 256, D_llm]
- teacher feature: get_image_features(gen_image), shape [B, 256, D_llm]
- loss type: smooth_l1
- attention weighting: True
- attention source: teacher_gt
- final attention scheme: teacher_gt + last layer + mean heads + mean_one + detach + loc_sampled
- action token construction: sample loc time/noise on gt_fps path, x_t = t * noise + (1 - t) * gt_action
- attention extraction: action token -> und patch tokens from the last action_dit self-attention layer
- implementation choice: reuse lightweight wrapper, not hook
- alpha_loc_perception schedule steps: [0, 1999, 2000]
- alpha_loc_perception schedule values: [0.0, 0.0, 0.1]
- effect: step < 2000 disabled; step >= 2000 alpha=0.1
- keep exp26 img_size=224 and use_short_instruction=True
- no REPA
- no aux_gen
- purpose: test whether teacher_gt action_dit attention can focus shallow vision_tower patch feature alignment
- dust2

**train_csgo.py**
```     CUDA_VISIBLE_DEVICES=0,2 torchrun --nproc_per_node=2 --master_port=29538 train_csgo.py --csgo_config csgo_configs/exp27_3_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp27_3_dust2 --num_train_epochs 100 --per_device_train_batch_size 2 --per_device_eval_batch_size 2 --gradient_accumulation_steps 32 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True       ```
**eval_csgo_loc.py** : step=4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp27_3_dust2_loc.yaml      ```
**eval_csgo.py** : step=4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp27_3_dust2_gen.yaml      ```
    **benchmark_csgo_v1.py after eval_csgo.py** 4000 8000
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp27_3_dust2_gen/test_20260521_003154/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2       ``
**continuous gen**  : step=4000 8000
```    CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp27_3_dust2_gen_conti.yaml      ```
    **benchmark_csgo_v1_conti.py after eval_csgo.py** 4000 8000
    ``      CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp27_3_dust2_gen_conti/test_20260521_003156/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2 --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224       ``

## exp28_dust2
- exp26_dust2 + exp27_3_dust2
- keep exp26 default `linear_1m_sigma` combined aux-loc
- add exp27_3 teacher_gt action_dit attention-weighted vision_tower perceptual alignment
- combined aux-loc = EM-inspired candidate responsibility + uncertainty-gated residual consistency
- is_loc_aux_loss: True
- is_aux_loc_combined_em_unc_loss: True
- aux_loc_timestep_weight_type: `linear_1m_sigma`
- alpha_loc_aux schedule steps: [0, 6000]
- alpha_loc_aux schedule values: [0.0, 2.0]
- alpha_loc_aux behavior: linearly warms up from 0 to 2 between step 0 and 6000, then stays at 2
- is_loc_perception_loss: True
- loc_perception_feature_source: `vision_tower`
- loc_perception_loss_type: `smooth_l1`
- loc_perception_use_attention_weight: True
- loc_perception_attention_source: `teacher_gt`
- loc_perception_attention_layer: `last`
- loc_perception_attention_head_reduce: `mean`
- loc_perception_attention_normalize: `mean_one`
- loc_perception_attention_detach: True
- loc_perception_attention_action_time: `loc_sampled`
- loc_perception_timestep_weight: `linear_1m_sigma`
- alpha_loc_perception schedule steps: [0, 1999, 2000]
- alpha_loc_perception schedule values: [0.0, 0.0, 0.1]
- alpha_loc_perception behavior: step < 2000 disabled; step >= 2000 alpha=0.1
- timing summary:
  - step < 2000: aux_loc is warming up, loc_perception = 0
  - 2000 <= step < 6000: aux_loc keeps warming up, loc_perception = 0.1
  - step >= 6000: aux_loc = 2.0, loc_perception = 0.1
- img_size: 224
- use_short_instruction: True
- start from original UniLIP-1B weights
- no resume_ckpt_path / base_init_ckpt_path / gen_init_ckpt_path / loc_init_ckpt_path
- no REPA
- no aux_gen
- purpose: test whether default `linear_1m_sigma` pose-level aux-loc and attention-weighted patch feature alignment are complementary
- dust2

**train_csgo.py**
    ``` CUDA_VISIBLE_DEVICES=1,2 torchrun --nproc_per_node=2 --master_port=29541 train_csgo.py --csgo_config csgo_configs/exp28_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp28_dust2 --num_train_epochs 100 --per_device_train_batch_size 4 --per_device_eval_batch_size 4 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True ```
**eval_csgo_loc.py** : step=8000 4000
    ```  CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp28_dust2_loc.yaml  ```
**eval_csgo.py** : step=8000 4000
```  CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp28_dust2_gen.yaml  ```
    **benchmark_csgo_v1.py after eval_csgo.py**8000 4000
    ```  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp28_dust2_gen/test_20260612_031722/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2  ```
**continuous gen**  : step=8000 4000
```  CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp28_dust2_gen_conti.yaml  ```
    **benchmark_csgo_v1_conti.py after eval_csgo.py**8000 4000
    ```  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp28_dust2_gen_conti/test_20260612_031721/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2 --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224  ```

## exp28_1_dust2
- exp26_2_dust2 + exp27_3_dust2
- same as exp28_dust2 except pose-level combined aux-loc timestep weighting
- keep exp26_2 exponential low-noise-biased combined aux-loc
- add exp27_3 teacher_gt action_dit attention-weighted vision_tower perceptual alignment
- combined aux-loc = EM-inspired candidate responsibility + uncertainty-gated residual consistency
- is_loc_aux_loss: True
- is_aux_loc_combined_em_unc_loss: True
- aux_loc_timestep_weight_type: `exp_sigma`
- aux_loc_exp_weight_lambda: 5.0
- aux_loc_timestep_weight_renorm: `none`
- effect: use `exp(-5*sigma)` to keep all aux-loc candidates active while strongly downweighting high-noise timesteps
- alpha_loc_aux schedule steps: [0, 6000]
- alpha_loc_aux schedule values: [0.0, 2.0]
- alpha_loc_aux behavior: linearly warms up from 0 to 2 between step 0 and 6000, then stays at 2
- is_loc_perception_loss: True
- loc_perception_feature_source: `vision_tower`
- loc_perception_loss_type: `smooth_l1`
- loc_perception_use_attention_weight: True
- loc_perception_attention_source: `teacher_gt`
- loc_perception_attention_layer: `last`
- loc_perception_attention_head_reduce: `mean`
- loc_perception_attention_normalize: `mean_one`
- loc_perception_attention_detach: True
- loc_perception_attention_action_time: `loc_sampled`
- loc_perception_timestep_weight: `linear_1m_sigma`
- alpha_loc_perception schedule steps: [0, 1999, 2000]
- alpha_loc_perception schedule values: [0.0, 0.0, 0.1]
- alpha_loc_perception behavior: step < 2000 disabled; step >= 2000 alpha=0.1
- timing summary:
  - step < 2000: aux_loc is warming up with exp-sigma timestep weights, loc_perception = 0
  - 2000 <= step < 6000: aux_loc keeps warming up with exp-sigma timestep weights, loc_perception = 0.1
  - step >= 6000: aux_loc = 2.0 with exp-sigma timestep weights, loc_perception = 0.1
- img_size: 224
- use_short_instruction: True
- start from original UniLIP-1B weights
- no resume_ckpt_path / base_init_ckpt_path / gen_init_ckpt_path / loc_init_ckpt_path
- no REPA
- no aux_gen
- purpose: test whether the exp26_2 low-noise exponential pose-level aux-loc weighting is more stable than exp28_dust2 default `linear_1m_sigma` when combined with attention-weighted patch feature alignment
- comparison target: exp28_dust2
- dust2
**train_csgo.py**
    ``` CUDA_VISIBLE_DEVICES=1,2 torchrun --nproc_per_node=2 --master_port=29542 train_csgo.py --csgo_config csgo_configs/exp28_1_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp28_1_dust2 --num_train_epochs 100 --per_device_train_batch_size 4 --per_device_eval_batch_size 4 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True ```
**eval_csgo_loc.py** : step=8000 4000 15700 12000
```  CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp28_1_dust2_loc.yaml  ```
**eval_csgo.py** : step=8000 4000 15700 12000
    ```  CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp28_1_dust2_gen.yaml  ```
    **benchmark_csgo_v1.py after eval_csgo.py** 8000 4000 15700 12000
    ```  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp28_1_dust2_gen/test_20260619_180605/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2  ```
**continuous gen**  : step=8000 4000 15700 12000 12000
```  CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp28_1_dust2_gen_conti.yaml  ```
    **benchmark_csgo_v1_conti.py after eval_csgo.py** 8000 4000 15700
    ```  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp28_1_dust2_gen_conti/test_20260619_180603/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2 --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224  ```
    **frames to video**
    ``    python frames_to_video.py --img_dir outputs_eval/exp28_1_dust2_gen_conti/test_20260615_164140/gen_imgs/de_dust2 --gt_dir data/preprocessed_data/de_dust2/imgs --output_dir outputs_eval/exp28_1_dust2_gen_conti/test_20260615_164140/gen_compared_videos/de_dust2 --max_duration 10        ``

### exp14_3_dust2_loc
- exp28_1_dust2 single-task loc ablation
- purpose: compare against exp28_1_dust2 to test whether exp-sigma combined aux-loc and attention-weighted loc perception actually improve localization
- dataset path: `is_multi_task=True`, `is_multi_task_balanced=False`, `task_mix_ratio=1.0`
- `alpha_loc_loss=1.0`; no alpha_loc schedule
- no loc/gen interaction or auxiliary losses: `is_loc_aux_loss=False`, `is_aux_loc_combined_em_unc_loss=False`, `is_gen_aux_loss=False`, `is_loc_perception_loss=False`, `is_loc_repa_loss=False`, `is_repa_loss=False`
- trainability follows exp28_1_dust2 full-head route, not LoRA: `is_lora=False`, `llm_train_mode=frozen`, `fix_vit=True`, `fix_llm=True`
- trainable loc modules only: `action_dit_connector`, `action_dit`, `action_dit_projector`, `action_dit_norm`, `action_in_proj`, `action_out_proj`, `time_mlp_in`, `time_mlp_out`
- inactive gen head frozen: `fix_connect=True`, `fix_dit=True`, `freeze_gen_head=True`
- dust2

**train_csgo.py**
```  CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29548 train_csgo.py --csgo_config csgo_configs/exp14_3_dust2_loc.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp14_3_dust2_loc --num_train_epochs 100 --per_device_train_batch_size 32 --per_device_eval_batch_size 32 --gradient_accumulation_steps 4 --eval_strategy "no" --save_strategy "steps" --save_steps 4000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm True  ```
**eval_csgo_loc.py** : step=15700 12000
```  CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp14_3_dust2_loc_loc.yaml  ```

### exp14_3_dust2_gen
- exp28_1_dust2 single-task gen ablation
- purpose: compare against exp28_1_dust2 to test whether exp-sigma combined aux-loc and attention-weighted loc perception actually improve generation
- dataset path: `is_multi_task=True`, `is_multi_task_balanced=False`, `task_mix_ratio=0.0`
- `alpha_loc_loss=1.0`; loc loss inactive because there are no loc samples
- no loc/gen interaction or auxiliary losses: `is_loc_aux_loss=False`, `is_aux_loc_combined_em_unc_loss=False`, `is_gen_aux_loss=False`, `is_loc_perception_loss=False`, `is_loc_repa_loss=False`, `is_repa_loss=False`
- trainability follows exp28_1_dust2 full-head route, not LoRA: `is_lora=False`, `llm_train_mode=frozen`, `fix_vit=True`, `fix_llm=True`
- trainable gen modules only: `llm_connector`, `projector`, `latent_queries`, `dit`
- inactive loc head frozen with `freeze_loc_head=True`
- dust2

**train_csgo.py**
```  CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29549 train_csgo.py --csgo_config csgo_configs/exp14_3_dust2_gen.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp14_3_dust2_gen --num_train_epochs 100 --per_device_train_batch_size 32 --per_device_eval_batch_size 32 --gradient_accumulation_steps 4 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True  ```
**eval_csgo.py** : step=15700 12000
```  CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp14_3_dust2_gen_gen.yaml  ```
    **benchmark_csgo_v1.py after eval_csgo.py** 15700 12000
    ```  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp14_3_dust2_gen_gen/test_20260619_163127/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2  ```
**continuous gen** : step=15700 12000
```  CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp14_3_dust2_gen_gen_conti.yaml  ```
    **benchmark_csgo_v1_conti.py after eval_csgo.py** 15700 12000
    ```  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp14_3_dust2_gen_gen_conti/test_20260619_163138/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2 --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224  ```
    **frames to video** 15700
    ``    python frames_to_video.py --img_dir outputs_eval/exp14_3_dust2_gen_gen_conti/test_20260617_183924/gen_imgs/de_dust2 --gt_dir data/preprocessed_data/de_dust2/imgs --output_dir outputs_eval/exp14_3_dust2_gen_gen_conti/test_20260617_183924/gen_compared_videos/de_dust2 --max_duration 10        ``

## exp28_1
- exp28_1_dust2 three-map generalization
- 3maps: ['de_dust2','de_nuke','de_ancient']
- purpose: test whether exp-sigma combined aux-loc and attention-weighted loc perception generalize beyond dust2
- keep all exp28_1_dust2 loss, schedule, model, and trainability settings unchanged except train/val/test maps

**train_csgo.py**
    ``` CUDA_VISIBLE_DEVICES=2,3 torchrun --nproc_per_node=2 --master_port=29542 train_csgo.py --csgo_config csgo_configs/exp28_1.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp28_1 --num_train_epochs 100 --per_device_train_batch_size 4 --per_device_eval_batch_size 4 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True ```
**eval_csgo_loc.py** : step=
```  CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp28_1_loc.yaml  ```
**eval_csgo.py** : step=
```  CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp28_1_gen.yaml  ```
    **benchmark_csgo_v1.py after eval_csgo.py**
    ```  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp28_1_gen//gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2  ```
**continuous gen**  : step=
```  CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp28_1_gen_conti.yaml  ```
    **benchmark_csgo_v1_conti.py after eval_csgo.py**
    ```  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp28_1_gen_conti//gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2 --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224  ```
    **frames to video**
    ``    python frames_to_video.py --img_dir outputs_eval/exp28_1_gen_conti//gen_imgs/de_dust2 --gt_dir data/preprocessed_data/de_dust2/imgs --output_dir outputs_eval/exp28_1_gen_conti//gen_compared_videos/de_dust2 --max_duration 10        ``

### exp14_3_gen
- exp14_3_dust2_gen three-map generalization
- 3maps: ['de_dust2','de_nuke','de_ancient']
- purpose: gen-only decoupled control for exp28_1; test whether aux_loc_loss and loc_perception_loss improve generation on multiple maps
- only generation samples: `is_multi_task_balanced=False`, `task_mix_ratio=0.0`
- no loc/gen interaction or auxiliary losses: `is_loc_aux_loss=False`, `is_aux_loc_combined_em_unc_loss=False`, `is_gen_aux_loss=False`, `is_loc_perception_loss=False`, `is_loc_repa_loss=False`, `is_repa_loss=False`
- trainability follows exp14_3_dust2_gen: full-head non-LoRA gen modules trainable, loc head frozen with `freeze_loc_head=True`

**train_csgo.py**
```  CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29550 train_csgo.py --csgo_config csgo_configs/exp14_3_gen.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp14_3_gen --num_train_epochs 100 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 --gradient_accumulation_steps 2 --eval_strategy "no" --save_strategy "steps" --save_steps 4000 --save_total_limit 5 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True  ```
**eval_csgo.py** : step=46900
```  CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp14_3_gen_gen.yaml  ```
    **benchmark_csgo_v1.py after eval_csgo.py**
    ```  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp14_3_gen_gen/test_20260623_034750/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2  ``` 46900
    ```  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp14_3_gen_gen/test_20260623_034750/gen_imgs/de_ancient --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_ancient  ``` 46900
    ```  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp14_3_gen_gen/test_20260623_034750/gen_imgs/de_nuke --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_nuke  ``` 46900
**continuous gen** : step=46900
```  CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp14_3_gen_gen_conti.yaml  ```
    **benchmark_csgo_v1_conti.py after eval_csgo.py**
    ```  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp14_3_gen_gen_conti/test_20260623_034753/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2 --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224  ``` 46900
    ```  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp14_3_gen_gen_conti/test_20260623_034753/gen_imgs/de_ancient --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_ancient --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224  ``` 46900
    ```  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp14_3_gen_gen_conti/test_20260623_034753/gen_imgs/de_nuke --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_nuke --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224  ``` 46900

### exp14_3_loc
- exp14_3_dust2_loc three-map generalization
- 3maps: ['de_dust2','de_nuke','de_ancient']
- purpose: loc-only decoupled control for exp28_1; test whether aux_loc_loss and loc_perception_loss improve localization on multiple maps
- only localization samples: `is_multi_task_balanced=False`, `task_mix_ratio=1.0`
- no loc/gen interaction or auxiliary losses: `is_loc_aux_loss=False`, `is_aux_loc_combined_em_unc_loss=False`, `is_gen_aux_loss=False`, `is_loc_perception_loss=False`, `is_loc_repa_loss=False`, `is_repa_loss=False`
- `alpha_loc_loss=1.0`; no alpha_loc schedule
- trainability follows exp14_3_dust2_loc: full-head non-LoRA loc modules trainable, gen head frozen with `freeze_gen_head=True`

**train_csgo.py**
```  CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29551 train_csgo.py --csgo_config csgo_configs/exp14_3_loc.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp14_3_loc --num_train_epochs 100 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 --gradient_accumulation_steps 2 --eval_strategy "no" --save_strategy "steps" --save_steps 4000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm True  ```
**eval_csgo_loc.py** : step=46900
```  CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp14_3_loc_loc.yaml  ```

### exp28_1_1_dust2
- exp28_1_dust2 joint-only ablation
- dataset path: `is_multi_task=True`, `is_multi_task_balanced=True`
- keep exp28_1_dust2 full-head non-LoRA route: `is_lora=False`, `fix_dit=False`, `fix_connect=False`, `fix_llm=True`
- keep loc main loss schedule: `[0,10000,18000,28000] -> [2,5,10,20]`
- disable aux/perception losses: `is_loc_aux_loss=False`, `is_loc_perception_loss=False`, `is_gen_aux_loss=False`, `is_repa_loss=False`, `is_loc_repa_loss=False`
- purpose: isolate balanced multi-task joint training without pose-level aux-loc or feature-level perception alignment

**train_csgo.py**
```  CUDA_VISIBLE_DEVICES=2,3 torchrun --nproc_per_node=2 --master_port=29552 train_csgo.py --csgo_config csgo_configs/exp28_1_1_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp28_1_1_dust2 --num_train_epochs 100 --per_device_train_batch_size 4 --per_device_eval_batch_size 4 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 4000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True  ```
**eval_csgo_loc.py** : step=
```  CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp28_1_1_dust2_loc.yaml  ```
**eval_csgo.py** : step=
```  CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp28_1_1_dust2_gen.yaml  ```
**continuous gen** : step=
```  CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp28_1_1_dust2_gen_conti.yaml  ```

### exp28_1_2_dust2
- exp28_1_dust2 aux-loc-only ablation
- dataset path: `is_multi_task=True`, `is_multi_task_balanced=True`
- keep exp28_1_dust2 full-head non-LoRA route: `is_lora=False`, `fix_dit=False`, `fix_connect=False`, `fix_llm=True`
- keep loc main loss schedule: `[0,10000,18000,28000] -> [2,5,10,20]`
- keep exp-sigma combined aux-loc: `is_loc_aux_loss=True`, `is_aux_loc_combined_em_unc_loss=True`, `aux_loc_timestep_weight_type=exp_sigma`, `aux_loc_exp_weight_lambda=5.0`, `aux_loc_timestep_weight_renorm=none`
- disable perception: `is_loc_perception_loss=False`
- purpose: isolate pose-level combined aux-loc contribution under balanced joint training

**train_csgo.py**
```  CUDA_VISIBLE_DEVICES=2,3 torchrun --nproc_per_node=2 --master_port=29553 train_csgo.py --csgo_config csgo_configs/exp28_1_2_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp28_1_2_dust2 --num_train_epochs 100 --per_device_train_batch_size 4 --per_device_eval_batch_size 4 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 4000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True  ```
**eval_csgo_loc.py** : step=
```  CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp28_1_2_dust2_loc.yaml  ```
**eval_csgo.py** : step=
```  CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp28_1_2_dust2_gen.yaml  ```
**continuous gen** : step=
```  CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp28_1_2_dust2_gen_conti.yaml  ```

### exp28_1_3_dust2
- exp28_1_dust2 perception-only ablation
- dataset path: `is_multi_task=True`, `is_multi_task_balanced=True`
- keep exp28_1_dust2 full-head non-LoRA route: `is_lora=False`, `fix_dit=False`, `fix_connect=False`, `fix_llm=True`
- keep loc main loss schedule: `[0,10000,18000,28000] -> [2,5,10,20]`
- disable aux-loc: `is_loc_aux_loss=False`, `is_aux_loc_combined_em_unc_loss=False`
- keep exp27_3-style perception: teacher_gt attention-weighted `vision_tower` patch features, `smooth_l1`, alpha disabled before step 2000 then `0.1`
- purpose: isolate feature-level loc perception contribution under balanced joint training

**train_csgo.py**
```  CUDA_VISIBLE_DEVICES=2,3 torchrun --nproc_per_node=2 --master_port=29554 train_csgo.py --csgo_config csgo_configs/exp28_1_3_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp28_1_3_dust2 --num_train_epochs 100 --per_device_train_batch_size 4 --per_device_eval_batch_size 4 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True  ```
**eval_csgo_loc.py** : step=
```  CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp28_1_3_dust2_loc.yaml  ```
**eval_csgo.py** : step=
```  CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp28_1_3_dust2_gen.yaml  ```
**continuous gen** : step=
```  CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp28_1_3_dust2_gen_conti.yaml  ```



## exp29_dust2
- localization uses shared `language_model + lm_head` with full-vocab CE over 5 loc bin tokens
- loc bins: `loc_head_type=lm_bin_ce`, `loc_bin_num=256`, tokens `<loc_000>` to `<loc_255>`
- no internal loc/action-DiT/loc-head modules: `skip_internal_loc_modules=True`, `use_pi05_action_dit=False`, `is_action_dit_projector=False`
- no interaction losses: aux_loc, loc_perception, loc_repa, REPA, aux_gen all disabled
- LoRA: `r=32`, `alpha=64`, `dropout=0.05`, `llm_lora_lr=1e-4`
- trainable loc token params: full `language_model.embed_tokens.weight` and `lm_head.weight`, with `loc_token_lr=1e-4`
- gen branch remains UniLIP generation branch; joint training is gen + loc only
**train_csgo.py**
```  CUDA_VISIBLE_DEVICES=4,5 torchrun --nproc_per_node=2 --master_port=29543 train_csgo.py --csgo_config csgo_configs/exp29_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp29_dust2 --num_train_epochs 100 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm False --lora_r 32 --lora_alpha 64  ```
```  CUDA_VISIBLE_DEVICES=4 torchrun --nproc_per_node=1 --master_port=29543 train_csgo.py --csgo_config csgo_configs/exp29_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp29_dust2 --num_train_epochs 100 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 --gradient_accumulation_steps 2 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm False --lora_r 32 --lora_alpha 64  ```
**eval_csgo_loc.py** : step=4000 8000
```  CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp29_dust2_loc.yaml  ```
**eval_csgo.py** : step=4000 8000
```  CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp29_dust2_gen.yaml  ```
    **benchmark_csgo_v1.py after eval_csgo.py** 4000
    ```  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp29_dust2_gen/test_20260523_182454/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2  ```
**continuous gen** : step=4000 8000
```  CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp29_dust2_gen_conti.yaml  ```
    **benchmark_csgo_v1_conti.py after eval_csgo.py** 4000 8000
    ```  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp29_dust2_gen_conti/test_20260523_182506/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2 --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224  ```

## exp29_1_dust2
- localization uses LLaVA-ST-style text-side coordinate tokens, without visual LAPE injection into image features
- loc mode: `loc_head_type=lm_st_ext_vocab`, `loc_bin_num=100`, dims `x/y/z/pitch/yaw`
- placeholders: `<loc_x_input>` to `<loc_yaw_input>` for conditioning prompts, `<loc_x_output>` to `<loc_yaw_output>` for loc answers
- anchor tokens: `<loc_x_000>` to `<loc_x_099>` etc.; anchors are used by the extended output vocab, not as normal resized base-vocab embeddings
- training replaces placeholder input positions with interpolated coordinate embeddings from `actions`; loc loss is soft CE over the extended vocab with NTP reparam
- circular NTP is enabled for `pitch/yaw`; `x/y/z` use linear distance
- generation branch remains the normal UniLIP gen branch in the same balanced multi-task training; gen prompts also get LLaVA-ST-style input placeholder embedding replacement
- no internal loc/action-DiT/loc-head modules: `skip_internal_loc_modules=True`, `use_pi05_action_dit=False`, `is_action_dit_projector=False`
- no interaction losses: aux_loc, loc_perception, loc_repa, REPA, aux_gen all disabled
- LoRA: `r=32`, `alpha=64`, `dropout=0.05`, `llm_lora_lr=1e-4`
- comparison target: exp29_dust2; only loc token expression/loss changes from 256 hard full-vocab bin tokens to 100-bin LLaVA-ST-style placeholder + extended-vocab NTP
**train_csgo.py**
```  CUDA_VISIBLE_DEVICES=4,5 torchrun --nproc_per_node=2 --master_port=29543 train_csgo.py --csgo_config csgo_configs/exp29_1_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp29_1_dust2 --num_train_epochs 100 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm False --lora_r 32 --lora_alpha 64  ```
```  CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29543 train_csgo.py --csgo_config csgo_configs/exp29_1_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp29_1_dust2 --num_train_epochs 100 --per_device_train_batch_size 32 --per_device_eval_batch_size 32 --gradient_accumulation_steps 4 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm False --lora_r 32 --lora_alpha 64  ```
**eval_csgo_loc.py** : step=15700 12000
```  CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp29_1_dust2_loc.yaml  ```
**eval_csgo.py** : step=15700 12000
```  CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp29_1_dust2_gen.yaml  ```
    **benchmark_csgo_v1.py after eval_csgo.py** 15700 12000
    ```  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp29_1_dust2_gen/test_20260603_213303/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2  ```
**continuous gen** : step=15700 12000
```  CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp29_1_dust2_gen_conti.yaml  ```
    **benchmark_csgo_v1_conti.py after eval_csgo.py** 15700 12000
    ```  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp29_1_dust2_gen_conti/test_20260603_213308/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2 --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224  ```

## exp14_2_gen_dust2
- current 224 + short-instruction + LoRA gen-only dust2 baseline
- dataset path remains `is_multi_task=True`, `is_multi_task_balanced=False`, `task_mix_ratio=0.0`
- LoRA: `r=32`, `alpha=64`, `dropout=0.05`, `llm_lora_lr=1e-4`
- trainable shared module: `language_model` LoRA
- trainable gen modules: `llm_connector` LoRA, SANA `dit` LoRA, gen projector / latent queries according to existing gen-head trainability
- inactive loc head: fully frozen by `freeze_inactive_head=True`, no `action_dit` LoRA
- no aux_loc / loc_perception / loc_repa / REPA / aux_gen
- effective batch target: 128
**train_csgo.py**
```  CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29544 train_csgo.py --csgo_config csgo_configs/exp14_2_gen_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp14_2_gen_dust2 --num_train_epochs 100 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm False --lora_r 32 --lora_alpha 64  ```
**eval_csgo.py** : step=8000 15600 12000
```  CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp14_2_gen_dust2_gen.yaml  ```
    **benchmark_csgo_v1.py after eval_csgo.py** 8000 15600 12000
    ```  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp14_2_gen_dust2_gen/test_20260601_185441/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2  ```
**continuous gen** : step=8000 15600 12000
```  CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp14_2_gen_dust2_gen_conti.yaml  ```
    **benchmark_csgo_v1_conti.py after eval_csgo.py** 8000 15600 12000
    ```  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp14_2_gen_dust2_gen_conti/test_20260601_185446/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2 --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224  ```

### exp14_2_gen
- exp14_2_gen_dust2
- 3maps: ['de_dust2','de_ancient','de_nuke']

**train_csgo.py**
```  CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29544 train_csgo.py --csgo_config csgo_configs/exp14_2_gen.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp14_2_gen --num_train_epochs 100 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm False --lora_r 32 --lora_alpha 64  ```
**eval_csgo.py** : step=46800
```  CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp14_2_gen.yaml  ```
    **benchmark_csgo_v1.py after eval_csgo.py**
    ```  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp14_2_gen/test_20260616_024131/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2  ``` 46800
    ```  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp14_2_gen/test_20260616_024131/gen_imgs/de_ancient --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_ancient  ``` 46800
    ```  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp14_2_gen/test_20260616_024131/gen_imgs/de_nuke --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_nuke  ``` 46800
**continuous gen** : step=46800
```  CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp14_2_gen_conti.yaml  ```
    **benchmark_csgo_v1_conti.py after eval_csgo.py**
    ```  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp14_2_gen_conti/test_20260616_024135/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2 --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224  ``` 46800
    ```  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp14_2_gen_conti/test_20260616_024135/gen_imgs/de_ancient --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_ancient --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224  ``` 46800
    ```  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp14_2_gen_conti/test_20260616_024135/gen_imgs/de_nuke --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_nuke --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224  ``` 46800

## exp14_2_loc_dust2
- current 224 + short-instruction + LoRA loc-only dust2 baseline
- dataset path remains `is_multi_task=True`, `is_multi_task_balanced=False`, `task_mix_ratio=1.0`
- LoRA: `r=32`, `alpha=64`, `dropout=0.05`, `llm_lora_lr=1e-4`
- trainable shared module: `language_model` LoRA
- trainable loc modules: `action_dit` LoRA and loc-side connector/projector/norm/in/out/time modules according to existing loc-head trainability
- inactive gen head: fully frozen by `freeze_inactive_head=True`, no `llm_connector` / SANA `dit` LoRA
- no aux_loc / loc_perception / loc_repa / REPA / aux_gen
- effective batch target: 128
**train_csgo.py**
```  CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29545 train_csgo.py --csgo_config csgo_configs/exp14_2_loc_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp14_2_loc_dust2 --num_train_epochs 100 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm False --lora_r 32 --lora_alpha 64  ```
**eval_csgo_loc.py** : step=15600 12000
```  CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp14_2_loc_dust2_loc.yaml  ```

### exp14_2_loc
- exp14_2_loc_dust2
- 3maps: ['de_dust2','de_ancient','de_nuke']

**train_csgo.py**
```  CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29545 train_csgo.py --csgo_config csgo_configs/exp14_2_loc.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp14_2_loc --num_train_epochs 100 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm False --lora_r 32 --lora_alpha 64  ```
**eval_csgo_loc.py** : step=46800
```  CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp14_2_loc.yaml  ```

## exp30_dust2
- exp14_2_gen_dust2 + exp14_2_loc_dust2 的 multi-task union LoRA baseline
- dataset path: `is_multi_task=True`, `is_multi_task_balanced=True`, `task_mix_ratio=0.5`
- shared trainable module: `language_model` LoRA
- gen trainable modules: `llm_connector` LoRA, SANA `dit` LoRA, `projector`, `latent_queries`
- loc trainable modules: `action_dit` LoRA, `action_dit_connector`, `action_dit_projector`, `action_dit_norm`, `action_in_proj`, `action_out_proj`, `time_mlp_in`, `time_mlp_out`
- no inactive-head freeze: `enable_language_model_lora=True`, `enable_gen_head_lora=True`, `enable_loc_head_lora=True`, `freeze_inactive_head=False`
- no aux losses: `is_loc_aux_loss=False`, `is_gen_aux_loss=False`
- loc main loss schedule follows exp27_3_dust2: `[0,10000,18000,28000] -> [2,5,10,20]`
- loc perception follows exp27_3_dust2: teacher_gt attention-weighted `vision_tower` patch features, `smooth_l1`, alpha disabled before step 2000 then `0.1`
- optimizer uses fine LR groups from AGENT.md:
  - `llm_lora_lr=1e-4`
  - `llm_connector_lora_lr=1e-4`
  - `gen_dit_lora_lr=1e-4`
  - `action_dit_lora_lr=5e-5`
  - `action_dit_connector_lr=1e-4`
  - `action_dit_projector_lr=5e-4`
  - `action_dit_norm_lr=5e-4`
  - `action_io_mlp_lr=1e-4`
- effective batch target: 128
**train_csgo.py**
```  CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29546 train_csgo.py --csgo_config csgo_configs/exp30_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp30_dust2 --num_train_epochs 100 --per_device_train_batch_size 4 --per_device_eval_batch_size 4 --gradient_accumulation_steps 32 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm False --lora_r 32 --lora_alpha 64  ```
**eval_csgo_loc.py**: step=8000 15700 12000
``` python eval_csgo_loc.py --csgo_config csgo_configs/test/exp30_dust2_loc.yaml ```
**eval_csgo.py**: step=8000 15700 12000
``` python eval_csgo.py --csgo_config csgo_configs/test/exp30_dust2_gen.yaml ```
    **benchmark_csgo_v1.py after eval_csgo.py** 8000 15700 12000
    ```  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp30_dust2_gen/test_20260615_164210/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2  ```
**continuous gen** : step=8000 15700 12000
``` python eval_csgo.py --csgo_config csgo_configs/test/exp30_dust2_gen_conti.yaml ```
    **benchmark_csgo_v1_conti.py after eval_csgo.py** 8000 15700 12000
    ```  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp30_dust2_gen_conti/test_20260615_164210/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2 --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224  ```

### exp30_1_dust2
- exp30_dust2 without loc_perception_loss
- pure multi-task LoRA union baseline
- dataset path: `is_multi_task=True`, `is_multi_task_balanced=True`, `task_mix_ratio=0.5`
- shared trainable module: `language_model` LoRA
- gen trainable modules: `llm_connector` LoRA, SANA `dit` LoRA, `projector`, `latent_queries`
- loc trainable modules: `action_dit` LoRA, `action_dit_connector`, `action_dit_projector`, `action_dit_norm`, `action_in_proj`, `action_out_proj`, `time_mlp_in`, `time_mlp_out`
- no inactive-head freeze: `enable_language_model_lora=True`, `enable_gen_head_lora=True`, `enable_loc_head_lora=True`, `freeze_inactive_head=False`
- no aux/perception losses: `is_loc_aux_loss=False`, `is_gen_aux_loss=False`, `is_loc_perception_loss=False`
- loc main loss schedule follows exp30_dust2 / exp27_3_dust2: `[0,10000,18000,28000] -> [2,5,10,20]`
- optimizer uses the same fine LR groups as exp30_dust2
- comparison target:
  - `exp14_2_gen_dust2` / `exp14_2_loc_dust2`: pure joint training gain over single-task LoRA baselines
  - `exp30_dust2`: added value of attention-weighted vision_tower loc perception loss

**train_csgo.py**
```  CUDA_VISIBLE_DEVICES=0,4 torchrun --nproc_per_node=2 --master_port=29547 train_csgo.py --csgo_config csgo_configs/exp30_1_dust2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp30_1_dust2 --num_train_epochs 100 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm False --lora_r 32 --lora_alpha 64  ```
**eval_csgo_loc.py** : step=15600 12000
``` python eval_csgo_loc.py --csgo_config csgo_configs/test/exp30_1_dust2_loc.yaml ```
**eval_csgo.py** : step=15600 12000
``` python eval_csgo.py --csgo_config csgo_configs/test/exp30_1_dust2_gen.yaml ```
    **benchmark_csgo_v1.py after eval_csgo.py**15600 12000
    ```  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp30_1_dust2_gen/test_20260603_222447/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2  ```
**continuous gen** : step=15600 12000
``` python eval_csgo.py --csgo_config csgo_configs/test/exp30_1_dust2_gen_conti.yaml ```
    **benchmark_csgo_v1_conti.py after eval_csgo.py**15600 12000
    ```  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp30_1_dust2_gen_conti/test_20260603_222450/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2 --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224  ```

### exp30_2
- exp30_1_dust2
- 3maps: ['de_dust2','de_ancient','de_nuke']

**train_csgo.py**
```  CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29547 train_csgo.py --csgo_config csgo_configs/exp30_2.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp30_2 --num_train_epochs 100 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 --gradient_accumulation_steps 2 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm False --lora_r 32 --lora_alpha 64  ```
**eval_csgo_loc.py** : step=46900
``` python eval_csgo_loc.py --csgo_config csgo_configs/test/exp30_2_loc.yaml ```
**eval_csgo.py** : step=46900
``` python eval_csgo.py --csgo_config csgo_configs/test/exp30_2_gen.yaml ```
    **benchmark_csgo_v1.py after eval_csgo.py**
    ```  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp30_2_gen/test_20260617_183221/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2  ``` 46900
    ```  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp30_2_gen/test_20260617_183221/gen_imgs/de_ancient --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_ancient  ``` 46900
    ```  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp30_2_gen/test_20260617_183221/gen_imgs/de_nuke --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_nuke  ``` 46900
**continuous gen** : step=46900
``` python eval_csgo.py --csgo_config csgo_configs/test/exp30_2_gen_conti.yaml ```
    **benchmark_csgo_v1_conti.py after eval_csgo.py**
    ```  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_dust2/imgs --pred outputs_eval/exp30_2_gen_conti/test_20260617_183225/gen_imgs/de_dust2 --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_dust2 --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224  ``` 46900
    ```  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_ancient/imgs --pred outputs_eval/exp30_2_gen_conti/test_20260617_183225/gen_imgs/de_ancient --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_ancient --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224  ``` 46900
    ```  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt data/preprocessed_data/de_nuke/imgs --pred outputs_eval/exp30_2_gen_conti/test_20260617_183225/gen_imgs/de_nuke --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name de_nuke --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224  ``` 46900





# csgo_benchmark_v2


## Benchmark v2 最小数据集参数
如果当前服务器只同步了 Benchmark v2 的扁平最小数据，不同步 277 GiB 的完整 `data/preprocessed_data`。训练、推理和 metric 统一通过一个开关使用最小数据集：
```yaml
benchmark_v2_asset_manifest: "data/csgo_benchmark_v2/minimal_dataset_report.json"
```


## exp31
- parent: `exp28_1`; Seen-10 balanced joint generation + localization, full-head route.
- v2 change: manifest-driven Seen-10 training with frozen per-map Z calibration; evaluation covers Seen-10 and CrossMap-4 zero-shot.

**Training**
```bash
set -euo pipefail
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port=29561 train_csgo.py --csgo_config csgo_configs/exp31.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp31 --num_train_epochs 50 --per_device_train_batch_size 4 --per_device_eval_batch_size 4 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 1000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True
```

**Inference**
```bash
set -euo pipefail
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CROSS_MAPS=(cs_office de_golden de_palacio de_vertigo)
CKPT="outputs/csgo_1b/exp31/model.safetensors"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp31_gen.yaml --output_dir outputs_eval/benchmark_v2/exp31/seen/discrete --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_maps "${SEEN_MAPS[@]}"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp31_gen_conti.yaml --output_dir outputs_eval/benchmark_v2/exp31/seen/continuous --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_continuous --benchmark_v2_maps "${SEEN_MAPS[@]}"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp31_gen.yaml --output_dir outputs_eval/benchmark_v2/exp31/zero_shot/crossmap/discrete --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_maps "${CROSS_MAPS[@]}"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp31_gen_conti.yaml --output_dir outputs_eval/benchmark_v2/exp31/zero_shot/crossmap/continuous --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_continuous --benchmark_v2_maps "${CROSS_MAPS[@]}"
```

**Inference and metric (same command)**
```bash
set -euo pipefail
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CROSS_MAPS=(cs_office de_golden de_palacio de_vertigo)
CKPT="outputs/csgo_1b/exp31/model.safetensors"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp31_loc.yaml --output_dir outputs_loc/benchmark_v2/exp31/seen --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_maps "${SEEN_MAPS[@]}"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp31_loc.yaml --output_dir outputs_loc/benchmark_v2/exp31/zero_shot/crossmap --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_maps "${CROSS_MAPS[@]}"
```

**Metric**
```bash
set -euo pipefail
V2_MANIFEST=data/csgo_benchmark_v2/benchmark_manifest.json
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CROSS_MAPS=(cs_office de_golden de_palacio de_vertigo)
EXTERNAL_LOC_ROOT=csgosquare
EXTERNAL_LOC_CONFIG=configs_reg_newdata/exp5_2.yaml
EXTERNAL_LOC_CKPT=checkpoints_reg_newdata/exp5_2/20251227_091745/current_model.pth
EXPERIMENT=exp31

run_discrete() {
  local input_root="$1"
  local split="$2"
  shift 2
  local map_name
  for map_name in "$@"; do
    CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py     --gt "data/preprocessed_data/${map_name}/imgs"     --pred "${input_root}/gen_imgs/${map_name}"     --batch_size 1     --device cuda     --paired_size 448     --data_dir data/preprocessed_data     --map_name "$map_name"     --benchmark_v2_manifest "$V2_MANIFEST"     --benchmark_v2_split "$split"     --external_loc_repo_root "$EXTERNAL_LOC_ROOT"     --external_loc_config_path "$EXTERNAL_LOC_CONFIG"     --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
  done
}

run_continuous() {
  local input_root="$1"
  local split="$2"
  shift 2
  local map_name
  for map_name in "$@"; do
    CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py     --gt "data/preprocessed_data/${map_name}/imgs"     --pred "${input_root}/gen_imgs/${map_name}"     --batch_size 1     --device cuda     --paired_size 448     --data_dir data/preprocessed_data     --map_name "$map_name"     --frame_diff_threshold 2     --min_track_len 4     --clip_length 16     --clip_stride 16     --fvd_size 224     --benchmark_v2_manifest "$V2_MANIFEST"     --benchmark_v2_split "$split"     --external_loc_repo_root "$EXTERNAL_LOC_ROOT"     --external_loc_config_path "$EXTERNAL_LOC_CONFIG"     --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
  done
}

aggregate() {
  local input_root="$1"
  local split="$2"
  local kind="$3"
  python scripts/aggregate_csgo_benchmark_v2_metrics.py maps   --manifest "$V2_MANIFEST"   --split "$split"   --input_root "$input_root"   --kind "$kind"   --output "${input_root}/summary.json"
}

run_discrete "outputs_eval/benchmark_v2/${EXPERIMENT}/seen/discrete" seen_discrete_test "${SEEN_MAPS[@]}"
aggregate "outputs_eval/benchmark_v2/${EXPERIMENT}/seen/discrete" seen_discrete_test discrete
run_continuous "outputs_eval/benchmark_v2/${EXPERIMENT}/seen/continuous" seen_continuous "${SEEN_MAPS[@]}"
aggregate "outputs_eval/benchmark_v2/${EXPERIMENT}/seen/continuous" seen_continuous continuous
run_discrete "outputs_eval/benchmark_v2/${EXPERIMENT}/zero_shot/crossmap/discrete" crossmap_query_test "${CROSS_MAPS[@]}"
aggregate "outputs_eval/benchmark_v2/${EXPERIMENT}/zero_shot/crossmap/discrete" crossmap_query_test discrete
run_continuous "outputs_eval/benchmark_v2/${EXPERIMENT}/zero_shot/crossmap/continuous" crossmap_continuous "${CROSS_MAPS[@]}"
aggregate "outputs_eval/benchmark_v2/${EXPERIMENT}/zero_shot/crossmap/continuous" crossmap_continuous continuous
```

### exp31_gen
- parent: `exp14_3_gen`; Seen-10 generation-only, full-head route.
- v2 change: same manifest and Z calibration, with localization head held inactive.

**Training**
```bash
set -euo pipefail
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29562 train_csgo.py --csgo_config csgo_configs/exp31_gen.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp31_gen --num_train_epochs 50 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 4000 --save_total_limit 5 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True
```

**Inference**
```bash
set -euo pipefail
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CROSS_MAPS=(cs_office de_golden de_palacio de_vertigo)
CKPT="outputs/csgo_1b/exp31_gen/model.safetensors"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp31_gen_gen.yaml --output_dir outputs_eval/benchmark_v2/exp31_gen/seen/discrete --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_maps "${SEEN_MAPS[@]}"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp31_gen_gen_conti.yaml --output_dir outputs_eval/benchmark_v2/exp31_gen/seen/continuous --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_continuous --benchmark_v2_maps "${SEEN_MAPS[@]}"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp31_gen_gen.yaml --output_dir outputs_eval/benchmark_v2/exp31_gen/zero_shot/crossmap/discrete --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_maps "${CROSS_MAPS[@]}"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp31_gen_gen_conti.yaml --output_dir outputs_eval/benchmark_v2/exp31_gen/zero_shot/crossmap/continuous --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_continuous --benchmark_v2_maps "${CROSS_MAPS[@]}"
```

**Metric**
```bash
set -euo pipefail
V2_MANIFEST=data/csgo_benchmark_v2/benchmark_manifest.json
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CROSS_MAPS=(cs_office de_golden de_palacio de_vertigo)
EXTERNAL_LOC_ROOT=csgosquare
EXTERNAL_LOC_CONFIG=configs_reg_newdata/exp5_2.yaml
EXTERNAL_LOC_CKPT=checkpoints_reg_newdata/exp5_2/20251227_091745/current_model.pth
EXPERIMENT=exp31_gen

run_discrete() {
  local input_root="$1"
  local split="$2"
  shift 2
  local map_name
  for map_name in "$@"; do
    CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py     --gt "data/preprocessed_data/${map_name}/imgs"     --pred "${input_root}/gen_imgs/${map_name}"     --batch_size 1     --device cuda     --paired_size 448     --data_dir data/preprocessed_data     --map_name "$map_name"     --benchmark_v2_manifest "$V2_MANIFEST"     --benchmark_v2_split "$split"     --external_loc_repo_root "$EXTERNAL_LOC_ROOT"     --external_loc_config_path "$EXTERNAL_LOC_CONFIG"     --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
  done
}

run_continuous() {
  local input_root="$1"
  local split="$2"
  shift 2
  local map_name
  for map_name in "$@"; do
    CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py     --gt "data/preprocessed_data/${map_name}/imgs"     --pred "${input_root}/gen_imgs/${map_name}"     --batch_size 1     --device cuda     --paired_size 448     --data_dir data/preprocessed_data     --map_name "$map_name"     --frame_diff_threshold 2     --min_track_len 4     --clip_length 16     --clip_stride 16     --fvd_size 224     --benchmark_v2_manifest "$V2_MANIFEST"     --benchmark_v2_split "$split"     --external_loc_repo_root "$EXTERNAL_LOC_ROOT"     --external_loc_config_path "$EXTERNAL_LOC_CONFIG"     --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
  done
}

aggregate() {
  local input_root="$1"
  local split="$2"
  local kind="$3"
  python scripts/aggregate_csgo_benchmark_v2_metrics.py maps   --manifest "$V2_MANIFEST"   --split "$split"   --input_root "$input_root"   --kind "$kind"   --output "${input_root}/summary.json"
}

run_discrete "outputs_eval/benchmark_v2/${EXPERIMENT}/seen/discrete" seen_discrete_test "${SEEN_MAPS[@]}"
aggregate "outputs_eval/benchmark_v2/${EXPERIMENT}/seen/discrete" seen_discrete_test discrete
run_continuous "outputs_eval/benchmark_v2/${EXPERIMENT}/seen/continuous" seen_continuous "${SEEN_MAPS[@]}"
aggregate "outputs_eval/benchmark_v2/${EXPERIMENT}/seen/continuous" seen_continuous continuous
run_discrete "outputs_eval/benchmark_v2/${EXPERIMENT}/zero_shot/crossmap/discrete" crossmap_query_test "${CROSS_MAPS[@]}"
aggregate "outputs_eval/benchmark_v2/${EXPERIMENT}/zero_shot/crossmap/discrete" crossmap_query_test discrete
run_continuous "outputs_eval/benchmark_v2/${EXPERIMENT}/zero_shot/crossmap/continuous" crossmap_continuous "${CROSS_MAPS[@]}"
aggregate "outputs_eval/benchmark_v2/${EXPERIMENT}/zero_shot/crossmap/continuous" crossmap_continuous continuous
```

### exp31_loc
- parent: `exp14_3_loc`; Seen-10 localization-only, full-head route.
- v2 change: same manifest and Z calibration, with generation head held inactive.

**Training**
```bash
set -euo pipefail
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29563 train_csgo.py --csgo_config csgo_configs/exp31_loc.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp31_loc --num_train_epochs 50 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 4000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm True
```

**Inference and metric (same command)**
```bash
set -euo pipefail
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CROSS_MAPS=(cs_office de_golden de_palacio de_vertigo)
CKPT="outputs/csgo_1b/exp31_loc/model.safetensors"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp31_loc_loc.yaml --output_dir outputs_loc/benchmark_v2/exp31_loc/seen --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_maps "${SEEN_MAPS[@]}"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp31_loc_loc.yaml --output_dir outputs_loc/benchmark_v2/exp31_loc/zero_shot/crossmap --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_maps "${CROSS_MAPS[@]}"
```


## exp32
- parent: `exp30_2`; Seen-10 balanced joint generation + localization, LoRA route.
- v2 change: manifest-driven Seen-10 training with frozen per-map Z calibration; evaluation covers Seen-10 and CrossMap-4 zero-shot.

**Training**
```bash
set -euo pipefail
CUDA_VISIBLE_DEVICES=2,3 torchrun --nproc_per_node=2 --master_port=29564 train_csgo.py --csgo_config csgo_configs/exp32.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp32 --num_train_epochs 50 --per_device_train_batch_size 4 --per_device_eval_batch_size 4 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 2 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm False --lora_r 32 --lora_alpha 64
```

**Inference**
```bash
set -euo pipefail
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CROSS_MAPS=(cs_office de_golden de_palacio de_vertigo)
CKPT="outputs/csgo_1b/exp32/model.safetensors"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp32_gen.yaml --output_dir outputs_eval/benchmark_v2/exp32/seen/discrete --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_maps "${SEEN_MAPS[@]}"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp32_gen_conti.yaml --output_dir outputs_eval/benchmark_v2/exp32/seen/continuous --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_continuous --benchmark_v2_maps "${SEEN_MAPS[@]}"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp32_gen.yaml --output_dir outputs_eval/benchmark_v2/exp32/zero_shot/crossmap/discrete --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_maps "${CROSS_MAPS[@]}"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp32_gen_conti.yaml --output_dir outputs_eval/benchmark_v2/exp32/zero_shot/crossmap/continuous --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_continuous --benchmark_v2_maps "${CROSS_MAPS[@]}"
```

**Inference and metric (same command)**
```bash
set -euo pipefail
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CROSS_MAPS=(cs_office de_golden de_palacio de_vertigo)
CKPT="outputs/csgo_1b/exp32/model.safetensors"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp32_loc.yaml --output_dir outputs_loc/benchmark_v2/exp32/seen --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_maps "${SEEN_MAPS[@]}"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp32_loc.yaml --output_dir outputs_loc/benchmark_v2/exp32/zero_shot/crossmap --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_maps "${CROSS_MAPS[@]}"
```

**Metric**
```bash
set -euo pipefail
V2_MANIFEST=data/csgo_benchmark_v2/benchmark_manifest.json
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CROSS_MAPS=(cs_office de_golden de_palacio de_vertigo)
EXTERNAL_LOC_ROOT=csgosquare
EXTERNAL_LOC_CONFIG=configs_reg_newdata/exp5_2.yaml
EXTERNAL_LOC_CKPT=checkpoints_reg_newdata/exp5_2/20251227_091745/current_model.pth
EXPERIMENT=exp32

run_discrete() {
  local input_root="$1"
  local split="$2"
  shift 2
  local map_name
  for map_name in "$@"; do
    CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py     --gt "data/preprocessed_data/${map_name}/imgs"     --pred "${input_root}/gen_imgs/${map_name}"     --batch_size 1     --device cuda     --paired_size 448     --data_dir data/preprocessed_data     --map_name "$map_name"     --benchmark_v2_manifest "$V2_MANIFEST"     --benchmark_v2_split "$split"     --external_loc_repo_root "$EXTERNAL_LOC_ROOT"     --external_loc_config_path "$EXTERNAL_LOC_CONFIG"     --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
  done
}

run_continuous() {
  local input_root="$1"
  local split="$2"
  shift 2
  local map_name
  for map_name in "$@"; do
    CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py     --gt "data/preprocessed_data/${map_name}/imgs"     --pred "${input_root}/gen_imgs/${map_name}"     --batch_size 1     --device cuda     --paired_size 448     --data_dir data/preprocessed_data     --map_name "$map_name"     --frame_diff_threshold 2     --min_track_len 4     --clip_length 16     --clip_stride 16     --fvd_size 224     --benchmark_v2_manifest "$V2_MANIFEST"     --benchmark_v2_split "$split"     --external_loc_repo_root "$EXTERNAL_LOC_ROOT"     --external_loc_config_path "$EXTERNAL_LOC_CONFIG"     --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
  done
}

aggregate() {
  local input_root="$1"
  local split="$2"
  local kind="$3"
  python scripts/aggregate_csgo_benchmark_v2_metrics.py maps   --manifest "$V2_MANIFEST"   --split "$split"   --input_root "$input_root"   --kind "$kind"   --output "${input_root}/summary.json"
}

run_discrete "outputs_eval/benchmark_v2/${EXPERIMENT}/seen/discrete" seen_discrete_test "${SEEN_MAPS[@]}"
aggregate "outputs_eval/benchmark_v2/${EXPERIMENT}/seen/discrete" seen_discrete_test discrete
run_continuous "outputs_eval/benchmark_v2/${EXPERIMENT}/seen/continuous" seen_continuous "${SEEN_MAPS[@]}"
aggregate "outputs_eval/benchmark_v2/${EXPERIMENT}/seen/continuous" seen_continuous continuous
run_discrete "outputs_eval/benchmark_v2/${EXPERIMENT}/zero_shot/crossmap/discrete" crossmap_query_test "${CROSS_MAPS[@]}"
aggregate "outputs_eval/benchmark_v2/${EXPERIMENT}/zero_shot/crossmap/discrete" crossmap_query_test discrete
run_continuous "outputs_eval/benchmark_v2/${EXPERIMENT}/zero_shot/crossmap/continuous" crossmap_continuous "${CROSS_MAPS[@]}"
aggregate "outputs_eval/benchmark_v2/${EXPERIMENT}/zero_shot/crossmap/continuous" crossmap_continuous continuous
```

## exp32_1
- parent: `exp32` (基于 exp32，启用 aux-loc 与 loc-perception loss，同时保留 LoRA 路径)
- 配置变动简述:
  - `is_loc_aux_loss: True` （原 exp32 为 False）
  - `alpha_loc_aux_loss: exp31同款scheduler`
  - `is_loc_perception_loss: True` （原 exp32 为 False）
  - `alpha_loc_perception_loss: exp31同款scheduler`
  - 其余参数（包括 `is_lora: True`、`enable_*_lora`、`freeze_inactive_head: False` 等）保持与 `exp32` 相同，避免新增单独的 gen/loc single-head 实验。

**Training**
```bash
set -euo pipefail
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port=29564 train_csgo.py --csgo_config csgo_configs/exp32_1.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp32_1 --num_train_epochs 50 --per_device_train_batch_size 4 --per_device_eval_batch_size 4 --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" --save_steps 1000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm False --lora_r 32 --lora_alpha 64 --benchmark_v2_asset_manifest data/csgo_benchmark_v2/minimal_dataset_report.json
```

**Inference**
```bash
set -euo pipefail
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CROSS_MAPS=(cs_office de_golden de_palacio de_vertigo)
CKPT="outputs/csgo_1b/exp32_1/model.safetensors"
# CKPT="outputs/csgo_1b/exp32_1/checkpoint-16000/model.safetensors"

CUDA_VISIBLE_DEVICES=1 python eval_csgo.py --csgo_config csgo_configs/test/exp32_1_gen.yaml --output_dir outputs_eval/benchmark_v2/exp32_1/seen/discrete --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_maps "${SEEN_MAPS[@]}"

CUDA_VISIBLE_DEVICES=1 python eval_csgo.py --csgo_config csgo_configs/test/exp32_1_gen_conti.yaml --output_dir outputs_eval/benchmark_v2/exp32_1/seen/continuous --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_continuous --benchmark_v2_maps "${SEEN_MAPS[@]}"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp32_1_gen.yaml --output_dir outputs_eval/benchmark_v2/exp32_1/zero_shot/crossmap/discrete --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_maps "${CROSS_MAPS[@]}"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp32_1_gen_conti.yaml --output_dir outputs_eval/benchmark_v2/exp32_1/zero_shot/crossmap/continuous --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_continuous --benchmark_v2_maps "${CROSS_MAPS[@]}"
```

**Inference and metric (same command)**
```bash
set -euo pipefail
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CROSS_MAPS=(cs_office de_golden de_palacio de_vertigo)
CKPT="outputs/csgo_1b/exp32_1/model.safetensors"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp32_1_loc.yaml --output_dir outputs_loc/benchmark_v2/exp32_1/seen --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_maps "${SEEN_MAPS[@]}"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp32_1_loc.yaml --output_dir outputs_loc/benchmark_v2/exp32_1/zero_shot/crossmap --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_maps "${CROSS_MAPS[@]}"
```

**Metric**
```bash
set -euo pipefail
V2_MANIFEST=data/csgo_benchmark_v2/benchmark_manifest.json
V2_ASSET_MANIFEST=data/csgo_benchmark_v2/minimal_dataset_report.json
V2_GT_ROOT=data/csgo_benchmark_v2/images
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CROSS_MAPS=(cs_office de_golden de_palacio de_vertigo)
EXTERNAL_LOC_ROOT=csgosquare
EXTERNAL_LOC_CONFIG=configs_reg_newdata/exp5_2.yaml
EXTERNAL_LOC_CKPT=checkpoints_reg_newdata/exp5_2/20251227_091745/current_model.pth
EXPERIMENT=exp32_1

run_discrete() {
  local input_root="$1"
  local split="$2"
  shift 2
  local map_name
  for map_name in "$@"; do
    CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py     --gt "${V2_GT_ROOT}/${map_name}"     --pred "${input_root}/gen_imgs/${map_name}"     --batch_size 1     --device cuda     --paired_size 448     --data_dir data/preprocessed_data     --map_name "$map_name"     --benchmark_v2_manifest "$V2_MANIFEST"     --benchmark_v2_asset_manifest "$V2_ASSET_MANIFEST"     --benchmark_v2_split "$split"     --external_loc_repo_root "$EXTERNAL_LOC_ROOT"     --external_loc_config_path "$EXTERNAL_LOC_CONFIG"     --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"     --metric_profile benchmark_v2_core
  done
}

run_continuous() {
  local input_root="$1"
  local split="$2"
  shift 2
  local map_name
  for map_name in "$@"; do
    CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py     --gt "${V2_GT_ROOT}/${map_name}"     --pred "${input_root}/gen_imgs/${map_name}"     --batch_size 1     --device cuda     --paired_size 448     --data_dir data/preprocessed_data     --map_name "$map_name"     --frame_diff_threshold 2     --min_track_len 4     --clip_length 16     --clip_stride 16     --fvd_size 224     --benchmark_v2_manifest "$V2_MANIFEST"     --benchmark_v2_asset_manifest "$V2_ASSET_MANIFEST"     --benchmark_v2_split "$split"     --external_loc_repo_root "$EXTERNAL_LOC_ROOT"     --external_loc_config_path "$EXTERNAL_LOC_CONFIG"     --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"     --metric_profile benchmark_v2_core
  done
}

aggregate() {
  local input_root="$1"
  local split="$2"
  local kind="$3"
  python scripts/aggregate_csgo_benchmark_v2_metrics.py maps   --manifest "$V2_MANIFEST"   --split "$split"   --input_root "$input_root"   --kind "$kind"   --output "${input_root}/summary.json"
}

run_discrete "outputs_eval/benchmark_v2/${EXPERIMENT}/seen/discrete" seen_discrete_test "${SEEN_MAPS[@]}"
aggregate "outputs_eval/benchmark_v2/${EXPERIMENT}/seen/discrete" seen_discrete_test discrete
run_continuous "outputs_eval/benchmark_v2/${EXPERIMENT}/seen/continuous" seen_continuous "${SEEN_MAPS[@]}"
aggregate "outputs_eval/benchmark_v2/${EXPERIMENT}/seen/continuous" seen_continuous continuous
run_discrete "outputs_eval/benchmark_v2/${EXPERIMENT}/zero_shot/crossmap/discrete" crossmap_query_test "${CROSS_MAPS[@]}"
aggregate "outputs_eval/benchmark_v2/${EXPERIMENT}/zero_shot/crossmap/discrete" crossmap_query_test discrete
run_continuous "outputs_eval/benchmark_v2/${EXPERIMENT}/zero_shot/crossmap/continuous" crossmap_continuous "${CROSS_MAPS[@]}"
aggregate "outputs_eval/benchmark_v2/${EXPERIMENT}/zero_shot/crossmap/continuous" crossmap_continuous continuous
```


### exp32_gen

- parent: `exp14_2_gen`; Seen-10 generation-only, LoRA route.
- v2 change: same manifest and Z calibration, with localization head held inactive.

**Training**
```bash
set -euo pipefail
# export WANDB_MODE=offline
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port=29565 train_csgo.py --csgo_config csgo_configs/exp32_gen.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp32_gen --num_train_epochs 35 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 4000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm False --lora_r 32 --lora_alpha 64

set -euo pipefail
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29565 train_csgo.py --csgo_config csgo_configs/exp32_gen.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp32_gen --num_train_epochs 50 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm False --lora_r 32 --lora_alpha 64
```

**Inference**
```bash
set -euo pipefail
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CROSS_MAPS=(cs_office de_golden de_palacio de_vertigo)
CKPT="outputs/csgo_1b/exp32_gen/model.safetensors"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp32_gen_gen.yaml --output_dir outputs_eval/benchmark_v2/exp32_gen/seen/discrete --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_maps "${SEEN_MAPS[@]}"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp32_gen_gen_conti.yaml --output_dir outputs_eval/benchmark_v2/exp32_gen/seen/continuous --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_continuous --benchmark_v2_maps "${SEEN_MAPS[@]}"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp32_gen_gen.yaml --output_dir outputs_eval/benchmark_v2/exp32_gen/zero_shot/crossmap/discrete --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_maps "${CROSS_MAPS[@]}"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp32_gen_gen_conti.yaml --output_dir outputs_eval/benchmark_v2/exp32_gen/zero_shot/crossmap/continuous --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_continuous --benchmark_v2_maps "${CROSS_MAPS[@]}"
```

**Metric**
```bash
set -euo pipefail
V2_MANIFEST=data/csgo_benchmark_v2/benchmark_manifest.json
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CROSS_MAPS=(cs_office de_golden de_palacio de_vertigo)
EXTERNAL_LOC_ROOT=csgosquare
EXTERNAL_LOC_CONFIG=configs_reg_newdata/exp5_2.yaml
EXTERNAL_LOC_CKPT=checkpoints_reg_newdata/exp5_2/20251227_091745/current_model.pth
EXPERIMENT=exp32_gen

run_discrete() {
  local input_root="$1"
  local split="$2"
  shift 2
  local map_name
  for map_name in "$@"; do
    CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py     --gt "data/preprocessed_data/${map_name}/imgs"     --pred "${input_root}/gen_imgs/${map_name}"     --batch_size 1     --device cuda     --paired_size 448     --data_dir data/preprocessed_data     --map_name "$map_name"     --benchmark_v2_manifest "$V2_MANIFEST"     --benchmark_v2_split "$split"     --external_loc_repo_root "$EXTERNAL_LOC_ROOT"     --external_loc_config_path "$EXTERNAL_LOC_CONFIG"     --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
  done
}

run_continuous() {
  local input_root="$1"
  local split="$2"
  shift 2
  local map_name
  for map_name in "$@"; do
    CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py     --gt "data/preprocessed_data/${map_name}/imgs"     --pred "${input_root}/gen_imgs/${map_name}"     --batch_size 1     --device cuda     --paired_size 448     --data_dir data/preprocessed_data     --map_name "$map_name"     --frame_diff_threshold 2     --min_track_len 4     --clip_length 16     --clip_stride 16     --fvd_size 224     --benchmark_v2_manifest "$V2_MANIFEST"     --benchmark_v2_split "$split"     --external_loc_repo_root "$EXTERNAL_LOC_ROOT"     --external_loc_config_path "$EXTERNAL_LOC_CONFIG"     --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
  done
}

aggregate() {
  local input_root="$1"
  local split="$2"
  local kind="$3"
  python scripts/aggregate_csgo_benchmark_v2_metrics.py maps   --manifest "$V2_MANIFEST"   --split "$split"   --input_root "$input_root"   --kind "$kind"   --output "${input_root}/summary.json"
}

run_discrete "outputs_eval/benchmark_v2/${EXPERIMENT}/seen/discrete" seen_discrete_test "${SEEN_MAPS[@]}"
aggregate "outputs_eval/benchmark_v2/${EXPERIMENT}/seen/discrete" seen_discrete_test discrete
run_continuous "outputs_eval/benchmark_v2/${EXPERIMENT}/seen/continuous" seen_continuous "${SEEN_MAPS[@]}"
aggregate "outputs_eval/benchmark_v2/${EXPERIMENT}/seen/continuous" seen_continuous continuous
run_discrete "outputs_eval/benchmark_v2/${EXPERIMENT}/zero_shot/crossmap/discrete" crossmap_query_test "${CROSS_MAPS[@]}"
aggregate "outputs_eval/benchmark_v2/${EXPERIMENT}/zero_shot/crossmap/discrete" crossmap_query_test discrete
run_continuous "outputs_eval/benchmark_v2/${EXPERIMENT}/zero_shot/crossmap/continuous" crossmap_continuous "${CROSS_MAPS[@]}"
aggregate "outputs_eval/benchmark_v2/${EXPERIMENT}/zero_shot/crossmap/continuous" crossmap_continuous continuous
```


<a id="exp32-gen-test-16000"></a>

#### Seen-10 TEST: exp32_gen checkpoint-16000

对照 exp38 Stage 2 local4000（从 exp37 checkpoint-12000 继续，累计16000次更新）；这里使用exp32_gen checkpoint-16000，更新次数相同。该checkpoint的Seen-10结果已完成，见[EXP38 Seen-10结果记录](CSGO_BENCHMARK_V2_EXP38_SEEN10.md)；以下命令可用于补齐或重算结果。默认使用已验证的 minimal 资源包；复制下面的完整 Bash 片段，即可依次执行初始化、离散推理与评测、连续推理与评测；任一步失败时停止。推理 batch 为 16，指标计算 batch 为 1。

```bash
set -euo pipefail
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CKPT=outputs/csgo_1b/exp32_gen/checkpoint-16000/model.safetensors
V2_MANIFEST=data/csgo_benchmark_v2/benchmark_manifest.json
ASSET_ARGS=(--benchmark_v2_asset_manifest data/csgo_benchmark_v2/minimal_dataset_report.json)
GT_ROOT=data/csgo_benchmark_v2/images
GT_SUFFIX=
GEN_ROOT=outputs_eval/benchmark_v2/exp32_gen/checkpoint-16000/test/seed_42/infer_bs16

# 离散生成：推理
CUDA_VISIBLE_DEVICES=0 python eval_csgo.py \
  --csgo_config csgo_configs/test/exp32_gen_gen.yaml \
  --output_dir "${GEN_ROOT}/discrete" --ckpt_path "$CKPT" --seed 42 \
  --benchmark_v2_split seen_discrete_test --benchmark_v2_maps "${SEEN_MAPS[@]}" \
  --test-gen-batch-size 16 "${ASSET_ARGS[@]}"

# 离散生成：逐图评测与汇总
for map_name in "${SEEN_MAPS[@]}"; do
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py \
    --gt "${GT_ROOT}/${map_name}${GT_SUFFIX}" \
    --pred "${GEN_ROOT}/discrete/gen_imgs/${map_name}" \
    --batch_size 1 --device cuda --paired_size 448 \
    --data_dir data/preprocessed_data --map_name "$map_name" \
    --metric_profile benchmark_v2_core --benchmark_v2_manifest "$V2_MANIFEST" \
    --benchmark_v2_split seen_discrete_test "${ASSET_ARGS[@]}"
done
python scripts/aggregate_csgo_benchmark_v2_metrics.py maps \
  --manifest "$V2_MANIFEST" --split seen_discrete_test --maps "${SEEN_MAPS[@]}" \
  --input_root "${GEN_ROOT}/discrete" --kind discrete \
  --output "${GEN_ROOT}/discrete/summary.json"

# 连续生成：推理
CUDA_VISIBLE_DEVICES=0 python eval_csgo.py \
  --csgo_config csgo_configs/test/exp32_gen_gen_conti.yaml \
  --output_dir "${GEN_ROOT}/continuous" --ckpt_path "$CKPT" --seed 42 \
  --benchmark_v2_split seen_continuous --benchmark_v2_maps "${SEEN_MAPS[@]}" \
  --test-gen-batch-size 16 "${ASSET_ARGS[@]}"

# 连续生成：逐图评测与汇总
for map_name in "${SEEN_MAPS[@]}"; do
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py \
    --gt "${GT_ROOT}/${map_name}${GT_SUFFIX}" \
    --pred "${GEN_ROOT}/continuous/gen_imgs/${map_name}" \
    --batch_size 1 --device cuda --paired_size 448 \
    --data_dir data/preprocessed_data --map_name "$map_name" \
    --frame_diff_threshold 2 --min_track_len 4 \
    --clip_length 16 --clip_stride 16 --fvd_size 224 \
    --metric_profile benchmark_v2_core --benchmark_v2_manifest "$V2_MANIFEST" \
    --benchmark_v2_split seen_continuous "${ASSET_ARGS[@]}"
done
python scripts/aggregate_csgo_benchmark_v2_metrics.py maps \
  --manifest "$V2_MANIFEST" --split seen_continuous --maps "${SEEN_MAPS[@]}" \
  --input_root "${GEN_ROOT}/continuous" --kind continuous \
  --output "${GEN_ROOT}/continuous/summary.json"
```

如使用完整数据，将 setup 中的 `ASSET_ARGS=()`、`GT_ROOT=data/preprocessed_data`、`GT_SUFFIX=/imgs` 一并设置；推理与指标命令都使用同一个开关。若完整数据位于其他目录，还须同步修改两个原始测试 YAML 的 `data_dir` 与指标命令的 `--data_dir`。

<a id="exp32-gen-test-12000"></a>

#### Seen-10 TEST: exp32_gen checkpoint-12000

2026-11-16已同步并核对：exp32_gen checkpoint-12000的Seen-10 test离散20000条、连续12800帧推理与十图评测均完成；推理batch16、指标batch1、seed42，结果见[12000步实验记录](CSGO_BENCHMARK_V2_EXP38_SEEN10.md#exp32-gen-test-12000-results-20261116)。本份Trainer状态为12000/13650、35 epochs计划，按中间checkpoint单列，不替换历史final结果。以下命令保留供复现或补跑，默认使用已验证的minimal资源包。
```bash
set -euo pipefail
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CKPT=outputs/csgo_1b/exp32_gen/checkpoint-12000/model.safetensors
test -f "$CKPT"
V2_MANIFEST=data/csgo_benchmark_v2/benchmark_manifest.json
ASSET_ARGS=(--benchmark_v2_asset_manifest data/csgo_benchmark_v2/minimal_dataset_report.json)
GT_ROOT=data/csgo_benchmark_v2/images
GT_SUFFIX=
GEN_ROOT=outputs_eval/benchmark_v2/exp32_gen/checkpoint-12000/test/seed_42/infer_bs16

# 离散生成：推理
CUDA_VISIBLE_DEVICES=0 python eval_csgo.py \
  --csgo_config csgo_configs/test/exp32_gen_gen.yaml \
  --output_dir "${GEN_ROOT}/discrete" --ckpt_path "$CKPT" --seed 42 \
  --benchmark_v2_split seen_discrete_test --benchmark_v2_maps "${SEEN_MAPS[@]}" \
  --test-gen-batch-size 16 "${ASSET_ARGS[@]}"

# 离散生成：逐图评测与汇总
for map_name in "${SEEN_MAPS[@]}"; do
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py \
    --gt "${GT_ROOT}/${map_name}${GT_SUFFIX}" \
    --pred "${GEN_ROOT}/discrete/gen_imgs/${map_name}" \
    --batch_size 1 --device cuda --paired_size 448 \
    --data_dir data/preprocessed_data --map_name "$map_name" \
    --metric_profile benchmark_v2_core --benchmark_v2_manifest "$V2_MANIFEST" \
    --benchmark_v2_split seen_discrete_test "${ASSET_ARGS[@]}"
done
python scripts/aggregate_csgo_benchmark_v2_metrics.py maps \
  --manifest "$V2_MANIFEST" --split seen_discrete_test --maps "${SEEN_MAPS[@]}" \
  --input_root "${GEN_ROOT}/discrete" --kind discrete \
  --output "${GEN_ROOT}/discrete/summary.json"
```

```bash
set -euo pipefail
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CKPT=outputs/csgo_1b/exp32_gen/checkpoint-12000/model.safetensors
test -f "$CKPT"
V2_MANIFEST=data/csgo_benchmark_v2/benchmark_manifest.json
ASSET_ARGS=(--benchmark_v2_asset_manifest data/csgo_benchmark_v2/minimal_dataset_report.json)
GT_ROOT=data/csgo_benchmark_v2/images
GT_SUFFIX=
GEN_ROOT=outputs_eval/benchmark_v2/exp32_gen/checkpoint-12000/test/seed_42/infer_bs16

# 连续生成：推理
CUDA_VISIBLE_DEVICES=1 python eval_csgo.py \
  --csgo_config csgo_configs/test/exp32_gen_gen_conti.yaml \
  --output_dir "${GEN_ROOT}/continuous" --ckpt_path "$CKPT" --seed 42 \
  --benchmark_v2_split seen_continuous --benchmark_v2_maps "${SEEN_MAPS[@]}" \
  --test-gen-batch-size 16 "${ASSET_ARGS[@]}"

# 连续生成：逐图评测与汇总
for map_name in "${SEEN_MAPS[@]}"; do
  CUDA_VISIBLE_DEVICES=1 python benchmark_csgo_v1_conti.py \
    --gt "${GT_ROOT}/${map_name}${GT_SUFFIX}" \
    --pred "${GEN_ROOT}/continuous/gen_imgs/${map_name}" \
    --batch_size 1 --device cuda --paired_size 448 \
    --data_dir data/preprocessed_data --map_name "$map_name" \
    --frame_diff_threshold 2 --min_track_len 4 \
    --clip_length 16 --clip_stride 16 --fvd_size 224 \
    --metric_profile benchmark_v2_core --benchmark_v2_manifest "$V2_MANIFEST" \
    --benchmark_v2_split seen_continuous "${ASSET_ARGS[@]}"
done
python scripts/aggregate_csgo_benchmark_v2_metrics.py maps \
  --manifest "$V2_MANIFEST" --split seen_continuous --maps "${SEEN_MAPS[@]}" \
  --input_root "${GEN_ROOT}/continuous" --kind continuous \
  --output "${GEN_ROOT}/continuous/summary.json"
```

如使用完整数据，将 setup 中的 `ASSET_ARGS=()`、`GT_ROOT=data/preprocessed_data`、`GT_SUFFIX=/imgs` 一并设置；推理与指标命令都使用同一个开关。若完整数据位于其他目录，还须同步修改两个原始测试 YAML 的 `data_dir` 与指标命令的 `--data_dir`。

### exp32_loc
- parent: `exp14_2_loc`; Seen-10 localization-only, LoRA route.
- v2 change: same manifest and Z calibration, with generation head held inactive.

**Training**
```bash
set -euo pipefail
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29566 train_csgo.py --csgo_config csgo_configs/exp32_loc.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp32_loc --num_train_epochs 35 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 4000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm False --lora_r 32 --lora_alpha 64

set -euo pipefail
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29566 train_csgo.py --csgo_config csgo_configs/exp32_loc.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp32_loc --num_train_epochs 50 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm False --lora_r 32 --lora_alpha 64
```

**Inference and metric (same command)**
```bash
set -euo pipefail
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CROSS_MAPS=(cs_office de_golden de_palacio de_vertigo)
CKPT="outputs/csgo_1b/exp32_loc/model.safetensors"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp32_loc_loc.yaml --output_dir outputs_loc/benchmark_v2/exp32_loc/seen --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_maps "${SEEN_MAPS[@]}"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp32_loc_loc.yaml --output_dir outputs_loc/benchmark_v2/exp32_loc/zero_shot/crossmap --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_maps "${CROSS_MAPS[@]}"
```



<a id="exp32-loc-test-16000"></a>

#### Seen-10 TEST: exp32_loc checkpoint-16000

对照 exp38 Stage 2 local4000（从 exp37 checkpoint-12000 继续，累计16000次更新）；这里使用exp32_loc checkpoint-16000，更新次数相同。该checkpoint的Seen-10结果已完成，见[EXP38 Seen-10结果记录](CSGO_BENCHMARK_V2_EXP38_SEEN10.md)。定位评测在 `eval_csgo_loc.py` 推理时直接计算指标，无需额外指标命令。默认使用已验证的 minimal 资源包，推理 batch 为 32；两段命令须在同一个 Bash 会话内按顺序执行。

```bash
set -euo pipefail
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CKPT=outputs/csgo_1b/exp32_loc/checkpoint-16000/model.safetensors
ASSET_ARGS=(--benchmark_v2_asset_manifest data/csgo_benchmark_v2/minimal_dataset_report.json)
LOC_ROOT=outputs_loc/benchmark_v2/exp32_loc/checkpoint-16000/test/seed_42/infer_bs32
```

**Inference and metric (same command)**
```bash
CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py \
  --csgo_config csgo_configs/test/exp32_loc_loc.yaml \
  --output_dir "$LOC_ROOT" --ckpt_path "$CKPT" --seed 42 \
  --benchmark_v2_split seen_discrete_test --benchmark_v2_maps "${SEEN_MAPS[@]}" \
  --test-loc-batch-size 32 "${ASSET_ARGS[@]}"
```

如使用完整数据，将 setup 中的 `ASSET_ARGS=()`；若完整数据位于其他目录，还须修改原始测试 YAML 的 `data_dir`。

#### Seen-10 TEST: exp32_loc checkpoint-12000
**Inference and metric (same command)**
```bash
set -euo pipefail
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CKPT=outputs/csgo_1b/exp32_loc/checkpoint-12000/model.safetensors
ASSET_ARGS=(--benchmark_v2_asset_manifest data/csgo_benchmark_v2/minimal_dataset_report.json)
LOC_ROOT=outputs_loc/benchmark_v2/exp32_loc/checkpoint-12000/test/seed_42/infer_bs32

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py \
  --csgo_config csgo_configs/test/exp32_loc_loc.yaml \
  --output_dir "$LOC_ROOT" --ckpt_path "$CKPT" --seed 42 \
  --benchmark_v2_split seen_discrete_test --benchmark_v2_maps "${SEEN_MAPS[@]}" \
  --test-loc-batch-size 32 "${ASSET_ARGS[@]}"
```

## exp33
- initialization: final Seen-10 `exp31` model; CrossMap-4 joint adaptation, full-head route.
- protocol: support seeds `0..4`, `SHOTS=100/50/20/10`, `MAX_STEPS=400`; evaluate CrossMap query and Seen retention.

**Training**
```bash
set -euo pipefail
SHOTS=100
MAX_STEPS=400
SUPPORT_SEEDS=(0 1 2 3 4)
case "$SHOTS" in
  100|50|20|10)
    BATCH_SIZE=4
    MASTER_PORT=29567
    ;;
  *)
    printf 'unsupported SHOTS=%s\n' "$SHOTS" >&2
    exit 2
    ;;
esac
for SUPPORT_SEED in "${SUPPORT_SEEDS[@]}"; do
  CUDA_VISIBLE_DEVICES=0 torchrun   --nproc_per_node=1   --master_port="$MASTER_PORT"   train_csgo.py   --csgo_config csgo_configs/exp33.yaml   --deepspeed deepspeed_scripts/zero0.json   --model_name_or_path UniLIP-1B   --unilip_factor 10.6   --mllm_hf_path OpenGVLab/InternVL3-1B-hf   --version internvl   --data_type "mix"   --csgo_image_folder data/preprocessed_data   --mm_use_im_start_end False   --mm_use_im_patch_token False   --bf16 True   --output_dir "outputs/csgo_1b/exp33/shot_${SHOTS}/seed_${SUPPORT_SEED}"   --num_train_epochs 10   --per_device_train_batch_size "$BATCH_SIZE"   --per_device_eval_batch_size 4   --gradient_accumulation_steps 32   --max_steps "$MAX_STEPS"   --eval_strategy "no"   --save_strategy "steps"   --save_steps 2000   --save_total_limit 3   --learning_rate 1e-4   --weight_decay 0.   --warmup_ratio 0.003   --lr_scheduler_type "cosine_with_min_lr"   --model_max_length 1024   --logging_steps 1   --tf32 True   --gradient_checkpointing True   --dataloader_num_workers 4   --lazy_preprocess True   --n_query 256   --n_und_query 0   --report_to wandb   --fix_dit False   --fix_connect False   --fix_llm True   --benchmark_v2_support_seed "$SUPPORT_SEED"   --benchmark_v2_shots_per_map "$SHOTS"
done
```

**Inference**
```bash
set -euo pipefail
SHOTS=100
SUPPORT_SEEDS=(0 1 2 3 4)
CROSS_MAPS=(cs_office de_golden de_palacio de_vertigo)
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
for SUPPORT_SEED in "${SUPPORT_SEEDS[@]}"; do
  CKPT="outputs/csgo_1b/exp33/shot_${SHOTS}/seed_${SUPPORT_SEED}/model.safetensors"

  CUDA_VISIBLE_DEVICES=0 python eval_csgo.py   --csgo_config csgo_configs/test/exp33_gen.yaml   --output_dir "outputs_eval/benchmark_v2/exp33/shot_${SHOTS}/seed_${SUPPORT_SEED}/discrete"   --ckpt_path "$CKPT"   --seed 42   --benchmark_v2_split crossmap_query_test   --benchmark_v2_support_seed "$SUPPORT_SEED"   --benchmark_v2_shots_per_map "$SHOTS"   --benchmark_v2_maps "${CROSS_MAPS[@]}"

  CUDA_VISIBLE_DEVICES=0 python eval_csgo.py   --csgo_config csgo_configs/test/exp33_gen_conti.yaml   --output_dir "outputs_eval/benchmark_v2/exp33/shot_${SHOTS}/seed_${SUPPORT_SEED}/continuous"   --ckpt_path "$CKPT"   --seed 42   --benchmark_v2_split crossmap_continuous   --benchmark_v2_support_seed "$SUPPORT_SEED"   --benchmark_v2_shots_per_map "$SHOTS"   --benchmark_v2_maps "${CROSS_MAPS[@]}"

  CUDA_VISIBLE_DEVICES=0 python eval_csgo.py   --csgo_config csgo_configs/test/exp33_gen.yaml   --output_dir "outputs_eval/benchmark_v2/exp33/shot_${SHOTS}/seed_${SUPPORT_SEED}/seen_retention_discrete"   --ckpt_path "$CKPT"   --seed 42   --benchmark_v2_split seen_discrete_test   --benchmark_v2_support_seed "$SUPPORT_SEED"   --benchmark_v2_shots_per_map "$SHOTS"   --benchmark_v2_maps "${SEEN_MAPS[@]}"

  CUDA_VISIBLE_DEVICES=0 python eval_csgo.py   --csgo_config csgo_configs/test/exp33_gen_conti.yaml   --output_dir "outputs_eval/benchmark_v2/exp33/shot_${SHOTS}/seed_${SUPPORT_SEED}/seen_retention_continuous"   --ckpt_path "$CKPT"   --seed 42   --benchmark_v2_split seen_continuous   --benchmark_v2_support_seed "$SUPPORT_SEED"   --benchmark_v2_shots_per_map "$SHOTS"   --benchmark_v2_maps "${SEEN_MAPS[@]}"
done
```

**Inference and metric (same command)**
```bash
set -euo pipefail
SHOTS=100
SUPPORT_SEEDS=(0 1 2 3 4)
CROSS_MAPS=(cs_office de_golden de_palacio de_vertigo)
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
for SUPPORT_SEED in "${SUPPORT_SEEDS[@]}"; do
  CKPT="outputs/csgo_1b/exp33/shot_${SHOTS}/seed_${SUPPORT_SEED}/model.safetensors"

  CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py   --csgo_config csgo_configs/test/exp33_loc.yaml   --output_dir "outputs_loc/benchmark_v2/exp33/shot_${SHOTS}/seed_${SUPPORT_SEED}"   --ckpt_path "$CKPT"   --seed 42   --benchmark_v2_split crossmap_query_test   --benchmark_v2_support_seed "$SUPPORT_SEED"   --benchmark_v2_shots_per_map "$SHOTS"   --benchmark_v2_maps "${CROSS_MAPS[@]}"

  CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py   --csgo_config csgo_configs/test/exp33_loc.yaml   --output_dir "outputs_loc/benchmark_v2/exp33/shot_${SHOTS}/seed_${SUPPORT_SEED}/seen_retention"   --ckpt_path "$CKPT"   --seed 42   --benchmark_v2_split seen_discrete_test   --benchmark_v2_support_seed "$SUPPORT_SEED"   --benchmark_v2_shots_per_map "$SHOTS"   --benchmark_v2_maps "${SEEN_MAPS[@]}"
done
```

**Metric (generation)**
```bash
set -euo pipefail
V2_MANIFEST=data/csgo_benchmark_v2/benchmark_manifest.json
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CROSS_MAPS=(cs_office de_golden de_palacio de_vertigo)
EXTERNAL_LOC_ROOT=csgosquare
EXTERNAL_LOC_CONFIG=configs_reg_newdata/exp5_2.yaml
EXTERNAL_LOC_CKPT=checkpoints_reg_newdata/exp5_2/20251227_091745/current_model.pth
SHOTS=100
SUPPORT_SEEDS=(0 1 2 3 4)
EXPERIMENT=exp33

run_discrete() {
  local input_root="$1"
  local split="$2"
  shift 2
  local map_name
  for map_name in "$@"; do
    CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py     --gt "data/preprocessed_data/${map_name}/imgs"     --pred "${input_root}/gen_imgs/${map_name}"     --batch_size 1     --device cuda     --paired_size 448     --data_dir data/preprocessed_data     --map_name "$map_name"     --benchmark_v2_manifest "$V2_MANIFEST"     --benchmark_v2_split "$split"     --external_loc_repo_root "$EXTERNAL_LOC_ROOT"     --external_loc_config_path "$EXTERNAL_LOC_CONFIG"     --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
  done
}

run_continuous() {
  local input_root="$1"
  local split="$2"
  shift 2
  local map_name
  for map_name in "$@"; do
    CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py     --gt "data/preprocessed_data/${map_name}/imgs"     --pred "${input_root}/gen_imgs/${map_name}"     --batch_size 1     --device cuda     --paired_size 448     --data_dir data/preprocessed_data     --map_name "$map_name"     --frame_diff_threshold 2     --min_track_len 4     --clip_length 16     --clip_stride 16     --fvd_size 224     --benchmark_v2_manifest "$V2_MANIFEST"     --benchmark_v2_split "$split"     --external_loc_repo_root "$EXTERNAL_LOC_ROOT"     --external_loc_config_path "$EXTERNAL_LOC_CONFIG"     --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
  done
}

aggregate_maps() {
  local input_root="$1"
  local split="$2"
  local kind="$3"
  python scripts/aggregate_csgo_benchmark_v2_metrics.py maps   --manifest "$V2_MANIFEST"   --split "$split"   --input_root "$input_root"   --kind "$kind"   --output "${input_root}/summary.json"
}

for SUPPORT_SEED in "${SUPPORT_SEEDS[@]}"; do
  BASE="outputs_eval/benchmark_v2/${EXPERIMENT}/shot_${SHOTS}/seed_${SUPPORT_SEED}"
  run_discrete "${BASE}/discrete" crossmap_query_test "${CROSS_MAPS[@]}"
  aggregate_maps "${BASE}/discrete" crossmap_query_test discrete
  run_continuous "${BASE}/continuous" crossmap_continuous "${CROSS_MAPS[@]}"
  aggregate_maps "${BASE}/continuous" crossmap_continuous continuous
  run_discrete "${BASE}/seen_retention_discrete" seen_discrete_test "${SEEN_MAPS[@]}"
  aggregate_maps "${BASE}/seen_retention_discrete" seen_discrete_test discrete
  run_continuous "${BASE}/seen_retention_continuous" seen_continuous "${SEEN_MAPS[@]}"
  aggregate_maps "${BASE}/seen_retention_continuous" seen_continuous continuous
done

SEED_ROOT="outputs_eval/benchmark_v2/${EXPERIMENT}/shot_${SHOTS}"
python scripts/aggregate_csgo_benchmark_v2_metrics.py seeds --seed_root_pattern "${SEED_ROOT}/seed_{seed}/discrete/summary.json" --seeds "${SUPPORT_SEEDS[@]}" --output "${SEED_ROOT}/benchmark_v2_discrete_crossmap_query_test_support_selection.json"
python scripts/aggregate_csgo_benchmark_v2_metrics.py seeds --seed_root_pattern "${SEED_ROOT}/seed_{seed}/continuous/summary.json" --seeds "${SUPPORT_SEEDS[@]}" --output "${SEED_ROOT}/benchmark_v2_continuous_crossmap_continuous_support_selection.json"
python scripts/aggregate_csgo_benchmark_v2_metrics.py seeds --seed_root_pattern "${SEED_ROOT}/seed_{seed}/seen_retention_discrete/summary.json" --seeds "${SUPPORT_SEEDS[@]}" --output "${SEED_ROOT}/benchmark_v2_discrete_seen_discrete_test_support_selection.json"
python scripts/aggregate_csgo_benchmark_v2_metrics.py seeds --seed_root_pattern "${SEED_ROOT}/seed_{seed}/seen_retention_continuous/summary.json" --seeds "${SUPPORT_SEEDS[@]}" --output "${SEED_ROOT}/benchmark_v2_continuous_seen_continuous_support_selection.json"
```

**Metric aggregation (localization)**
```bash
set -euo pipefail
SHOTS=100
SUPPORT_SEEDS=(0 1 2 3 4)
SEED_ROOT="outputs_loc/benchmark_v2/exp33/shot_${SHOTS}"

python scripts/aggregate_csgo_benchmark_v2_metrics.py seeds --seed_root_pattern "${SEED_ROOT}/seed_{seed}/benchmark_csgo_v2_loc.json" --seeds "${SUPPORT_SEEDS[@]}" --output "${SEED_ROOT}/benchmark_v2_localization_crossmap_query_test_support_selection.json"
python scripts/aggregate_csgo_benchmark_v2_metrics.py seeds --seed_root_pattern "${SEED_ROOT}/seed_{seed}/seen_retention/benchmark_csgo_v2_loc.json" --seeds "${SUPPORT_SEEDS[@]}" --output "${SEED_ROOT}/benchmark_v2_localization_seen_discrete_test_support_selection.json"
```

### exp33_gen
- initialization: final Seen-10 `exp31_gen` model; CrossMap-4 generation-only adaptation, full-head route.
- protocol: support seeds `0..4`, `SHOTS=100/50/20/10`, `MAX_STEPS=400`; batch policy 100/50=>128, 20=>80, 10=>40.

**Training**
```bash
set -euo pipefail
SHOTS=100
MAX_STEPS=400
SUPPORT_SEEDS=(0 1 2 3 4)
case "$SHOTS" in
  100|50)
    BATCH_SIZE=128
    MASTER_PORT=29568
    ;;
  20)
    BATCH_SIZE=80
    MASTER_PORT=29820
    ;;
  10)
    BATCH_SIZE=40
    MASTER_PORT=29810
    ;;
  *)
    printf 'unsupported SHOTS=%s\n' "$SHOTS" >&2
    exit 2
    ;;
esac
for SUPPORT_SEED in "${SUPPORT_SEEDS[@]}"; do
  CUDA_VISIBLE_DEVICES=0 torchrun   --nproc_per_node=1   --master_port="$MASTER_PORT"   train_csgo.py   --csgo_config csgo_configs/exp33_gen.yaml   --deepspeed deepspeed_scripts/zero0.json   --model_name_or_path UniLIP-1B   --unilip_factor 10.6   --mllm_hf_path OpenGVLab/InternVL3-1B-hf   --version internvl   --data_type "mix"   --csgo_image_folder data/preprocessed_data   --mm_use_im_start_end False   --mm_use_im_patch_token False   --bf16 True   --output_dir "outputs/csgo_1b/exp33_gen/shot_${SHOTS}/seed_${SUPPORT_SEED}"   --num_train_epochs 10   --per_device_train_batch_size "$BATCH_SIZE"   --per_device_eval_batch_size 128   --gradient_accumulation_steps 1   --max_steps "$MAX_STEPS"   --eval_strategy "no"   --save_strategy "steps"   --save_steps 4000   --save_total_limit 5   --learning_rate 1e-4   --weight_decay 0.   --warmup_ratio 0.003   --lr_scheduler_type "cosine_with_min_lr"   --model_max_length 1024   --logging_steps 1   --tf32 True   --gradient_checkpointing True   --dataloader_num_workers 4   --lazy_preprocess True   --n_query 256   --n_und_query 0   --report_to wandb   --fix_dit False   --fix_connect False   --fix_llm True   --benchmark_v2_support_seed "$SUPPORT_SEED"   --benchmark_v2_shots_per_map "$SHOTS"
done
```

**Inference**
```bash
set -euo pipefail
SHOTS=100
SUPPORT_SEEDS=(0 1 2 3 4)
CROSS_MAPS=(cs_office de_golden de_palacio de_vertigo)
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
for SUPPORT_SEED in "${SUPPORT_SEEDS[@]}"; do
  CKPT="outputs/csgo_1b/exp33_gen/shot_${SHOTS}/seed_${SUPPORT_SEED}/model.safetensors"

  CUDA_VISIBLE_DEVICES=0 python eval_csgo.py   --csgo_config csgo_configs/test/exp33_gen_gen.yaml   --output_dir "outputs_eval/benchmark_v2/exp33_gen/shot_${SHOTS}/seed_${SUPPORT_SEED}/discrete"   --ckpt_path "$CKPT"   --seed 42   --benchmark_v2_split crossmap_query_test   --benchmark_v2_support_seed "$SUPPORT_SEED"   --benchmark_v2_shots_per_map "$SHOTS"   --benchmark_v2_maps "${CROSS_MAPS[@]}"

  CUDA_VISIBLE_DEVICES=0 python eval_csgo.py   --csgo_config csgo_configs/test/exp33_gen_gen_conti.yaml   --output_dir "outputs_eval/benchmark_v2/exp33_gen/shot_${SHOTS}/seed_${SUPPORT_SEED}/continuous"   --ckpt_path "$CKPT"   --seed 42   --benchmark_v2_split crossmap_continuous   --benchmark_v2_support_seed "$SUPPORT_SEED"   --benchmark_v2_shots_per_map "$SHOTS"   --benchmark_v2_maps "${CROSS_MAPS[@]}"

  CUDA_VISIBLE_DEVICES=0 python eval_csgo.py   --csgo_config csgo_configs/test/exp33_gen_gen.yaml   --output_dir "outputs_eval/benchmark_v2/exp33_gen/shot_${SHOTS}/seed_${SUPPORT_SEED}/seen_retention_discrete"   --ckpt_path "$CKPT"   --seed 42   --benchmark_v2_split seen_discrete_test   --benchmark_v2_support_seed "$SUPPORT_SEED"   --benchmark_v2_shots_per_map "$SHOTS"   --benchmark_v2_maps "${SEEN_MAPS[@]}"

  CUDA_VISIBLE_DEVICES=0 python eval_csgo.py   --csgo_config csgo_configs/test/exp33_gen_gen_conti.yaml   --output_dir "outputs_eval/benchmark_v2/exp33_gen/shot_${SHOTS}/seed_${SUPPORT_SEED}/seen_retention_continuous"   --ckpt_path "$CKPT"   --seed 42   --benchmark_v2_split seen_continuous   --benchmark_v2_support_seed "$SUPPORT_SEED"   --benchmark_v2_shots_per_map "$SHOTS"   --benchmark_v2_maps "${SEEN_MAPS[@]}"
done
```

**Metric**
```bash
set -euo pipefail
V2_MANIFEST=data/csgo_benchmark_v2/benchmark_manifest.json
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CROSS_MAPS=(cs_office de_golden de_palacio de_vertigo)
EXTERNAL_LOC_ROOT=csgosquare
EXTERNAL_LOC_CONFIG=configs_reg_newdata/exp5_2.yaml
EXTERNAL_LOC_CKPT=checkpoints_reg_newdata/exp5_2/20251227_091745/current_model.pth
SHOTS=100
SUPPORT_SEEDS=(0 1 2 3 4)
EXPERIMENT=exp33_gen

run_discrete() {
  local input_root="$1"
  local split="$2"
  shift 2
  local map_name
  for map_name in "$@"; do
    CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py     --gt "data/preprocessed_data/${map_name}/imgs"     --pred "${input_root}/gen_imgs/${map_name}"     --batch_size 1     --device cuda     --paired_size 448     --data_dir data/preprocessed_data     --map_name "$map_name"     --benchmark_v2_manifest "$V2_MANIFEST"     --benchmark_v2_split "$split"     --external_loc_repo_root "$EXTERNAL_LOC_ROOT"     --external_loc_config_path "$EXTERNAL_LOC_CONFIG"     --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
  done
}

run_continuous() {
  local input_root="$1"
  local split="$2"
  shift 2
  local map_name
  for map_name in "$@"; do
    CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py     --gt "data/preprocessed_data/${map_name}/imgs"     --pred "${input_root}/gen_imgs/${map_name}"     --batch_size 1     --device cuda     --paired_size 448     --data_dir data/preprocessed_data     --map_name "$map_name"     --frame_diff_threshold 2     --min_track_len 4     --clip_length 16     --clip_stride 16     --fvd_size 224     --benchmark_v2_manifest "$V2_MANIFEST"     --benchmark_v2_split "$split"     --external_loc_repo_root "$EXTERNAL_LOC_ROOT"     --external_loc_config_path "$EXTERNAL_LOC_CONFIG"     --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
  done
}

aggregate_maps() {
  local input_root="$1"
  local split="$2"
  local kind="$3"
  python scripts/aggregate_csgo_benchmark_v2_metrics.py maps   --manifest "$V2_MANIFEST"   --split "$split"   --input_root "$input_root"   --kind "$kind"   --output "${input_root}/summary.json"
}

for SUPPORT_SEED in "${SUPPORT_SEEDS[@]}"; do
  BASE="outputs_eval/benchmark_v2/${EXPERIMENT}/shot_${SHOTS}/seed_${SUPPORT_SEED}"
  run_discrete "${BASE}/discrete" crossmap_query_test "${CROSS_MAPS[@]}"
  aggregate_maps "${BASE}/discrete" crossmap_query_test discrete
  run_continuous "${BASE}/continuous" crossmap_continuous "${CROSS_MAPS[@]}"
  aggregate_maps "${BASE}/continuous" crossmap_continuous continuous
  run_discrete "${BASE}/seen_retention_discrete" seen_discrete_test "${SEEN_MAPS[@]}"
  aggregate_maps "${BASE}/seen_retention_discrete" seen_discrete_test discrete
  run_continuous "${BASE}/seen_retention_continuous" seen_continuous "${SEEN_MAPS[@]}"
  aggregate_maps "${BASE}/seen_retention_continuous" seen_continuous continuous
done

SEED_ROOT="outputs_eval/benchmark_v2/${EXPERIMENT}/shot_${SHOTS}"
python scripts/aggregate_csgo_benchmark_v2_metrics.py seeds --seed_root_pattern "${SEED_ROOT}/seed_{seed}/discrete/summary.json" --seeds "${SUPPORT_SEEDS[@]}" --output "${SEED_ROOT}/benchmark_v2_discrete_crossmap_query_test_support_selection.json"
python scripts/aggregate_csgo_benchmark_v2_metrics.py seeds --seed_root_pattern "${SEED_ROOT}/seed_{seed}/continuous/summary.json" --seeds "${SUPPORT_SEEDS[@]}" --output "${SEED_ROOT}/benchmark_v2_continuous_crossmap_continuous_support_selection.json"
python scripts/aggregate_csgo_benchmark_v2_metrics.py seeds --seed_root_pattern "${SEED_ROOT}/seed_{seed}/seen_retention_discrete/summary.json" --seeds "${SUPPORT_SEEDS[@]}" --output "${SEED_ROOT}/benchmark_v2_discrete_seen_discrete_test_support_selection.json"
python scripts/aggregate_csgo_benchmark_v2_metrics.py seeds --seed_root_pattern "${SEED_ROOT}/seed_{seed}/seen_retention_continuous/summary.json" --seeds "${SUPPORT_SEEDS[@]}" --output "${SEED_ROOT}/benchmark_v2_continuous_seen_continuous_support_selection.json"
```

### exp33_loc
- initialization: final Seen-10 `exp31_loc` model; CrossMap-4 localization-only adaptation, full-head route.
- protocol: support seeds `0..4`, `SHOTS=100/50/20/10`, `MAX_STEPS=400`; batch policy 100/50=>128, 20=>80, 10=>40.

**Training**
```bash
set -euo pipefail
SHOTS=100
MAX_STEPS=400
SUPPORT_SEEDS=(0 1 2 3 4)
case "$SHOTS" in
  100|50)
    BATCH_SIZE=128
    MASTER_PORT=29569
    ;;
  20)
    BATCH_SIZE=80
    MASTER_PORT=29620
    ;;
  10)
    BATCH_SIZE=40
    MASTER_PORT=29610
    ;;
  *)
    printf 'unsupported SHOTS=%s\n' "$SHOTS" >&2
    exit 2
    ;;
esac
for SUPPORT_SEED in "${SUPPORT_SEEDS[@]}"; do
  CUDA_VISIBLE_DEVICES=0 torchrun   --nproc_per_node=1   --master_port="$MASTER_PORT"   train_csgo.py   --csgo_config csgo_configs/exp33_loc.yaml   --deepspeed deepspeed_scripts/zero0.json   --model_name_or_path UniLIP-1B   --unilip_factor 10.6   --mllm_hf_path OpenGVLab/InternVL3-1B-hf   --version internvl   --data_type "mix"   --csgo_image_folder data/preprocessed_data   --mm_use_im_start_end False   --mm_use_im_patch_token False   --bf16 True   --output_dir "outputs/csgo_1b/exp33_loc/shot_${SHOTS}/seed_${SUPPORT_SEED}"   --num_train_epochs 10   --per_device_train_batch_size "$BATCH_SIZE"   --per_device_eval_batch_size 128   --gradient_accumulation_steps 1   --max_steps "$MAX_STEPS"   --eval_strategy "no"   --save_strategy "steps"   --save_steps 4000   --save_total_limit 4   --learning_rate 1e-4   --weight_decay 0.   --warmup_ratio 0.003   --lr_scheduler_type "cosine_with_min_lr"   --model_max_length 1024   --logging_steps 1   --tf32 True   --gradient_checkpointing True   --dataloader_num_workers 4   --lazy_preprocess True   --n_query 256   --n_und_query 0   --report_to wandb   --fix_dit True   --fix_connect True   --fix_llm True   --benchmark_v2_support_seed "$SUPPORT_SEED"   --benchmark_v2_shots_per_map "$SHOTS"
done
```

**Inference and metric (same command)**
```bash
set -euo pipefail
SHOTS=100
SUPPORT_SEEDS=(0 1 2 3 4)
CROSS_MAPS=(cs_office de_golden de_palacio de_vertigo)
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
for SUPPORT_SEED in "${SUPPORT_SEEDS[@]}"; do
  CKPT="outputs/csgo_1b/exp33_loc/shot_${SHOTS}/seed_${SUPPORT_SEED}/model.safetensors"

  CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py   --csgo_config csgo_configs/test/exp33_loc_loc.yaml   --output_dir "outputs_loc/benchmark_v2/exp33_loc/shot_${SHOTS}/seed_${SUPPORT_SEED}"   --ckpt_path "$CKPT"   --seed 42   --benchmark_v2_split crossmap_query_test   --benchmark_v2_support_seed "$SUPPORT_SEED"   --benchmark_v2_shots_per_map "$SHOTS"   --benchmark_v2_maps "${CROSS_MAPS[@]}"

  CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py   --csgo_config csgo_configs/test/exp33_loc_loc.yaml   --output_dir "outputs_loc/benchmark_v2/exp33_loc/shot_${SHOTS}/seed_${SUPPORT_SEED}/seen_retention"   --ckpt_path "$CKPT"   --seed 42   --benchmark_v2_split seen_discrete_test   --benchmark_v2_support_seed "$SUPPORT_SEED"   --benchmark_v2_shots_per_map "$SHOTS"   --benchmark_v2_maps "${SEEN_MAPS[@]}"
done
```

**Metric aggregation**
```bash
set -euo pipefail
SHOTS=100
SUPPORT_SEEDS=(0 1 2 3 4)
SEED_ROOT="outputs_loc/benchmark_v2/exp33_loc/shot_${SHOTS}"

python scripts/aggregate_csgo_benchmark_v2_metrics.py seeds --seed_root_pattern "${SEED_ROOT}/seed_{seed}/benchmark_csgo_v2_loc.json" --seeds "${SUPPORT_SEEDS[@]}" --output "${SEED_ROOT}/benchmark_v2_localization_crossmap_query_test_support_selection.json"
python scripts/aggregate_csgo_benchmark_v2_metrics.py seeds --seed_root_pattern "${SEED_ROOT}/seed_{seed}/seen_retention/benchmark_csgo_v2_loc.json" --seeds "${SUPPORT_SEEDS[@]}" --output "${SEED_ROOT}/benchmark_v2_localization_seen_discrete_test_support_selection.json"
```

## exp34
- initialization: final Seen-10 `exp32` model; CrossMap-4 joint adaptation, LoRA route.
- protocol: support seeds `0..4`, `SHOTS=100/50/20/10`, `MAX_STEPS=400`; evaluate CrossMap query and Seen retention.

**Training**
```bash
set -euo pipefail
SHOTS=100
MAX_STEPS=400
SUPPORT_SEEDS=(0 1 2 3 4)
case "$SHOTS" in
  100|50|20|10)
    BATCH_SIZE=4
    MASTER_PORT=29570
    ;;
  *)
    printf 'unsupported SHOTS=%s\n' "$SHOTS" >&2
    exit 2
    ;;
esac
for SUPPORT_SEED in "${SUPPORT_SEEDS[@]}"; do
  CUDA_VISIBLE_DEVICES=0 torchrun   --nproc_per_node=1   --master_port="$MASTER_PORT"   train_csgo.py   --csgo_config csgo_configs/exp34.yaml   --deepspeed deepspeed_scripts/zero0.json   --model_name_or_path UniLIP-1B   --unilip_factor 10.6   --mllm_hf_path OpenGVLab/InternVL3-1B-hf   --version internvl   --data_type "mix"   --csgo_image_folder data/preprocessed_data   --mm_use_im_start_end False   --mm_use_im_patch_token False   --bf16 True   --output_dir "outputs/csgo_1b/exp34/shot_${SHOTS}/seed_${SUPPORT_SEED}"   --num_train_epochs 10   --per_device_train_batch_size "$BATCH_SIZE"   --per_device_eval_batch_size 4   --gradient_accumulation_steps 32   --max_steps "$MAX_STEPS"   --eval_strategy "no"   --save_strategy "steps"   --save_steps 2000   --save_total_limit 4   --learning_rate 1e-4   --weight_decay 0.   --warmup_ratio 0.003   --lr_scheduler_type "cosine_with_min_lr"   --model_max_length 1024   --logging_steps 1   --tf32 True   --gradient_checkpointing True   --dataloader_num_workers 4   --lazy_preprocess True   --n_query 256   --n_und_query 0   --report_to wandb   --fix_dit False   --fix_connect False   --fix_llm False   --lora_r 32   --lora_alpha 64   --benchmark_v2_support_seed "$SUPPORT_SEED"   --benchmark_v2_shots_per_map "$SHOTS"
done
```

**Inference**
```bash
set -euo pipefail
SHOTS=100
SUPPORT_SEEDS=(0 1 2 3 4)
CROSS_MAPS=(cs_office de_golden de_palacio de_vertigo)
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
for SUPPORT_SEED in "${SUPPORT_SEEDS[@]}"; do
  CKPT="outputs/csgo_1b/exp34/shot_${SHOTS}/seed_${SUPPORT_SEED}/model.safetensors"

  CUDA_VISIBLE_DEVICES=0 python eval_csgo.py   --csgo_config csgo_configs/test/exp34_gen.yaml   --output_dir "outputs_eval/benchmark_v2/exp34/shot_${SHOTS}/seed_${SUPPORT_SEED}/discrete"   --ckpt_path "$CKPT"   --seed 42   --benchmark_v2_split crossmap_query_test   --benchmark_v2_support_seed "$SUPPORT_SEED"   --benchmark_v2_shots_per_map "$SHOTS"   --benchmark_v2_maps "${CROSS_MAPS[@]}"

  CUDA_VISIBLE_DEVICES=0 python eval_csgo.py   --csgo_config csgo_configs/test/exp34_gen_conti.yaml   --output_dir "outputs_eval/benchmark_v2/exp34/shot_${SHOTS}/seed_${SUPPORT_SEED}/continuous"   --ckpt_path "$CKPT"   --seed 42   --benchmark_v2_split crossmap_continuous   --benchmark_v2_support_seed "$SUPPORT_SEED"   --benchmark_v2_shots_per_map "$SHOTS"   --benchmark_v2_maps "${CROSS_MAPS[@]}"

  CUDA_VISIBLE_DEVICES=0 python eval_csgo.py   --csgo_config csgo_configs/test/exp34_gen.yaml   --output_dir "outputs_eval/benchmark_v2/exp34/shot_${SHOTS}/seed_${SUPPORT_SEED}/seen_retention_discrete"   --ckpt_path "$CKPT"   --seed 42   --benchmark_v2_split seen_discrete_test   --benchmark_v2_support_seed "$SUPPORT_SEED"   --benchmark_v2_shots_per_map "$SHOTS"   --benchmark_v2_maps "${SEEN_MAPS[@]}"

  CUDA_VISIBLE_DEVICES=0 python eval_csgo.py   --csgo_config csgo_configs/test/exp34_gen_conti.yaml   --output_dir "outputs_eval/benchmark_v2/exp34/shot_${SHOTS}/seed_${SUPPORT_SEED}/seen_retention_continuous"   --ckpt_path "$CKPT"   --seed 42   --benchmark_v2_split seen_continuous   --benchmark_v2_support_seed "$SUPPORT_SEED"   --benchmark_v2_shots_per_map "$SHOTS"   --benchmark_v2_maps "${SEEN_MAPS[@]}"
done
```

**Inference and metric (same command)**
```bash
set -euo pipefail
SHOTS=100
SUPPORT_SEEDS=(0 1 2 3 4)
CROSS_MAPS=(cs_office de_golden de_palacio de_vertigo)
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
for SUPPORT_SEED in "${SUPPORT_SEEDS[@]}"; do
  CKPT="outputs/csgo_1b/exp34/shot_${SHOTS}/seed_${SUPPORT_SEED}/model.safetensors"

  CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py   --csgo_config csgo_configs/test/exp34_loc.yaml   --output_dir "outputs_loc/benchmark_v2/exp34/shot_${SHOTS}/seed_${SUPPORT_SEED}"   --ckpt_path "$CKPT"   --seed 42   --benchmark_v2_split crossmap_query_test   --benchmark_v2_support_seed "$SUPPORT_SEED"   --benchmark_v2_shots_per_map "$SHOTS"   --benchmark_v2_maps "${CROSS_MAPS[@]}"

  CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py   --csgo_config csgo_configs/test/exp34_loc.yaml   --output_dir "outputs_loc/benchmark_v2/exp34/shot_${SHOTS}/seed_${SUPPORT_SEED}/seen_retention"   --ckpt_path "$CKPT"   --seed 42   --benchmark_v2_split seen_discrete_test   --benchmark_v2_support_seed "$SUPPORT_SEED"   --benchmark_v2_shots_per_map "$SHOTS"   --benchmark_v2_maps "${SEEN_MAPS[@]}"
done
```

**Metric (generation)**
```bash
set -euo pipefail
V2_MANIFEST=data/csgo_benchmark_v2/benchmark_manifest.json
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CROSS_MAPS=(cs_office de_golden de_palacio de_vertigo)
EXTERNAL_LOC_ROOT=csgosquare
EXTERNAL_LOC_CONFIG=configs_reg_newdata/exp5_2.yaml
EXTERNAL_LOC_CKPT=checkpoints_reg_newdata/exp5_2/20251227_091745/current_model.pth
SHOTS=100
SUPPORT_SEEDS=(0 1 2 3 4)
EXPERIMENT=exp34

run_discrete() {
  local input_root="$1"
  local split="$2"
  shift 2
  local map_name
  for map_name in "$@"; do
    CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py     --gt "data/preprocessed_data/${map_name}/imgs"     --pred "${input_root}/gen_imgs/${map_name}"     --batch_size 1     --device cuda     --paired_size 448     --data_dir data/preprocessed_data     --map_name "$map_name"     --benchmark_v2_manifest "$V2_MANIFEST"     --benchmark_v2_split "$split"     --external_loc_repo_root "$EXTERNAL_LOC_ROOT"     --external_loc_config_path "$EXTERNAL_LOC_CONFIG"     --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
  done
}

run_continuous() {
  local input_root="$1"
  local split="$2"
  shift 2
  local map_name
  for map_name in "$@"; do
    CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py     --gt "data/preprocessed_data/${map_name}/imgs"     --pred "${input_root}/gen_imgs/${map_name}"     --batch_size 1     --device cuda     --paired_size 448     --data_dir data/preprocessed_data     --map_name "$map_name"     --frame_diff_threshold 2     --min_track_len 4     --clip_length 16     --clip_stride 16     --fvd_size 224     --benchmark_v2_manifest "$V2_MANIFEST"     --benchmark_v2_split "$split"     --external_loc_repo_root "$EXTERNAL_LOC_ROOT"     --external_loc_config_path "$EXTERNAL_LOC_CONFIG"     --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
  done
}

aggregate_maps() {
  local input_root="$1"
  local split="$2"
  local kind="$3"
  python scripts/aggregate_csgo_benchmark_v2_metrics.py maps   --manifest "$V2_MANIFEST"   --split "$split"   --input_root "$input_root"   --kind "$kind"   --output "${input_root}/summary.json"
}

for SUPPORT_SEED in "${SUPPORT_SEEDS[@]}"; do
  BASE="outputs_eval/benchmark_v2/${EXPERIMENT}/shot_${SHOTS}/seed_${SUPPORT_SEED}"
  run_discrete "${BASE}/discrete" crossmap_query_test "${CROSS_MAPS[@]}"
  aggregate_maps "${BASE}/discrete" crossmap_query_test discrete
  run_continuous "${BASE}/continuous" crossmap_continuous "${CROSS_MAPS[@]}"
  aggregate_maps "${BASE}/continuous" crossmap_continuous continuous
  run_discrete "${BASE}/seen_retention_discrete" seen_discrete_test "${SEEN_MAPS[@]}"
  aggregate_maps "${BASE}/seen_retention_discrete" seen_discrete_test discrete
  run_continuous "${BASE}/seen_retention_continuous" seen_continuous "${SEEN_MAPS[@]}"
  aggregate_maps "${BASE}/seen_retention_continuous" seen_continuous continuous
done

SEED_ROOT="outputs_eval/benchmark_v2/${EXPERIMENT}/shot_${SHOTS}"
python scripts/aggregate_csgo_benchmark_v2_metrics.py seeds --seed_root_pattern "${SEED_ROOT}/seed_{seed}/discrete/summary.json" --seeds "${SUPPORT_SEEDS[@]}" --output "${SEED_ROOT}/benchmark_v2_discrete_crossmap_query_test_support_selection.json"
python scripts/aggregate_csgo_benchmark_v2_metrics.py seeds --seed_root_pattern "${SEED_ROOT}/seed_{seed}/continuous/summary.json" --seeds "${SUPPORT_SEEDS[@]}" --output "${SEED_ROOT}/benchmark_v2_continuous_crossmap_continuous_support_selection.json"
python scripts/aggregate_csgo_benchmark_v2_metrics.py seeds --seed_root_pattern "${SEED_ROOT}/seed_{seed}/seen_retention_discrete/summary.json" --seeds "${SUPPORT_SEEDS[@]}" --output "${SEED_ROOT}/benchmark_v2_discrete_seen_discrete_test_support_selection.json"
python scripts/aggregate_csgo_benchmark_v2_metrics.py seeds --seed_root_pattern "${SEED_ROOT}/seed_{seed}/seen_retention_continuous/summary.json" --seeds "${SUPPORT_SEEDS[@]}" --output "${SEED_ROOT}/benchmark_v2_continuous_seen_continuous_support_selection.json"
```

**Metric aggregation (localization)**
```bash
set -euo pipefail
SHOTS=100
SUPPORT_SEEDS=(0 1 2 3 4)
SEED_ROOT="outputs_loc/benchmark_v2/exp34/shot_${SHOTS}"

python scripts/aggregate_csgo_benchmark_v2_metrics.py seeds --seed_root_pattern "${SEED_ROOT}/seed_{seed}/benchmark_csgo_v2_loc.json" --seeds "${SUPPORT_SEEDS[@]}" --output "${SEED_ROOT}/benchmark_v2_localization_crossmap_query_test_support_selection.json"
python scripts/aggregate_csgo_benchmark_v2_metrics.py seeds --seed_root_pattern "${SEED_ROOT}/seed_{seed}/seen_retention/benchmark_csgo_v2_loc.json" --seeds "${SUPPORT_SEEDS[@]}" --output "${SEED_ROOT}/benchmark_v2_localization_seen_discrete_test_support_selection.json"
```

### exp34_gen
- initialization: final Seen-10 `exp32_gen` model; CrossMap-4 generation-only adaptation, LoRA route.
- protocol: support seeds `0..4`, `SHOTS=100/50/20/10`, `MAX_STEPS=400`; batch policy 100/50=>128, 20=>80, 10=>40.

**Training**
```bash
set -euo pipefail
SHOTS=100
MAX_STEPS=400
SUPPORT_SEEDS=(0 1 2 3 4)
case "$SHOTS" in
  100|50)
    BATCH_SIZE=128
    MASTER_PORT=29571
    ;;
  20)
    BATCH_SIZE=80
    MASTER_PORT=29920
    ;;
  10)
    BATCH_SIZE=40
    MASTER_PORT=29910
    ;;
  *)
    printf 'unsupported SHOTS=%s\n' "$SHOTS" >&2
    exit 2
    ;;
esac
for SUPPORT_SEED in "${SUPPORT_SEEDS[@]}"; do
  CUDA_VISIBLE_DEVICES=0 torchrun   --nproc_per_node=1   --master_port="$MASTER_PORT"   train_csgo.py   --csgo_config csgo_configs/exp34_gen.yaml   --deepspeed deepspeed_scripts/zero0.json   --model_name_or_path UniLIP-1B   --unilip_factor 10.6   --mllm_hf_path OpenGVLab/InternVL3-1B-hf   --version internvl   --data_type "mix"   --csgo_image_folder data/preprocessed_data   --mm_use_im_start_end False   --mm_use_im_patch_token False   --bf16 True   --output_dir "outputs/csgo_1b/exp34_gen/shot_${SHOTS}/seed_${SUPPORT_SEED}"   --num_train_epochs 10   --per_device_train_batch_size "$BATCH_SIZE"   --per_device_eval_batch_size 128   --gradient_accumulation_steps 1   --max_steps "$MAX_STEPS"   --eval_strategy "no"   --save_strategy "steps"   --save_steps 2000   --save_total_limit 4   --learning_rate 1e-4   --weight_decay 0.   --warmup_ratio 0.003   --lr_scheduler_type "cosine_with_min_lr"   --model_max_length 1024   --logging_steps 1   --tf32 True   --gradient_checkpointing True   --dataloader_num_workers 4   --lazy_preprocess True   --n_query 256   --n_und_query 0   --report_to wandb   --fix_dit False   --fix_connect False   --fix_llm False   --lora_r 32   --lora_alpha 64   --benchmark_v2_support_seed "$SUPPORT_SEED"   --benchmark_v2_shots_per_map "$SHOTS"
done
```

**Inference**
```bash
set -euo pipefail
SHOTS=100
SUPPORT_SEEDS=(0 1 2 3 4)
CROSS_MAPS=(cs_office de_golden de_palacio de_vertigo)
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
for SUPPORT_SEED in "${SUPPORT_SEEDS[@]}"; do
  CKPT="outputs/csgo_1b/exp34_gen/shot_${SHOTS}/seed_${SUPPORT_SEED}/model.safetensors"

  CUDA_VISIBLE_DEVICES=0 python eval_csgo.py   --csgo_config csgo_configs/test/exp34_gen_gen.yaml   --output_dir "outputs_eval/benchmark_v2/exp34_gen/shot_${SHOTS}/seed_${SUPPORT_SEED}/discrete"   --ckpt_path "$CKPT"   --seed 42   --benchmark_v2_split crossmap_query_test   --benchmark_v2_support_seed "$SUPPORT_SEED"   --benchmark_v2_shots_per_map "$SHOTS"   --benchmark_v2_maps "${CROSS_MAPS[@]}"

  CUDA_VISIBLE_DEVICES=0 python eval_csgo.py   --csgo_config csgo_configs/test/exp34_gen_gen_conti.yaml   --output_dir "outputs_eval/benchmark_v2/exp34_gen/shot_${SHOTS}/seed_${SUPPORT_SEED}/continuous"   --ckpt_path "$CKPT"   --seed 42   --benchmark_v2_split crossmap_continuous   --benchmark_v2_support_seed "$SUPPORT_SEED"   --benchmark_v2_shots_per_map "$SHOTS"   --benchmark_v2_maps "${CROSS_MAPS[@]}"

  CUDA_VISIBLE_DEVICES=0 python eval_csgo.py   --csgo_config csgo_configs/test/exp34_gen_gen.yaml   --output_dir "outputs_eval/benchmark_v2/exp34_gen/shot_${SHOTS}/seed_${SUPPORT_SEED}/seen_retention_discrete"   --ckpt_path "$CKPT"   --seed 42   --benchmark_v2_split seen_discrete_test   --benchmark_v2_support_seed "$SUPPORT_SEED"   --benchmark_v2_shots_per_map "$SHOTS"   --benchmark_v2_maps "${SEEN_MAPS[@]}"

  CUDA_VISIBLE_DEVICES=0 python eval_csgo.py   --csgo_config csgo_configs/test/exp34_gen_gen_conti.yaml   --output_dir "outputs_eval/benchmark_v2/exp34_gen/shot_${SHOTS}/seed_${SUPPORT_SEED}/seen_retention_continuous"   --ckpt_path "$CKPT"   --seed 42   --benchmark_v2_split seen_continuous   --benchmark_v2_support_seed "$SUPPORT_SEED"   --benchmark_v2_shots_per_map "$SHOTS"   --benchmark_v2_maps "${SEEN_MAPS[@]}"
done
```

**Metric**
```bash
set -euo pipefail
V2_MANIFEST=data/csgo_benchmark_v2/benchmark_manifest.json
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CROSS_MAPS=(cs_office de_golden de_palacio de_vertigo)
EXTERNAL_LOC_ROOT=csgosquare
EXTERNAL_LOC_CONFIG=configs_reg_newdata/exp5_2.yaml
EXTERNAL_LOC_CKPT=checkpoints_reg_newdata/exp5_2/20251227_091745/current_model.pth
SHOTS=100
SUPPORT_SEEDS=(0 1 2 3 4)
EXPERIMENT=exp34_gen

run_discrete() {
  local input_root="$1"
  local split="$2"
  shift 2
  local map_name
  for map_name in "$@"; do
    CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py     --gt "data/preprocessed_data/${map_name}/imgs"     --pred "${input_root}/gen_imgs/${map_name}"     --batch_size 1     --device cuda     --paired_size 448     --data_dir data/preprocessed_data     --map_name "$map_name"     --benchmark_v2_manifest "$V2_MANIFEST"     --benchmark_v2_split "$split"     --external_loc_repo_root "$EXTERNAL_LOC_ROOT"     --external_loc_config_path "$EXTERNAL_LOC_CONFIG"     --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
  done
}

run_continuous() {
  local input_root="$1"
  local split="$2"
  shift 2
  local map_name
  for map_name in "$@"; do
    CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py     --gt "data/preprocessed_data/${map_name}/imgs"     --pred "${input_root}/gen_imgs/${map_name}"     --batch_size 1     --device cuda     --paired_size 448     --data_dir data/preprocessed_data     --map_name "$map_name"     --frame_diff_threshold 2     --min_track_len 4     --clip_length 16     --clip_stride 16     --fvd_size 224     --benchmark_v2_manifest "$V2_MANIFEST"     --benchmark_v2_split "$split"     --external_loc_repo_root "$EXTERNAL_LOC_ROOT"     --external_loc_config_path "$EXTERNAL_LOC_CONFIG"     --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
  done
}

aggregate_maps() {
  local input_root="$1"
  local split="$2"
  local kind="$3"
  python scripts/aggregate_csgo_benchmark_v2_metrics.py maps   --manifest "$V2_MANIFEST"   --split "$split"   --input_root "$input_root"   --kind "$kind"   --output "${input_root}/summary.json"
}

for SUPPORT_SEED in "${SUPPORT_SEEDS[@]}"; do
  BASE="outputs_eval/benchmark_v2/${EXPERIMENT}/shot_${SHOTS}/seed_${SUPPORT_SEED}"
  run_discrete "${BASE}/discrete" crossmap_query_test "${CROSS_MAPS[@]}"
  aggregate_maps "${BASE}/discrete" crossmap_query_test discrete
  run_continuous "${BASE}/continuous" crossmap_continuous "${CROSS_MAPS[@]}"
  aggregate_maps "${BASE}/continuous" crossmap_continuous continuous
  run_discrete "${BASE}/seen_retention_discrete" seen_discrete_test "${SEEN_MAPS[@]}"
  aggregate_maps "${BASE}/seen_retention_discrete" seen_discrete_test discrete
  run_continuous "${BASE}/seen_retention_continuous" seen_continuous "${SEEN_MAPS[@]}"
  aggregate_maps "${BASE}/seen_retention_continuous" seen_continuous continuous
done

SEED_ROOT="outputs_eval/benchmark_v2/${EXPERIMENT}/shot_${SHOTS}"
python scripts/aggregate_csgo_benchmark_v2_metrics.py seeds --seed_root_pattern "${SEED_ROOT}/seed_{seed}/discrete/summary.json" --seeds "${SUPPORT_SEEDS[@]}" --output "${SEED_ROOT}/benchmark_v2_discrete_crossmap_query_test_support_selection.json"
python scripts/aggregate_csgo_benchmark_v2_metrics.py seeds --seed_root_pattern "${SEED_ROOT}/seed_{seed}/continuous/summary.json" --seeds "${SUPPORT_SEEDS[@]}" --output "${SEED_ROOT}/benchmark_v2_continuous_crossmap_continuous_support_selection.json"
python scripts/aggregate_csgo_benchmark_v2_metrics.py seeds --seed_root_pattern "${SEED_ROOT}/seed_{seed}/seen_retention_discrete/summary.json" --seeds "${SUPPORT_SEEDS[@]}" --output "${SEED_ROOT}/benchmark_v2_discrete_seen_discrete_test_support_selection.json"
python scripts/aggregate_csgo_benchmark_v2_metrics.py seeds --seed_root_pattern "${SEED_ROOT}/seed_{seed}/seen_retention_continuous/summary.json" --seeds "${SUPPORT_SEEDS[@]}" --output "${SEED_ROOT}/benchmark_v2_continuous_seen_continuous_support_selection.json"
```

### exp34_loc
- initialization: final Seen-10 `exp32_loc` model; CrossMap-4 localization-only adaptation, LoRA route.
- protocol: support seeds `0..4`, `SHOTS=100/50/20/10`, `MAX_STEPS=400`; batch policy 100/50=>128, 20=>80, 10=>40.

**Training**
```bash
set -euo pipefail
SHOTS=100
MAX_STEPS=400
SUPPORT_SEEDS=(0 1 2 3 4)
case "$SHOTS" in
  100|50)
    BATCH_SIZE=128
    MASTER_PORT=29572
    ;;
  20)
    BATCH_SIZE=80
    MASTER_PORT=29720
    ;;
  10)
    BATCH_SIZE=40
    MASTER_PORT=29710
    ;;
  *)
    printf 'unsupported SHOTS=%s\n' "$SHOTS" >&2
    exit 2
    ;;
esac
for SUPPORT_SEED in "${SUPPORT_SEEDS[@]}"; do
  CUDA_VISIBLE_DEVICES=0 torchrun   --nproc_per_node=1   --master_port="$MASTER_PORT"   train_csgo.py   --csgo_config csgo_configs/exp34_loc.yaml   --deepspeed deepspeed_scripts/zero0.json   --model_name_or_path UniLIP-1B   --unilip_factor 10.6   --mllm_hf_path OpenGVLab/InternVL3-1B-hf   --version internvl   --data_type "mix"   --csgo_image_folder data/preprocessed_data   --mm_use_im_start_end False   --mm_use_im_patch_token False   --bf16 True   --output_dir "outputs/csgo_1b/exp34_loc/shot_${SHOTS}/seed_${SUPPORT_SEED}"   --num_train_epochs 10   --per_device_train_batch_size "$BATCH_SIZE"   --per_device_eval_batch_size 128   --gradient_accumulation_steps 1   --max_steps "$MAX_STEPS"   --eval_strategy "no"   --save_strategy "steps"   --save_steps 2000   --save_total_limit 4   --learning_rate 1e-4   --weight_decay 0.   --warmup_ratio 0.003   --lr_scheduler_type "cosine_with_min_lr"   --model_max_length 1024   --logging_steps 1   --tf32 True   --gradient_checkpointing True   --dataloader_num_workers 4   --lazy_preprocess True   --n_query 256   --n_und_query 0   --report_to wandb   --fix_dit True   --fix_connect True   --fix_llm False   --lora_r 32   --lora_alpha 64   --benchmark_v2_support_seed "$SUPPORT_SEED"   --benchmark_v2_shots_per_map "$SHOTS"
done
```

**Inference and metric (same command)**
```bash
set -euo pipefail
SHOTS=100
SUPPORT_SEEDS=(0 1 2 3 4)
CROSS_MAPS=(cs_office de_golden de_palacio de_vertigo)
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
for SUPPORT_SEED in "${SUPPORT_SEEDS[@]}"; do
  CKPT="outputs/csgo_1b/exp34_loc/shot_${SHOTS}/seed_${SUPPORT_SEED}/model.safetensors"

  CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py   --csgo_config csgo_configs/test/exp34_loc_loc.yaml   --output_dir "outputs_loc/benchmark_v2/exp34_loc/shot_${SHOTS}/seed_${SUPPORT_SEED}"   --ckpt_path "$CKPT"   --seed 42   --benchmark_v2_split crossmap_query_test   --benchmark_v2_support_seed "$SUPPORT_SEED"   --benchmark_v2_shots_per_map "$SHOTS"   --benchmark_v2_maps "${CROSS_MAPS[@]}"

  CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py   --csgo_config csgo_configs/test/exp34_loc_loc.yaml   --output_dir "outputs_loc/benchmark_v2/exp34_loc/shot_${SHOTS}/seed_${SUPPORT_SEED}/seen_retention"   --ckpt_path "$CKPT"   --seed 42   --benchmark_v2_split seen_discrete_test   --benchmark_v2_support_seed "$SUPPORT_SEED"   --benchmark_v2_shots_per_map "$SHOTS"   --benchmark_v2_maps "${SEEN_MAPS[@]}"
done
```

**Metric aggregation**
```bash
set -euo pipefail
SHOTS=100
SUPPORT_SEEDS=(0 1 2 3 4)
SEED_ROOT="outputs_loc/benchmark_v2/exp34_loc/shot_${SHOTS}"

python scripts/aggregate_csgo_benchmark_v2_metrics.py seeds --seed_root_pattern "${SEED_ROOT}/seed_{seed}/benchmark_csgo_v2_loc.json" --seeds "${SUPPORT_SEEDS[@]}" --output "${SEED_ROOT}/benchmark_v2_localization_crossmap_query_test_support_selection.json"
python scripts/aggregate_csgo_benchmark_v2_metrics.py seeds --seed_root_pattern "${SEED_ROOT}/seed_{seed}/seen_retention/benchmark_csgo_v2_loc.json" --seeds "${SUPPORT_SEEDS[@]}" --output "${SEED_ROOT}/benchmark_v2_localization_seen_discrete_test_support_selection.json"
```

## exp35_cs_office
- exp33-style map-specific CrossMap-4 adaptation; full-head route.
- initialization: final Seen-10 `exp31` model, loaded directly; target map only: `cs_office`.
- protocol: `support_seed=0`, `SHOTS=100/50/20/10`, `MAX_STEPS=400`; query is target-map only and Seen-retention covers all Seen-10 maps.

**Training**
```bash
set -euo pipefail
EXPERIMENT=exp35_cs_office
SHOTS=100
MAX_STEPS=400
SUPPORT_SEED=0
MASTER_PORT=30101
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port="$MASTER_PORT" train_csgo.py --csgo_config csgo_configs/exp35_cs_office.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir "outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED" --num_train_epochs 10 --per_device_train_batch_size 4 --per_device_eval_batch_size 4 --gradient_accumulation_steps 32 --max_steps "$MAX_STEPS" --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS"
```

**Generation inference**
```bash
set -euo pipefail
EXPERIMENT=exp35_cs_office
MAP_NAME=cs_office
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CKPT="outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED/model.safetensors"
BASE="outputs_eval/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen.yaml" --output_dir "$BASE/discrete" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen_conti.yaml" --output_dir "$BASE/continuous" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_continuous --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen.yaml" --output_dir "$BASE/seen_retention_discrete" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen_conti.yaml" --output_dir "$BASE/seen_retention_continuous" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_continuous --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"
```

**Localization inference and metric**
```bash
set -euo pipefail
EXPERIMENT=exp35_cs_office
MAP_NAME=cs_office
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CKPT="outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED/model.safetensors"
LOC_BASE="outputs_loc/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config "csgo_configs/test/$EXPERIMENT_loc.yaml" --output_dir "$LOC_BASE" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config "csgo_configs/test/$EXPERIMENT_loc.yaml" --output_dir "$LOC_BASE/seen_retention" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"
```

**Generation metric**
```bash
set -euo pipefail
V2_MANIFEST=data/csgo_benchmark_v2/benchmark_manifest.json
EXPERIMENT=exp35_cs_office
MAP_NAME=cs_office
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
EXTERNAL_LOC_ROOT=csgosquare
EXTERNAL_LOC_CONFIG=configs_reg_newdata/exp5_2.yaml
EXTERNAL_LOC_CKPT=checkpoints_reg_newdata/exp5_2/20251227_091745/current_model.pth
BASE="outputs_eval/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

run_discrete() {
  local input_root="$1"
  local split="$2"
  local map_name="$3"
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py   --gt "data/preprocessed_data/$map_name/imgs"   --pred "$input_root/gen_imgs/$map_name"   --batch_size 1   --device cuda   --paired_size 448   --data_dir data/preprocessed_data   --map_name "$map_name"   --benchmark_v2_manifest "$V2_MANIFEST"   --benchmark_v2_split "$split"   --external_loc_repo_root "$EXTERNAL_LOC_ROOT"   --external_loc_config_path "$EXTERNAL_LOC_CONFIG"   --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
}

run_continuous() {
  local input_root="$1"
  local split="$2"
  local map_name="$3"
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py   --gt "data/preprocessed_data/$map_name/imgs"   --pred "$input_root/gen_imgs/$map_name"   --batch_size 1   --device cuda   --paired_size 448   --data_dir data/preprocessed_data   --map_name "$map_name"   --frame_diff_threshold 2   --min_track_len 4   --clip_length 16   --clip_stride 16   --fvd_size 224   --benchmark_v2_manifest "$V2_MANIFEST"   --benchmark_v2_split "$split"   --external_loc_repo_root "$EXTERNAL_LOC_ROOT"   --external_loc_config_path "$EXTERNAL_LOC_CONFIG"   --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
}

aggregate_maps() {
  local input_root="$1"
  local split="$2"
  local kind="$3"
  python scripts/aggregate_csgo_benchmark_v2_metrics.py maps   --manifest "$V2_MANIFEST"   --split "$split"   --input_root "$input_root"   --kind "$kind"   --output "$input_root/summary.json"
}

run_discrete "$BASE/discrete" crossmap_query_test "$MAP_NAME"
run_continuous "$BASE/continuous" crossmap_continuous "$MAP_NAME"

for map_name in "${SEEN_MAPS[@]}"; do
  run_discrete "$BASE/seen_retention_discrete" seen_discrete_test "$map_name"
done
aggregate_maps "$BASE/seen_retention_discrete" seen_discrete_test discrete

for map_name in "${SEEN_MAPS[@]}"; do
  run_continuous "$BASE/seen_retention_continuous" seen_continuous "$map_name"
done
aggregate_maps "$BASE/seen_retention_continuous" seen_continuous continuous
```
### exp35_gen_cs_office
- map-specific generation-only adaptation; direct initialization from final Seen-10 `exp31_gen`; target map only: `cs_office`.
- protocol: `support_seed=0`, `SHOTS=100/50/20/10`, `MAX_STEPS=400`; train batch is `SHOTS`, eval batch `128`, accumulation `1`.

**Training**
```bash
set -euo pipefail
EXPERIMENT=exp35_gen_cs_office
SHOTS=100
MAX_STEPS=400
SUPPORT_SEED=0
case "$SHOTS" in
  100) BATCH_SIZE="$SHOTS"; MASTER_PORT=30102 ;;
  50) BATCH_SIZE="$SHOTS"; MASTER_PORT=30103 ;;
  20) BATCH_SIZE="$SHOTS"; MASTER_PORT=30104 ;;
  10) BATCH_SIZE="$SHOTS"; MASTER_PORT=30105 ;;
  *)
    printf 'unsupported SHOTS=%s\n' "$SHOTS" >&2
    exit 2
    ;;
esac
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port="$MASTER_PORT" train_csgo.py --csgo_config csgo_configs/exp35_gen_cs_office.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir "outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED" --num_train_epochs 10 --per_device_train_batch_size "$BATCH_SIZE" --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --max_steps "$MAX_STEPS" --eval_strategy "no" --save_strategy "steps" --save_steps 4000 --save_total_limit 5 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS"
```

**Generation inference**
```bash
set -euo pipefail
EXPERIMENT=exp35_gen_cs_office
MAP_NAME=cs_office
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CKPT="outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED/model.safetensors"
BASE="outputs_eval/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen.yaml" --output_dir "$BASE/discrete" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen_conti.yaml" --output_dir "$BASE/continuous" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_continuous --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen.yaml" --output_dir "$BASE/seen_retention_discrete" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen_conti.yaml" --output_dir "$BASE/seen_retention_continuous" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_continuous --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"
```

**Metric**
```bash
set -euo pipefail
V2_MANIFEST=data/csgo_benchmark_v2/benchmark_manifest.json
EXPERIMENT=exp35_gen_cs_office
MAP_NAME=cs_office
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
EXTERNAL_LOC_ROOT=csgosquare
EXTERNAL_LOC_CONFIG=configs_reg_newdata/exp5_2.yaml
EXTERNAL_LOC_CKPT=checkpoints_reg_newdata/exp5_2/20251227_091745/current_model.pth
BASE="outputs_eval/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

run_discrete() {
  local input_root="$1"
  local split="$2"
  local map_name="$3"
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py   --gt "data/preprocessed_data/$map_name/imgs"   --pred "$input_root/gen_imgs/$map_name"   --batch_size 1   --device cuda   --paired_size 448   --data_dir data/preprocessed_data   --map_name "$map_name"   --benchmark_v2_manifest "$V2_MANIFEST"   --benchmark_v2_split "$split"   --external_loc_repo_root "$EXTERNAL_LOC_ROOT"   --external_loc_config_path "$EXTERNAL_LOC_CONFIG"   --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
}

run_continuous() {
  local input_root="$1"
  local split="$2"
  local map_name="$3"
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py   --gt "data/preprocessed_data/$map_name/imgs"   --pred "$input_root/gen_imgs/$map_name"   --batch_size 1   --device cuda   --paired_size 448   --data_dir data/preprocessed_data   --map_name "$map_name"   --frame_diff_threshold 2   --min_track_len 4   --clip_length 16   --clip_stride 16   --fvd_size 224   --benchmark_v2_manifest "$V2_MANIFEST"   --benchmark_v2_split "$split"   --external_loc_repo_root "$EXTERNAL_LOC_ROOT"   --external_loc_config_path "$EXTERNAL_LOC_CONFIG"   --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
}

aggregate_maps() {
  local input_root="$1"
  local split="$2"
  local kind="$3"
  python scripts/aggregate_csgo_benchmark_v2_metrics.py maps   --manifest "$V2_MANIFEST"   --split "$split"   --input_root "$input_root"   --kind "$kind"   --output "$input_root/summary.json"
}

run_discrete "$BASE/discrete" crossmap_query_test "$MAP_NAME"
run_continuous "$BASE/continuous" crossmap_continuous "$MAP_NAME"

for map_name in "${SEEN_MAPS[@]}"; do
  run_discrete "$BASE/seen_retention_discrete" seen_discrete_test "$map_name"
done
aggregate_maps "$BASE/seen_retention_discrete" seen_discrete_test discrete

for map_name in "${SEEN_MAPS[@]}"; do
  run_continuous "$BASE/seen_retention_continuous" seen_continuous "$map_name"
done
aggregate_maps "$BASE/seen_retention_continuous" seen_continuous continuous
```
### exp35_loc_cs_office
- map-specific localization-only adaptation; direct initialization from final Seen-10 `exp31_loc`; target map only: `cs_office`.
- protocol: `support_seed=0`, `SHOTS=100/50/20/10`, `MAX_STEPS=400`; train batch is `SHOTS`, eval batch `128`, accumulation `1`.

**Training**
```bash
set -euo pipefail
EXPERIMENT=exp35_loc_cs_office
SHOTS=100
MAX_STEPS=400
SUPPORT_SEED=0
case "$SHOTS" in
  100) BATCH_SIZE="$SHOTS"; MASTER_PORT=30106 ;;
  50) BATCH_SIZE="$SHOTS"; MASTER_PORT=30107 ;;
  20) BATCH_SIZE="$SHOTS"; MASTER_PORT=30108 ;;
  10) BATCH_SIZE="$SHOTS"; MASTER_PORT=30109 ;;
  *)
    printf 'unsupported SHOTS=%s\n' "$SHOTS" >&2
    exit 2
    ;;
esac
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port="$MASTER_PORT" train_csgo.py --csgo_config csgo_configs/exp35_loc_cs_office.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir "outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED" --num_train_epochs 10 --per_device_train_batch_size "$BATCH_SIZE" --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --max_steps "$MAX_STEPS" --eval_strategy "no" --save_strategy "steps" --save_steps 4000 --save_total_limit 5 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm True --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS"
```

**Inference and metric**
```bash
set -euo pipefail
EXPERIMENT=exp35_loc_cs_office
MAP_NAME=cs_office
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CKPT="outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED/model.safetensors"
LOC_BASE="outputs_loc/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config "csgo_configs/test/$EXPERIMENT_loc.yaml" --output_dir "$LOC_BASE" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config "csgo_configs/test/$EXPERIMENT_loc.yaml" --output_dir "$LOC_BASE/seen_retention" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"
```

## exp35_de_golden
- exp33-style map-specific CrossMap-4 adaptation; full-head route.
- initialization: final Seen-10 `exp31` model, loaded directly; target map only: `de_golden`.
- protocol: `support_seed=0`, `SHOTS=100/50/20/10`, `MAX_STEPS=400`; query is target-map only and Seen-retention covers all Seen-10 maps.

**Training**
```bash
set -euo pipefail
EXPERIMENT=exp35_de_golden
SHOTS=100
MAX_STEPS=400
SUPPORT_SEED=0
MASTER_PORT=30110
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port="$MASTER_PORT" train_csgo.py --csgo_config csgo_configs/exp35_de_golden.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir "outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED" --num_train_epochs 10 --per_device_train_batch_size 4 --per_device_eval_batch_size 4 --gradient_accumulation_steps 32 --max_steps "$MAX_STEPS" --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS"
```

**Generation inference**
```bash
set -euo pipefail
EXPERIMENT=exp35_de_golden
MAP_NAME=de_golden
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CKPT="outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED/model.safetensors"
BASE="outputs_eval/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen.yaml" --output_dir "$BASE/discrete" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen_conti.yaml" --output_dir "$BASE/continuous" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_continuous --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen.yaml" --output_dir "$BASE/seen_retention_discrete" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen_conti.yaml" --output_dir "$BASE/seen_retention_continuous" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_continuous --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"
```

**Localization inference and metric**
```bash
set -euo pipefail
EXPERIMENT=exp35_de_golden
MAP_NAME=de_golden
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CKPT="outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED/model.safetensors"
LOC_BASE="outputs_loc/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config "csgo_configs/test/$EXPERIMENT_loc.yaml" --output_dir "$LOC_BASE" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config "csgo_configs/test/$EXPERIMENT_loc.yaml" --output_dir "$LOC_BASE/seen_retention" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"
```

**Generation metric**
```bash
set -euo pipefail
V2_MANIFEST=data/csgo_benchmark_v2/benchmark_manifest.json
EXPERIMENT=exp35_de_golden
MAP_NAME=de_golden
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
EXTERNAL_LOC_ROOT=csgosquare
EXTERNAL_LOC_CONFIG=configs_reg_newdata/exp5_2.yaml
EXTERNAL_LOC_CKPT=checkpoints_reg_newdata/exp5_2/20251227_091745/current_model.pth
BASE="outputs_eval/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

run_discrete() {
  local input_root="$1"
  local split="$2"
  local map_name="$3"
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py   --gt "data/preprocessed_data/$map_name/imgs"   --pred "$input_root/gen_imgs/$map_name"   --batch_size 1   --device cuda   --paired_size 448   --data_dir data/preprocessed_data   --map_name "$map_name"   --benchmark_v2_manifest "$V2_MANIFEST"   --benchmark_v2_split "$split"   --external_loc_repo_root "$EXTERNAL_LOC_ROOT"   --external_loc_config_path "$EXTERNAL_LOC_CONFIG"   --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
}

run_continuous() {
  local input_root="$1"
  local split="$2"
  local map_name="$3"
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py   --gt "data/preprocessed_data/$map_name/imgs"   --pred "$input_root/gen_imgs/$map_name"   --batch_size 1   --device cuda   --paired_size 448   --data_dir data/preprocessed_data   --map_name "$map_name"   --frame_diff_threshold 2   --min_track_len 4   --clip_length 16   --clip_stride 16   --fvd_size 224   --benchmark_v2_manifest "$V2_MANIFEST"   --benchmark_v2_split "$split"   --external_loc_repo_root "$EXTERNAL_LOC_ROOT"   --external_loc_config_path "$EXTERNAL_LOC_CONFIG"   --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
}

aggregate_maps() {
  local input_root="$1"
  local split="$2"
  local kind="$3"
  python scripts/aggregate_csgo_benchmark_v2_metrics.py maps   --manifest "$V2_MANIFEST"   --split "$split"   --input_root "$input_root"   --kind "$kind"   --output "$input_root/summary.json"
}

run_discrete "$BASE/discrete" crossmap_query_test "$MAP_NAME"
run_continuous "$BASE/continuous" crossmap_continuous "$MAP_NAME"

for map_name in "${SEEN_MAPS[@]}"; do
  run_discrete "$BASE/seen_retention_discrete" seen_discrete_test "$map_name"
done
aggregate_maps "$BASE/seen_retention_discrete" seen_discrete_test discrete

for map_name in "${SEEN_MAPS[@]}"; do
  run_continuous "$BASE/seen_retention_continuous" seen_continuous "$map_name"
done
aggregate_maps "$BASE/seen_retention_continuous" seen_continuous continuous
```
### exp35_gen_de_golden
- map-specific generation-only adaptation; direct initialization from final Seen-10 `exp31_gen`; target map only: `de_golden`.
- protocol: `support_seed=0`, `SHOTS=100/50/20/10`, `MAX_STEPS=400`; train batch is `SHOTS`, eval batch `128`, accumulation `1`.

**Training**
```bash
set -euo pipefail
EXPERIMENT=exp35_gen_de_golden
SHOTS=100
MAX_STEPS=400
SUPPORT_SEED=0
case "$SHOTS" in
  100) BATCH_SIZE="$SHOTS"; MASTER_PORT=30111 ;;
  50) BATCH_SIZE="$SHOTS"; MASTER_PORT=30112 ;;
  20) BATCH_SIZE="$SHOTS"; MASTER_PORT=30113 ;;
  10) BATCH_SIZE="$SHOTS"; MASTER_PORT=30114 ;;
  *)
    printf 'unsupported SHOTS=%s\n' "$SHOTS" >&2
    exit 2
    ;;
esac
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port="$MASTER_PORT" train_csgo.py --csgo_config csgo_configs/exp35_gen_de_golden.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir "outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED" --num_train_epochs 10 --per_device_train_batch_size "$BATCH_SIZE" --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --max_steps "$MAX_STEPS" --eval_strategy "no" --save_strategy "steps" --save_steps 4000 --save_total_limit 5 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS"
```

**Generation inference**
```bash
set -euo pipefail
EXPERIMENT=exp35_gen_de_golden
MAP_NAME=de_golden
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CKPT="outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED/model.safetensors"
BASE="outputs_eval/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen.yaml" --output_dir "$BASE/discrete" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen_conti.yaml" --output_dir "$BASE/continuous" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_continuous --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen.yaml" --output_dir "$BASE/seen_retention_discrete" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen_conti.yaml" --output_dir "$BASE/seen_retention_continuous" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_continuous --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"
```

**Metric**
```bash
set -euo pipefail
V2_MANIFEST=data/csgo_benchmark_v2/benchmark_manifest.json
EXPERIMENT=exp35_gen_de_golden
MAP_NAME=de_golden
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
EXTERNAL_LOC_ROOT=csgosquare
EXTERNAL_LOC_CONFIG=configs_reg_newdata/exp5_2.yaml
EXTERNAL_LOC_CKPT=checkpoints_reg_newdata/exp5_2/20251227_091745/current_model.pth
BASE="outputs_eval/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

run_discrete() {
  local input_root="$1"
  local split="$2"
  local map_name="$3"
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py   --gt "data/preprocessed_data/$map_name/imgs"   --pred "$input_root/gen_imgs/$map_name"   --batch_size 1   --device cuda   --paired_size 448   --data_dir data/preprocessed_data   --map_name "$map_name"   --benchmark_v2_manifest "$V2_MANIFEST"   --benchmark_v2_split "$split"   --external_loc_repo_root "$EXTERNAL_LOC_ROOT"   --external_loc_config_path "$EXTERNAL_LOC_CONFIG"   --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
}

run_continuous() {
  local input_root="$1"
  local split="$2"
  local map_name="$3"
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py   --gt "data/preprocessed_data/$map_name/imgs"   --pred "$input_root/gen_imgs/$map_name"   --batch_size 1   --device cuda   --paired_size 448   --data_dir data/preprocessed_data   --map_name "$map_name"   --frame_diff_threshold 2   --min_track_len 4   --clip_length 16   --clip_stride 16   --fvd_size 224   --benchmark_v2_manifest "$V2_MANIFEST"   --benchmark_v2_split "$split"   --external_loc_repo_root "$EXTERNAL_LOC_ROOT"   --external_loc_config_path "$EXTERNAL_LOC_CONFIG"   --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
}

aggregate_maps() {
  local input_root="$1"
  local split="$2"
  local kind="$3"
  python scripts/aggregate_csgo_benchmark_v2_metrics.py maps   --manifest "$V2_MANIFEST"   --split "$split"   --input_root "$input_root"   --kind "$kind"   --output "$input_root/summary.json"
}

run_discrete "$BASE/discrete" crossmap_query_test "$MAP_NAME"
run_continuous "$BASE/continuous" crossmap_continuous "$MAP_NAME"

for map_name in "${SEEN_MAPS[@]}"; do
  run_discrete "$BASE/seen_retention_discrete" seen_discrete_test "$map_name"
done
aggregate_maps "$BASE/seen_retention_discrete" seen_discrete_test discrete

for map_name in "${SEEN_MAPS[@]}"; do
  run_continuous "$BASE/seen_retention_continuous" seen_continuous "$map_name"
done
aggregate_maps "$BASE/seen_retention_continuous" seen_continuous continuous
```
### exp35_loc_de_golden
- map-specific localization-only adaptation; direct initialization from final Seen-10 `exp31_loc`; target map only: `de_golden`.
- protocol: `support_seed=0`, `SHOTS=100/50/20/10`, `MAX_STEPS=400`; train batch is `SHOTS`, eval batch `128`, accumulation `1`.

**Training**
```bash
set -euo pipefail
EXPERIMENT=exp35_loc_de_golden
SHOTS=100
MAX_STEPS=400
SUPPORT_SEED=0
case "$SHOTS" in
  100) BATCH_SIZE="$SHOTS"; MASTER_PORT=30115 ;;
  50) BATCH_SIZE="$SHOTS"; MASTER_PORT=30116 ;;
  20) BATCH_SIZE="$SHOTS"; MASTER_PORT=30117 ;;
  10) BATCH_SIZE="$SHOTS"; MASTER_PORT=30118 ;;
  *)
    printf 'unsupported SHOTS=%s\n' "$SHOTS" >&2
    exit 2
    ;;
esac
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port="$MASTER_PORT" train_csgo.py --csgo_config csgo_configs/exp35_loc_de_golden.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir "outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED" --num_train_epochs 10 --per_device_train_batch_size "$BATCH_SIZE" --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --max_steps "$MAX_STEPS" --eval_strategy "no" --save_strategy "steps" --save_steps 4000 --save_total_limit 5 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm True --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS"
```

**Inference and metric**
```bash
set -euo pipefail
EXPERIMENT=exp35_loc_de_golden
MAP_NAME=de_golden
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CKPT="outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED/model.safetensors"
LOC_BASE="outputs_loc/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config "csgo_configs/test/$EXPERIMENT_loc.yaml" --output_dir "$LOC_BASE" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config "csgo_configs/test/$EXPERIMENT_loc.yaml" --output_dir "$LOC_BASE/seen_retention" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"
```

## exp35_de_palacio
- exp33-style map-specific CrossMap-4 adaptation; full-head route.
- initialization: final Seen-10 `exp31` model, loaded directly; target map only: `de_palacio`.
- protocol: `support_seed=0`, `SHOTS=100/50/20/10`, `MAX_STEPS=400`; query is target-map only and Seen-retention covers all Seen-10 maps.

**Training**
```bash
set -euo pipefail
EXPERIMENT=exp35_de_palacio
SHOTS=100
MAX_STEPS=400
SUPPORT_SEED=0
MASTER_PORT=30119
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port="$MASTER_PORT" train_csgo.py --csgo_config csgo_configs/exp35_de_palacio.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir "outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED" --num_train_epochs 10 --per_device_train_batch_size 4 --per_device_eval_batch_size 4 --gradient_accumulation_steps 32 --max_steps "$MAX_STEPS" --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS"
```

**Generation inference**
```bash
set -euo pipefail
EXPERIMENT=exp35_de_palacio
MAP_NAME=de_palacio
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CKPT="outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED/model.safetensors"
BASE="outputs_eval/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen.yaml" --output_dir "$BASE/discrete" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen_conti.yaml" --output_dir "$BASE/continuous" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_continuous --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen.yaml" --output_dir "$BASE/seen_retention_discrete" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen_conti.yaml" --output_dir "$BASE/seen_retention_continuous" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_continuous --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"
```

**Localization inference and metric**
```bash
set -euo pipefail
EXPERIMENT=exp35_de_palacio
MAP_NAME=de_palacio
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CKPT="outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED/model.safetensors"
LOC_BASE="outputs_loc/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config "csgo_configs/test/$EXPERIMENT_loc.yaml" --output_dir "$LOC_BASE" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config "csgo_configs/test/$EXPERIMENT_loc.yaml" --output_dir "$LOC_BASE/seen_retention" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"
```

**Generation metric**
```bash
set -euo pipefail
V2_MANIFEST=data/csgo_benchmark_v2/benchmark_manifest.json
EXPERIMENT=exp35_de_palacio
MAP_NAME=de_palacio
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
EXTERNAL_LOC_ROOT=csgosquare
EXTERNAL_LOC_CONFIG=configs_reg_newdata/exp5_2.yaml
EXTERNAL_LOC_CKPT=checkpoints_reg_newdata/exp5_2/20251227_091745/current_model.pth
BASE="outputs_eval/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

run_discrete() {
  local input_root="$1"
  local split="$2"
  local map_name="$3"
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py   --gt "data/preprocessed_data/$map_name/imgs"   --pred "$input_root/gen_imgs/$map_name"   --batch_size 1   --device cuda   --paired_size 448   --data_dir data/preprocessed_data   --map_name "$map_name"   --benchmark_v2_manifest "$V2_MANIFEST"   --benchmark_v2_split "$split"   --external_loc_repo_root "$EXTERNAL_LOC_ROOT"   --external_loc_config_path "$EXTERNAL_LOC_CONFIG"   --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
}

run_continuous() {
  local input_root="$1"
  local split="$2"
  local map_name="$3"
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py   --gt "data/preprocessed_data/$map_name/imgs"   --pred "$input_root/gen_imgs/$map_name"   --batch_size 1   --device cuda   --paired_size 448   --data_dir data/preprocessed_data   --map_name "$map_name"   --frame_diff_threshold 2   --min_track_len 4   --clip_length 16   --clip_stride 16   --fvd_size 224   --benchmark_v2_manifest "$V2_MANIFEST"   --benchmark_v2_split "$split"   --external_loc_repo_root "$EXTERNAL_LOC_ROOT"   --external_loc_config_path "$EXTERNAL_LOC_CONFIG"   --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
}

aggregate_maps() {
  local input_root="$1"
  local split="$2"
  local kind="$3"
  python scripts/aggregate_csgo_benchmark_v2_metrics.py maps   --manifest "$V2_MANIFEST"   --split "$split"   --input_root "$input_root"   --kind "$kind"   --output "$input_root/summary.json"
}

run_discrete "$BASE/discrete" crossmap_query_test "$MAP_NAME"
run_continuous "$BASE/continuous" crossmap_continuous "$MAP_NAME"

for map_name in "${SEEN_MAPS[@]}"; do
  run_discrete "$BASE/seen_retention_discrete" seen_discrete_test "$map_name"
done
aggregate_maps "$BASE/seen_retention_discrete" seen_discrete_test discrete

for map_name in "${SEEN_MAPS[@]}"; do
  run_continuous "$BASE/seen_retention_continuous" seen_continuous "$map_name"
done
aggregate_maps "$BASE/seen_retention_continuous" seen_continuous continuous
```
### exp35_gen_de_palacio
- map-specific generation-only adaptation; direct initialization from final Seen-10 `exp31_gen`; target map only: `de_palacio`.
- protocol: `support_seed=0`, `SHOTS=100/50/20/10`, `MAX_STEPS=400`; train batch is `SHOTS`, eval batch `128`, accumulation `1`.

**Training**
```bash
set -euo pipefail
EXPERIMENT=exp35_gen_de_palacio
SHOTS=100
MAX_STEPS=400
SUPPORT_SEED=0
case "$SHOTS" in
  100) BATCH_SIZE="$SHOTS"; MASTER_PORT=30120 ;;
  50) BATCH_SIZE="$SHOTS"; MASTER_PORT=30121 ;;
  20) BATCH_SIZE="$SHOTS"; MASTER_PORT=30122 ;;
  10) BATCH_SIZE="$SHOTS"; MASTER_PORT=30123 ;;
  *)
    printf 'unsupported SHOTS=%s\n' "$SHOTS" >&2
    exit 2
    ;;
esac
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port="$MASTER_PORT" train_csgo.py --csgo_config csgo_configs/exp35_gen_de_palacio.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir "outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED" --num_train_epochs 10 --per_device_train_batch_size "$BATCH_SIZE" --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --max_steps "$MAX_STEPS" --eval_strategy "no" --save_strategy "steps" --save_steps 4000 --save_total_limit 5 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS"
```

**Generation inference**
```bash
set -euo pipefail
EXPERIMENT=exp35_gen_de_palacio
MAP_NAME=de_palacio
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CKPT="outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED/model.safetensors"
BASE="outputs_eval/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen.yaml" --output_dir "$BASE/discrete" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen_conti.yaml" --output_dir "$BASE/continuous" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_continuous --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen.yaml" --output_dir "$BASE/seen_retention_discrete" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen_conti.yaml" --output_dir "$BASE/seen_retention_continuous" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_continuous --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"
```

**Metric**
```bash
set -euo pipefail
V2_MANIFEST=data/csgo_benchmark_v2/benchmark_manifest.json
EXPERIMENT=exp35_gen_de_palacio
MAP_NAME=de_palacio
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
EXTERNAL_LOC_ROOT=csgosquare
EXTERNAL_LOC_CONFIG=configs_reg_newdata/exp5_2.yaml
EXTERNAL_LOC_CKPT=checkpoints_reg_newdata/exp5_2/20251227_091745/current_model.pth
BASE="outputs_eval/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

run_discrete() {
  local input_root="$1"
  local split="$2"
  local map_name="$3"
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py   --gt "data/preprocessed_data/$map_name/imgs"   --pred "$input_root/gen_imgs/$map_name"   --batch_size 1   --device cuda   --paired_size 448   --data_dir data/preprocessed_data   --map_name "$map_name"   --benchmark_v2_manifest "$V2_MANIFEST"   --benchmark_v2_split "$split"   --external_loc_repo_root "$EXTERNAL_LOC_ROOT"   --external_loc_config_path "$EXTERNAL_LOC_CONFIG"   --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
}

run_continuous() {
  local input_root="$1"
  local split="$2"
  local map_name="$3"
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py   --gt "data/preprocessed_data/$map_name/imgs"   --pred "$input_root/gen_imgs/$map_name"   --batch_size 1   --device cuda   --paired_size 448   --data_dir data/preprocessed_data   --map_name "$map_name"   --frame_diff_threshold 2   --min_track_len 4   --clip_length 16   --clip_stride 16   --fvd_size 224   --benchmark_v2_manifest "$V2_MANIFEST"   --benchmark_v2_split "$split"   --external_loc_repo_root "$EXTERNAL_LOC_ROOT"   --external_loc_config_path "$EXTERNAL_LOC_CONFIG"   --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
}

aggregate_maps() {
  local input_root="$1"
  local split="$2"
  local kind="$3"
  python scripts/aggregate_csgo_benchmark_v2_metrics.py maps   --manifest "$V2_MANIFEST"   --split "$split"   --input_root "$input_root"   --kind "$kind"   --output "$input_root/summary.json"
}

run_discrete "$BASE/discrete" crossmap_query_test "$MAP_NAME"
run_continuous "$BASE/continuous" crossmap_continuous "$MAP_NAME"

for map_name in "${SEEN_MAPS[@]}"; do
  run_discrete "$BASE/seen_retention_discrete" seen_discrete_test "$map_name"
done
aggregate_maps "$BASE/seen_retention_discrete" seen_discrete_test discrete

for map_name in "${SEEN_MAPS[@]}"; do
  run_continuous "$BASE/seen_retention_continuous" seen_continuous "$map_name"
done
aggregate_maps "$BASE/seen_retention_continuous" seen_continuous continuous
```
### exp35_loc_de_palacio
- map-specific localization-only adaptation; direct initialization from final Seen-10 `exp31_loc`; target map only: `de_palacio`.
- protocol: `support_seed=0`, `SHOTS=100/50/20/10`, `MAX_STEPS=400`; train batch is `SHOTS`, eval batch `128`, accumulation `1`.

**Training**
```bash
set -euo pipefail
EXPERIMENT=exp35_loc_de_palacio
SHOTS=100
MAX_STEPS=400
SUPPORT_SEED=0
case "$SHOTS" in
  100) BATCH_SIZE="$SHOTS"; MASTER_PORT=30124 ;;
  50) BATCH_SIZE="$SHOTS"; MASTER_PORT=30125 ;;
  20) BATCH_SIZE="$SHOTS"; MASTER_PORT=30126 ;;
  10) BATCH_SIZE="$SHOTS"; MASTER_PORT=30127 ;;
  *)
    printf 'unsupported SHOTS=%s\n' "$SHOTS" >&2
    exit 2
    ;;
esac
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port="$MASTER_PORT" train_csgo.py --csgo_config csgo_configs/exp35_loc_de_palacio.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir "outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED" --num_train_epochs 10 --per_device_train_batch_size "$BATCH_SIZE" --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --max_steps "$MAX_STEPS" --eval_strategy "no" --save_strategy "steps" --save_steps 4000 --save_total_limit 5 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm True --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS"
```

**Inference and metric**
```bash
set -euo pipefail
EXPERIMENT=exp35_loc_de_palacio
MAP_NAME=de_palacio
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CKPT="outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED/model.safetensors"
LOC_BASE="outputs_loc/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config "csgo_configs/test/$EXPERIMENT_loc.yaml" --output_dir "$LOC_BASE" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config "csgo_configs/test/$EXPERIMENT_loc.yaml" --output_dir "$LOC_BASE/seen_retention" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"
```

## exp35_de_vertigo
- exp33-style map-specific CrossMap-4 adaptation; full-head route.
- initialization: final Seen-10 `exp31` model, loaded directly; target map only: `de_vertigo`.
- protocol: `support_seed=0`, `SHOTS=100/50/20/10`, `MAX_STEPS=400`; query is target-map only and Seen-retention covers all Seen-10 maps.

**Training**
```bash
set -euo pipefail
EXPERIMENT=exp35_de_vertigo
SHOTS=100
MAX_STEPS=400
SUPPORT_SEED=0
MASTER_PORT=30128
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port="$MASTER_PORT" train_csgo.py --csgo_config csgo_configs/exp35_de_vertigo.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir "outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED" --num_train_epochs 10 --per_device_train_batch_size 4 --per_device_eval_batch_size 4 --gradient_accumulation_steps 32 --max_steps "$MAX_STEPS" --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS"
```

**Generation inference**
```bash
set -euo pipefail
EXPERIMENT=exp35_de_vertigo
MAP_NAME=de_vertigo
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CKPT="outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED/model.safetensors"
BASE="outputs_eval/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen.yaml" --output_dir "$BASE/discrete" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen_conti.yaml" --output_dir "$BASE/continuous" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_continuous --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen.yaml" --output_dir "$BASE/seen_retention_discrete" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen_conti.yaml" --output_dir "$BASE/seen_retention_continuous" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_continuous --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"
```

**Localization inference and metric**
```bash
set -euo pipefail
EXPERIMENT=exp35_de_vertigo
MAP_NAME=de_vertigo
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CKPT="outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED/model.safetensors"
LOC_BASE="outputs_loc/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config "csgo_configs/test/$EXPERIMENT_loc.yaml" --output_dir "$LOC_BASE" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config "csgo_configs/test/$EXPERIMENT_loc.yaml" --output_dir "$LOC_BASE/seen_retention" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"
```

**Generation metric**
```bash
set -euo pipefail
V2_MANIFEST=data/csgo_benchmark_v2/benchmark_manifest.json
EXPERIMENT=exp35_de_vertigo
MAP_NAME=de_vertigo
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
EXTERNAL_LOC_ROOT=csgosquare
EXTERNAL_LOC_CONFIG=configs_reg_newdata/exp5_2.yaml
EXTERNAL_LOC_CKPT=checkpoints_reg_newdata/exp5_2/20251227_091745/current_model.pth
BASE="outputs_eval/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

run_discrete() {
  local input_root="$1"
  local split="$2"
  local map_name="$3"
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py   --gt "data/preprocessed_data/$map_name/imgs"   --pred "$input_root/gen_imgs/$map_name"   --batch_size 1   --device cuda   --paired_size 448   --data_dir data/preprocessed_data   --map_name "$map_name"   --benchmark_v2_manifest "$V2_MANIFEST"   --benchmark_v2_split "$split"   --external_loc_repo_root "$EXTERNAL_LOC_ROOT"   --external_loc_config_path "$EXTERNAL_LOC_CONFIG"   --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
}

run_continuous() {
  local input_root="$1"
  local split="$2"
  local map_name="$3"
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py   --gt "data/preprocessed_data/$map_name/imgs"   --pred "$input_root/gen_imgs/$map_name"   --batch_size 1   --device cuda   --paired_size 448   --data_dir data/preprocessed_data   --map_name "$map_name"   --frame_diff_threshold 2   --min_track_len 4   --clip_length 16   --clip_stride 16   --fvd_size 224   --benchmark_v2_manifest "$V2_MANIFEST"   --benchmark_v2_split "$split"   --external_loc_repo_root "$EXTERNAL_LOC_ROOT"   --external_loc_config_path "$EXTERNAL_LOC_CONFIG"   --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
}

aggregate_maps() {
  local input_root="$1"
  local split="$2"
  local kind="$3"
  python scripts/aggregate_csgo_benchmark_v2_metrics.py maps   --manifest "$V2_MANIFEST"   --split "$split"   --input_root "$input_root"   --kind "$kind"   --output "$input_root/summary.json"
}

run_discrete "$BASE/discrete" crossmap_query_test "$MAP_NAME"
run_continuous "$BASE/continuous" crossmap_continuous "$MAP_NAME"

for map_name in "${SEEN_MAPS[@]}"; do
  run_discrete "$BASE/seen_retention_discrete" seen_discrete_test "$map_name"
done
aggregate_maps "$BASE/seen_retention_discrete" seen_discrete_test discrete

for map_name in "${SEEN_MAPS[@]}"; do
  run_continuous "$BASE/seen_retention_continuous" seen_continuous "$map_name"
done
aggregate_maps "$BASE/seen_retention_continuous" seen_continuous continuous
```
### exp35_gen_de_vertigo
- map-specific generation-only adaptation; direct initialization from final Seen-10 `exp31_gen`; target map only: `de_vertigo`.
- protocol: `support_seed=0`, `SHOTS=100/50/20/10`, `MAX_STEPS=400`; train batch is `SHOTS`, eval batch `128`, accumulation `1`.

**Training**
```bash
set -euo pipefail
EXPERIMENT=exp35_gen_de_vertigo
SHOTS=100
MAX_STEPS=400
SUPPORT_SEED=0
case "$SHOTS" in
  100) BATCH_SIZE="$SHOTS"; MASTER_PORT=30129 ;;
  50) BATCH_SIZE="$SHOTS"; MASTER_PORT=30130 ;;
  20) BATCH_SIZE="$SHOTS"; MASTER_PORT=30131 ;;
  10) BATCH_SIZE="$SHOTS"; MASTER_PORT=30132 ;;
  *)
    printf 'unsupported SHOTS=%s\n' "$SHOTS" >&2
    exit 2
    ;;
esac
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port="$MASTER_PORT" train_csgo.py --csgo_config csgo_configs/exp35_gen_de_vertigo.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir "outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED" --num_train_epochs 10 --per_device_train_batch_size "$BATCH_SIZE" --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --max_steps "$MAX_STEPS" --eval_strategy "no" --save_strategy "steps" --save_steps 4000 --save_total_limit 5 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS"
```

**Generation inference**
```bash
set -euo pipefail
EXPERIMENT=exp35_gen_de_vertigo
MAP_NAME=de_vertigo
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CKPT="outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED/model.safetensors"
BASE="outputs_eval/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen.yaml" --output_dir "$BASE/discrete" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen_conti.yaml" --output_dir "$BASE/continuous" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_continuous --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen.yaml" --output_dir "$BASE/seen_retention_discrete" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen_conti.yaml" --output_dir "$BASE/seen_retention_continuous" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_continuous --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"
```

**Metric**
```bash
set -euo pipefail
V2_MANIFEST=data/csgo_benchmark_v2/benchmark_manifest.json
EXPERIMENT=exp35_gen_de_vertigo
MAP_NAME=de_vertigo
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
EXTERNAL_LOC_ROOT=csgosquare
EXTERNAL_LOC_CONFIG=configs_reg_newdata/exp5_2.yaml
EXTERNAL_LOC_CKPT=checkpoints_reg_newdata/exp5_2/20251227_091745/current_model.pth
BASE="outputs_eval/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

run_discrete() {
  local input_root="$1"
  local split="$2"
  local map_name="$3"
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py   --gt "data/preprocessed_data/$map_name/imgs"   --pred "$input_root/gen_imgs/$map_name"   --batch_size 1   --device cuda   --paired_size 448   --data_dir data/preprocessed_data   --map_name "$map_name"   --benchmark_v2_manifest "$V2_MANIFEST"   --benchmark_v2_split "$split"   --external_loc_repo_root "$EXTERNAL_LOC_ROOT"   --external_loc_config_path "$EXTERNAL_LOC_CONFIG"   --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
}

run_continuous() {
  local input_root="$1"
  local split="$2"
  local map_name="$3"
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py   --gt "data/preprocessed_data/$map_name/imgs"   --pred "$input_root/gen_imgs/$map_name"   --batch_size 1   --device cuda   --paired_size 448   --data_dir data/preprocessed_data   --map_name "$map_name"   --frame_diff_threshold 2   --min_track_len 4   --clip_length 16   --clip_stride 16   --fvd_size 224   --benchmark_v2_manifest "$V2_MANIFEST"   --benchmark_v2_split "$split"   --external_loc_repo_root "$EXTERNAL_LOC_ROOT"   --external_loc_config_path "$EXTERNAL_LOC_CONFIG"   --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
}

aggregate_maps() {
  local input_root="$1"
  local split="$2"
  local kind="$3"
  python scripts/aggregate_csgo_benchmark_v2_metrics.py maps   --manifest "$V2_MANIFEST"   --split "$split"   --input_root "$input_root"   --kind "$kind"   --output "$input_root/summary.json"
}

run_discrete "$BASE/discrete" crossmap_query_test "$MAP_NAME"
run_continuous "$BASE/continuous" crossmap_continuous "$MAP_NAME"

for map_name in "${SEEN_MAPS[@]}"; do
  run_discrete "$BASE/seen_retention_discrete" seen_discrete_test "$map_name"
done
aggregate_maps "$BASE/seen_retention_discrete" seen_discrete_test discrete

for map_name in "${SEEN_MAPS[@]}"; do
  run_continuous "$BASE/seen_retention_continuous" seen_continuous "$map_name"
done
aggregate_maps "$BASE/seen_retention_continuous" seen_continuous continuous
```
### exp35_loc_de_vertigo
- map-specific localization-only adaptation; direct initialization from final Seen-10 `exp31_loc`; target map only: `de_vertigo`.
- protocol: `support_seed=0`, `SHOTS=100/50/20/10`, `MAX_STEPS=400`; train batch is `SHOTS`, eval batch `128`, accumulation `1`.

**Training**
```bash
set -euo pipefail
EXPERIMENT=exp35_loc_de_vertigo
SHOTS=100
MAX_STEPS=400
SUPPORT_SEED=0
case "$SHOTS" in
  100) BATCH_SIZE="$SHOTS"; MASTER_PORT=30133 ;;
  50) BATCH_SIZE="$SHOTS"; MASTER_PORT=30134 ;;
  20) BATCH_SIZE="$SHOTS"; MASTER_PORT=30135 ;;
  10) BATCH_SIZE="$SHOTS"; MASTER_PORT=30136 ;;
  *)
    printf 'unsupported SHOTS=%s\n' "$SHOTS" >&2
    exit 2
    ;;
esac
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port="$MASTER_PORT" train_csgo.py --csgo_config csgo_configs/exp35_loc_de_vertigo.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir "outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED" --num_train_epochs 10 --per_device_train_batch_size "$BATCH_SIZE" --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --max_steps "$MAX_STEPS" --eval_strategy "no" --save_strategy "steps" --save_steps 4000 --save_total_limit 5 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm True --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS"
```

**Inference and metric**
```bash
set -euo pipefail
EXPERIMENT=exp35_loc_de_vertigo
MAP_NAME=de_vertigo
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CKPT="outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED/model.safetensors"
LOC_BASE="outputs_loc/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config "csgo_configs/test/$EXPERIMENT_loc.yaml" --output_dir "$LOC_BASE" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config "csgo_configs/test/$EXPERIMENT_loc.yaml" --output_dir "$LOC_BASE/seen_retention" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"
```

## exp36_cs_office
- exp34-style map-specific CrossMap-4 adaptation; LoRA route.
- initialization: final Seen-10 `exp32` model, loaded directly; target map only: `cs_office`.
- protocol: `support_seed=0`, `SHOTS=100/50/20/10`, `MAX_STEPS=400`; query is target-map only and Seen-retention covers all Seen-10 maps.

**Training**
```bash
set -euo pipefail
EXPERIMENT=exp36_cs_office
SHOTS=100
MAX_STEPS=400
SUPPORT_SEED=0
MASTER_PORT=30137
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port="$MASTER_PORT" train_csgo.py --csgo_config csgo_configs/exp36_cs_office.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir "outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED" --num_train_epochs 10 --per_device_train_batch_size 4 --per_device_eval_batch_size 4 --gradient_accumulation_steps 32 --max_steps "$MAX_STEPS" --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm False --lora_r 32 --lora_alpha 64 --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS"
```

**Generation inference**
```bash
set -euo pipefail
EXPERIMENT=exp36_cs_office
MAP_NAME=cs_office
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CKPT="outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED/model.safetensors"
BASE="outputs_eval/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen.yaml" --output_dir "$BASE/discrete" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen_conti.yaml" --output_dir "$BASE/continuous" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_continuous --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen.yaml" --output_dir "$BASE/seen_retention_discrete" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen_conti.yaml" --output_dir "$BASE/seen_retention_continuous" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_continuous --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"
```

**Localization inference and metric**
```bash
set -euo pipefail
EXPERIMENT=exp36_cs_office
MAP_NAME=cs_office
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CKPT="outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED/model.safetensors"
LOC_BASE="outputs_loc/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config "csgo_configs/test/$EXPERIMENT_loc.yaml" --output_dir "$LOC_BASE" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config "csgo_configs/test/$EXPERIMENT_loc.yaml" --output_dir "$LOC_BASE/seen_retention" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"
```

**Generation metric**
```bash
set -euo pipefail
V2_MANIFEST=data/csgo_benchmark_v2/benchmark_manifest.json
EXPERIMENT=exp36_cs_office
MAP_NAME=cs_office
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
EXTERNAL_LOC_ROOT=csgosquare
EXTERNAL_LOC_CONFIG=configs_reg_newdata/exp5_2.yaml
EXTERNAL_LOC_CKPT=checkpoints_reg_newdata/exp5_2/20251227_091745/current_model.pth
BASE="outputs_eval/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

run_discrete() {
  local input_root="$1"
  local split="$2"
  local map_name="$3"
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py   --gt "data/preprocessed_data/$map_name/imgs"   --pred "$input_root/gen_imgs/$map_name"   --batch_size 1   --device cuda   --paired_size 448   --data_dir data/preprocessed_data   --map_name "$map_name"   --benchmark_v2_manifest "$V2_MANIFEST"   --benchmark_v2_split "$split"   --external_loc_repo_root "$EXTERNAL_LOC_ROOT"   --external_loc_config_path "$EXTERNAL_LOC_CONFIG"   --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
}

run_continuous() {
  local input_root="$1"
  local split="$2"
  local map_name="$3"
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py   --gt "data/preprocessed_data/$map_name/imgs"   --pred "$input_root/gen_imgs/$map_name"   --batch_size 1   --device cuda   --paired_size 448   --data_dir data/preprocessed_data   --map_name "$map_name"   --frame_diff_threshold 2   --min_track_len 4   --clip_length 16   --clip_stride 16   --fvd_size 224   --benchmark_v2_manifest "$V2_MANIFEST"   --benchmark_v2_split "$split"   --external_loc_repo_root "$EXTERNAL_LOC_ROOT"   --external_loc_config_path "$EXTERNAL_LOC_CONFIG"   --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
}

aggregate_maps() {
  local input_root="$1"
  local split="$2"
  local kind="$3"
  python scripts/aggregate_csgo_benchmark_v2_metrics.py maps   --manifest "$V2_MANIFEST"   --split "$split"   --input_root "$input_root"   --kind "$kind"   --output "$input_root/summary.json"
}

run_discrete "$BASE/discrete" crossmap_query_test "$MAP_NAME"
run_continuous "$BASE/continuous" crossmap_continuous "$MAP_NAME"

for map_name in "${SEEN_MAPS[@]}"; do
  run_discrete "$BASE/seen_retention_discrete" seen_discrete_test "$map_name"
done
aggregate_maps "$BASE/seen_retention_discrete" seen_discrete_test discrete

for map_name in "${SEEN_MAPS[@]}"; do
  run_continuous "$BASE/seen_retention_continuous" seen_continuous "$map_name"
done
aggregate_maps "$BASE/seen_retention_continuous" seen_continuous continuous
```
### exp36_gen_cs_office
- map-specific generation-only adaptation; direct initialization from final Seen-10 `exp32_gen`; target map only: `cs_office`.
- protocol: `support_seed=0`, `SHOTS=100/50/20/10`, `MAX_STEPS=400`; train batch is `SHOTS`, eval batch `128`, accumulation `1`.

**Training**
```bash
set -euo pipefail
EXPERIMENT=exp36_gen_cs_office
SHOTS=100
MAX_STEPS=400
SUPPORT_SEED=0
case "$SHOTS" in
  100) BATCH_SIZE="$SHOTS"; MASTER_PORT=30138 ;;
  50) BATCH_SIZE="$SHOTS"; MASTER_PORT=30139 ;;
  20) BATCH_SIZE="$SHOTS"; MASTER_PORT=30140 ;;
  10) BATCH_SIZE="$SHOTS"; MASTER_PORT=30141 ;;
  *)
    printf 'unsupported SHOTS=%s\n' "$SHOTS" >&2
    exit 2
    ;;
esac
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port="$MASTER_PORT" train_csgo.py --csgo_config csgo_configs/exp36_gen_cs_office.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir "outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED" --num_train_epochs 10 --per_device_train_batch_size "$BATCH_SIZE" --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --max_steps "$MAX_STEPS" --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm False --lora_r 32 --lora_alpha 64 --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS"
```

**Generation inference**
```bash
set -euo pipefail
EXPERIMENT=exp36_gen_cs_office
MAP_NAME=cs_office
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CKPT="outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED/model.safetensors"
BASE="outputs_eval/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen.yaml" --output_dir "$BASE/discrete" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen_conti.yaml" --output_dir "$BASE/continuous" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_continuous --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen.yaml" --output_dir "$BASE/seen_retention_discrete" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen_conti.yaml" --output_dir "$BASE/seen_retention_continuous" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_continuous --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"
```

**Metric**
```bash
set -euo pipefail
V2_MANIFEST=data/csgo_benchmark_v2/benchmark_manifest.json
EXPERIMENT=exp36_gen_cs_office
MAP_NAME=cs_office
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
EXTERNAL_LOC_ROOT=csgosquare
EXTERNAL_LOC_CONFIG=configs_reg_newdata/exp5_2.yaml
EXTERNAL_LOC_CKPT=checkpoints_reg_newdata/exp5_2/20251227_091745/current_model.pth
BASE="outputs_eval/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

run_discrete() {
  local input_root="$1"
  local split="$2"
  local map_name="$3"
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py   --gt "data/preprocessed_data/$map_name/imgs"   --pred "$input_root/gen_imgs/$map_name"   --batch_size 1   --device cuda   --paired_size 448   --data_dir data/preprocessed_data   --map_name "$map_name"   --benchmark_v2_manifest "$V2_MANIFEST"   --benchmark_v2_split "$split"   --external_loc_repo_root "$EXTERNAL_LOC_ROOT"   --external_loc_config_path "$EXTERNAL_LOC_CONFIG"   --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
}

run_continuous() {
  local input_root="$1"
  local split="$2"
  local map_name="$3"
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py   --gt "data/preprocessed_data/$map_name/imgs"   --pred "$input_root/gen_imgs/$map_name"   --batch_size 1   --device cuda   --paired_size 448   --data_dir data/preprocessed_data   --map_name "$map_name"   --frame_diff_threshold 2   --min_track_len 4   --clip_length 16   --clip_stride 16   --fvd_size 224   --benchmark_v2_manifest "$V2_MANIFEST"   --benchmark_v2_split "$split"   --external_loc_repo_root "$EXTERNAL_LOC_ROOT"   --external_loc_config_path "$EXTERNAL_LOC_CONFIG"   --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
}

aggregate_maps() {
  local input_root="$1"
  local split="$2"
  local kind="$3"
  python scripts/aggregate_csgo_benchmark_v2_metrics.py maps   --manifest "$V2_MANIFEST"   --split "$split"   --input_root "$input_root"   --kind "$kind"   --output "$input_root/summary.json"
}

run_discrete "$BASE/discrete" crossmap_query_test "$MAP_NAME"
run_continuous "$BASE/continuous" crossmap_continuous "$MAP_NAME"

for map_name in "${SEEN_MAPS[@]}"; do
  run_discrete "$BASE/seen_retention_discrete" seen_discrete_test "$map_name"
done
aggregate_maps "$BASE/seen_retention_discrete" seen_discrete_test discrete

for map_name in "${SEEN_MAPS[@]}"; do
  run_continuous "$BASE/seen_retention_continuous" seen_continuous "$map_name"
done
aggregate_maps "$BASE/seen_retention_continuous" seen_continuous continuous
```
### exp36_loc_cs_office
- map-specific localization-only adaptation; direct initialization from final Seen-10 `exp32_loc`; target map only: `cs_office`.
- protocol: `support_seed=0`, `SHOTS=100/50/20/10`, `MAX_STEPS=400`; train batch is `SHOTS`, eval batch `128`, accumulation `1`.

**Training**
```bash
set -euo pipefail
EXPERIMENT=exp36_loc_cs_office
SHOTS=100
MAX_STEPS=400
SUPPORT_SEED=0
case "$SHOTS" in
  100) BATCH_SIZE="$SHOTS"; MASTER_PORT=30142 ;;
  50) BATCH_SIZE="$SHOTS"; MASTER_PORT=30143 ;;
  20) BATCH_SIZE="$SHOTS"; MASTER_PORT=30144 ;;
  10) BATCH_SIZE="$SHOTS"; MASTER_PORT=30145 ;;
  *)
    printf 'unsupported SHOTS=%s\n' "$SHOTS" >&2
    exit 2
    ;;
esac
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port="$MASTER_PORT" train_csgo.py --csgo_config csgo_configs/exp36_loc_cs_office.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir "outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED" --num_train_epochs 10 --per_device_train_batch_size "$BATCH_SIZE" --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --max_steps "$MAX_STEPS" --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm False --lora_r 32 --lora_alpha 64 --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS"
```

**Inference and metric**
```bash
set -euo pipefail
EXPERIMENT=exp36_loc_cs_office
MAP_NAME=cs_office
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CKPT="outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED/model.safetensors"
LOC_BASE="outputs_loc/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config "csgo_configs/test/$EXPERIMENT_loc.yaml" --output_dir "$LOC_BASE" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config "csgo_configs/test/$EXPERIMENT_loc.yaml" --output_dir "$LOC_BASE/seen_retention" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"
```

## exp36_de_golden
- exp34-style map-specific CrossMap-4 adaptation; LoRA route.
- initialization: final Seen-10 `exp32` model, loaded directly; target map only: `de_golden`.
- protocol: `support_seed=0`, `SHOTS=100/50/20/10`, `MAX_STEPS=400`; query is target-map only and Seen-retention covers all Seen-10 maps.

**Training**
```bash
set -euo pipefail
EXPERIMENT=exp36_de_golden
SHOTS=100
MAX_STEPS=400
SUPPORT_SEED=0
MASTER_PORT=30146
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port="$MASTER_PORT" train_csgo.py --csgo_config csgo_configs/exp36_de_golden.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir "outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED" --num_train_epochs 10 --per_device_train_batch_size 4 --per_device_eval_batch_size 4 --gradient_accumulation_steps 32 --max_steps "$MAX_STEPS" --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm False --lora_r 32 --lora_alpha 64 --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS"
```

**Generation inference**
```bash
set -euo pipefail
EXPERIMENT=exp36_de_golden
MAP_NAME=de_golden
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CKPT="outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED/model.safetensors"
BASE="outputs_eval/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen.yaml" --output_dir "$BASE/discrete" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen_conti.yaml" --output_dir "$BASE/continuous" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_continuous --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen.yaml" --output_dir "$BASE/seen_retention_discrete" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen_conti.yaml" --output_dir "$BASE/seen_retention_continuous" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_continuous --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"
```

**Localization inference and metric**
```bash
set -euo pipefail
EXPERIMENT=exp36_de_golden
MAP_NAME=de_golden
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CKPT="outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED/model.safetensors"
LOC_BASE="outputs_loc/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config "csgo_configs/test/$EXPERIMENT_loc.yaml" --output_dir "$LOC_BASE" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config "csgo_configs/test/$EXPERIMENT_loc.yaml" --output_dir "$LOC_BASE/seen_retention" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"
```

**Generation metric**
```bash
set -euo pipefail
V2_MANIFEST=data/csgo_benchmark_v2/benchmark_manifest.json
EXPERIMENT=exp36_de_golden
MAP_NAME=de_golden
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
EXTERNAL_LOC_ROOT=csgosquare
EXTERNAL_LOC_CONFIG=configs_reg_newdata/exp5_2.yaml
EXTERNAL_LOC_CKPT=checkpoints_reg_newdata/exp5_2/20251227_091745/current_model.pth
BASE="outputs_eval/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

run_discrete() {
  local input_root="$1"
  local split="$2"
  local map_name="$3"
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py   --gt "data/preprocessed_data/$map_name/imgs"   --pred "$input_root/gen_imgs/$map_name"   --batch_size 1   --device cuda   --paired_size 448   --data_dir data/preprocessed_data   --map_name "$map_name"   --benchmark_v2_manifest "$V2_MANIFEST"   --benchmark_v2_split "$split"   --external_loc_repo_root "$EXTERNAL_LOC_ROOT"   --external_loc_config_path "$EXTERNAL_LOC_CONFIG"   --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
}

run_continuous() {
  local input_root="$1"
  local split="$2"
  local map_name="$3"
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py   --gt "data/preprocessed_data/$map_name/imgs"   --pred "$input_root/gen_imgs/$map_name"   --batch_size 1   --device cuda   --paired_size 448   --data_dir data/preprocessed_data   --map_name "$map_name"   --frame_diff_threshold 2   --min_track_len 4   --clip_length 16   --clip_stride 16   --fvd_size 224   --benchmark_v2_manifest "$V2_MANIFEST"   --benchmark_v2_split "$split"   --external_loc_repo_root "$EXTERNAL_LOC_ROOT"   --external_loc_config_path "$EXTERNAL_LOC_CONFIG"   --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
}

aggregate_maps() {
  local input_root="$1"
  local split="$2"
  local kind="$3"
  python scripts/aggregate_csgo_benchmark_v2_metrics.py maps   --manifest "$V2_MANIFEST"   --split "$split"   --input_root "$input_root"   --kind "$kind"   --output "$input_root/summary.json"
}

run_discrete "$BASE/discrete" crossmap_query_test "$MAP_NAME"
run_continuous "$BASE/continuous" crossmap_continuous "$MAP_NAME"

for map_name in "${SEEN_MAPS[@]}"; do
  run_discrete "$BASE/seen_retention_discrete" seen_discrete_test "$map_name"
done
aggregate_maps "$BASE/seen_retention_discrete" seen_discrete_test discrete

for map_name in "${SEEN_MAPS[@]}"; do
  run_continuous "$BASE/seen_retention_continuous" seen_continuous "$map_name"
done
aggregate_maps "$BASE/seen_retention_continuous" seen_continuous continuous
```
### exp36_gen_de_golden
- map-specific generation-only adaptation; direct initialization from final Seen-10 `exp32_gen`; target map only: `de_golden`.
- protocol: `support_seed=0`, `SHOTS=100/50/20/10`, `MAX_STEPS=400`; train batch is `SHOTS`, eval batch `128`, accumulation `1`.

**Training**
```bash
set -euo pipefail
EXPERIMENT=exp36_gen_de_golden
SHOTS=100
MAX_STEPS=400
SUPPORT_SEED=0
case "$SHOTS" in
  100) BATCH_SIZE="$SHOTS"; MASTER_PORT=30147 ;;
  50) BATCH_SIZE="$SHOTS"; MASTER_PORT=30148 ;;
  20) BATCH_SIZE="$SHOTS"; MASTER_PORT=30149 ;;
  10) BATCH_SIZE="$SHOTS"; MASTER_PORT=30150 ;;
  *)
    printf 'unsupported SHOTS=%s\n' "$SHOTS" >&2
    exit 2
    ;;
esac
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port="$MASTER_PORT" train_csgo.py --csgo_config csgo_configs/exp36_gen_de_golden.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir "outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED" --num_train_epochs 10 --per_device_train_batch_size "$BATCH_SIZE" --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --max_steps "$MAX_STEPS" --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm False --lora_r 32 --lora_alpha 64 --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS"
```

**Generation inference**
```bash
set -euo pipefail
EXPERIMENT=exp36_gen_de_golden
MAP_NAME=de_golden
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CKPT="outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED/model.safetensors"
BASE="outputs_eval/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen.yaml" --output_dir "$BASE/discrete" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen_conti.yaml" --output_dir "$BASE/continuous" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_continuous --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen.yaml" --output_dir "$BASE/seen_retention_discrete" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen_conti.yaml" --output_dir "$BASE/seen_retention_continuous" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_continuous --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"
```

**Metric**
```bash
set -euo pipefail
V2_MANIFEST=data/csgo_benchmark_v2/benchmark_manifest.json
EXPERIMENT=exp36_gen_de_golden
MAP_NAME=de_golden
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
EXTERNAL_LOC_ROOT=csgosquare
EXTERNAL_LOC_CONFIG=configs_reg_newdata/exp5_2.yaml
EXTERNAL_LOC_CKPT=checkpoints_reg_newdata/exp5_2/20251227_091745/current_model.pth
BASE="outputs_eval/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

run_discrete() {
  local input_root="$1"
  local split="$2"
  local map_name="$3"
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py   --gt "data/preprocessed_data/$map_name/imgs"   --pred "$input_root/gen_imgs/$map_name"   --batch_size 1   --device cuda   --paired_size 448   --data_dir data/preprocessed_data   --map_name "$map_name"   --benchmark_v2_manifest "$V2_MANIFEST"   --benchmark_v2_split "$split"   --external_loc_repo_root "$EXTERNAL_LOC_ROOT"   --external_loc_config_path "$EXTERNAL_LOC_CONFIG"   --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
}

run_continuous() {
  local input_root="$1"
  local split="$2"
  local map_name="$3"
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py   --gt "data/preprocessed_data/$map_name/imgs"   --pred "$input_root/gen_imgs/$map_name"   --batch_size 1   --device cuda   --paired_size 448   --data_dir data/preprocessed_data   --map_name "$map_name"   --frame_diff_threshold 2   --min_track_len 4   --clip_length 16   --clip_stride 16   --fvd_size 224   --benchmark_v2_manifest "$V2_MANIFEST"   --benchmark_v2_split "$split"   --external_loc_repo_root "$EXTERNAL_LOC_ROOT"   --external_loc_config_path "$EXTERNAL_LOC_CONFIG"   --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
}

aggregate_maps() {
  local input_root="$1"
  local split="$2"
  local kind="$3"
  python scripts/aggregate_csgo_benchmark_v2_metrics.py maps   --manifest "$V2_MANIFEST"   --split "$split"   --input_root "$input_root"   --kind "$kind"   --output "$input_root/summary.json"
}

run_discrete "$BASE/discrete" crossmap_query_test "$MAP_NAME"
run_continuous "$BASE/continuous" crossmap_continuous "$MAP_NAME"

for map_name in "${SEEN_MAPS[@]}"; do
  run_discrete "$BASE/seen_retention_discrete" seen_discrete_test "$map_name"
done
aggregate_maps "$BASE/seen_retention_discrete" seen_discrete_test discrete

for map_name in "${SEEN_MAPS[@]}"; do
  run_continuous "$BASE/seen_retention_continuous" seen_continuous "$map_name"
done
aggregate_maps "$BASE/seen_retention_continuous" seen_continuous continuous
```
### exp36_loc_de_golden
- map-specific localization-only adaptation; direct initialization from final Seen-10 `exp32_loc`; target map only: `de_golden`.
- protocol: `support_seed=0`, `SHOTS=100/50/20/10`, `MAX_STEPS=400`; train batch is `SHOTS`, eval batch `128`, accumulation `1`.

**Training**
```bash
set -euo pipefail
EXPERIMENT=exp36_loc_de_golden
SHOTS=100
MAX_STEPS=400
SUPPORT_SEED=0
case "$SHOTS" in
  100) BATCH_SIZE="$SHOTS"; MASTER_PORT=30151 ;;
  50) BATCH_SIZE="$SHOTS"; MASTER_PORT=30152 ;;
  20) BATCH_SIZE="$SHOTS"; MASTER_PORT=30153 ;;
  10) BATCH_SIZE="$SHOTS"; MASTER_PORT=30154 ;;
  *)
    printf 'unsupported SHOTS=%s\n' "$SHOTS" >&2
    exit 2
    ;;
esac
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port="$MASTER_PORT" train_csgo.py --csgo_config csgo_configs/exp36_loc_de_golden.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir "outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED" --num_train_epochs 10 --per_device_train_batch_size "$BATCH_SIZE" --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --max_steps "$MAX_STEPS" --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm False --lora_r 32 --lora_alpha 64 --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS"
```

**Inference and metric**
```bash
set -euo pipefail
EXPERIMENT=exp36_loc_de_golden
MAP_NAME=de_golden
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CKPT="outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED/model.safetensors"
LOC_BASE="outputs_loc/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config "csgo_configs/test/$EXPERIMENT_loc.yaml" --output_dir "$LOC_BASE" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config "csgo_configs/test/$EXPERIMENT_loc.yaml" --output_dir "$LOC_BASE/seen_retention" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"
```

## exp36_de_palacio
- exp34-style map-specific CrossMap-4 adaptation; LoRA route.
- initialization: final Seen-10 `exp32` model, loaded directly; target map only: `de_palacio`.
- protocol: `support_seed=0`, `SHOTS=100/50/20/10`, `MAX_STEPS=400`; query is target-map only and Seen-retention covers all Seen-10 maps.

**Training**
```bash
set -euo pipefail
EXPERIMENT=exp36_de_palacio
SHOTS=100
MAX_STEPS=400
SUPPORT_SEED=0
MASTER_PORT=30155
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port="$MASTER_PORT" train_csgo.py --csgo_config csgo_configs/exp36_de_palacio.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir "outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED" --num_train_epochs 10 --per_device_train_batch_size 4 --per_device_eval_batch_size 4 --gradient_accumulation_steps 32 --max_steps "$MAX_STEPS" --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm False --lora_r 32 --lora_alpha 64 --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS"
```

**Generation inference**
```bash
set -euo pipefail
EXPERIMENT=exp36_de_palacio
MAP_NAME=de_palacio
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CKPT="outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED/model.safetensors"
BASE="outputs_eval/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen.yaml" --output_dir "$BASE/discrete" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen_conti.yaml" --output_dir "$BASE/continuous" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_continuous --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen.yaml" --output_dir "$BASE/seen_retention_discrete" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen_conti.yaml" --output_dir "$BASE/seen_retention_continuous" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_continuous --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"
```

**Localization inference and metric**
```bash
set -euo pipefail
EXPERIMENT=exp36_de_palacio
MAP_NAME=de_palacio
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CKPT="outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED/model.safetensors"
LOC_BASE="outputs_loc/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config "csgo_configs/test/$EXPERIMENT_loc.yaml" --output_dir "$LOC_BASE" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config "csgo_configs/test/$EXPERIMENT_loc.yaml" --output_dir "$LOC_BASE/seen_retention" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"
```

**Generation metric**
```bash
set -euo pipefail
V2_MANIFEST=data/csgo_benchmark_v2/benchmark_manifest.json
EXPERIMENT=exp36_de_palacio
MAP_NAME=de_palacio
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
EXTERNAL_LOC_ROOT=csgosquare
EXTERNAL_LOC_CONFIG=configs_reg_newdata/exp5_2.yaml
EXTERNAL_LOC_CKPT=checkpoints_reg_newdata/exp5_2/20251227_091745/current_model.pth
BASE="outputs_eval/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

run_discrete() {
  local input_root="$1"
  local split="$2"
  local map_name="$3"
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py   --gt "data/preprocessed_data/$map_name/imgs"   --pred "$input_root/gen_imgs/$map_name"   --batch_size 1   --device cuda   --paired_size 448   --data_dir data/preprocessed_data   --map_name "$map_name"   --benchmark_v2_manifest "$V2_MANIFEST"   --benchmark_v2_split "$split"   --external_loc_repo_root "$EXTERNAL_LOC_ROOT"   --external_loc_config_path "$EXTERNAL_LOC_CONFIG"   --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
}

run_continuous() {
  local input_root="$1"
  local split="$2"
  local map_name="$3"
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py   --gt "data/preprocessed_data/$map_name/imgs"   --pred "$input_root/gen_imgs/$map_name"   --batch_size 1   --device cuda   --paired_size 448   --data_dir data/preprocessed_data   --map_name "$map_name"   --frame_diff_threshold 2   --min_track_len 4   --clip_length 16   --clip_stride 16   --fvd_size 224   --benchmark_v2_manifest "$V2_MANIFEST"   --benchmark_v2_split "$split"   --external_loc_repo_root "$EXTERNAL_LOC_ROOT"   --external_loc_config_path "$EXTERNAL_LOC_CONFIG"   --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
}

aggregate_maps() {
  local input_root="$1"
  local split="$2"
  local kind="$3"
  python scripts/aggregate_csgo_benchmark_v2_metrics.py maps   --manifest "$V2_MANIFEST"   --split "$split"   --input_root "$input_root"   --kind "$kind"   --output "$input_root/summary.json"
}

run_discrete "$BASE/discrete" crossmap_query_test "$MAP_NAME"
run_continuous "$BASE/continuous" crossmap_continuous "$MAP_NAME"

for map_name in "${SEEN_MAPS[@]}"; do
  run_discrete "$BASE/seen_retention_discrete" seen_discrete_test "$map_name"
done
aggregate_maps "$BASE/seen_retention_discrete" seen_discrete_test discrete

for map_name in "${SEEN_MAPS[@]}"; do
  run_continuous "$BASE/seen_retention_continuous" seen_continuous "$map_name"
done
aggregate_maps "$BASE/seen_retention_continuous" seen_continuous continuous
```
### exp36_gen_de_palacio
- map-specific generation-only adaptation; direct initialization from final Seen-10 `exp32_gen`; target map only: `de_palacio`.
- protocol: `support_seed=0`, `SHOTS=100/50/20/10`, `MAX_STEPS=400`; train batch is `SHOTS`, eval batch `128`, accumulation `1`.

**Training**
```bash
set -euo pipefail
EXPERIMENT=exp36_gen_de_palacio
SHOTS=100
MAX_STEPS=400
SUPPORT_SEED=0
case "$SHOTS" in
  100) BATCH_SIZE="$SHOTS"; MASTER_PORT=30156 ;;
  50) BATCH_SIZE="$SHOTS"; MASTER_PORT=30157 ;;
  20) BATCH_SIZE="$SHOTS"; MASTER_PORT=30158 ;;
  10) BATCH_SIZE="$SHOTS"; MASTER_PORT=30159 ;;
  *)
    printf 'unsupported SHOTS=%s\n' "$SHOTS" >&2
    exit 2
    ;;
esac
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port="$MASTER_PORT" train_csgo.py --csgo_config csgo_configs/exp36_gen_de_palacio.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir "outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED" --num_train_epochs 10 --per_device_train_batch_size "$BATCH_SIZE" --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --max_steps "$MAX_STEPS" --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm False --lora_r 32 --lora_alpha 64 --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS"
```

**Generation inference**
```bash
set -euo pipefail
EXPERIMENT=exp36_gen_de_palacio
MAP_NAME=de_palacio
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CKPT="outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED/model.safetensors"
BASE="outputs_eval/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen.yaml" --output_dir "$BASE/discrete" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen_conti.yaml" --output_dir "$BASE/continuous" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_continuous --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen.yaml" --output_dir "$BASE/seen_retention_discrete" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen_conti.yaml" --output_dir "$BASE/seen_retention_continuous" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_continuous --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"
```

**Metric**
```bash
set -euo pipefail
V2_MANIFEST=data/csgo_benchmark_v2/benchmark_manifest.json
EXPERIMENT=exp36_gen_de_palacio
MAP_NAME=de_palacio
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
EXTERNAL_LOC_ROOT=csgosquare
EXTERNAL_LOC_CONFIG=configs_reg_newdata/exp5_2.yaml
EXTERNAL_LOC_CKPT=checkpoints_reg_newdata/exp5_2/20251227_091745/current_model.pth
BASE="outputs_eval/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

run_discrete() {
  local input_root="$1"
  local split="$2"
  local map_name="$3"
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py   --gt "data/preprocessed_data/$map_name/imgs"   --pred "$input_root/gen_imgs/$map_name"   --batch_size 1   --device cuda   --paired_size 448   --data_dir data/preprocessed_data   --map_name "$map_name"   --benchmark_v2_manifest "$V2_MANIFEST"   --benchmark_v2_split "$split"   --external_loc_repo_root "$EXTERNAL_LOC_ROOT"   --external_loc_config_path "$EXTERNAL_LOC_CONFIG"   --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
}

run_continuous() {
  local input_root="$1"
  local split="$2"
  local map_name="$3"
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py   --gt "data/preprocessed_data/$map_name/imgs"   --pred "$input_root/gen_imgs/$map_name"   --batch_size 1   --device cuda   --paired_size 448   --data_dir data/preprocessed_data   --map_name "$map_name"   --frame_diff_threshold 2   --min_track_len 4   --clip_length 16   --clip_stride 16   --fvd_size 224   --benchmark_v2_manifest "$V2_MANIFEST"   --benchmark_v2_split "$split"   --external_loc_repo_root "$EXTERNAL_LOC_ROOT"   --external_loc_config_path "$EXTERNAL_LOC_CONFIG"   --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
}

aggregate_maps() {
  local input_root="$1"
  local split="$2"
  local kind="$3"
  python scripts/aggregate_csgo_benchmark_v2_metrics.py maps   --manifest "$V2_MANIFEST"   --split "$split"   --input_root "$input_root"   --kind "$kind"   --output "$input_root/summary.json"
}

run_discrete "$BASE/discrete" crossmap_query_test "$MAP_NAME"
run_continuous "$BASE/continuous" crossmap_continuous "$MAP_NAME"

for map_name in "${SEEN_MAPS[@]}"; do
  run_discrete "$BASE/seen_retention_discrete" seen_discrete_test "$map_name"
done
aggregate_maps "$BASE/seen_retention_discrete" seen_discrete_test discrete

for map_name in "${SEEN_MAPS[@]}"; do
  run_continuous "$BASE/seen_retention_continuous" seen_continuous "$map_name"
done
aggregate_maps "$BASE/seen_retention_continuous" seen_continuous continuous
```
### exp36_loc_de_palacio
- map-specific localization-only adaptation; direct initialization from final Seen-10 `exp32_loc`; target map only: `de_palacio`.
- protocol: `support_seed=0`, `SHOTS=100/50/20/10`, `MAX_STEPS=400`; train batch is `SHOTS`, eval batch `128`, accumulation `1`.

**Training**
```bash
set -euo pipefail
EXPERIMENT=exp36_loc_de_palacio
SHOTS=100
MAX_STEPS=400
SUPPORT_SEED=0
case "$SHOTS" in
  100) BATCH_SIZE="$SHOTS"; MASTER_PORT=30160 ;;
  50) BATCH_SIZE="$SHOTS"; MASTER_PORT=30161 ;;
  20) BATCH_SIZE="$SHOTS"; MASTER_PORT=30162 ;;
  10) BATCH_SIZE="$SHOTS"; MASTER_PORT=30163 ;;
  *)
    printf 'unsupported SHOTS=%s\n' "$SHOTS" >&2
    exit 2
    ;;
esac
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port="$MASTER_PORT" train_csgo.py --csgo_config csgo_configs/exp36_loc_de_palacio.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir "outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED" --num_train_epochs 10 --per_device_train_batch_size "$BATCH_SIZE" --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --max_steps "$MAX_STEPS" --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm False --lora_r 32 --lora_alpha 64 --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS"
```

**Inference and metric**
```bash
set -euo pipefail
EXPERIMENT=exp36_loc_de_palacio
MAP_NAME=de_palacio
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CKPT="outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED/model.safetensors"
LOC_BASE="outputs_loc/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config "csgo_configs/test/$EXPERIMENT_loc.yaml" --output_dir "$LOC_BASE" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config "csgo_configs/test/$EXPERIMENT_loc.yaml" --output_dir "$LOC_BASE/seen_retention" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"
```

## exp36_de_vertigo
- exp34-style map-specific CrossMap-4 adaptation; LoRA route.
- initialization: final Seen-10 `exp32` model, loaded directly; target map only: `de_vertigo`.
- protocol: `support_seed=0`, `SHOTS=100/50/20/10`, `MAX_STEPS=400`; query is target-map only and Seen-retention covers all Seen-10 maps.

**Training**
```bash
set -euo pipefail
EXPERIMENT=exp36_de_vertigo
SHOTS=100
MAX_STEPS=400
SUPPORT_SEED=0
MASTER_PORT=30164
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port="$MASTER_PORT" train_csgo.py --csgo_config csgo_configs/exp36_de_vertigo.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir "outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED" --num_train_epochs 10 --per_device_train_batch_size 4 --per_device_eval_batch_size 4 --gradient_accumulation_steps 32 --max_steps "$MAX_STEPS" --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm False --lora_r 32 --lora_alpha 64 --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS"
```

**Generation inference**
```bash
set -euo pipefail
EXPERIMENT=exp36_de_vertigo
MAP_NAME=de_vertigo
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CKPT="outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED/model.safetensors"
BASE="outputs_eval/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen.yaml" --output_dir "$BASE/discrete" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen_conti.yaml" --output_dir "$BASE/continuous" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_continuous --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen.yaml" --output_dir "$BASE/seen_retention_discrete" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen_conti.yaml" --output_dir "$BASE/seen_retention_continuous" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_continuous --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"
```

**Localization inference and metric**
```bash
set -euo pipefail
EXPERIMENT=exp36_de_vertigo
MAP_NAME=de_vertigo
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CKPT="outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED/model.safetensors"
LOC_BASE="outputs_loc/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config "csgo_configs/test/$EXPERIMENT_loc.yaml" --output_dir "$LOC_BASE" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config "csgo_configs/test/$EXPERIMENT_loc.yaml" --output_dir "$LOC_BASE/seen_retention" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"
```

**Generation metric**
```bash
set -euo pipefail
V2_MANIFEST=data/csgo_benchmark_v2/benchmark_manifest.json
EXPERIMENT=exp36_de_vertigo
MAP_NAME=de_vertigo
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
EXTERNAL_LOC_ROOT=csgosquare
EXTERNAL_LOC_CONFIG=configs_reg_newdata/exp5_2.yaml
EXTERNAL_LOC_CKPT=checkpoints_reg_newdata/exp5_2/20251227_091745/current_model.pth
BASE="outputs_eval/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

run_discrete() {
  local input_root="$1"
  local split="$2"
  local map_name="$3"
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py   --gt "data/preprocessed_data/$map_name/imgs"   --pred "$input_root/gen_imgs/$map_name"   --batch_size 1   --device cuda   --paired_size 448   --data_dir data/preprocessed_data   --map_name "$map_name"   --benchmark_v2_manifest "$V2_MANIFEST"   --benchmark_v2_split "$split"   --external_loc_repo_root "$EXTERNAL_LOC_ROOT"   --external_loc_config_path "$EXTERNAL_LOC_CONFIG"   --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
}

run_continuous() {
  local input_root="$1"
  local split="$2"
  local map_name="$3"
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py   --gt "data/preprocessed_data/$map_name/imgs"   --pred "$input_root/gen_imgs/$map_name"   --batch_size 1   --device cuda   --paired_size 448   --data_dir data/preprocessed_data   --map_name "$map_name"   --frame_diff_threshold 2   --min_track_len 4   --clip_length 16   --clip_stride 16   --fvd_size 224   --benchmark_v2_manifest "$V2_MANIFEST"   --benchmark_v2_split "$split"   --external_loc_repo_root "$EXTERNAL_LOC_ROOT"   --external_loc_config_path "$EXTERNAL_LOC_CONFIG"   --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
}

aggregate_maps() {
  local input_root="$1"
  local split="$2"
  local kind="$3"
  python scripts/aggregate_csgo_benchmark_v2_metrics.py maps   --manifest "$V2_MANIFEST"   --split "$split"   --input_root "$input_root"   --kind "$kind"   --output "$input_root/summary.json"
}

run_discrete "$BASE/discrete" crossmap_query_test "$MAP_NAME"
run_continuous "$BASE/continuous" crossmap_continuous "$MAP_NAME"

for map_name in "${SEEN_MAPS[@]}"; do
  run_discrete "$BASE/seen_retention_discrete" seen_discrete_test "$map_name"
done
aggregate_maps "$BASE/seen_retention_discrete" seen_discrete_test discrete

for map_name in "${SEEN_MAPS[@]}"; do
  run_continuous "$BASE/seen_retention_continuous" seen_continuous "$map_name"
done
aggregate_maps "$BASE/seen_retention_continuous" seen_continuous continuous
```
### exp36_gen_de_vertigo
- map-specific generation-only adaptation; direct initialization from final Seen-10 `exp32_gen`; target map only: `de_vertigo`.
- protocol: `support_seed=0`, `SHOTS=100/50/20/10`, `MAX_STEPS=400`; train batch is `SHOTS`, eval batch `128`, accumulation `1`.

**Training**
```bash
set -euo pipefail
EXPERIMENT=exp36_gen_de_vertigo
SHOTS=100
MAX_STEPS=400
SUPPORT_SEED=0
case "$SHOTS" in
  100) BATCH_SIZE="$SHOTS"; MASTER_PORT=30165 ;;
  50) BATCH_SIZE="$SHOTS"; MASTER_PORT=30166 ;;
  20) BATCH_SIZE="$SHOTS"; MASTER_PORT=30167 ;;
  10) BATCH_SIZE="$SHOTS"; MASTER_PORT=30168 ;;
  *)
    printf 'unsupported SHOTS=%s\n' "$SHOTS" >&2
    exit 2
    ;;
esac
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port="$MASTER_PORT" train_csgo.py --csgo_config csgo_configs/exp36_gen_de_vertigo.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir "outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED" --num_train_epochs 10 --per_device_train_batch_size "$BATCH_SIZE" --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --max_steps "$MAX_STEPS" --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm False --lora_r 32 --lora_alpha 64 --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS"
```

**Generation inference**
```bash
set -euo pipefail
EXPERIMENT=exp36_gen_de_vertigo
MAP_NAME=de_vertigo
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CKPT="outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED/model.safetensors"
BASE="outputs_eval/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen.yaml" --output_dir "$BASE/discrete" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen_conti.yaml" --output_dir "$BASE/continuous" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_continuous --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen.yaml" --output_dir "$BASE/seen_retention_discrete" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/$EXPERIMENT_gen_conti.yaml" --output_dir "$BASE/seen_retention_continuous" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_continuous --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"
```

**Metric**
```bash
set -euo pipefail
V2_MANIFEST=data/csgo_benchmark_v2/benchmark_manifest.json
EXPERIMENT=exp36_gen_de_vertigo
MAP_NAME=de_vertigo
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
EXTERNAL_LOC_ROOT=csgosquare
EXTERNAL_LOC_CONFIG=configs_reg_newdata/exp5_2.yaml
EXTERNAL_LOC_CKPT=checkpoints_reg_newdata/exp5_2/20251227_091745/current_model.pth
BASE="outputs_eval/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

run_discrete() {
  local input_root="$1"
  local split="$2"
  local map_name="$3"
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py   --gt "data/preprocessed_data/$map_name/imgs"   --pred "$input_root/gen_imgs/$map_name"   --batch_size 1   --device cuda   --paired_size 448   --data_dir data/preprocessed_data   --map_name "$map_name"   --benchmark_v2_manifest "$V2_MANIFEST"   --benchmark_v2_split "$split"   --external_loc_repo_root "$EXTERNAL_LOC_ROOT"   --external_loc_config_path "$EXTERNAL_LOC_CONFIG"   --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
}

run_continuous() {
  local input_root="$1"
  local split="$2"
  local map_name="$3"
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py   --gt "data/preprocessed_data/$map_name/imgs"   --pred "$input_root/gen_imgs/$map_name"   --batch_size 1   --device cuda   --paired_size 448   --data_dir data/preprocessed_data   --map_name "$map_name"   --frame_diff_threshold 2   --min_track_len 4   --clip_length 16   --clip_stride 16   --fvd_size 224   --benchmark_v2_manifest "$V2_MANIFEST"   --benchmark_v2_split "$split"   --external_loc_repo_root "$EXTERNAL_LOC_ROOT"   --external_loc_config_path "$EXTERNAL_LOC_CONFIG"   --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
}

aggregate_maps() {
  local input_root="$1"
  local split="$2"
  local kind="$3"
  python scripts/aggregate_csgo_benchmark_v2_metrics.py maps   --manifest "$V2_MANIFEST"   --split "$split"   --input_root "$input_root"   --kind "$kind"   --output "$input_root/summary.json"
}

run_discrete "$BASE/discrete" crossmap_query_test "$MAP_NAME"
run_continuous "$BASE/continuous" crossmap_continuous "$MAP_NAME"

for map_name in "${SEEN_MAPS[@]}"; do
  run_discrete "$BASE/seen_retention_discrete" seen_discrete_test "$map_name"
done
aggregate_maps "$BASE/seen_retention_discrete" seen_discrete_test discrete

for map_name in "${SEEN_MAPS[@]}"; do
  run_continuous "$BASE/seen_retention_continuous" seen_continuous "$map_name"
done
aggregate_maps "$BASE/seen_retention_continuous" seen_continuous continuous
```
### exp36_loc_de_vertigo
- map-specific localization-only adaptation; direct initialization from final Seen-10 `exp32_loc`; target map only: `de_vertigo`.
- protocol: `support_seed=0`, `SHOTS=100/50/20/10`, `MAX_STEPS=400`; train batch is `SHOTS`, eval batch `128`, accumulation `1`.

**Training**
```bash
set -euo pipefail
EXPERIMENT=exp36_loc_de_vertigo
SHOTS=100
MAX_STEPS=400
SUPPORT_SEED=0
case "$SHOTS" in
  100) BATCH_SIZE="$SHOTS"; MASTER_PORT=30169 ;;
  50) BATCH_SIZE="$SHOTS"; MASTER_PORT=30170 ;;
  20) BATCH_SIZE="$SHOTS"; MASTER_PORT=30171 ;;
  10) BATCH_SIZE="$SHOTS"; MASTER_PORT=30172 ;;
  *)
    printf 'unsupported SHOTS=%s\n' "$SHOTS" >&2
    exit 2
    ;;
esac
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port="$MASTER_PORT" train_csgo.py --csgo_config csgo_configs/exp36_loc_de_vertigo.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir "outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED" --num_train_epochs 10 --per_device_train_batch_size "$BATCH_SIZE" --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --max_steps "$MAX_STEPS" --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 4 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit True --fix_connect True --fix_llm False --lora_r 32 --lora_alpha 64 --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS"
```

**Inference and metric**
```bash
set -euo pipefail
EXPERIMENT=exp36_loc_de_vertigo
MAP_NAME=de_vertigo
SHOTS=100
SUPPORT_SEED=0
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CKPT="outputs/csgo_1b/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED/model.safetensors"
LOC_BASE="outputs_loc/benchmark_v2/$EXPERIMENT/shot_$SHOTS/seed_$SUPPORT_SEED"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config "csgo_configs/test/$EXPERIMENT_loc.yaml" --output_dir "$LOC_BASE" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "$MAP_NAME"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config "csgo_configs/test/$EXPERIMENT_loc.yaml" --output_dir "$LOC_BASE/seen_retention" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_support_seed "$SUPPORT_SEED" --benchmark_v2_shots_per_map "$SHOTS" --benchmark_v2_maps "${SEEN_MAPS[@]}"
```



## exp31_1
- parent: `exp31`; Seen-10 balanced joint generation + localization (`task_mix_ratio=0.5`), full-head route with the LLM frozen.
- ablation: preserve `exp31` trainability and main localization schedule; disable only `aux_loc_loss` and `loc_perception_loss`.
- exp31_1对应的单独生成和单独定位实际就是exp31_gen和exp31_loc，无需重复设置实验。

**Training**
```bash
set -euo pipefail
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29567 train_csgo.py --csgo_config csgo_configs/exp31_1.yaml --deepspeed deepspeed_scripts/zero0.json --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True --output_dir outputs/csgo_1b/exp31_1 --num_train_epochs 50 --per_device_train_batch_size 128 --per_device_eval_batch_size 128 --gradient_accumulation_steps 1 --eval_strategy "no" --save_strategy "steps" --save_steps 8000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True
```

**Inference**
```bash
set -euo pipefail
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CROSS_MAPS=(cs_office de_golden de_palacio de_vertigo)
CKPT="outputs/csgo_1b/exp31_1/model.safetensors"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp31_1_gen.yaml --output_dir outputs_eval/benchmark_v2/exp31_1/seen/discrete --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_maps "${SEEN_MAPS[@]}"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp31_1_gen_conti.yaml --output_dir outputs_eval/benchmark_v2/exp31_1/seen/continuous --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_continuous --benchmark_v2_maps "${SEEN_MAPS[@]}"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp31_1_gen.yaml --output_dir outputs_eval/benchmark_v2/exp31_1/zero_shot/crossmap/discrete --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_maps "${CROSS_MAPS[@]}"

CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config csgo_configs/test/exp31_1_gen_conti.yaml --output_dir outputs_eval/benchmark_v2/exp31_1/zero_shot/crossmap/continuous --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_continuous --benchmark_v2_maps "${CROSS_MAPS[@]}"
```

**Inference and metric (same command)**
```bash
set -euo pipefail
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CROSS_MAPS=(cs_office de_golden de_palacio de_vertigo)
CKPT="outputs/csgo_1b/exp31_1/model.safetensors"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp31_1_loc.yaml --output_dir outputs_loc/benchmark_v2/exp31_1/seen --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_maps "${SEEN_MAPS[@]}"

CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config csgo_configs/test/exp31_1_loc.yaml --output_dir outputs_loc/benchmark_v2/exp31_1/zero_shot/crossmap --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split crossmap_query_test --benchmark_v2_maps "${CROSS_MAPS[@]}"
```

**Metric**
```bash
set -euo pipefail
V2_MANIFEST=data/csgo_benchmark_v2/benchmark_manifest.json
SEEN_MAPS=(cs_agency cs_italy de_ancient de_anubis de_dust2 de_inferno de_mirage de_nuke de_overpass de_train)
CROSS_MAPS=(cs_office de_golden de_palacio de_vertigo)
EXTERNAL_LOC_ROOT=csgosquare
EXTERNAL_LOC_CONFIG=configs_reg_newdata/exp5_2.yaml
EXTERNAL_LOC_CKPT=checkpoints_reg_newdata/exp5_2/20251227_091745/current_model.pth
EXPERIMENT=exp31_1

run_discrete() {
  local input_root="$1"
  local split="$2"
  shift 2
  local map_name
  for map_name in "$@"; do
    CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py     --gt "data/preprocessed_data/${map_name}/imgs"     --pred "${input_root}/gen_imgs/${map_name}"     --batch_size 1     --device cuda     --paired_size 448     --data_dir data/preprocessed_data     --map_name "$map_name"     --benchmark_v2_manifest "$V2_MANIFEST"     --benchmark_v2_split "$split"     --external_loc_repo_root "$EXTERNAL_LOC_ROOT"     --external_loc_config_path "$EXTERNAL_LOC_CONFIG"     --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
  done
}

run_continuous() {
  local input_root="$1"
  local split="$2"
  shift 2
  local map_name
  for map_name in "$@"; do
    CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py     --gt "data/preprocessed_data/${map_name}/imgs"     --pred "${input_root}/gen_imgs/${map_name}"     --batch_size 1     --device cuda     --paired_size 448     --data_dir data/preprocessed_data     --map_name "$map_name"     --frame_diff_threshold 2     --min_track_len 4     --clip_length 16     --clip_stride 16     --fvd_size 224     --benchmark_v2_manifest "$V2_MANIFEST"     --benchmark_v2_split "$split"     --external_loc_repo_root "$EXTERNAL_LOC_ROOT"     --external_loc_config_path "$EXTERNAL_LOC_CONFIG"     --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
  done
}

aggregate() {
  local input_root="$1"
  local split="$2"
  local kind="$3"
  python scripts/aggregate_csgo_benchmark_v2_metrics.py maps   --manifest "$V2_MANIFEST"   --split "$split"   --input_root "$input_root"   --kind "$kind"   --output "${input_root}/summary.json"
}

run_discrete "outputs_eval/benchmark_v2/${EXPERIMENT}/seen/discrete" seen_discrete_test "${SEEN_MAPS[@]}"
aggregate "outputs_eval/benchmark_v2/${EXPERIMENT}/seen/discrete" seen_discrete_test discrete
run_continuous "outputs_eval/benchmark_v2/${EXPERIMENT}/seen/continuous" seen_continuous "${SEEN_MAPS[@]}"
aggregate "outputs_eval/benchmark_v2/${EXPERIMENT}/seen/continuous" seen_continuous continuous
run_discrete "outputs_eval/benchmark_v2/${EXPERIMENT}/zero_shot/crossmap/discrete" crossmap_query_test "${CROSS_MAPS[@]}"
aggregate "outputs_eval/benchmark_v2/${EXPERIMENT}/zero_shot/crossmap/discrete" crossmap_query_test discrete
run_continuous "outputs_eval/benchmark_v2/${EXPERIMENT}/zero_shot/crossmap/continuous" crossmap_continuous "${CROSS_MAPS[@]}"
aggregate "outputs_eval/benchmark_v2/${EXPERIMENT}/zero_shot/crossmap/continuous" crossmap_continuous continuous
```

## exp31_3maps
- Benchmark v2 Seen-3 balanced joint ablation on `de_ancient`, `de_dust2`, and `de_nuke`.
- full loss arm: exp-sigma combined aux-loc and attention-weighted vision-tower perception are enabled.
- full-head route with frozen ViT/LLM; schedules are scaled by `0.3`; no CrossMap evaluation.

**Training**
```bash
set -euo pipefail
CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 --master_port=29568 train_csgo.py \
  --csgo_config csgo_configs/exp31_3maps.yaml \
  --deepspeed deepspeed_scripts/zero0.json \
  --model_name_or_path UniLIP-1B \
  --unilip_factor 10.6 \
  --mllm_hf_path OpenGVLab/InternVL3-1B-hf \
  --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data \
  --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True \
  --output_dir outputs/csgo_1b/exp31_3maps --num_train_epochs 50 \
  --per_device_train_batch_size 4 --per_device_eval_batch_size 4 \
  --gradient_accumulation_steps 16 --eval_strategy "no" --save_strategy "steps" \
  --save_steps 1000 --save_total_limit 3 --learning_rate 1e-4 --weight_decay 0. \
  --warmup_ratio 0.003 --lr_scheduler_type "cosine_with_min_lr" \
  --model_max_length 1024 --logging_steps 1 --tf32 True --gradient_checkpointing True \
  --dataloader_num_workers 4 --lazy_preprocess True --n_query 256 --n_und_query 0 \
  --report_to wandb --fix_dit False --fix_connect False --fix_llm True
```

**Inference**
```bash
set -euo pipefail
EXPERIMENT=exp31_3maps
SEEN3_MAPS=(de_ancient de_dust2 de_nuke)
CKPT="outputs/csgo_1b/$EXPERIMENT/model.safetensors"
CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config "csgo_configs/test/${EXPERIMENT}_loc.yaml" --output_dir "outputs_loc/benchmark_v2/$EXPERIMENT/seen3" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_maps "${SEEN3_MAPS[@]}"
CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/${EXPERIMENT}_gen.yaml" --output_dir "outputs_eval/benchmark_v2/$EXPERIMENT/seen3/discrete" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_maps "${SEEN3_MAPS[@]}"
CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/${EXPERIMENT}_gen_conti.yaml" --output_dir "outputs_eval/benchmark_v2/$EXPERIMENT/seen3/continuous" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_continuous --benchmark_v2_maps "${SEEN3_MAPS[@]}"
```

**Metric**
```bash
set -euo pipefail
EXPERIMENT=exp31_3maps
V2_MANIFEST=data/csgo_benchmark_v2/benchmark_manifest.json
SEEN3_MAPS=(de_ancient de_dust2 de_nuke)
EXTERNAL_LOC_ROOT=csgosquare
EXTERNAL_LOC_CONFIG=configs_reg_newdata/exp5_2.yaml
EXTERNAL_LOC_CKPT=checkpoints_reg_newdata/exp5_2/20251227_091745/current_model.pth
for MAP_NAME in "${SEEN3_MAPS[@]}"; do
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt "data/preprocessed_data/$MAP_NAME/imgs" --pred "outputs_eval/benchmark_v2/$EXPERIMENT/seen3/discrete/gen_imgs/$MAP_NAME" --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name "$MAP_NAME" --benchmark_v2_manifest "$V2_MANIFEST" --benchmark_v2_split seen_discrete_test --external_loc_repo_root "$EXTERNAL_LOC_ROOT" --external_loc_config_path "$EXTERNAL_LOC_CONFIG" --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt "data/preprocessed_data/$MAP_NAME/imgs" --pred "outputs_eval/benchmark_v2/$EXPERIMENT/seen3/continuous/gen_imgs/$MAP_NAME" --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name "$MAP_NAME" --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224 --benchmark_v2_manifest "$V2_MANIFEST" --benchmark_v2_split seen_continuous --external_loc_repo_root "$EXTERNAL_LOC_ROOT" --external_loc_config_path "$EXTERNAL_LOC_CONFIG" --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
done
python scripts/aggregate_csgo_benchmark_v2_metrics.py maps --manifest "$V2_MANIFEST" --split seen_discrete_test --maps "${SEEN3_MAPS[@]}" --input_root "outputs_eval/benchmark_v2/$EXPERIMENT/seen3/discrete" --kind discrete --output "outputs_eval/benchmark_v2/$EXPERIMENT/seen3/discrete/summary.json"
python scripts/aggregate_csgo_benchmark_v2_metrics.py maps --manifest "$V2_MANIFEST" --split seen_continuous --maps "${SEEN3_MAPS[@]}" --input_root "outputs_eval/benchmark_v2/$EXPERIMENT/seen3/continuous" --kind continuous --output "outputs_eval/benchmark_v2/$EXPERIMENT/seen3/continuous/summary.json"
```

## exp31_1_3maps
- Benchmark v2 Seen-3 balanced joint-only control on `de_ancient`, `de_dust2`, and `de_nuke`.
- aux-loc and perception are both disabled; every other model, data, optimizer, and launch setting matches `exp31_3maps`.

**Training**
```bash
set -euo pipefail
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29569 train_csgo.py \
  --csgo_config csgo_configs/exp31_1_3maps.yaml --deepspeed deepspeed_scripts/zero0.json \
  --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf \
  --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data \
  --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True \
  --output_dir outputs/csgo_1b/exp31_1_3maps --num_train_epochs 50 \
  --per_device_train_batch_size 32 --per_device_eval_batch_size 32 --gradient_accumulation_steps 4 \
  --eval_strategy "no" --save_strategy "steps" --save_steps 1000 --save_total_limit 3 \
  --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 \
  --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 \
  --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True \
  --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True
```

**Inference**
```bash
set -euo pipefail
EXPERIMENT=exp31_1_3maps
SEEN3_MAPS=(de_ancient de_dust2 de_nuke)
CKPT="outputs/csgo_1b/$EXPERIMENT/model.safetensors"
CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config "csgo_configs/test/${EXPERIMENT}_loc.yaml" --output_dir "outputs_loc/benchmark_v2/$EXPERIMENT/seen3" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_maps "${SEEN3_MAPS[@]}"
CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/${EXPERIMENT}_gen.yaml" --output_dir "outputs_eval/benchmark_v2/$EXPERIMENT/seen3/discrete" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_maps "${SEEN3_MAPS[@]}"
CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/${EXPERIMENT}_gen_conti.yaml" --output_dir "outputs_eval/benchmark_v2/$EXPERIMENT/seen3/continuous" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_continuous --benchmark_v2_maps "${SEEN3_MAPS[@]}"
```

**Metric**
```bash
set -euo pipefail
EXPERIMENT=exp31_1_3maps
V2_MANIFEST=data/csgo_benchmark_v2/benchmark_manifest.json
SEEN3_MAPS=(de_ancient de_dust2 de_nuke)
EXTERNAL_LOC_ROOT=csgosquare
EXTERNAL_LOC_CONFIG=configs_reg_newdata/exp5_2.yaml
EXTERNAL_LOC_CKPT=checkpoints_reg_newdata/exp5_2/20251227_091745/current_model.pth
for MAP_NAME in "${SEEN3_MAPS[@]}"; do
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt "data/preprocessed_data/$MAP_NAME/imgs" --pred "outputs_eval/benchmark_v2/$EXPERIMENT/seen3/discrete/gen_imgs/$MAP_NAME" --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name "$MAP_NAME" --benchmark_v2_manifest "$V2_MANIFEST" --benchmark_v2_split seen_discrete_test --external_loc_repo_root "$EXTERNAL_LOC_ROOT" --external_loc_config_path "$EXTERNAL_LOC_CONFIG" --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt "data/preprocessed_data/$MAP_NAME/imgs" --pred "outputs_eval/benchmark_v2/$EXPERIMENT/seen3/continuous/gen_imgs/$MAP_NAME" --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name "$MAP_NAME" --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224 --benchmark_v2_manifest "$V2_MANIFEST" --benchmark_v2_split seen_continuous --external_loc_repo_root "$EXTERNAL_LOC_ROOT" --external_loc_config_path "$EXTERNAL_LOC_CONFIG" --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
done
python scripts/aggregate_csgo_benchmark_v2_metrics.py maps --manifest "$V2_MANIFEST" --split seen_discrete_test --maps "${SEEN3_MAPS[@]}" --input_root "outputs_eval/benchmark_v2/$EXPERIMENT/seen3/discrete" --kind discrete --output "outputs_eval/benchmark_v2/$EXPERIMENT/seen3/discrete/summary.json"
python scripts/aggregate_csgo_benchmark_v2_metrics.py maps --manifest "$V2_MANIFEST" --split seen_continuous --maps "${SEEN3_MAPS[@]}" --input_root "outputs_eval/benchmark_v2/$EXPERIMENT/seen3/continuous" --kind continuous --output "outputs_eval/benchmark_v2/$EXPERIMENT/seen3/continuous/summary.json"
```

## exp31_2_3maps
- Benchmark v2 Seen-3 aux-only arm on `de_ancient`, `de_dust2`, and `de_nuke`.
- exp-sigma combined aux-loc is enabled; perception is disabled; all other settings match `exp31_3maps`.

**Training**
```bash
set -euo pipefail
CUDA_VISIBLE_DEVICES=1,2 torchrun --nproc_per_node=2 --master_port=29570 train_csgo.py \
  --csgo_config csgo_configs/exp31_2_3maps.yaml --deepspeed deepspeed_scripts/zero0.json \
  --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf \
  --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data \
  --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True \
  --output_dir outputs/csgo_1b/exp31_2_3maps --num_train_epochs 50 \
  --per_device_train_batch_size 4 --per_device_eval_batch_size 4 --gradient_accumulation_steps 16 \
  --eval_strategy "no" --save_strategy "steps" --save_steps 1000 --save_total_limit 3 \
  --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 \
  --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 \
  --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True \
  --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True
```

**Inference**
```bash
set -euo pipefail
EXPERIMENT=exp31_2_3maps
SEEN3_MAPS=(de_ancient de_dust2 de_nuke)
CKPT="outputs/csgo_1b/$EXPERIMENT/model.safetensors"
CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config "csgo_configs/test/${EXPERIMENT}_loc.yaml" --output_dir "outputs_loc/benchmark_v2/$EXPERIMENT/seen3" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_maps "${SEEN3_MAPS[@]}"
CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/${EXPERIMENT}_gen.yaml" --output_dir "outputs_eval/benchmark_v2/$EXPERIMENT/seen3/discrete" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_maps "${SEEN3_MAPS[@]}"
CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/${EXPERIMENT}_gen_conti.yaml" --output_dir "outputs_eval/benchmark_v2/$EXPERIMENT/seen3/continuous" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_continuous --benchmark_v2_maps "${SEEN3_MAPS[@]}"
```

**Metric**
```bash
set -euo pipefail
EXPERIMENT=exp31_2_3maps
V2_MANIFEST=data/csgo_benchmark_v2/benchmark_manifest.json
SEEN3_MAPS=(de_ancient de_dust2 de_nuke)
EXTERNAL_LOC_ROOT=csgosquare
EXTERNAL_LOC_CONFIG=configs_reg_newdata/exp5_2.yaml
EXTERNAL_LOC_CKPT=checkpoints_reg_newdata/exp5_2/20251227_091745/current_model.pth
for MAP_NAME in "${SEEN3_MAPS[@]}"; do
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt "data/preprocessed_data/$MAP_NAME/imgs" --pred "outputs_eval/benchmark_v2/$EXPERIMENT/seen3/discrete/gen_imgs/$MAP_NAME" --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name "$MAP_NAME" --benchmark_v2_manifest "$V2_MANIFEST" --benchmark_v2_split seen_discrete_test --external_loc_repo_root "$EXTERNAL_LOC_ROOT" --external_loc_config_path "$EXTERNAL_LOC_CONFIG" --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt "data/preprocessed_data/$MAP_NAME/imgs" --pred "outputs_eval/benchmark_v2/$EXPERIMENT/seen3/continuous/gen_imgs/$MAP_NAME" --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name "$MAP_NAME" --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224 --benchmark_v2_manifest "$V2_MANIFEST" --benchmark_v2_split seen_continuous --external_loc_repo_root "$EXTERNAL_LOC_ROOT" --external_loc_config_path "$EXTERNAL_LOC_CONFIG" --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
done
python scripts/aggregate_csgo_benchmark_v2_metrics.py maps --manifest "$V2_MANIFEST" --split seen_discrete_test --maps "${SEEN3_MAPS[@]}" --input_root "outputs_eval/benchmark_v2/$EXPERIMENT/seen3/discrete" --kind discrete --output "outputs_eval/benchmark_v2/$EXPERIMENT/seen3/discrete/summary.json"
python scripts/aggregate_csgo_benchmark_v2_metrics.py maps --manifest "$V2_MANIFEST" --split seen_continuous --maps "${SEEN3_MAPS[@]}" --input_root "outputs_eval/benchmark_v2/$EXPERIMENT/seen3/continuous" --kind continuous --output "outputs_eval/benchmark_v2/$EXPERIMENT/seen3/continuous/summary.json"
```

## exp31_3_3maps
- Benchmark v2 Seen-3 perception-only arm on `de_ancient`, `de_dust2`, and `de_nuke`.
- attention-weighted vision-tower perception is enabled; aux-loc is disabled; all other settings match `exp31_3maps`.

**Training**
```bash
set -euo pipefail
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29571 train_csgo.py \
  --csgo_config csgo_configs/exp31_3_3maps.yaml --deepspeed deepspeed_scripts/zero0.json \
  --model_name_or_path UniLIP-1B --unilip_factor 10.6 --mllm_hf_path OpenGVLab/InternVL3-1B-hf \
  --version internvl --data_type "mix" --csgo_image_folder data/preprocessed_data \
  --mm_use_im_start_end False --mm_use_im_patch_token False --bf16 True \
  --output_dir outputs/csgo_1b/exp31_3_3maps --num_train_epochs 50 \
  --per_device_train_batch_size 4 --per_device_eval_batch_size 4 --gradient_accumulation_steps 32 \
  --eval_strategy "no" --save_strategy "steps" --save_steps 2000 --save_total_limit 3 \
  --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.003 \
  --lr_scheduler_type "cosine_with_min_lr" --model_max_length 1024 --logging_steps 1 \
  --tf32 True --gradient_checkpointing True --dataloader_num_workers 4 --lazy_preprocess True \
  --n_query 256 --n_und_query 0 --report_to wandb --fix_dit False --fix_connect False --fix_llm True
```

**Inference**
```bash
set -euo pipefail
EXPERIMENT=exp31_3_3maps
SEEN3_MAPS=(de_ancient de_dust2 de_nuke)
CKPT="outputs/csgo_1b/$EXPERIMENT/model.safetensors"
CUDA_VISIBLE_DEVICES=0 python eval_csgo_loc.py --csgo_config "csgo_configs/test/${EXPERIMENT}_loc.yaml" --output_dir "outputs_loc/benchmark_v2/$EXPERIMENT/seen3" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_maps "${SEEN3_MAPS[@]}"
CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/${EXPERIMENT}_gen.yaml" --output_dir "outputs_eval/benchmark_v2/$EXPERIMENT/seen3/discrete" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_discrete_test --benchmark_v2_maps "${SEEN3_MAPS[@]}"
CUDA_VISIBLE_DEVICES=0 python eval_csgo.py --csgo_config "csgo_configs/test/${EXPERIMENT}_gen_conti.yaml" --output_dir "outputs_eval/benchmark_v2/$EXPERIMENT/seen3/continuous" --ckpt_path "$CKPT" --seed 42 --benchmark_v2_split seen_continuous --benchmark_v2_maps "${SEEN3_MAPS[@]}"
```

**Metric**
```bash
set -euo pipefail
EXPERIMENT=exp31_3_3maps
V2_MANIFEST=data/csgo_benchmark_v2/benchmark_manifest.json
SEEN3_MAPS=(de_ancient de_dust2 de_nuke)
EXTERNAL_LOC_ROOT=csgosquare
EXTERNAL_LOC_CONFIG=configs_reg_newdata/exp5_2.yaml
EXTERNAL_LOC_CKPT=checkpoints_reg_newdata/exp5_2/20251227_091745/current_model.pth
for MAP_NAME in "${SEEN3_MAPS[@]}"; do
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1.py --gt "data/preprocessed_data/$MAP_NAME/imgs" --pred "outputs_eval/benchmark_v2/$EXPERIMENT/seen3/discrete/gen_imgs/$MAP_NAME" --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name "$MAP_NAME" --benchmark_v2_manifest "$V2_MANIFEST" --benchmark_v2_split seen_discrete_test --external_loc_repo_root "$EXTERNAL_LOC_ROOT" --external_loc_config_path "$EXTERNAL_LOC_CONFIG" --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
  CUDA_VISIBLE_DEVICES=0 python benchmark_csgo_v1_conti.py --gt "data/preprocessed_data/$MAP_NAME/imgs" --pred "outputs_eval/benchmark_v2/$EXPERIMENT/seen3/continuous/gen_imgs/$MAP_NAME" --batch_size 1 --device cuda --paired_size 448 --data_dir data/preprocessed_data --map_name "$MAP_NAME" --frame_diff_threshold 2 --min_track_len 4 --clip_length 16 --clip_stride 16 --fvd_size 224 --benchmark_v2_manifest "$V2_MANIFEST" --benchmark_v2_split seen_continuous --external_loc_repo_root "$EXTERNAL_LOC_ROOT" --external_loc_config_path "$EXTERNAL_LOC_CONFIG" --external_loc_checkpoint_path "$EXTERNAL_LOC_CKPT"
done
python scripts/aggregate_csgo_benchmark_v2_metrics.py maps --manifest "$V2_MANIFEST" --split seen_discrete_test --maps "${SEEN3_MAPS[@]}" --input_root "outputs_eval/benchmark_v2/$EXPERIMENT/seen3/discrete" --kind discrete --output "outputs_eval/benchmark_v2/$EXPERIMENT/seen3/discrete/summary.json"
python scripts/aggregate_csgo_benchmark_v2_metrics.py maps --manifest "$V2_MANIFEST" --split seen_continuous --maps "${SEEN3_MAPS[@]}" --input_root "outputs_eval/benchmark_v2/$EXPERIMENT/seen3/continuous" --kind continuous --output "outputs_eval/benchmark_v2/$EXPERIMENT/seen3/continuous/summary.json"
```

## exp36_1 CrossMap-4 map-specific few-shot
- parent: final Seen-10 `exp31_1`, loaded independently from `outputs/csgo_1b/exp31_1/model.safetensors` for every map/shot.
- experiments: `exp36_1_cs_office`, `exp36_1_de_golden`, `exp36_1_de_palacio`, `exp36_1_de_vertigo`.
- protocol: joint-only full-head adaptation, `support_seed=0`, `SHOTS=100/50/20/10`, `MAX_STEPS=400`, train/eval/accumulation batch `4/4/32`.
- loss: static `alpha_loc_loss=20`; aux-loc and perception loss remain disabled.
- each joint checkpoint runs target-map localization, discrete generation, continuous generation, and Seen-10 retention. There are no `exp36_1_gen_<map>` or `exp36_1_loc_<map>` training routes.

**Validate configuration**
```bash
set -euo pipefail
test -s outputs/csgo_1b/exp31_1/model.safetensors
python scripts/run_csgo_benchmark_v2_map_specific.py validate
python scripts/run_csgo_benchmark_v2_map_specific.py status \
  --families exp36_1 \
  --routes joint \
  --shots 100 50 20 10
```

**Run the complete matrix in launch-order priority**

The queue launches all 100-shot jobs before 50-shot, then 20-shot, then 10-shot.
Finishing every pipeline in the preceding shot is not a barrier, so later-shot
training may overlap earlier-shot inference and metrics when the live VRAM gate
permits. Every individual map pipeline keeps `train ->
localization/discrete/continuous inference -> metric -> aggregation` strictly
serial.

```bash
set -euo pipefail
python scripts/run_csgo_benchmark_v2_map_specific.py schedule \
  --families exp36_1 \
  --routes joint \
  --shots 100 50 20 10 \
  --cuda-device 0
```

**Run or resume one map/shot pipeline**
```bash
set -euo pipefail
EXPERIMENT=exp36_1_cs_office
SHOTS=100
python scripts/run_csgo_benchmark_v2_map_specific.py run \
  --experiment "$EXPERIMENT" \
  --shots "$SHOTS" \
  --families exp36_1 \
  --routes joint \
  --cuda-device 0
```

Valid `EXPERIMENT` values are:

```text
exp36_1_cs_office
exp36_1_de_golden
exp36_1_de_palacio
exp36_1_de_vertigo
```

Outputs use the existing map-specific layout:

```text
outputs/csgo_1b/exp36_1_<map>/shot_<N>/seed_0/
outputs_eval/benchmark_v2/exp36_1_<map>/shot_<N>/seed_0/
outputs_loc/benchmark_v2/exp36_1_<map>/shot_<N>/seed_0/
logs/benchmark_v2_map_specific/exp36_1_<map>/shot_<N>/seed_0/
```



## exp32_3maps 两轮实验与分阶段筛选

详细实验设置和定位见exp32_3maps两轮实验的说明文档[CSGO_BENCHMARK_V2_EXP32_3MAPS.md]

训练时分阶段(checkpoint/step)评测的设计，需要手动执行以下操作：**阶段训练 → validation 推理 → 指标计算 → 查看结果 → 决定是否续训**。
具体命令如下：
```bash
# 例如，第一轮在 2400 停止后：
EXPERIMENT=exp32_3maps_joint_sharedlr_constloc
# 对 checkpoint-2400 做验证推理和指标计算
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 2400 --split validation --cuda-devices 0 --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 2400 --split validation --cuda-devices 0 --execute
# 查看结果后，若决定继续到 3600，再执行：
python scripts/run_exp32_3maps.py train --experiment "$EXPERIMENT" --resume --stop-after-step 3600 --cuda-devices 0 --execute
# 若决定直接完成剩余全部训练，则续训命令改为：
python scripts/run_exp32_3maps.py train --experiment "$EXPERIMENT" --resume --stop-after-step 0 --cuda-devices 0 --execute
# 这里 0 表示取消阶段停止限制，恢复模型、优化器、scheduler 等状态，继续完成原定总计 50 epoch 的剩余部分。完整训练结束后，仍需单独执行推理和评测。
```


**最终 test 统一说明（L0／G0／J8／A1_J8～A3_J8／S0_J8～S3_J8）**：以下各组的独立命令须逐组手动启动，不自动训练、等待或串行启动其他组。`--checkpoint-step final` 只在本组 Trainer state 证明 `global_step=max_steps`、对应 checkpoint 目录匹配且模型权重存在时解析；它不等同 latest。`infer`／`metrics` 使用本组训练保存的 `resolved_config.yaml` 及其实际数据后端，另存 `outputs_eval/.../<实验名>/checkpoint-<实际最终步数>/test/seed_42/evaluation_config.yaml`，不改训练 YAML 或恢复指纹。test 固定三图：定位及离散生成每图 2,000 条，连续生成每图 20×64 帧；`--task all` 按本组可用任务执行。每段 `EVAL_GPU=0` 改成实际空闲的单张 GPU；日志追加到本组 `.test.nohup.out`。


### exp32_3maps_loc_single
- L0：定位单任务参照。
- 配置：`csgo_configs/exp32_3maps_loc_single.yaml`；第一评测 checkpoint：`checkpoint-2400`，使用 `seen_validation`。

**Training**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_loc_single
python scripts/run_exp32_3maps.py train --experiment "$EXPERIMENT" --stop-after-step 2400 --cuda-devices 0 --execute

nohup python scripts/run_exp32_3maps.py train --experiment exp32_3maps_loc_single --stop-after-step 2400 --cuda-devices 5 --execute >fst_outs/exp32_3maps_loc_single.nohup.out 2>&1 &

nohup python scripts/run_exp32_3maps.py train --resume --experiment exp32_3maps_loc_single --stop-after-step 0 --cuda-devices 5 --execute >>fst_outs/exp32_3maps_loc_single.nohup.out 2>&1 &
```

**Inference**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_loc_single
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 2400 --split validation --cuda-devices 0 --execute

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_loc_single --checkpoint-step 2400 --split validation --cuda-devices 0 --execute

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_loc_single --checkpoint-step 3600 --split validation --cuda-devices 0 --execute

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_loc_single --checkpoint-step 5850 --split validation --cuda-devices 0 --execute
```

**Metric**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_loc_single
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 2400 --split validation --cuda-devices 0 --execute
```


**最终 test：L0（手动单独启动）**。本机已核实最终 `checkpoint-5850`。只评定位；定位指标由 `infer` 生成，`metrics` 仅提示已有定位指标，不重复计算。

```bash
set -euo pipefail
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EXPERIMENT=exp32_3maps_loc_single
EVAL_GPU=0
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step final --split test --task all --seed 42 --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step final --split test --task all --seed 42 --cuda-devices "$EVAL_GPU" --execute
' >>fst_outs/exp32_3maps_loc_single.test.nohup.out 2>&1 < /dev/null &
```


### exp32_3maps_gen_single
- G0：生成单任务参照。
- 配置：`csgo_configs/exp32_3maps_gen_single.yaml`；第一评测 checkpoint：`checkpoint-2400`，使用 `seen_validation`。

#### @3600 @4800 exp32_3maps_gen_single

远程双卡从头训练 → 3600 test 推理／评测 → 完整恢复到 4800 → 4800 test 推理／评测。

- 训练使用 GPU `0,1`：每卡 batch `64`，梯度累积 `1`，有效 batch `128`；推理和指标计算使用 GPU `0`，batch `1`。
- 保持 `50` epoch 的完整学习率调度；当前三图共 `15000` 条训练样本、每 epoch `117` 个更新步，总计 `5850` 步。`--stop-after-step` 只控制保存并停止的位置。
- 首次执行要求 `outputs/csgo_1b/exp32_3maps_gen_single` 没有已有运行的 checkpoint／权重；若有旧实验，请先另行归档。此命令用于双卡从头训练，第二段用 `--resume` 恢复同一双卡运行。
- 在仓库根目录、已激活训练环境后执行。minimal 数据包默认位于 `data/csgo_benchmark_v2`，含 `minimal_dataset_report.json`；`UniLIP-1B` 和 pi05 权重需在远程可访问。若路径不同，可在执行前 `export MODEL_PATH=/实际路径/UniLIP-1B`、`export PI05_PATH=/实际路径/pi05_base`，两段训练会使用同一组路径。
- `--task all` 对本生成单任务实验执行三图的离散／连续生成 test 及逐图、三图汇总指标，不执行定位。`--report-to none` 不连接 W&B。

```bash
set -euo pipefail
mkdir -p fst_outs
python scripts/run_exp32_3maps.py train "${TRAIN_ARGS[@]}" --stop-after-step 3600 --execute --resume

nohup bash -c '
set -euo pipefail
EXPERIMENT=exp32_3maps_gen_single
TRAIN_GPUS=1,3
EVAL_GPU=3
MODEL_PATH="${MODEL_PATH:-UniLIP-1B}"
PI05_PATH="${PI05_PATH:-$HOME/.cache/openpi/openpi-assets/checkpoints/pi05_base}"
TRAIN_ARGS=(
  --experiment "$EXPERIMENT"
  --cuda-devices "$TRAIN_GPUS" --micro-batch 64 --master-port 29632
  --seed 42 --report-to none --asset-mode minimal
  --model-path "$MODEL_PATH" --pi05-path "$PI05_PATH"
)
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 3600 --split test --task all --seed 42 --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 3600 --split test --task all --seed 42 --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp32_3maps.py train "${TRAIN_ARGS[@]}" --resume --stop-after-step 4800 --execute
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 4800 --split test --task all --seed 42 --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 4800 --split test --task all --seed 42 --cuda-devices "$EVAL_GPU" --execute
' >>fst_outs/exp32_3maps_gen_single_dual_gpu_step3600_step4800.nohup.out 2>&1 < /dev/null &
```

**Training**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_gen_single
python scripts/run_exp32_3maps.py train --experiment "$EXPERIMENT" --stop-after-step 3600 --cuda-devices 0 --execute

nohup python scripts/run_exp32_3maps.py train --master-port 29633 --experiment exp32_3maps_gen_single --stop-after-step 3600 --cuda-devices 5 --execute >fst_outs/exp32_3maps_gen_single.nohup.out 2>&1 &

nohup python scripts/run_exp32_3maps.py train --master-port 29633 --resume --experiment exp32_3maps_gen_single --stop-after-step 4800 --cuda-devices 5 --execute >>fst_outs/exp32_3maps_gen_single.nohup.out 2>&1 &
```

**Inference**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_gen_single
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 2400 --split validation --cuda-devices 0 --execute

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_gen_single --checkpoint-step 2400 --split validation --cuda-devices 0 --execute

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_gen_single --checkpoint-step 3600 --split validation --cuda-devices 0 --execute

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_gen_single --checkpoint-step 5850 --split validation --cuda-devices 0 --execute
```

**Metric**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_gen_single
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 2400 --split validation --cuda-devices 0 --execute

python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_gen_single --checkpoint-step 2400 --split validation --cuda-devices 0 --execute

python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_gen_single --checkpoint-step 3600 --split validation --cuda-devices 0 --execute

python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_gen_single --checkpoint-step 5850 --split validation --cuda-devices 0 --execute
```

<!-- 终端loc5850 gen2400 3600 5850正在执行以下命令：2026.10.8 1:33 -->
<!-- 已完成 2026.10.8 3:09 -->
<!-- python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_loc_single --checkpoint-step 5850 --split validation --cuda-devices 0 --execute

python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_gen_single --checkpoint-step 2400 --split validation --cuda-devices 0 --execute

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_gen_single --checkpoint-step 3600 --split validation --cuda-devices 0 --execute
python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_gen_single --checkpoint-step 3600 --split validation --cuda-devices 0 --execute

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_gen_single --checkpoint-step 5850 --split validation --cuda-devices 0 --execute
python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_gen_single --checkpoint-step 5850 --split validation --cuda-devices 0 --execute -->



**最终 test：G0（手动单独启动）**。本机已核实最终 `checkpoint-5850`。评离散与连续生成。

```bash
set -euo pipefail
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EXPERIMENT=exp32_3maps_gen_single
EVAL_GPU=0
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step final --split test --task all --seed 42 --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step final --split test --task all --seed 42 --cuda-devices "$EVAL_GPU" --execute
' >>fst_outs/exp32_3maps_gen_single.test.nohup.out 2>&1 < /dev/null &
```


### exp32_3maps_joint_original
- J0：原联合优化配方，使用统一 GAS 归一化。
- 配置：`csgo_configs/exp32_3maps_joint_original.yaml`；第一评测 checkpoint：`checkpoint-2400`，使用 `seen_validation`。

**Training**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_joint_original
python scripts/run_exp32_3maps.py train --experiment "$EXPERIMENT" --stop-after-step 2400 --cuda-devices 0 --execute

nohup python scripts/run_exp32_3maps.py train --master-port 29634 --experiment exp32_3maps_joint_original --stop-after-step 2400 --cuda-devices 5 --execute >fst_outs/exp32_3maps_joint_original.nohup.out 2>&1 &

nohup python scripts/run_exp32_3maps.py train --master-port 29634 --resume --experiment exp32_3maps_joint_original --stop-after-step 0 --cuda-devices 5 --execute >>fst_outs/exp32_3maps_joint_original.nohup.out 2>&1 &
```

**Inference**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_joint_original
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 2400 --split validation --cuda-devices 0 --execute

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_joint_original --checkpoint-step 2400 --split validation --cuda-devices 0 --execute

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_joint_original --checkpoint-step 5850 --split validation --cuda-devices 0 --execute
```

**Metric**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_joint_original
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 2400 --split validation --cuda-devices 0 --execute

python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_joint_original --checkpoint-step 2400 --split validation --cuda-devices 0 --execute

python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_joint_original --checkpoint-step 5850 --split validation --cuda-devices 0 --execute
```
<!-- fst exp32_3maps_joint_original全部step训练完成后，一次性执行以下命令： -->
<!-- 执行完毕2026.10.9 1:49 -->
<!-- nohup bash -c '
set -euo pipefail

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_joint_original --checkpoint-step 2400 --split validation --cuda-devices 5 --execute
python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_joint_original --checkpoint-step 2400 --split validation --cuda-devices 5 --execute

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_joint_original --checkpoint-step 5850 --split validation --cuda-devices 5 --execute
python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_joint_original --checkpoint-step 5850 --split validation --cuda-devices 5 --execute
' >>fst_outs/exp32_3maps_joint_original.nohup.out 2>&1 < /dev/null & -->

### exp32_3maps_joint_headlr
- J1：在 J0 基础上对齐定位私有模块学习率。
- 配置：`csgo_configs/exp32_3maps_joint_headlr.yaml`；第一评测 checkpoint：`checkpoint-2400`，使用 `seen_validation`。

**Training**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_joint_headlr
python scripts/run_exp32_3maps.py train --experiment "$EXPERIMENT" --stop-after-step 2400 --cuda-devices 0 --execute

nohup python scripts/run_exp32_3maps.py train --master-port 29635 --experiment exp32_3maps_joint_headlr --stop-after-step 0 --cuda-devices 5 --execute >fst_outs/exp32_3maps_joint_headlr.nohup.out 2>&1 &
```

**Inference**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_joint_headlr
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 2400 --split validation --cuda-devices 0 --execute

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_joint_headlr --checkpoint-step 2400 --split validation --cuda-devices 0 --execute

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_joint_headlr --checkpoint-step 5850 --split validation --cuda-devices 0 --execute
```

**Metric**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_joint_headlr
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 2400 --split validation --cuda-devices 0 --execute

python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_joint_headlr --checkpoint-step 2400 --split validation --cuda-devices 0 --execute

python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_joint_headlr --checkpoint-step 5850 --split validation --cuda-devices 0 --execute
```
<!-- fst exp32_3maps_joint_headlr全部step训练完成后，同步至67 exp32_3maps_joint_headlr 终端中，一次性执行以下命令： -->
<!-- 执行完毕2026.10.9 3:41 -->
<!-- python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_joint_headlr --checkpoint-step 2400 --split validation --cuda-devices 0 --execute
python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_joint_headlr --checkpoint-step 2400 --split validation --cuda-devices 0 --execute

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_joint_headlr --checkpoint-step 5850 --split validation --cuda-devices 0 --execute
python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_joint_headlr --checkpoint-step 5850 --split validation --cuda-devices 0 --execute -->


### exp32_3maps_joint_sharedlr
- J2：在 J1 基础上仅降低共享 LLM LoRA 学习率。
- 配置：`csgo_configs/exp32_3maps_joint_sharedlr.yaml`；第一评测 checkpoint：`checkpoint-2400`，使用 `seen_validation`。

**Training**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_joint_sharedlr
python scripts/run_exp32_3maps.py train --experiment "$EXPERIMENT" --stop-after-step 2400 --cuda-devices 0 --execute

nohup python scripts/run_exp32_3maps.py train --master-port 29636 --experiment exp32_3maps_joint_sharedlr --stop-after-step 0 --cuda-devices 1 --execute >fst_outs/exp32_3maps_joint_sharedlr.nohup.out 2>&1 &
```

**Inference**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_joint_sharedlr
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 2400 --split validation --cuda-devices 0 --execute

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_joint_sharedlr --checkpoint-step 2400 --split validation --cuda-devices 1 --execute
python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_joint_sharedlr --checkpoint-step 5850 --split validation --cuda-devices 1 --execute
```

**Metric**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_joint_sharedlr
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 2400 --split validation --cuda-devices 0 --execute

python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_joint_sharedlr --checkpoint-step 2400 --split validation --cuda-devices 1 --execute
python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_joint_sharedlr --checkpoint-step 5850 --split validation --cuda-devices 1 --execute
```
<!-- fst a100 cuda1 一次性执行以下任务： -->
<!-- 执行完毕2026.10.9 1:49 -->
<!-- nohup bash -c '
set -euo pipefail

python scripts/run_exp32_3maps.py train --master-port 29636 --experiment exp32_3maps_joint_sharedlr --stop-after-step 0 --cuda-devices 1 --execute

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_joint_sharedlr --checkpoint-step 2400 --split validation --cuda-devices 1 --execute
python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_joint_sharedlr --checkpoint-step 2400 --split validation --cuda-devices 1 --execute

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_joint_sharedlr --checkpoint-step 5850 --split validation --cuda-devices 1 --execute
python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_joint_sharedlr --checkpoint-step 5850 --split validation --cuda-devices 1 --execute
' > fst_outs/exp32_3maps_joint_sharedlr.nohup.out 2>&1 < /dev/null & -->


### exp32_3maps_joint_constloc
- J3：在 J1 基础上将定位主任务权重固定为 2。
- 配置：`csgo_configs/exp32_3maps_joint_constloc.yaml`；第一评测 checkpoint：`checkpoint-2400`，使用 `seen_validation`。

**Training**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_joint_constloc
python scripts/run_exp32_3maps.py train --experiment "$EXPERIMENT" --stop-after-step 2400 --cuda-devices 0 --execute

nohup python scripts/run_exp32_3maps.py train --master-port 29637 --experiment exp32_3maps_joint_constloc --stop-after-step 0 --cuda-devices 2 --execute >fst_outs/exp32_3maps_joint_constloc.nohup.out 2>&1 &
```

**Inference**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_joint_constloc
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 2400 --split validation --cuda-devices 0 --execute

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_joint_constloc --checkpoint-step 2400 --split validation --cuda-devices 2 --execute

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_joint_constloc --checkpoint-step 5850 --split validation --cuda-devices 2 --execute
```

**Metric**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_joint_constloc
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 2400 --split validation --cuda-devices 0 --execute

python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_joint_constloc --checkpoint-step 2400 --split validation --cuda-devices 2 --execute

python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_joint_constloc--checkpoint-step 5850 --split validation --cuda-devices 2 --execute
```

<!-- fst a100 cuda2 一次性执行以下任务： -->
<!-- 执行完毕2026.10.9 1:49 -->
<!-- nohup bash -c '
set -euo pipefail

python scripts/run_exp32_3maps.py train --master-port 29637 --experiment exp32_3maps_joint_constloc --stop-after-step 0 --cuda-devices 2 --execute

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_joint_constloc --checkpoint-step 2400 --split validation --cuda-devices 2 --execute
python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_joint_constloc --checkpoint-step 2400 --split validation --cuda-devices 2 --execute

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_joint_constloc --checkpoint-step 5850 --split validation --cuda-devices 2 --execute
python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_joint_constloc --checkpoint-step 5850 --split validation --cuda-devices 2 --execute
' > fst_outs/exp32_3maps_joint_constloc.nohup.out 2>&1 < /dev/null & -->


### exp32_3maps_joint_sharedlr_constloc
- J4：对齐定位头、降低共享 LR、固定定位权重。
- 配置：`csgo_configs/exp32_3maps_joint_sharedlr_constloc.yaml`；第一评测 checkpoint：`checkpoint-2400`，使用 `seen_validation`。

**Training**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_joint_sharedlr_constloc
python scripts/run_exp32_3maps.py train --experiment "$EXPERIMENT" --stop-after-step 2400 --cuda-devices 0 --execute

nohup python scripts/run_exp32_3maps.py train --master-port 29638 --experiment exp32_3maps_joint_sharedlr_constloc --stop-after-step 0 --cuda-devices 0 --execute >fst_outs/exp32_3maps_joint_sharedlr_constloc.nohup.out 2>&1 &
```

**Inference**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_joint_sharedlr_constloc
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 2400 --split validation --cuda-devices 0 --execute

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_joint_sharedlr_constloc --checkpoint-step 2400 --split validation --cuda-devices 0 --execute
python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_joint_sharedlr_constloc --checkpoint-step 5850 --split validation --cuda-devices 0 --execute
```

**Metric**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_joint_sharedlr_constloc
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 2400 --split validation --cuda-devices 0 --execute

python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_joint_sharedlr_constloc --checkpoint-step 2400 --split validation --cuda-devices 0 --execute
python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_joint_sharedlr_constloc --checkpoint-step 5850 --split validation --cuda-devices 0 --execute
```

<!-- 65 cuda1 一次性执行以下任务中~： -->
<!-- nohup bash -c '
set -euo pipefail

python scripts/run_exp32_3maps.py train --master-port 29638 --experiment exp32_3maps_joint_sharedlr_constloc --stop-after-step 0 --cuda-devices 1 --execute

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_joint_sharedlr_constloc --checkpoint-step 2400 --split validation --cuda-devices 1 --execute
python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_joint_sharedlr_constloc --checkpoint-step 2400 --split validation --cuda-devices 1 --execute

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_joint_sharedlr_constloc --checkpoint-step 5850 --split validation --cuda-devices 1 --execute
python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_joint_sharedlr_constloc --checkpoint-step 5850 --split validation --cuda-devices 1 --execute
' > fst_outs/exp32_3maps_joint_sharedlr_constloc.nohup.out 2>&1 < /dev/null & -->


### exp32_3maps_aux_control
- A0：第二轮匹配预算对照，关闭两项辅助 loss。
- 配置：`csgo_configs/exp32_3maps_aux_control.yaml`；第一评测 checkpoint：`checkpoint-3600`，使用 `seen_validation`。

**Training**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_aux_control
JOINT_BASE=exp32_3maps_joint_sharedlr_constloc  # 第二轮四组统一设置；仅预指定默认。
python scripts/run_exp32_3maps.py train --experiment "$EXPERIMENT" --joint-base "$JOINT_BASE" --stop-after-step 3600 --cuda-devices 0 --execute
```

**Inference**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_aux_control
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 3600 --split validation --cuda-devices 0 --execute
```

**Metric**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_aux_control
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 3600 --split validation --cuda-devices 0 --execute
```


### exp32_3maps_perception
- A1：仅开启 perception，优先验证其独立作用。
- 配置：`csgo_configs/exp32_3maps_perception.yaml`；第一评测 checkpoint：`checkpoint-3600`，使用 `seen_validation`。

**Training**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_perception
JOINT_BASE=exp32_3maps_joint_sharedlr_constloc  # 第二轮四组统一设置；仅预指定默认。
python scripts/run_exp32_3maps.py train --experiment "$EXPERIMENT" --joint-base "$JOINT_BASE" --stop-after-step 3600 --cuda-devices 0 --execute
```

**Inference**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_perception
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 3600 --split validation --cuda-devices 0 --execute
```

**Metric**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_perception
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 3600 --split validation --cuda-devices 0 --execute
```


### exp32_3maps_auxloc
- A2：仅开启两候选 combined aux-loc。
- 配置：`csgo_configs/exp32_3maps_auxloc.yaml`；第一评测 checkpoint：`checkpoint-3600`，使用 `seen_validation`。

**Training**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_auxloc
JOINT_BASE=exp32_3maps_joint_sharedlr_constloc  # 第二轮四组统一设置；仅预指定默认。
python scripts/run_exp32_3maps.py train --experiment "$EXPERIMENT" --joint-base "$JOINT_BASE" --stop-after-step 3600 --cuda-devices 0 --execute
```

**Inference**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_auxloc
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 3600 --split validation --cuda-devices 0 --execute
```

**Metric**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_auxloc
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 3600 --split validation --cuda-devices 0 --execute
```


### exp32_3maps_both
- A3：同时开启 aux-loc 与 perception。
- 配置：`csgo_configs/exp32_3maps_both.yaml`；第一评测 checkpoint：`checkpoint-3600`，使用 `seen_validation`。

**Training**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_both
JOINT_BASE=exp32_3maps_joint_sharedlr_constloc  # 第二轮四组统一设置；仅预指定默认。
python scripts/run_exp32_3maps.py train --experiment "$EXPERIMENT" --joint-base "$JOINT_BASE" --stop-after-step 3600 --cuda-devices 0 --execute
```

**Inference**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_both
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 3600 --split validation --cuda-devices 0 --execute
```

**Metric**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_both
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 3600 --split validation --cuda-devices 0 --execute
```

<!-- fst a100 cuda4,5 一次性执行以下任务中~： -->
<!-- nohup bash -c '
set -euo pipefail
python scripts/run_exp32_3maps.py train --master-port 29642 --experiment exp32_3maps_both --joint-base exp32_3maps_joint_sharedlr_constloc --stop-after-step 0 --cuda-devices 4,5 --micro-batch 4 --execute

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_both --checkpoint-step 3600 --split validation --cuda-devices 4 --execute
python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_both --checkpoint-step 3600 --split validation --cuda-devices 4 --execute

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_both --checkpoint-step 5900 --split validation --cuda-devices 5 --execute
python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_both --checkpoint-step 5900 --split validation --cuda-devices 5 --execute
' >>fst_outs/exp32_3maps_both.nohup.out 2>&1 < /dev/null & -->

<!-- 或以下命令，用于自动获取最后一个checkpoint的steps -->

<!-- nohup bash -c '
set -euo pipefail

python scripts/run_exp32_3maps.py train --master-port 29642 --experiment exp32_3maps_both --joint-base exp32_3maps_joint_sharedlr_constloc --stop-after-step 0 --cuda-devices 4,5 --micro-batch 4 --execute

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_both --checkpoint-step 3600 --split validation --cuda-devices 4 --execute
python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_both --checkpoint-step 3600 --split validation --cuda-devices 4 --execute

FINAL_STEP=$(python -c "import json; print(json.load(open(\"outputs/csgo_1b/exp32_3maps_both/trainer_state.json\"))[\"global_step\"])")
test -f "outputs/csgo_1b/exp32_3maps_both/checkpoint-$FINAL_STEP/model.safetensors"

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_both --checkpoint-step "$FINAL_STEP" --split validation --cuda-devices 5 --execute
python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_both --checkpoint-step "$FINAL_STEP" --split validation --cuda-devices 5 --execute
' > fst_outs/exp32_3maps_both.nohup.out 2>&1 < /dev/null & -->



## exp32_3maps 补充联合对照 J5～J10

以下命令按阶段执行：每个 checkpoint 训练完成且有模型文件后才运行相应的 Inference／Metric。runner 默认每 1200 step 保存，保留完整 50 epoch 调度，源样本有效 batch=128。2400 仅作初筛，3600 复核；已有 J0～J4 后期排序变化，不以 2400 单点淘汰。


### exp32_3maps_joint_original_constloc
- J5：J0 原定位头学习率，αloc 恒定 2；待运行、待 validation 推理及指标计算。
- 配置：`csgo_configs/exp32_3maps_joint_original_constloc.yaml`；首评 `checkpoint-2400`，复核 `checkpoint-3600`，必要时评实际最后 checkpoint，均使用 `seen_validation`。
- 默认 minimal 后端；如首次训练用 full，命令末尾统一加 `--asset-mode full --data-dir /path/to/preprocessed_data`，训练、推理、metrics 使用同一后端和路径。

**Training**
```bash
set -euo pipefail
python scripts/run_exp32_3maps.py train --experiment exp32_3maps_joint_original_constloc --stop-after-step 0 --cuda-devices 0 --execute
```
**Inference**
```bash
set -euo pipefail
python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_joint_original_constloc --checkpoint-step 2400 --split validation --cuda-devices 0 --execute
```
**Metric**
```bash
set -euo pipefail
python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_joint_original_constloc --checkpoint-step 2400 --split validation --cuda-devices 0 --execute
```
<!-- 一次性执行以下任务： -->
<!-- nohup bash -c '
set -euo pipefail
export DEVICES=1

python scripts/run_exp32_3maps.py train --master-port 29643 --resume --experiment exp32_3maps_joint_original_constloc --stop-after-step 0 --cuda-devices "$DEVICES" --execute

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_joint_original_constloc --checkpoint-step 2400 --split validation --cuda-devices "$DEVICES" --execute
python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_joint_original_constloc --checkpoint-step 2400 --split validation --cuda-devices "$DEVICES" --execute

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_joint_original_constloc --checkpoint-step 5850 --split validation --cuda-devices "$DEVICES" --execute
python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_joint_original_constloc --checkpoint-step 5850 --split validation --cuda-devices "$DEVICES" --execute
' >>fst_outs/exp32_3maps_joint_original_constloc.nohup.out 2>&1 < /dev/null & -->


### exp32_3maps_joint_constloc1
- J6：J3 的 αloc 恒定 1；待运行、待 validation 推理及指标计算。
- 配置：`csgo_configs/exp32_3maps_joint_constloc1.yaml`；首评 `checkpoint-2400`，复核 `checkpoint-3600`，必要时评实际最后 checkpoint，均使用 `seen_validation`。
- 默认 minimal 后端；如首次训练用 full，命令末尾统一加 `--asset-mode full --data-dir /path/to/preprocessed_data`，训练、推理、metrics 使用同一后端和路径。

**Training**
```bash
set -euo pipefail
export EXPERIMENT=exp32_3maps_joint_constloc1
python scripts/run_exp32_3maps.py train --experiment "$EXPERIMENT" --stop-after-step 2400 --cuda-devices 0 --execute
```
**Inference**
```bash
set -euo pipefail
export EXPERIMENT=exp32_3maps_joint_constloc1
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 2400 --split validation --cuda-devices 0 --execute
```
**Metric**
```bash
set -euo pipefail
export EXPERIMENT=exp32_3maps_joint_constloc1
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 2400 --split validation --cuda-devices 0 --execute
```
<!-- 一次性执行以下任务： -->
<!-- nohup bash -c '
set -euo pipefail
export DEVICES=1

python scripts/run_exp32_3maps.py train --master-port 29644 --resume --experiment exp32_3maps_joint_constloc1 --stop-after-step 0 --cuda-devices "$DEVICES" --execute

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_joint_constloc1 --checkpoint-step 2400 --split validation --cuda-devices "$DEVICES" --execute
python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_joint_constloc1 --checkpoint-step 2400 --split validation --cuda-devices "$DEVICES" --execute

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_joint_constloc1 --checkpoint-step 5850 --split validation --cuda-devices "$DEVICES" --execute
python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_joint_constloc1 --checkpoint-step 5850 --split validation --cuda-devices "$DEVICES" --execute
' >>fst_outs/exp32_3maps_joint_constloc1.nohup.out 2>&1 < /dev/null & -->


### exp32_3maps_joint_constloc4
- J7：J3 的 αloc 恒定 4；待运行、待 validation 推理及指标计算。
- 配置：`csgo_configs/exp32_3maps_joint_constloc4.yaml`；首评 `checkpoint-2400`，复核 `checkpoint-3600`，必要时评实际最后 checkpoint，均使用 `seen_validation`。
- 默认 minimal 后端；如首次训练用 full，命令末尾统一加 `--asset-mode full --data-dir /path/to/preprocessed_data`，训练、推理、metrics 使用同一后端和路径。

**Training**
```bash
set -euo pipefail
export EXPERIMENT=exp32_3maps_joint_constloc4
python scripts/run_exp32_3maps.py train --experiment "$EXPERIMENT" --stop-after-step 2400 --cuda-devices 0 --execute
```
**Inference**
```bash
set -euo pipefail
export EXPERIMENT=exp32_3maps_joint_constloc4
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 2400 --split validation --cuda-devices 0 --execute
```
**Metric**
```bash
set -euo pipefail
export EXPERIMENT=exp32_3maps_joint_constloc4
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 2400 --split validation --cuda-devices 0 --execute
```
<!-- 一次性执行以下任务： -->
<!-- nohup bash -c '
set -euo pipefail
export DEVICES=2

python scripts/run_exp32_3maps.py train --master-port 29645 --resume --experiment exp32_3maps_joint_constloc4 --stop-after-step 0 --cuda-devices "$DEVICES" --execute

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_joint_constloc4 --checkpoint-step 2400 --split validation --cuda-devices "$DEVICES" --execute
python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_joint_constloc4 --checkpoint-step 2400 --split validation --cuda-devices "$DEVICES" --execute

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_joint_constloc4 --checkpoint-step 5850 --split validation --cuda-devices "$DEVICES" --execute
python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_joint_constloc4 --checkpoint-step 5850 --split validation --cuda-devices "$DEVICES" --execute
' >>fst_outs/exp32_3maps_joint_constloc4.nohup.out 2>&1 < /dev/null & -->


### exp32_3maps_joint_constloc8
- J8：J3 的 αloc 恒定 8；待运行、待 validation 推理及指标计算。
- 配置：`csgo_configs/exp32_3maps_joint_constloc8.yaml`；首评 `checkpoint-2400`，复核 `checkpoint-3600`，必要时评实际最后 checkpoint，均使用 `seen_validation`。
- 默认 minimal 后端；如首次训练用 full，命令末尾统一加 `--asset-mode full --data-dir /path/to/preprocessed_data`，训练、推理、metrics 使用同一后端和路径。

**Training**
```bash
set -euo pipefail
export EXPERIMENT=exp32_3maps_joint_constloc8
python scripts/run_exp32_3maps.py train --experiment "$EXPERIMENT" --stop-after-step 2400 --cuda-devices 0 --execute
```
**Inference**
```bash
set -euo pipefail
export EXPERIMENT=exp32_3maps_joint_constloc8
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 2400 --split validation --cuda-devices 0 --execute
```
**Metric**
```bash
set -euo pipefail
export EXPERIMENT=exp32_3maps_joint_constloc8
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 2400 --split validation --cuda-devices 0 --execute
```
<!-- 一次性执行以下任务： -->
<!-- nohup bash -c '
set -euo pipefail
export DEVICES=2

python scripts/run_exp32_3maps.py train --master-port 29646 --resume --experiment exp32_3maps_joint_constloc8 --stop-after-step 0 --cuda-devices "$DEVICES" --execute

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_joint_constloc8 --checkpoint-step 2400 --split validation --cuda-devices "$DEVICES" --execute
python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_joint_constloc8 --checkpoint-step 2400 --split validation --cuda-devices "$DEVICES" --execute

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_joint_constloc8 --checkpoint-step 5850 --split validation --cuda-devices "$DEVICES" --execute
python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_joint_constloc8 --checkpoint-step 5850 --split validation --cuda-devices "$DEVICES" --execute
' >>fst_outs/exp32_3maps_joint_constloc8.nohup.out 2>&1 < /dev/null & -->



**最终 test：J8（手动单独启动）**。本机已核实最终 `checkpoint-5850`。评定位、离散与连续生成。

```bash
set -euo pipefail
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EXPERIMENT=exp32_3maps_joint_constloc8
EVAL_GPU=0
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step final --split test --task all --seed 42 --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step final --split test --task all --seed 42 --cuda-devices "$EVAL_GPU" --execute
' >>fst_outs/exp32_3maps_joint_constloc8.test.nohup.out 2>&1 < /dev/null &
```


### exp32_3maps_joint_constloc12
- J9：完整继承 J8 `exp32_3maps_joint_constloc8` 配置，仅将 αloc 恒定值改为 12；从原始初始化开始，不从 J8 checkpoint 续训；暂无运行。
- 配置：`csgo_configs/exp32_3maps_joint_constloc12.yaml`；2400 首评、3600 复核，必要时评实际最后 step，均使用 validation。训练保留完整 50 epoch；当前单卡默认 micro-batch=64、GAS=2 布局预期最后 step 为 5850，最终以 `trainer_state.json` 的 `global_step` 为准。Inference/Metric 的 `--checkpoint-step` 必须替换为实际已保存 step，不要用 0。
- 命令分阶段执行：先训练；查看 validation 后再按需选择续训到 3600 或续训至完整结束（以下两条续训命令只能选一条，取消注释后手动执行，不会自动运行）。训练不会自动启动推理或评测。
- 默认 minimal 后端；如首次训练用 full，训练、推理和 metrics 命令末尾统一加 `--asset-mode full --data-dir /path/to/preprocessed_data`，并保持同一后端和路径。

**Training**
```bash
set -euo pipefail
export EXPERIMENT=exp32_3maps_joint_constloc12
python scripts/run_exp32_3maps.py train --master-port 29647 --experiment "$EXPERIMENT" --stop-after-step 2400 --cuda-devices 0 --execute
```
**Inference**
```bash
set -euo pipefail
export EXPERIMENT=exp32_3maps_joint_constloc12
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 2400 --split validation --cuda-devices 0 --execute
```
**Metric**
```bash
set -euo pipefail
export EXPERIMENT=exp32_3maps_joint_constloc12
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 2400 --split validation --cuda-devices 0 --execute
```
<!-- 一次性执行以下任务： -->
<!-- python scripts/run_exp32_3maps.py train --master-port 29647 --experiment exp32_3maps_joint_constloc12 --stop-after-step 0 --cuda-devices "$DEVICES" --execute -->
<!-- nohup bash -c '
set -euo pipefail
export DEVICES=1



python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_joint_constloc12 --checkpoint-step 2400 --split validation --cuda-devices "$DEVICES" --execute
python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_joint_constloc12 --checkpoint-step 2400 --split validation --cuda-devices "$DEVICES" --execute

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_joint_constloc12 --checkpoint-step 5850 --split validation --cuda-devices "$DEVICES" --execute
python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_joint_constloc12 --checkpoint-step 5850 --split validation --cuda-devices "$DEVICES" --execute
' >>fst_outs/exp32_3maps_joint_constloc12.nohup.out 2>&1 < /dev/null & -->

### exp32_3maps_joint_constloc16
- J10：完整继承 J8 `exp32_3maps_joint_constloc8` 配置，仅将 αloc 恒定值改为 16；从原始初始化开始，不从 J8 checkpoint 续训；暂无运行。
- 配置：`csgo_configs/exp32_3maps_joint_constloc16.yaml`；2400 首评、3600 复核，必要时评实际最后 step，均使用 validation。训练保留完整 50 epoch；当前单卡默认 micro-batch=64、GAS=2 布局预期最后 step 为 5850，最终以 `trainer_state.json` 的 `global_step` 为准。Inference/Metric 的 `--checkpoint-step` 必须替换为实际已保存 step，不要用 0。
- 命令分阶段执行：先训练；查看 validation 后再按需选择续训到 3600 或续训至完整结束（以下两条续训命令只能选一条，取消注释后手动执行，不会自动运行）。训练不会自动启动推理或评测。
- 默认 minimal 后端；如首次训练用 full，训练、推理和 metrics 命令末尾统一加 `--asset-mode full --data-dir /path/to/preprocessed_data`，并保持同一后端和路径。

**Training**
```bash
set -euo pipefail
export EXPERIMENT=exp32_3maps_joint_constloc16
python scripts/run_exp32_3maps.py train --master-port 29648 --experiment "$EXPERIMENT" --stop-after-step 2400 --cuda-devices 0 --execute
```
**Inference**
```bash
set -euo pipefail
export EXPERIMENT=exp32_3maps_joint_constloc16
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 2400 --split validation --cuda-devices 0 --execute
```
**Metric**
```bash
set -euo pipefail
export EXPERIMENT=exp32_3maps_joint_constloc16
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 2400 --split validation --cuda-devices 0 --execute
```
<!-- 一次性执行以下任务： -->
<!-- python scripts/run_exp32_3maps.py train --master-port 29648 --experiment exp32_3maps_joint_constloc16 --stop-after-step 0 --cuda-devices "$DEVICES" --execute -->
<!-- nohup bash -c '
set -euo pipefail
export DEVICES=2



python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_joint_constloc16 --checkpoint-step 2400 --split validation --cuda-devices "$DEVICES" --execute
python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_joint_constloc16 --checkpoint-step 2400 --split validation --cuda-devices "$DEVICES" --execute

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_joint_constloc16 --checkpoint-step 5850 --split validation --cuda-devices "$DEVICES" --execute
python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_joint_constloc16 --checkpoint-step 5850 --split validation --cuda-devices "$DEVICES" --execute
' >>fst_outs/exp32_3maps_joint_constloc16.nohup.out 2>&1 < /dev/null & -->


## exp32_3maps J8 辅助消融 A1_J8～A3_J8

2026-10-22 更新：A1_J8 已完成 50 epoch、5900 steps，2400／5900 的定位和离散生成 validation 结果已同步至 [实验结果表](CSGO_BENCHMARK_V2_EXP32_3MAPS.md)；3600 未发现本地评测。实际运行采用双卡 microbatch=4、GAS=16，名义有效 batch=128；A2_J8／A3_J8 保留原待评测记录。以下三组独立于原 J4 默认的 A1～A3；保留旧实验的 YAML、输出和命令。固定主配方 `exp32_3maps_joint_constloc8`：αloc=8，LLM LoRA 与 Action LoRA LR=1e-4，Action connector／norm／projector LR=5e-4，IO LR=1e-4。新组从原始 UniLIP-1B／pi05 权重各自初始化，不从 J8 训练 checkpoint 续训。均使用 seed=42、单卡默认 microbatch=64／GAS=2／有效 batch=128、50 epoch horizon、首停 3600、save_steps=1200／save_total_limit=6。`--joint-base` 可省略（YAML 已固定 J8）或显式使用 `--joint-base exp32_3maps_joint_constloc8`；不能切换其他 base。默认数据后端为 minimal；首次训练改用全量后端时追加 `--asset-mode full --data-dir /path/to/preprocessed_data`，续训及推理／metric 使用相同后端与路径布局。服务器上的模型权重路径如不同，在首次训练传 `--model-path`／`--pi05-path`，恢复时保持一致。

J8 仅在同 seed、主配方、原始权重初始化、数据布局、有效 batch、评测步数和推理设置核实一致时作为无辅助对照。本地 J8 目前仅有 2400／5850 的 validation 指标；3600 主筛选须先取得相应 checkpoint 并补评 J8@3600，不用 J8@5850 跨步比较。以下命令保留为启动／评测操作记录；A1_J8 的已完成节点以上述同步结果为准，本次未再次执行。


### exp32_3maps_perception_j8
- A1_J8：仅开启 perception；权重 `[0,599,600] -> [0,0,0.1]`，沿用旧 A1 设置。
- 配置：`csgo_configs/exp32_3maps_perception_j8.yaml`；原计划首评 `checkpoint-3600`；实际已同步 `checkpoint-2400`／`checkpoint-5900` 的 `seen_validation` 指标，3600 结果暂缺。

**Training**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_perception_j8
python scripts/run_exp32_3maps.py train --master-port 29649 --experiment "$EXPERIMENT" --stop-after-step 3600 --cuda-devices 0 --execute
```
**Inference**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_perception_j8
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 3600 --split validation --cuda-devices 0 --execute
```
**Metric**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_perception_j8
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 3600 --split validation --cuda-devices 0 --execute
```
<!-- 一次性执行以下任务： -->
<!-- nohup bash -c '
set -euo pipefail
export DEVICES=2,3
python scripts/run_exp32_3maps.py train --master-port 29649 --resume --experiment exp32_3maps_perception_j8 --stop-after-step 0 --cuda-devices "$DEVICES" --micro-batch 4 --execute
' >>fst_outs/exp32_3maps_perception_j8.nohup.out 2>&1 < /dev/null & -->
<!-- nohup bash -c '
set -euo pipefail
export DEVICES=2
python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_perception_j8 --checkpoint-step 2400 --split validation --cuda-devices "$DEVICES" --execute
python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_perception_j8 --checkpoint-step 2400 --split validation --cuda-devices "$DEVICES" --execute
' >>fst_outs/exp32_3maps_perception_j8.nohup.out 2>&1 < /dev/null & -->
<!-- nohup bash -c '
set -euo pipefail
export DEVICES=2
python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_perception_j8 --checkpoint-step 5900 --split validation --cuda-devices "$DEVICES" --execute
python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_perception_j8 --checkpoint-step 5900 --split validation --cuda-devices "$DEVICES" --execute
' >>fst_outs/exp32_3maps_perception_j8.nohup.out 2>&1 < /dev/null & -->


**最终 test：A1_J8（手动单独启动）**。本机已核实最终 `checkpoint-5900`（不是 5850）。评定位、离散与连续生成。

```bash
set -euo pipefail
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EXPERIMENT=exp32_3maps_perception_j8
EVAL_GPU=0
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step final --split test --task all --seed 42 --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step final --split test --task all --seed 42 --cuda-devices "$EVAL_GPU" --execute
' >>fst_outs/exp32_3maps_perception_j8.test.nohup.out 2>&1 < /dev/null &
```


### exp32_3maps_auxloc_j8
- A2_J8：仅开启两候选 combined aux-loc；权重 `[0,1800] -> [0,2]`，沿用旧 A2 设置。
- 配置：`csgo_configs/exp32_3maps_auxloc_j8.yaml`；第一评测 checkpoint：`checkpoint-3600`，使用 `seen_validation`。

**Training**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_auxloc_j8
python scripts/run_exp32_3maps.py train --master-port 29650 --experiment "$EXPERIMENT" --stop-after-step 3600 --cuda-devices 0 --execute
```
**Inference**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_auxloc_j8
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 3600 --split validation --cuda-devices 0 --execute
```
**Metric**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_auxloc_j8
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 3600 --split validation --cuda-devices 0 --execute
```
<!-- 一次性执行以下任务： -->
<!-- nohup bash -c '
set -euo pipefail
export DEVICES=0,2

python scripts/run_exp32_3maps.py train --master-port 29650 --experiment exp32_3maps_auxloc_j8 --stop-after-step 0 --cuda-devices "$DEVICES" --execute --micro-batch 4

export DEVICES=0
python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_auxloc_j8 --checkpoint-step 2400 --split validation --cuda-devices "$DEVICES" --execute
python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_auxloc_j8 --checkpoint-step 2400 --split validation --cuda-devices "$DEVICES" --execute

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_auxloc_j8 --checkpoint-step 5850 --split validation --cuda-devices "$DEVICES" --execute
python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_auxloc_j8 --checkpoint-step 5850 --split validation --cuda-devices "$DEVICES" --execute
' >>fst_outs/exp32_3maps_auxloc_j8.nohup.out 2>&1 < /dev/null & -->


**最终 test：A2_J8（手动单独启动）**。本机尚无该组输出、Trainer state 或 checkpoint；待远程训练完成，且本组最终模型权重与元数据齐备后再执行。不要猜最终步数。评定位、离散与连续生成。

```bash
set -euo pipefail
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EXPERIMENT=exp32_3maps_auxloc_j8
EVAL_GPU=0
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step final --split test --task all --seed 42 --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step final --split test --task all --seed 42 --cuda-devices "$EVAL_GPU" --execute
' >>fst_outs/exp32_3maps_auxloc_j8.test.nohup.out 2>&1 < /dev/null &
```


### exp32_3maps_both_j8
- A3_J8：同时开启 aux-loc 与 perception；两项权重分别沿用旧 A2／A1 调度。
- 配置：`csgo_configs/exp32_3maps_both_j8.yaml`；第一评测 checkpoint：`checkpoint-3600`，使用 `seen_validation`。

**Training**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_both_j8
python scripts/run_exp32_3maps.py train --master-port 29651 --experiment "$EXPERIMENT" --stop-after-step 3600 --cuda-devices 0 --execute
```
**Inference**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_both_j8
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 3600 --split validation --cuda-devices 0 --execute
```
**Metric**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_both_j8
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 3600 --split validation --cuda-devices 0 --execute
```
<!-- 一次性执行以下任务： -->
<!-- nohup bash -c '
set -euo pipefail
export DEVICES=1,4

python scripts/run_exp32_3maps.py train --master-port 29651 --experiment exp32_3maps_both_j8 --stop-after-step 0 --cuda-devices "$DEVICES" --execute --micro-batch 4

export DEVICES=1
python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_both_j8 --checkpoint-step 2400 --split validation --cuda-devices "$DEVICES" --execute
python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_both_j8 --checkpoint-step 2400 --split validation --cuda-devices "$DEVICES" --execute

python scripts/run_exp32_3maps.py infer --experiment exp32_3maps_both_j8 --checkpoint-step 5850 --split validation --cuda-devices "$DEVICES" --execute
python scripts/run_exp32_3maps.py metrics --experiment exp32_3maps_both_j8 --checkpoint-step 5850 --split validation --cuda-devices "$DEVICES" --execute
' >>fst_outs/exp32_3maps_both_j8.nohup.out 2>&1 < /dev/null & -->




**最终 test：A3_J8（手动单独启动）**。本机尚无该组输出、Trainer state 或 checkpoint；待远程训练完成，且本组最终模型权重与元数据齐备后再执行。不要猜最终步数。评定位、离散与连续生成。

```bash
set -euo pipefail
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EXPERIMENT=exp32_3maps_both_j8
EVAL_GPU=0
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step final --split test --task all --seed 42 --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step final --split test --task all --seed 42 --cuda-devices "$EVAL_GPU" --execute
' >>fst_outs/exp32_3maps_both_j8.test.nohup.out 2>&1 < /dev/null &
```


## exp32_3maps J8 两阶段辅助微调 Stage 2

2026-10-22 更新：本节 S0_J8～S3_J8 四组均已完成 Stage 2 local 1800，local1200／1800 的定位和离散生成 validation 指标已同步至 [实验结果表及分析](CSGO_BENCHMARK_V2_EXP32_3MAPS.md#stage2-results-20261022)；local600 未发现本地评测产物。实际采用双卡 S0 microbatch64/GAS1、S1/S2 microbatch8/GAS8、S3 microbatch4/GAS16，名义有效 batch 均为128，实际曝光受 epoch 尾批影响略有差异。下列启动与恢复命令保留为操作记录，不表示本次再次执行。设计与固定配方见 [J8 两阶段辅助微调设计](CSGO_BENCHMARK_V2_EXP32_3MAPS_STAGE2.md)，进度及结果见 [Seen-3 实验文档](CSGO_BENCHMARK_V2_EXP32_3MAPS.md)。S1～S3 是三个辅助主组，S0 是必要的无辅助等更新预算归因对照。既有 J8@5850 可作初始化参照，却不能单独分离额外训练、optimizer 重置和 LR 重启的影响；S0 的设计目标是匹配 optimizer 更新、主任务曝光和 LR；本次实际曝光略不等，辅助计算也使 GPU 时间不匹配。报告总成本时计入共享的 J8 Stage 1 成本。

四组首次训练从 `outputs/csgo_1b/exp32_3maps_joint_constloc8/checkpoint-5850/model.safetensors` **仅加载模型权重**，新建 optimizer、scheduler 与 Trainer/RNG 状态，Stage 2 local step 从 0 起。源服务器至少同步该完整模型文件、J8 的 `resolved_config.yaml` 和 `trainer_state.json`（优先 checkpoint 内状态，也可核对根目录最终状态），核对 J8 身份、完成 step=5850、文件 SHA-256／大小及模型加载覆盖；不要求同步 J8 optimizer。Stage 2 自己的恢复只用本组完整 checkpoint，不能再次加载 J8 权重。四组独立输出，首次训练不传 `--resume`；新组无需、也不接受 `--joint-base`。

设计默认 paired joint、αloc=8、单卡 microbatch=64／GAS=2／seed=42、源样本有效 batch=128；本次实际运行布局见本节开头。Stage 2 `max_steps=1800`，默认 `--stop-after-step 1200`；保存每 300 local steps、最多 6 个完整 checkpoint。全部 J8 LR 峰值乘 0.2：普通组 2e-5、Action connector/norm/projector 1e-4；新 AdamW，cosine min LR、warmup 60、min LR rate 0.1。perception 若开启，local `[0,120] -> [0,0.1]`；aux-loc 若开启，local `[0,120] -> [0,2]`。默认停在 1200 后**不会自动推理、评测或续训**。下面先单独执行 Training，确认 checkpoint 保存后，才手动执行对应 Evaluation；不自动排队四组。

默认 minimal asset manifest。首次切换 full 时，在 Training 命令追加 `--asset-mode full --data-dir /path/to/preprocessed_data`，后续本组恢复时保持相同参数与路径；infer/metrics 读取已保存的 `resolved_config.yaml`。基础模型路径需要覆盖时，首次 Training 追加 `--model-path /path/to/UniLIP-1B --pi05-path /path/to/pi05_base`，恢复时同样保持。恢复不改变 GPU 数、microbatch、seed、数据后端、模型路径、LR 或辅助调度；可改变所用 GPU 编号。

所有 `--checkpoint-step` 都是 Stage 2 **local** 600／1200／1800，不是两阶段累计 6450／7050／7650，更不是来源 J8 的 5850。seen_validation 固定三图每图 500 条、seed=42，定位与离散生成取同一 checkpoint；600 用于观察、1200 用于四组主比较、1800 仅用于同预算的补充分析。以下 `infer` 默认 `--task all` 运行两任务并计算定位指标；`metrics` 复用定位结果，并计算、汇总离散生成指标。



### S0_J8：无辅助等更新预算对照（`exp32_3maps_stage2_control_j8`）

**Training：首次启动；只执行本组训练**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_stage2_control_j8
GPU=0
MASTER_PORT=29652
python scripts/run_exp32_3maps.py train --experiment "$EXPERIMENT" --stop-after-step 1200 --cuda-devices "$GPU" --master-port "$MASTER_PORT" --execute
```
**Evaluation：Training 停在 1200 后，手动执行 local 600 与 1200**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_stage2_control_j8
GPU=0
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 600 --split validation --cuda-devices "$GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 600 --split validation --cuda-devices "$GPU" --execute
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 1200 --split validation --cuda-devices "$GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 1200 --split validation --cuda-devices "$GPU" --execute
```
<!-- 一次性执行以下任务： -->
<!-- nohup bash -c '
set -euo pipefail
EXPERIMENT=exp32_3maps_stage2_control_j8
GPU=2,3
MASTER_PORT=29652
python scripts/run_exp32_3maps.py train --experiment "$EXPERIMENT" --stop-after-step 0 --cuda-devices "$GPU" --master-port "$MASTER_PORT" --execute

GPU=2
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 1200 --split validation --cuda-devices "$GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 1200 --split validation --cuda-devices "$GPU" --execute
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 1800 --split validation --cuda-devices "$GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 1800 --split validation --cuda-devices "$GPU" --execute
' >fst_outs/exp32_3maps_stage2_control_j8.nohup.out 2>&1 < /dev/null & -->


**最终 test：S0_J8（手动单独启动）**。本机已核实最终 Stage 2 local `checkpoint-1800`。评定位、离散与连续生成。

```bash
set -euo pipefail
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EXPERIMENT=exp32_3maps_stage2_control_j8
EVAL_GPU=0
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step final --split test --task all --seed 42 --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step final --split test --task all --seed 42 --cuda-devices "$EVAL_GPU" --execute
' >>fst_outs/exp32_3maps_stage2_control_j8.test.nohup.out 2>&1 < /dev/null &
```


### S1_J8：仅 perception（`exp32_3maps_stage2_perception_j8`）

**Training：首次启动；只执行本组训练**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_stage2_perception_j8
GPU=0
MASTER_PORT=29653
python scripts/run_exp32_3maps.py train --experiment "$EXPERIMENT" --stop-after-step 1200 --cuda-devices "$GPU" --master-port "$MASTER_PORT" --execute
```
**Evaluation：Training 停在 1200 后，手动执行 local 600 与 1200**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_stage2_perception_j8
GPU=0
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 600 --split validation --cuda-devices "$GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 600 --split validation --cuda-devices "$GPU" --execute
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 1200 --split validation --cuda-devices "$GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 1200 --split validation --cuda-devices "$GPU" --execute
```
<!-- 一次性执行以下任务： -->
<!-- nohup bash -c '
set -euo pipefail
EXPERIMENT=exp32_3maps_stage2_perception_j8
GPU=1,3
MASTER_PORT=29653
python scripts/run_exp32_3maps.py train --experiment "$EXPERIMENT" --stop-after-step 0 --cuda-devices "$GPU" --master-port "$MASTER_PORT" --execute --micro-batch 8

GPU=1
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 1200 --split validation --cuda-devices "$GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 1200 --split validation --cuda-devices "$GPU" --execute
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 1800 --split validation --cuda-devices "$GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 1800 --split validation --cuda-devices "$GPU" --execute
' >fst_outs/exp32_3maps_stage2_perception_j8.nohup.out 2>&1 < /dev/null & -->


**最终 test：S1_J8（手动单独启动）**。本机已核实最终 Stage 2 local `checkpoint-1800`。评定位、离散与连续生成。

```bash
set -euo pipefail
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EXPERIMENT=exp32_3maps_stage2_perception_j8
EVAL_GPU=0
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step final --split test --task all --seed 42 --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step final --split test --task all --seed 42 --cuda-devices "$EVAL_GPU" --execute
' >>fst_outs/exp32_3maps_stage2_perception_j8.test.nohup.out 2>&1 < /dev/null &
```


### S2_J8：仅 aux-loc（`exp32_3maps_stage2_auxloc_j8`）
**Training：首次启动；只执行本组训练**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_stage2_auxloc_j8
GPU=0
MASTER_PORT=29654
python scripts/run_exp32_3maps.py train --experiment "$EXPERIMENT" --stop-after-step 1200 --cuda-devices "$GPU" --master-port "$MASTER_PORT" --execute
```
**Evaluation：Training 停在 1200 后，手动执行 local 600 与 1200**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_stage2_auxloc_j8
GPU=0
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 600 --split validation --cuda-devices "$GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 600 --split validation --cuda-devices "$GPU" --execute
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 1200 --split validation --cuda-devices "$GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 1200 --split validation --cuda-devices "$GPU" --execute
```
<!-- 一次性执行以下任务： -->
<!-- nohup bash -c '
set -euo pipefail
EXPERIMENT=exp32_3maps_stage2_auxloc_j8
GPU=2,3
MASTER_PORT=29654
python scripts/run_exp32_3maps.py train --experiment "$EXPERIMENT" --stop-after-step 0 --cuda-devices "$GPU" --master-port "$MASTER_PORT" --execute --micro-batch 8

GPU=3
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 1200 --split validation --cuda-devices "$GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 1200 --split validation --cuda-devices "$GPU" --execute
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 1800 --split validation --cuda-devices "$GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 1800 --split validation --cuda-devices "$GPU" --execute
' >fst_outs/exp32_3maps_stage2_auxloc_j8.nohup.out 2>&1 < /dev/null & -->


**最终 test：S2_J8（手动单独启动）**。本机已核实最终 Stage 2 local `checkpoint-1800`。评定位、离散与连续生成。

```bash
set -euo pipefail
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EXPERIMENT=exp32_3maps_stage2_auxloc_j8
EVAL_GPU=0
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step final --split test --task all --seed 42 --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step final --split test --task all --seed 42 --cuda-devices "$EVAL_GPU" --execute
' >>fst_outs/exp32_3maps_stage2_auxloc_j8.test.nohup.out 2>&1 < /dev/null &
```


### S3_J8：perception＋aux-loc（`exp32_3maps_stage2_both_j8`）
**Training：首次启动；只执行本组训练**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_stage2_both_j8
GPU=0
MASTER_PORT=29655
python scripts/run_exp32_3maps.py train --experiment "$EXPERIMENT" --stop-after-step 1200 --cuda-devices "$GPU" --master-port "$MASTER_PORT" --execute
```
**Evaluation：Training 停在 1200 后，手动执行 local 600 与 1200**
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_stage2_both_j8
GPU=0
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 600 --split validation --cuda-devices "$GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 600 --split validation --cuda-devices "$GPU" --execute
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 1200 --split validation --cuda-devices "$GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 1200 --split validation --cuda-devices "$GPU" --execute
```
<!-- 一次性执行以下任务： -->
<!-- nohup bash -c '
set -euo pipefail
EXPERIMENT=exp32_3maps_stage2_both_j8
GPU=0,2
MASTER_PORT=29655
python scripts/run_exp32_3maps.py train --experiment "$EXPERIMENT" --stop-after-step 0 --cuda-devices "$GPU" --master-port "$MASTER_PORT" --execute --micro-batch 4

GPU=0
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 1200 --split validation --cuda-devices "$GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 1200 --split validation --cuda-devices "$GPU" --execute
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 1800 --split validation --cuda-devices "$GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 1800 --split validation --cuda-devices "$GPU" --execute
' >fst_outs/exp32_3maps_stage2_both_j8.nohup.out 2>&1 < /dev/null & -->


**最终 test：S3_J8（手动单独启动）**。本机已核实最终 Stage 2 local `checkpoint-1800`。评定位、离散与连续生成。

```bash
set -euo pipefail
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EXPERIMENT=exp32_3maps_stage2_both_j8
EVAL_GPU=0
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step final --split test --task all --seed 42 --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step final --split test --task all --seed 42 --cuda-devices "$EVAL_GPU" --execute
' >>fst_outs/exp32_3maps_stage2_both_j8.test.nohup.out 2>&1 < /dev/null &
```


### 手动恢复与 Slurm 中断恢复模板
仅在人工查看 1200 validation 后，决定让 S0 与需要比较的主组以**相同 Stage 2 local 节点**继续到 1800。下例选择 S0；改跑其他组时将 `EXPERIMENT` 与 `MASTER_PORT` 对应改为上表同组的值。`--stop-after-step 0` 表示去掉提前停止，仍保持 Stage 2 固定 `max_steps=1800`，并从本组最新**完整** checkpoint 恢复 optimizer、scheduler、Trainer 与 RNG。恢复后手动评测 local 1800。
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_stage2_control_j8
GPU=0
MASTER_PORT=29660
python scripts/run_exp32_3maps.py train --resume --experiment "$EXPERIMENT" --stop-after-step 0 --cuda-devices "$GPU" --master-port "$MASTER_PORT" --execute
```
```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_stage2_control_j8
GPU=0
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 1800 --split validation --cuda-devices "$GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 1800 --split validation --cuda-devices "$GPU" --execute
```
Slurm 作业在 1200 前中断且本组已有完整 checkpoint 时，用同一实验名与相同运行布局重提作业，并使用 `--resume --stop-after-step 1200`，使原默认停止点保持 1200。若中断发生在人工决定继续到 1800 之后，改用 `--resume --stop-after-step 0`。两种恢复都只恢复本组 checkpoint；若尚无完整 checkpoint，需排查原因并重新首次训练，不能对 J8@5850 使用 `--resume`。


## exp32_3maps J8 Stage 2 2026-10-23 九组新消融（手动命令；三组配方于 2026-10-28 修订）

本节仅记录新九组的可复制操作命令；上方 S0_J8～S3_J8 的历史命令、save_steps=300 和结果保留。S1／S2／S3 及 P3／U2 只作为配方参考，首次训练均只从 J8@5850 加载模型权重，并从 local step 0 新建 optimizer、scheduler、Trainer/RNG；不使用 `--resume` 或 `--joint-base` 初始化。每组固定 max_steps=1800，`--stop-after-step 0` 表示完整训练，local 600／1200／1800 每 600 步保存完整 checkpoint。单卡默认 microbatch=4，目标有效 batch=128；切换 GPU 环境可修改训练用 `TRAIN_GPUS` 与 microbatch；`EVAL_GPU` 始终只填一张推理／评测卡，但恢复同一实验须保持原实际布局。αloc=8、分组 LR、seed 和未注明配置沿用原 Stage 2。

每个代码块只对应一组，须由人手动逐块启动；先完成前七组并人工查看两节点完整 validation，之后再决定是否运行后两组。代码块内部依次训练、local1200／1800 validation、local1800 test；它们不读取指标来选择或触发其他组。首次全量数据后端可在本组 `train` 命令加入 `--asset-mode full --data-dir /path/to/preprocessed_data`；后续 infer/metrics 读取该组保存的 `resolved_config.yaml`，不能临时切换后端。若中断，使用本组最新完整 checkpoint 和相同 GPU／microbatch／数据后端，以 `train --resume --stop-after-step 0` 恢复，不再次加载 J8 或重置调度。详见本节末尾恢复模板。

以下所有 `--checkpoint-step` 都是 Stage 2 local step；validation 只评测 1200／1800，600 仅保存。`infer`／`metrics` 明确使用 `--task all` 且单 GPU；test 的 `--task all --split test` 自动运行定位、离散生成和连续生成，定位指标随 infer 生成，metrics 复用定位输出并生成离散与连续各自的三图 summary，无需另加 continuous 参数。test 定位／离散每图 2,000 条（共 6,000），连续每图 20×64=1,280 帧（共 3,840），沿用 clip_length=16、stride=16、FVD size=224。正式 test 仅作结果报告。日志统一追加到 `fst_outs/<实验名>.nohup.out`；运行前先确认 J8@5850 来源文件、所选 GPU 与数据路径。2026-10-28 修订时 B1／P4／U4 尚无本地训练产物；若其他服务器已有旧同名配方的完整 checkpoint，不得用 `--resume` 接入本次新配方，应保留旧产物并将新运行分开。

**2026-10-29 结果同步**：九组已有 P1／P2／P3／P4／U1／U2／U3 共 7/9 组完成；B1／U4 尚无 1200／1800 评测；早期可见的 local600 checkpoint 在最终复核时已不可见（B1 仅剩计划／配置，U4 训练目录未见），不推断远端状态。完整组本地现存模型 checkpoint 为 1200／1800；九组外 U5／P5 同样完成，P/U 共 9/10 组完整。当前进度和源 JSON 见[主文档九组结果](CSGO_BENCHMARK_V2_EXP32_3MAPS.md#nine-ablation-results-20261026)、[test 总表](CSGO_BENCHMARK_V2_EXP32_3MAPS.md#test-overall-20261029)与[新增分析](CSGO_BENCHMARK_V2_EXP32_3MAPS.md#stage2-pu-results-20261029)。以下命令保留原手动操作模板。

### 第一批：先手动运行七组

#### P1_S1_J8：perception 从 step 0 恒定 0.1；aux-loc 关
h100
```bash
set -euo pipefail
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EXPERIMENT=exp32_3maps_P1_S1_J8
TRAIN_GPUS=1
EVAL_GPU=1
MASTER_PORT=29661
python scripts/run_exp32_3maps.py train --experiment "$EXPERIMENT" --stop-after-step 0 --micro-batch 4 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --execute
for STEP in 1200 1800; do
  python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --cuda-devices "$EVAL_GPU" --execute
  python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --cuda-devices "$EVAL_GPU" --execute
done
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 1800 --split test --task all --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 1800 --split test --task all --cuda-devices "$EVAL_GPU" --execute
' >> fst_outs/exp32_3maps_P1_S1_J8.nohup.out 2>&1 < /dev/null &
```

#### U1_S2_J8：aux-loc 从 step 0 恒定 2；perception 关
h100
```bash
set -euo pipefail
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EXPERIMENT=exp32_3maps_U1_S2_J8
TRAIN_GPUS=1
EVAL_GPU=1
MASTER_PORT=29662
python scripts/run_exp32_3maps.py train --experiment "$EXPERIMENT" --stop-after-step 0 --micro-batch 4 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --execute  --resume
for STEP in 1200 1800; do
  python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --cuda-devices "$EVAL_GPU" --execute
  python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --cuda-devices "$EVAL_GPU" --execute
done
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 1800 --split test --task all --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 1800 --split test --task all --cuda-devices "$EVAL_GPU" --execute
' >> fst_outs/exp32_3maps_U1_S2_J8.nohup.out 2>&1 < /dev/null &
```

#### B1_S3_J8：联合 P3 的 perception `[0,120] → [0,0.05]` 与 U2 的 aux-loc `[0,120] → [0,1]`；attention=true、candidate_tau=1
h100 -> 65
```bash
set -euo pipefail
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EXPERIMENT=exp32_3maps_B1_S3_J8
TRAIN_GPUS=1
EVAL_GPU=1
MASTER_PORT=29663
python scripts/run_exp32_3maps.py train --experiment "$EXPERIMENT" --stop-after-step 0 --micro-batch 4 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --execute --resume
for STEP in 1200 1800; do
  python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --cuda-devices "$EVAL_GPU" --execute
  python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --cuda-devices "$EVAL_GPU" --execute
done
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 1800 --split test --task all --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 1800 --split test --task all --cuda-devices "$EVAL_GPU" --execute
' >> fst_outs/exp32_3maps_B1_S3_J8.nohup.out 2>&1 < /dev/null &
```

#### P2_S1_J8：perception `[0,120] → [0,0.2]`；aux-loc 关
65
```bash
set -euo pipefail
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EXPERIMENT=exp32_3maps_P2_S1_J8
TRAIN_GPUS=1
EVAL_GPU=1
MASTER_PORT=29664
python scripts/run_exp32_3maps.py train --experiment "$EXPERIMENT" --stop-after-step 0 --micro-batch 4 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --execute
for STEP in 1200 1800; do
  python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --cuda-devices "$EVAL_GPU" --execute
  python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --cuda-devices "$EVAL_GPU" --execute
done
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 1800 --split test --task all --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 1800 --split test --task all --cuda-devices "$EVAL_GPU" --execute
' >> fst_outs/exp32_3maps_P2_S1_J8.nohup.out 2>&1 < /dev/null &
```

#### P3_S1_J8：perception `[0,120] → [0,0.05]`；aux-loc 关
h100
```bash
set -euo pipefail
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EXPERIMENT=exp32_3maps_P3_S1_J8
TRAIN_GPUS=3
EVAL_GPU=3
MASTER_PORT=29665
python scripts/run_exp32_3maps.py train --experiment "$EXPERIMENT" --stop-after-step 0 --micro-batch 4 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --execute --resume
for STEP in 1200 1800; do
  python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --cuda-devices "$EVAL_GPU" --execute
  python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --cuda-devices "$EVAL_GPU" --execute
done
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 1800 --split test --task all --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 1800 --split test --task all --cuda-devices "$EVAL_GPU" --execute
' >> fst_outs/exp32_3maps_P3_S1_J8.nohup.out 2>&1 < /dev/null &
```

#### U2_S2_J8：aux-loc `[0,120] → [0,1]`；perception 关
67
```bash
set -euo pipefail
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EXPERIMENT=exp32_3maps_U2_S2_J8
TRAIN_GPUS=0
EVAL_GPU=0
MASTER_PORT=29666
python scripts/run_exp32_3maps.py train --experiment "$EXPERIMENT" --stop-after-step 0 --micro-batch 4 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --execute
for STEP in 1200 1800; do
  python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --cuda-devices "$EVAL_GPU" --execute
  python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --cuda-devices "$EVAL_GPU" --execute
done
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 1800 --split test --task all --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 1800 --split test --task all --cuda-devices "$EVAL_GPU" --execute
' >> fst_outs/exp32_3maps_U2_S2_J8.nohup.out 2>&1 < /dev/null &
```

#### U3_S2_J8：aux-loc `[0,120] → [0,4]`；perception 关
65
```bash
set -euo pipefail
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EXPERIMENT=exp32_3maps_U3_S2_J8
TRAIN_GPUS=1
EVAL_GPU=1
MASTER_PORT=29667
python scripts/run_exp32_3maps.py train --experiment "$EXPERIMENT" --stop-after-step 0 --micro-batch 4 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --execute --resume
for STEP in 1200 1800; do
  python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --cuda-devices "$EVAL_GPU" --execute
  python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --cuda-devices "$EVAL_GPU" --execute
done
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 1800 --split test --task all --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 1800 --split test --task all --cuda-devices "$EVAL_GPU" --execute
' >> fst_outs/exp32_3maps_U3_S2_J8.nohup.out 2>&1 < /dev/null &
```

### 第二批：前七组完成并人工查看后，再手动运行两组

#### P4_S1_J8：完整沿用 P3，perception `[0,120] → [0,0.05]`、aux-loc 关；仅 attention=false
67
```bash
set -euo pipefail
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EXPERIMENT=exp32_3maps_P4_S1_J8
TRAIN_GPUS=0
EVAL_GPU=0
MASTER_PORT=29668
python scripts/run_exp32_3maps.py train --experiment "$EXPERIMENT" --stop-after-step 0 --micro-batch 4 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --execute
for STEP in 1200 1800; do
  python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --cuda-devices "$EVAL_GPU" --execute
  python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --cuda-devices "$EVAL_GPU" --execute
done
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 1800 --split test --task all --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 1800 --split test --task all --cuda-devices "$EVAL_GPU" --execute
' >> fst_outs/exp32_3maps_P4_S1_J8.nohup.out 2>&1 < /dev/null &
```

#### U4_S2_J8：完整沿用 U2，aux-loc `[0,120] → [0,1]`、perception 关；仅 candidate_tau=0.001
h100 -> 65
```bash
set -euo pipefail
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EXPERIMENT=exp32_3maps_U4_S2_J8
TRAIN_GPUS=1
EVAL_GPU=1
MASTER_PORT=29669
python scripts/run_exp32_3maps.py train --experiment "$EXPERIMENT" --stop-after-step 0 --micro-batch 4 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --execute --resume
for STEP in 1200 1800; do
  python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --cuda-devices "$EVAL_GPU" --execute
  python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --cuda-devices "$EVAL_GPU" --execute
done
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 1800 --split test --task all --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 1800 --split test --task all --cuda-devices "$EVAL_GPU" --execute
' >> fst_outs/exp32_3maps_U4_S2_J8.nohup.out 2>&1 < /dev/null &
```

### 九组中断恢复模板（选定同一组后手动执行）

下例以 P1_S1_J8 为例。首次训练如果用了 full 后端，恢复命令也要加入同一 `--asset-mode full --data-dir` 和首次训练使用的模型路径覆盖参数。infer/metrics 从保存的 resolved_config 读取后端。必须保持原 GPU 数与 microbatch，单卡默认示例用 4；`--stop-after-step 0` 保持训练到 local1800。恢复后按上方同组命令手动补做未完成的 validation／test，避免不必要的重复评测。

```bash
set -euo pipefail
EXPERIMENT=exp32_3maps_P1_S1_J8
TRAIN_GPUS=0
EVAL_GPU=0
MASTER_PORT=29661
python scripts/run_exp32_3maps.py train --resume --experiment "$EXPERIMENT" --stop-after-step 0 --micro-batch 4 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --execute
```


<a id="exp32_3maps-u5_s2_j8-2026-10-27-手动命令"></a>

## exp32_3maps U5_S2_J8 aux-loc 终值 0.5（仅手动执行）
67
本组是九组消融之外的独立补充，配置为 [`csgo_configs/exp32_3maps_U5_S2_J8.yaml`](csgo_configs/exp32_3maps_U5_S2_J8.yaml)。完整继承 U2_S2_J8，只将 aux-loc 权重 local `[0,120] → [0,1]` 改为 `[0,120] → [0,0.5]`，之后恒定 0.5；perception 关。首次训练只加载 J8@5850 `model.safetensors` 模型权重，从 local step 0 新建 optimizer、scheduler、Trainer/RNG，不从 U2 终点续训，也不加 `--resume`。保留 paired joint、αloc=8、普通组峰值 LR 2e-5、Action connector/norm/projector 峰值 1e-4、warmup 60、max_steps=1800、seed=42；单卡 microbatch=4 对应目标有效 batch=128。local 600／1200／1800 保存完整 checkpoint，1200／1800 做定位＋离散生成 validation，1800 做定位＋离散＋连续生成 test。

以下代码块是 2026-10-27 留存的手动执行模板；截至 2026-10-29，U5 已完成 local1800 及两节点 validation、三项 test，结果见[主文档 U5](CSGO_BENCHMARK_V2_EXP32_3MAPS.md#u5-aux05-20261027)。默认 minimal 资源；若首次训练使用 full 资源，在 `train` 命令加入 `--asset-mode full --data-dir /path/to/preprocessed_data`。后续 infer/metrics 从 U5 保存的 `resolved_config.yaml` 继承后端。若中断，从 U5 自己的完整 checkpoint 恢复，将同一 `train` 命令加上 `--resume`（即 `train --resume --experiment ... --stop-after-step 0`），保持首次训练的 GPU 数、microbatch、数据后端与路径，并补做未完成的评测；不得从 J8 或 U2 完整恢复 optimizer。`--checkpoint-step` 均为 Stage 2 local step。

```bash
set -euo pipefail
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EXPERIMENT=exp32_3maps_U5_S2_J8
TRAIN_GPUS=0
EVAL_GPU=0
MASTER_PORT=29670
python scripts/run_exp32_3maps.py train --experiment "$EXPERIMENT" --stop-after-step 0 --micro-batch 4 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --execute
for STEP in 1200 1800; do
  python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --cuda-devices "$EVAL_GPU" --execute
  python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --cuda-devices "$EVAL_GPU" --execute
done
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 1800 --split test --task all --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 1800 --split test --task all --cuda-devices "$EVAL_GPU" --execute
' >> fst_outs/exp32_3maps_U5_S2_J8.nohup.out 2>&1 < /dev/null &
```


<a id="exp32_3maps-p5_s1_j8-2026-10-28-手动命令"></a>

## exp32_3maps P5_S1_J8 perception 终值 0.025（仅手动执行）
65
本组是原九组与 U5 之外的独立补充，配置为 [`csgo_configs/exp32_3maps_P5_S1_J8.yaml`](csgo_configs/exp32_3maps_P5_S1_J8.yaml)。完整继承 P3_S1_J8，只将 perception 权重 local `[0,120] → [0,0.05]` 改为 `[0,120] → [0,0.025]`，之后恒定 0.025；保留 ramp，aux-loc 关。首次训练只加载 J8@5850 `model.safetensors` 模型权重，从 local step 0 新建 optimizer、scheduler、Trainer/RNG，不从 P3 终点续训，也不加 `--resume`。保留 paired joint、αloc=8、普通组峰值 LR 2e-5、Action connector/norm/projector 峰值 1e-4、AdamW、cosine min LR `min_lr_rate=0.1`、warmup 60、max_steps=1800、seed=42；单卡 microbatch=4 对应目标有效 batch=128。local 600／1200／1800 保存完整 checkpoint，1200／1800 做定位＋离散生成 validation，1800 做定位＋离散＋连续生成 test。

以下代码块是 2026-10-28 留存的手动执行模板；截至 2026-10-29，P5 已完成 local1800 及两节点 validation、三项 test，结果见[主文档 P5](CSGO_BENCHMARK_V2_EXP32_3MAPS.md#p5-perception025-20261028)。默认 minimal 资源；若首次训练使用 full 资源，在 `train` 命令加入 `--asset-mode full --data-dir /path/to/preprocessed_data`。后续 infer/metrics 从 P5 保存的 `resolved_config.yaml` 继承后端。若中断，只从 P5 自己的完整 checkpoint 恢复，将同一 `train` 命令加上 `--resume`（即 `train --resume --experiment ... --stop-after-step 0`），保持首次训练的 GPU 数、microbatch、数据后端与路径，并补做未完成的评测。`--checkpoint-step` 均为 Stage 2 local step。

```bash
set -euo pipefail
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EXPERIMENT=exp32_3maps_P5_S1_J8
TRAIN_GPUS=1
EVAL_GPU=1
MASTER_PORT=29671
python scripts/run_exp32_3maps.py train --experiment "$EXPERIMENT" --stop-after-step 0 --micro-batch 4 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --execute
for STEP in 1200 1800; do
  python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --cuda-devices "$EVAL_GPU" --execute
  python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --cuda-devices "$EVAL_GPU" --execute
done
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 1800 --split test --task all --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 1800 --split test --task all --cuda-devices "$EVAL_GPU" --execute
' >> fst_outs/exp32_3maps_P5_S1_J8.nohup.out 2>&1 < /dev/null &
```


<a id="exp32_3maps-b2_s3_j8-2026-10-30-手动命令"></a>

## B2_S3_J8=P4＋U2 Seen-3 Stage 2（手动命令；未启动）

B2 是第 38 个计划中的独立运行名，配置为 [`csgo_configs/exp32_3maps_B2_S3_J8.yaml`](csgo_configs/exp32_3maps_B2_S3_J8.yaml)；设计及结果占位见[主实验文档](CSGO_BENCHMARK_V2_EXP32_3MAPS.md#b2-stage2-j8-20261030)。只从 J8@5850 严格加载 `model.safetensors` 模型权重，重建 optimizer、scheduler、Trainer/RNG，并从 local step 0 训练。P4、U2、B1 均不提供初始化权重。B2 与 B1 的配方仅相差 perception `attention=false`（B1 为 true）；perception 权重 local 0～120 从 0 到 0.05，aux-loc combined 权重同段从 0 到 1，aux-loc `aux_loc_combined_candidate_tau=1`、`aux_loc_combined_num_samples=2`；其余分支设置沿用 P4／U2。保持 paired joint、αloc=8、三图 ancient／dust2／nuke、seed42、有效 batch128（单卡显式 microbatch4、GAS32）、普通组峰值 LR2e-5、Action connector／norm／projector 峰值 LR1e-4、warmup60、cosine min_lr_rate0.1、AdamW β=(0.9,0.999)、eps1e-8、WD0、clip norm1。完整训练 local1800，保存 600／1200／1800、最多六份；validation 只做 1200／1800 定位＋离散，test 只做 1800 定位＋离散＋连续。

下面默认使用 minimal 资产，执行前按机器设置空闲 `TRAIN_GPUS`／`EVAL_GPU` 并检查端口。29685 只是建议端口，不表示已核实可用。首次使用 full 资产时，仅在 train 行追加 `--asset-mode full --data-dir /path/to/preprocessed_data`；后续 infer/metrics 读取 B2 自身的 `resolved_config.yaml`。首次 train 不带 `--resume`。`--stop-after-step 0` 表示完整跑到 local1800；`--checkpoint-step` 均为 B2 local step。命令顺序为训练成功后逐一做 validation infer/metrics，最后做 test infer/metrics；`set -euo pipefail` 使失败后停止后续评测。下列模板不会自行启动。

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EXPERIMENT=exp32_3maps_B2_S3_J8
TRAIN_GPUS=1,3
EVAL_GPU=1
MASTER_PORT=29685
python scripts/run_exp32_3maps.py train --experiment "$EXPERIMENT" --stop-after-step 0 --micro-batch 4 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --execute
for STEP in 1200 1800; do
  python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --cuda-devices "$EVAL_GPU" --execute
  python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --cuda-devices "$EVAL_GPU" --execute
done
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 1800 --split test --task all --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 1800 --split test --task all --cuda-devices "$EVAL_GPU" --execute
' >> fst_outs/exp32_3maps_B2_S3_J8.nohup.out 2>&1 < /dev/null &
```


<a id="single-stage2-controls-20261030"></a>

## G0／L0 单任务 Stage 2 无辅助续训（仅手动执行）

在既有 35 组之外新增 S0_G0／S0_L0，计划共 37 组。配置分别为 [`S0_G0`](csgo_configs/exp32_3maps_stage2_control_g0.yaml) 与 [`S0_L0`](csgo_configs/exp32_3maps_stage2_control_l0.yaml)，配方与结果占位见[主文档](CSGO_BENCHMARK_V2_EXP32_3MAPS.md#single-stage2-controls-20261030)及[设计补充](CSGO_BENCHMARK_V2_EXP32_3MAPS_STAGE2.md#single-stage2-controls-20261030)。G0@5850、L0@5850 来源 checkpoint 已确认存在；实际严格加载、训练与评测尚未执行。首次 train 仅从各自 source 加载模型权重，重建 optimizer／scheduler／Trainer/RNG；不得用 `--resume` 继承 source 状态。两组都从 local0 完整训练至 1800，不在 1200 自动停止；保存 600／1200／1800，validation 只做 1200／1800 本任务，test 只做 1800 本任务。`--task all` 按单任务配置路由：G0 仅离散／连续生成，L0 仅定位。以下代码只作手动复制模板；`TRAIN_GPUS`／`EVAL_GPU` 由执行者按机器修改，不自动启动。

默认 minimal 资源。首次 train 如改用 full，在该组 train 命令追加 `--asset-mode full --data-dir /path/to/preprocessed_data`；infer/metrics 从该组保存的 `resolved_config.yaml` 读取相同后端。中断后只用本组完整 checkpoint 加 `--resume --stop-after-step 0` 恢复，维持首次训练的 GPU 数、microbatch=4、数据后端和路径；source@5850 的 optimizer 不可恢复。所有 `--checkpoint-step` 都是 Stage 2 local step；1200／1800 对应累计 7050／7650。若恢复后已有评测结果，应只补未完成节点。两个新端口 29672／29673 在写入模板时无监听冲突，执行时仍需核对本机占用。日志分别写入 `fst_outs` 下独立文件。

跨服务器首次运行至少同步各自源 `model.safetensors`、源 `resolved_config.yaml` 和完成 5850 的 `trainer_state.json`（checkpoint 内优先，可使用根目录最终状态）；无需源 optimizer／scheduler／RNG。本组恢复仍需自己的完整 checkpoint，且不再要求源模型文件在场。来源只读预检已通过，实际模型加载与实验仍待人工执行。

### S0_G0：生成单任务（G0@5850）

```bash
set -euo pipefail
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EXPERIMENT=exp32_3maps_stage2_control_g0
TRAIN_GPUS=0
EVAL_GPU=0
MASTER_PORT=29672
python scripts/run_exp32_3maps.py train --experiment "$EXPERIMENT" --stop-after-step 0 --micro-batch 4 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --execute --resume
for STEP in 1200 1800; do
  python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --cuda-devices "$EVAL_GPU" --execute
  python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --cuda-devices "$EVAL_GPU" --execute
done
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 1800 --split test --task all --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 1800 --split test --task all --cuda-devices "$EVAL_GPU" --execute
' >> fst_outs/exp32_3maps_stage2_control_g0.nohup.out 2>&1 < /dev/null &
```

### S0_L0：定位单任务（L0@5850）

```bash
set -euo pipefail
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EXPERIMENT=exp32_3maps_stage2_control_l0
TRAIN_GPUS=1
EVAL_GPU=1
MASTER_PORT=29673
python scripts/run_exp32_3maps.py train --experiment "$EXPERIMENT" --stop-after-step 0 --micro-batch 4 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --execute --resume
for STEP in 1200 1800; do
  python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --cuda-devices "$EVAL_GPU" --execute
  python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --cuda-devices "$EVAL_GPU" --execute
done
python scripts/run_exp32_3maps.py infer --experiment "$EXPERIMENT" --checkpoint-step 1800 --split test --task all --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp32_3maps.py metrics --experiment "$EXPERIMENT" --checkpoint-step 1800 --split test --task all --cuda-devices "$EVAL_GPU" --execute
' >> fst_outs/exp32_3maps_stage2_control_l0.nohup.out 2>&1 < /dev/null &
```

<a id="exp37-seen10-2026-10-30"></a>


## exp37 Seen-10 两阶段原五组（仅手动执行）

2026-11-06 批量推理更新：下列 exp37 infer/metrics 命令现在默认定位 batch=32、生成 batch=16，并写入独立 `infer_bs{B}` 目录。只评测已有旧结果时显式加 `--test-loc-batch-size 1 --test-gen-batch-size 1`；训练参数不变。新参数、旧结果兼容与单点模板见[批量推理说明](#exp37-batched-inference-20261106)。

2026-11-01 已增加第六组 [exp37_s2_both_b1（P3＋U2）](#exp37-s2-both-b1-2026-11-01)，当前总计1次Stage1＋5次Stage2；本段保留原五组的命令，新增组见后文独立章节。

协议见 [`CSGO_BENCHMARK_V2_EXP37_SEEN10.md`](CSGO_BENCHMARK_V2_EXP37_SEEN10.md)，结果见 [`csgo_benchmark_v2_experiments_results.md`](csgo_benchmark_v2_experiments_results.md)。2026-11-07本机同步核查：exp37@19550及exp37_s2_gen／loc／s2@6000已完成相应validation和test；exp37_s2_both已训练6000/6000，checkpoint-6000权重／状态齐全，最终test定位／离散／连续均已完成（batch8）；validation@4000仅定位完成（batch1），该节点离散中断、validation@6000尚未同步。exp37_s2_both_b1仍无本机产物，远端状态待确认。以下保留手动复现命令，已完成组无需重复执行。首次运行默认 minimal 资产，下面显式传 `--asset-mode minimal`，由 `data/csgo_benchmark_v2/minimal_dataset_report.json` 映射资产；manifest 为 `data/csgo_benchmark_v2/benchmark_manifest.json`，必须保留完整十张 Seen 地图。若需全量资产，仅在首次 train 将 `--asset-mode minimal` 改为 `--asset-mode full --data-dir /path/to/preprocessed_data`，恢复时保持同一后端与路径。infer/metrics 从各组 `resolved_config.yaml` 继承相同后端。下列命令是五个分别启动的任务，不是自动队列；选定空闲 GPU 并避免同卡同时启动。端口 29680～29684 写入时未发现监听，实际启动前仍检查占用。

`exp37` 是原始 UniLIP+π0.5 的 fresh J8（αloc=8，无辅助）50 epochs；不在 2400 提前停止。Stage 1 保存 @4000 倍数和真正 final，validation @8000/final，test @final。四组 Stage 2 均 local 0→6000，保存 @2000/4000/6000，validation @4000/6000，test @6000；有效 batch=128，默认单卡 microbatch=4、GAS=32。S2 gen/loc 分别仅从旧 Seen-10 `exp32_gen@19500`/`exp32_loc@19500` 加载模型；S2 joint 两组仅从本次 `exp37` 完整 Stage 1 实际 final 加载模型。来源 optimizer、scheduler、local step、RNG 均不继承。runner 在 joint 来源未完成时应报错停止，不能自动选取早期 checkpoint。Stage 2 正式表格统一用 local 6000；Stage 1 final 为参照。

以下每块先训练，成功后依次执行对应 validation infer/metrics 与 test infer/metrics；`set -euo pipefail` 保证失败后不继续评测。`--task all` 根据配置路由：gen 仅离散/连续，loc 仅定位。定位摘要由 infer 生成；loc-only 的 metrics 不重复计算定位，须核对 infer 产物。日志每组独立写入 `fst_outs/<实验名>.nohup.out`。

2026-11-07 batch8 对照补跑：按本次安排，`exp37_s2`／`exp37_s2_loc`／`exp37_s2_gen` 需要补齐相同batch8的最终test；已有batch1完成记录继续保留。三个章节末尾新增了**仅推理／评测**命令，[三组顺序队列](#exp37-s2-controls-test-bs8-20261107)先joint、再loc-only、最后gen-only。只补本次对照时使用新增命令，不重复下面的历史训练流程。

### exp37：Stage 1 joint 基线

```bash
python scripts/run_exp37_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step 16000 --split test --task all --cuda-devices "$EVAL_GPU" --execute

nohup bash -c '
set -euo pipefail
TRAIN_GPUS=0
EVAL_GPU=0
MASTER_PORT=29680
EXPERIMENT=exp37
python scripts/run_exp37_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step 16000 --split test --task all --cuda-devices "$EVAL_GPU" --execute
' >> fst_outs/exp37.nohup.out 2>&1 < /dev/null &

mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
TRAIN_GPUS=0,2
EVAL_GPU=0
MASTER_PORT=29680
EXPERIMENT=exp37
python scripts/run_exp37_seen10.py train --experiment "$EXPERIMENT" --stop-after-step 0 --micro-batch 64 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --asset-mode minimal --execute --resume

python scripts/run_exp37_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step final --split validation --task all --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp37_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step final --split validation --task all --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp37_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step final --split test --task all --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp37_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step final --split test --task all --cuda-devices "$EVAL_GPU" --execute
' >> fst_outs/exp37.nohup.out 2>&1 < /dev/null &
```

### exp37_s2_gen：Stage 2 生成单任务

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
TRAIN_GPUS=0
EVAL_GPU=0
MASTER_PORT=29681
EXPERIMENT=exp37_s2_gen
python scripts/run_exp37_seen10.py train --experiment "$EXPERIMENT" --stop-after-step 0 --micro-batch 64 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --asset-mode minimal --execute
python scripts/run_exp37_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step 4000 --split validation --task all --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp37_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step 4000 --split validation --task all --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp37_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step 6000 --split validation --task all --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp37_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step 6000 --split validation --task all --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp37_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step 6000 --split test --task all --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp37_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step 6000 --split test --task all --cuda-devices "$EVAL_GPU" --execute
' >> fst_outs/exp37_s2_gen.nohup.out 2>&1 < /dev/null &
```

<a id="exp37-s2-gen-test-bs8-20261107"></a>

#### final test batch8 补跑（2026-11-07；仅手动执行）

为对齐 `exp37_s2_both@6000` 已完成的 batch8 test，本组仅重新推理／评测 **离散生成＋连续生成**，不重新训练；固定 local6000、seed42，GPU 0 可改为空闲卡。此处单组命令与下方[三组顺序队列](#exp37-s2-controls-test-bs8-20261107)二选一，不重复执行。

```bash
python scripts/run_exp37_seen10.py infer --experiment exp37_s2_gen --checkpoint-step 6000 --split test --task all --test-loc-batch-size 8 --test-gen-batch-size 8 --seed 42 --cuda-devices 0 --execute &&
python scripts/run_exp37_seen10.py metrics --experiment exp37_s2_gen --checkpoint-step 6000 --split test --task all --test-loc-batch-size 8 --test-gen-batch-size 8 --seed 42 --cuda-devices 0 --execute
```

### exp37_s2_loc：Stage 2 定位单任务

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
TRAIN_GPUS=1
EVAL_GPU=1
MASTER_PORT=29682
EXPERIMENT=exp37_s2_loc
python scripts/run_exp37_seen10.py train --experiment "$EXPERIMENT" --stop-after-step 0 --micro-batch 64 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --asset-mode minimal --execute
python scripts/run_exp37_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step 4000 --split validation --task all --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp37_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step 4000 --split validation --task all --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp37_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step 6000 --split validation --task all --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp37_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step 6000 --split validation --task all --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp37_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step 6000 --split test --task all --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp37_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step 6000 --split test --task all --cuda-devices "$EVAL_GPU" --execute
' >> fst_outs/exp37_s2_loc.nohup.out 2>&1 < /dev/null &
```

<a id="exp37-s2-loc-test-bs8-20261107"></a>

#### final test batch8 补跑（2026-11-07；仅手动执行）

为对齐 `exp37_s2_both@6000` 已完成的 batch8 test，本组仅重新推理／评测 **定位**，不重新训练；固定 local6000、seed42，GPU 0 可改为空闲卡。此处单组命令与下方[三组顺序队列](#exp37-s2-controls-test-bs8-20261107)二选一，不重复执行。

```bash
python scripts/run_exp37_seen10.py infer --experiment exp37_s2_loc --checkpoint-step 6000 --split test --task all --test-loc-batch-size 8 --test-gen-batch-size 8 --seed 42 --cuda-devices 0 --execute &&
python scripts/run_exp37_seen10.py metrics --experiment exp37_s2_loc --checkpoint-step 6000 --split test --task all --test-loc-batch-size 8 --test-gen-batch-size 8 --seed 42 --cuda-devices 0 --execute
```

### exp37_s2：Stage 2 joint 无辅助对照

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
TRAIN_GPUS=1,3
EVAL_GPU=1
MASTER_PORT=29683
EXPERIMENT=exp37_s2
python scripts/run_exp37_seen10.py train --experiment "$EXPERIMENT" --stop-after-step 0 --micro-batch 64 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --asset-mode minimal --execute
python scripts/run_exp37_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step 4000 --split validation --task all --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp37_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step 4000 --split validation --task all --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp37_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step 6000 --split validation --task all --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp37_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step 6000 --split validation --task all --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp37_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step 6000 --split test --task all --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp37_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step 6000 --split test --task all --cuda-devices "$EVAL_GPU" --execute
' >> fst_outs/exp37_s2.nohup.out 2>&1 < /dev/null &
```

<a id="exp37-s2-test-bs8-20261107"></a>

#### final test batch8 补跑（2026-11-07；仅手动执行）

为对齐 `exp37_s2_both@6000` 已完成的 batch8 test，本组仅重新推理／评测 **定位＋离散生成＋连续生成**，不重新训练；固定 local6000、seed42，GPU 0 可改为空闲卡。此处单组命令与下方[三组顺序队列](#exp37-s2-controls-test-bs8-20261107)二选一，不重复执行。

```bash
python scripts/run_exp37_seen10.py infer --experiment exp37_s2 --checkpoint-step 6000 --split test --task all --test-loc-batch-size 8 --test-gen-batch-size 8 --seed 42 --cuda-devices 0 --execute &&
python scripts/run_exp37_seen10.py metrics --experiment exp37_s2 --checkpoint-step 6000 --split test --task all --test-loc-batch-size 8 --test-gen-batch-size 8 --seed 42 --cuda-devices 0 --execute
```

<a id="exp37-s2-controls-test-bs8-20261107"></a>

#### 三个 Stage2 对照的 batch8 final test 顺序队列（2026-11-07 配置；2026-11-08 中断核查）

执行顺序固定为 `exp37_s2 → exp37_s2_loc → exp37_s2_gen`；三组均使用已完成的 `checkpoint-6000`，只运行 test infer／metrics。`--task all` 自动分发：joint为定位＋离散＋连续，loc-only仅定位，gen-only为离散＋连续，共6项任务。每个实验的infer成功后才进入metrics，全部成功后再进入下一个实验；`set -euo pipefail` 使失败时队列退出。此队列和上述三个单组命令二选一。

定位与生成推理batch均为8、seed42；模型加载模式、采样器和推理步数沿用现有runner，与已完成both相同，不在此次命令中修改。每组资产后端和数据路径从自身 `resolved_config.yaml` 继承。定位infer已计算指标，定位metrics只校验已有摘要；metrics中的两个批量参数选择 `infer_bs8` 结果，不改变指标计算器自身batch。

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EVAL_GPU=0
for EXPERIMENT in exp37_s2 exp37_s2_loc exp37_s2_gen; do
  python scripts/run_exp37_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step 6000 --split test --task all --test-loc-batch-size 8 --test-gen-batch-size 8 --seed 42 --cuda-devices "$EVAL_GPU" --execute
  python scripts/run_exp37_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step 6000 --split test --task all --test-loc-batch-size 8 --test-gen-batch-size 8 --seed 42 --cuda-devices "$EVAL_GPU" --execute
done
' >> fst_outs/exp37_s2_controls.test_bs8.nohup.out 2>&1 < /dev/null &
```

统一日志为 `fst_outs/exp37_s2_controls.test_bs8.nohup.out`。定位写入 `outputs_loc/benchmark_v2/<experiment>/checkpoint-6000/test/seed_42/infer_bs8/`；生成写入 `outputs_eval/benchmark_v2/<experiment>/checkpoint-6000/test/seed_42/infer_bs8/{discrete,continuous}/`。旧batch1结果保留，新的推理／评测都读取batch8目录。已完成的 `exp37_s2_both` 不在队列中，Stage1 `exp37` 和B1也不包含在本次范围内。

若队列中断，只补失败／未完成的实验或任务，不从头重复已完成组；同一infer不会自动跳过已生成图像。三个单组入口都列在各自章节末尾，分别可独立执行。上述为最初队列命令；2026-11-08已核查用户执行日志，实际停在首组metrics预检，恢复顺序见下方。

<a id="exp37-s2-controls-test-bs8-recovery-20261108"></a>

#### 2026-11-08：batch8 中断原因及剩余任务命令

**2026-11-09最新结果更新：** 五组Stage2的适用final test均已完成：原四组9份batch8摘要，加上本次B1（`exp37_s2_both_b1`）3份摘要，共12份。B1训练6000/6000、validation@4000／6000定位与离散均已完成；定位推理batch32、生成batch16，test XY/Z/Pitch/Yaw=47.5643/2.8302/2.6703/26.0658，离散PSNR/LPIPS/FID=13.7606/0.6230/35.6276，连续FVD=906.5443。B1与原batch8对照的推理批量不同，完整结果及分析见[B1完成记录](CSGO_BENCHMARK_V2_EXP37_SEEN10.md#exp37-s2-both-b1-results-20261109)。下列命令保留供复现，无需重跑已完成项；本次仅整理结果，不启动任务。

[日志第391行](fst_outs/exp37_s2_controls.test_bs8.nohup.out)报 `Localization summary inference provenance differs`。`exp37_s2` 的定位／离散／连续推理均已完成；定位指标有效，离散20000张和连续12800帧的文件名与十图manifest逐项匹配，缺失／多余均为0。随后 `metrics --task all` 在定位摘要预检处退出，尚未执行生成指标计算；`set -e` 随即终止循环，因此本队列没有进入 `exp37_s2_loc` 和 `exp37_s2_gen`。

原因是 `outputs_loc` 为符号链接，且 [摘要构建函数](scripts/aggregate_csgo_benchmark_v2_metrics.py)显式用 `.resolve()` 保存provenance路径：摘要记录 `/data/home/jiahao/UniLIP_outputs/outputs_loc/.../inference_manifest.json`，而 [Seen10校验器](scripts/run_exp37_seen10.py)按项目内 `/home/jiahao/task/UniLIP/outputs_loc/.../inference_manifest.json` 直接比较路径对象；两者 `.resolve()` 相同、`.samefile()` 为真，内嵌payload也与manifest完全相同。本次已修复exp37与exp38入口：评测身份比较统一使用两侧解析符号链接后的路径，同时保留payload、checkpoint、split、seed、样本数与推理batch校验；exp38同时补齐定位摘要校验所需的模块导入。不修改既有JSON或模型权重。远端执行前须先同步本次脚本更新。已通过exp37／exp38共35项CPU测试；使用本机现有batch8产物对 `metrics --task all` 做只读预检也通过（拦截评测子进程并禁止写入，7份原有元数据哈希不变），未实际执行GPU评测。

以下为11月8日使用的恢复片段（最新状态见上，不应整段重复执行）：先用 `metrics --task all` 校验joint已有定位摘要并计算两类生成指标，再执行两个单任务的infer／metrics。定位infer本身计算指标，定位metrics只复核已有摘要；三组都保留正常校验流程。脚本不重复joint推理，继续追加原日志；本次未执行此片段。原整段队列也能通过本次修复的路径校验，但从头执行会重新推理joint，因此恢复时使用本片段。

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EVAL_GPU=0

# Joint: validate existing localization and evaluate completed generation outputs.
python scripts/run_exp37_seen10.py metrics --experiment exp37_s2 --checkpoint-step 6000 --split test --task all --test-loc-batch-size 8 --test-gen-batch-size 8 --seed 42 --cuda-devices "$EVAL_GPU" --execute
' >> fst_outs/exp37_s2_controls.test_bs8.nohup.out 2>&1 < /dev/null &

nohup bash -c '
set -euo pipefail
EVAL_GPU=0
# Loc-only: infer computes metrics; metrics validates the saved summary.
python scripts/run_exp37_seen10.py infer --experiment exp37_s2_loc --checkpoint-step 6000 --split test --task all --test-loc-batch-size 8 --test-gen-batch-size 8 --seed 42 --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp37_seen10.py metrics --experiment exp37_s2_loc --checkpoint-step 6000 --split test --task all --test-loc-batch-size 8 --test-gen-batch-size 8 --seed 42 --cuda-devices "$EVAL_GPU" --execute

# Gen-only: run both kinds of inference, then both kinds of metrics.
python scripts/run_exp37_seen10.py infer --experiment exp37_s2_gen --checkpoint-step 6000 --split test --task all --test-loc-batch-size 8 --test-gen-batch-size 8 --seed 42 --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp37_seen10.py metrics --experiment exp37_s2_gen --checkpoint-step 6000 --split test --task all --test-loc-batch-size 8 --test-gen-batch-size 8 --seed 42 --cuda-devices "$EVAL_GPU" --execute
' >> fst_outs/exp37_s2_gen_loc_controls.test_bs8.nohup.out 2>&1 < /dev/null &
```

结果仍写入各实验既有 `checkpoint-6000/test/seed_42/infer_bs8/` 目录。完成后再以这些新JSON更新主表，原batch1历史表保留。本片段已经包含修复后的定位 `metrics` 摘要复核。

<a id="exp37-s2-gen-bs8-cuda-recovery-20261109"></a>

#### 2026-11-09：gen-only 连续推理／评测完成记录与复现命令

**已完成，无需重跑。** `exp37_s2_gen@6000` 的离散推理／CPU指标与连续推理／CUDA指标均已完成。本次[连续summary](outputs_eval/benchmark_v2/exp37_s2_gen/checkpoint-6000/test/seed_42/infer_bs8/continuous/summary.json)覆盖十图12800帧、200个64帧clip；推理batch8、seed42、local6000，指标batch1，FVD使用窗口16／stride16／size224。PSNR/SSIM/LPIPS/Boundary_F1/Pixel_MAE_255/T-Warp/T-Diff/OFE/FVD=14.6329/0.4223/0.5814/0.5373/36.9202/34.4580/40.6634/17.2615/822.6760。此前加载失败只作历史记录；以下两条命令保留供复现，GPU编号保持原有设置，本次未执行。

```bash

mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EVAL_GPU=3
CUDA_VISIBLE_DEVICES="$EVAL_GPU" python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
python scripts/run_exp37_seen10.py infer --experiment exp37_s2_gen --checkpoint-step 6000 --split test --task gen_continuous --test-loc-batch-size 8 --test-gen-batch-size 8 --seed 42 --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp37_seen10.py metrics --experiment exp37_s2_gen --checkpoint-step 6000 --split test --task gen_continuous --test-loc-batch-size 8 --test-gen-batch-size 8 --seed 42 --cuda-devices "$EVAL_GPU" --execute
' >> fst_outs/exp37_s2_gen_loc_controls.test_bs8.nohup.out 2>&1 < /dev/null &
```

以上仍写入原 `checkpoint-6000/test/seed_42/infer_bs8/continuous`，追加原gen／loc日志。若首行CUDA检查失败，后续任务不会启动；须解决GPU不可见问题后再执行，不能靠CPU回退完成这套推理配置。

<a id="exp37-s2-gen-discrete-cpu-metrics-20261109"></a>

#### 2026-11-09：GPU不可见时，临时用CPU评测已完成的离散图片

**完成记录：** 本次用户已执行完整CPU评测，[summary.json](outputs_eval/benchmark_v2/exp37_s2_gen/checkpoint-6000/test/seed_42/infer_bs8/discrete/summary.json)与十图原始指标已核验，PSNR/SSIM/LPIPS/Boundary_F1/FID/Pixel_MAE_255/CLIP=14.1692/0.4158/0.6025/0.5217/34.3244/38.9383/0.8455。下方命令保留供复现，无需重跑；batch8指已完成的GPU推理，指标计算设备为CPU。

`exp37_s2_gen@6000` 的 `test/seed_42/infer_bs8/discrete` 已有完整20000张预测图。新增 `--metrics-device cpu` 只改变评测计算设备；默认仍为 `cuda`，GPU修复后原有命令无需修改。`--task gen` 仅评离散生成；`--test-gen-batch-size 8` 用于选择既有batch8图片目录，指标计算器自身保持原先batch1。完整保留benchmark_v2_core的PSNR、SSIM、LPIPS、Boundary_F1、FID、Pixel_MAE_255与CLIP，仍做十图覆盖、推理来源校验和宏平均；不重新推理、不加载UniLIP生成模型，不改变split或推理配置。

如需复现，在项目目录激活 `UniLIP` 后执行：

```bash
conda activate UniLIP
mkdir -p fst_outs
nohup env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
  python -u scripts/run_exp37_seen10.py metrics \
  --experiment exp37_s2_gen --checkpoint-step 6000 --split test --task gen \
  --test-gen-batch-size 8 --seed 42 --metrics-device cpu --execute \
  >> fst_outs/exp37_s2_gen.test_bs8.discrete_cpu_metrics.nohup.out 2>&1 < /dev/null &
```

结果仍写入 `outputs_eval/benchmark_v2/exp37_s2_gen/checkpoint-6000/test/seed_42/infer_bs8/discrete/benchmark_csgo_v2_<map>.json` 及同目录 `summary.json`；逐图JSON的 `config.device` 记录为 `cpu`。8为CPU计算线程设置，可按可用CPU资源修改。若随后用原GPU命令重评，会更新同目录的指标文件；图片与推理清单保持原样。离散CPU指标与上一节连续CUDA指标现已全部完成；两段命令只供复现，无需再次计算。

兼容性历史记录：最初用4对图片验证七项核心指标均可在CPU计算，未写入正式结果；用户随后完成了20000张正式CPU评测，结果如上。此次仅核对并记录结果，未重新执行评测。

### exp37_s2_both：Stage 2 joint P4+U2

2026-11-07最新同步：训练local6000及最终test三项已完成，无需重复训练或推理。test实际batch均为8：定位XY/Z/Pitch/Yaw=46.7915/2.7853/2.7759/26.0181；离散PSNR/LPIPS/FID=13.7378/0.6238/35.8402；连续FVD=922.6230。validation仍仅有@4000定位（batch1，XY=41.3281），同节点旧单样本离散生成在1290/5000处SIGKILL，@6000 validation未同步。详见[完整结果与比较边界](CSGO_BENCHMARK_V2_EXP37_SEEN10.md#exp37-s2-both-update-20261107)。以下流程保留供手动复现；只补缺项时跳过已完成步骤。读取现有test结果的metrics须指定对应batch=8，读取旧validation定位结果则使用`--test-loc-batch-size 1`。

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
TRAIN_GPUS=0,1
EVAL_GPU=0
MASTER_PORT=29684
EXPERIMENT=exp37_s2_both
python scripts/run_exp37_seen10.py train --experiment "$EXPERIMENT" --stop-after-step 0 --micro-batch 4 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --asset-mode minimal --execute
python scripts/run_exp37_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step 4000 --split validation --task all --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp37_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step 4000 --split validation --task all --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp37_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step 6000 --split validation --task all --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp37_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step 6000 --split validation --task all --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp37_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step 6000 --split test --task all --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp37_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step 6000 --split test --task all --cuda-devices "$EVAL_GPU" --execute
' >> fst_outs/exp37_s2_both.nohup.out 2>&1 < /dev/null &
```


<a id="exp37-s2-both-batched-eval-20261107"></a>

#### 批量推理／评测：按 checkpoint、split、任务独立执行（2026-11-07）

以下共7组、14条命令，均针对已训练完成的 `exp37_s2_both`，不包含训练。当前validation模板使用定位batch32／生成batch16；test三项命令均为实际已完成的batch8，GPU按各命令为0或1，可改为空闲卡。同一组先完成infer，再执行metrics；第5～7组test已有完整结果，无需重复执行。只校验或重新汇总现有结果时单独执行对应metrics，保持该结果的实际batch。

若调整batch大小，要同步修改该组infer和metrics的同名参数。batch>1的定位结果写入 `outputs_loc/benchmark_v2/exp37_s2_both/checkpoint-<step>/<split>/seed_42/infer_bs<B>/`；生成结果写入 `outputs_eval/benchmark_v2/exp37_s2_both/checkpoint-<step>/<split>/seed_42/infer_bs<B>/{discrete,continuous}/`。当前已完成test三项的B均为8。metrics中的batch参数用于选择对应结果目录，不改变指标计算器自身的batch。

`--task localization`只处理定位，且infer会计算定位指标，metrics负责校验已有清单与摘要；`--task gen`只处理离散生成；`--task gen_continuous`只处理连续生成，且仅支持test。4000步不运行test，validation不运行连续生成。

4000 validation已有batch=1定位结果，下方第1组仅在需要batch=32结果时执行；4000 validation的旧单样本生成只完成部分图片，下方batch=16推理会独立生成完整集合。新批量结果与旧batch=1分开保存，对照实验应保持相同推理batch；生成Dropout与批量结果的比较口径见[批量推理说明](#exp37-batched-inference-20261106)。

1. checkpoint-4000／validation／定位
```bash
python scripts/run_exp37_seen10.py infer --experiment exp37_s2_both --checkpoint-step 4000 --split validation --task localization --test-loc-batch-size 32 --seed 42 --cuda-devices 0 --execute &&
python scripts/run_exp37_seen10.py metrics --experiment exp37_s2_both --checkpoint-step 4000 --split validation --task localization --test-loc-batch-size 32 --seed 42 --cuda-devices 0 --execute
```

2. checkpoint-4000／validation／离散生成
```bash
python scripts/run_exp37_seen10.py infer --experiment exp37_s2_both --checkpoint-step 4000 --split validation --task gen --test-gen-batch-size 16 --seed 42 --cuda-devices 0 --execute &&
python scripts/run_exp37_seen10.py metrics --experiment exp37_s2_both --checkpoint-step 4000 --split validation --task gen --test-gen-batch-size 16 --seed 42 --cuda-devices 0 --execute
```

3. checkpoint-6000／validation／定位
```bash
python scripts/run_exp37_seen10.py infer --experiment exp37_s2_both --checkpoint-step 6000 --split validation --task localization --test-loc-batch-size 32 --seed 42 --cuda-devices 0 --execute &&
python scripts/run_exp37_seen10.py metrics --experiment exp37_s2_both --checkpoint-step 6000 --split validation --task localization --test-loc-batch-size 32 --seed 42 --cuda-devices 0 --execute
```

4. checkpoint-6000／validation／离散生成
```bash
python scripts/run_exp37_seen10.py infer --experiment exp37_s2_both --checkpoint-step 6000 --split validation --task gen --test-gen-batch-size 16 --seed 42 --cuda-devices 0 --execute &&
python scripts/run_exp37_seen10.py metrics --experiment exp37_s2_both --checkpoint-step 6000 --split validation --task gen --test-gen-batch-size 16 --seed 42 --cuda-devices 0 --execute
```

5. checkpoint-6000／test／定位
```bash
python scripts/run_exp37_seen10.py infer --experiment exp37_s2_both --checkpoint-step 6000 --split test --task localization --test-loc-batch-size 8 --seed 42 --cuda-devices 0 --execute &&
python scripts/run_exp37_seen10.py metrics --experiment exp37_s2_both --checkpoint-step 6000 --split test --task localization --test-loc-batch-size 8 --seed 42 --cuda-devices 0 --execute
```

6. checkpoint-6000／test／离散生成
```bash
python scripts/run_exp37_seen10.py infer --experiment exp37_s2_both --checkpoint-step 6000 --split test --task gen --test-gen-batch-size 8 --seed 42 --cuda-devices 1 --execute &&
python scripts/run_exp37_seen10.py metrics --experiment exp37_s2_both --checkpoint-step 6000 --split test --task gen --test-gen-batch-size 8 --seed 42 --cuda-devices 1 --execute
```

7. checkpoint-6000／test／连续生成
```bash
python scripts/run_exp37_seen10.py infer --experiment exp37_s2_both --checkpoint-step 6000 --split test --task gen_continuous --test-gen-batch-size 8 --seed 42 --cuda-devices 0 --execute &&
python scripts/run_exp37_seen10.py metrics --experiment exp37_s2_both --checkpoint-step 6000 --split test --task gen_continuous --test-gen-batch-size 8 --seed 42 --cuda-devices 0 --execute
```

<a id="exp37-s2-both-lora-dropout-off-20261111"></a>

#### exp37_s2_both：关闭 LoRA dropout 的 test 离散生成对照（2026-11-11）

状态：新增实验入口与命令，正式推理、评测由用户手动运行；尚无 dropout-off 指标。复用已完成的 `exp37_s2_both/checkpoint-6000`，只执行 Seen-10 `test` 离散生成（`--task gen`），固定 seed=42、推理 batch=8、20000 张图片、20 个采样步、原 CFG／bf16／minimal 资产及样本顺序。指标沿用 `benchmark_v2_core`、CUDA、paired_size=448、指标 batch=1。无需训练或重跑旧基线。

对照只在 LoRA 注入、checkpoint 加载后，将 LoRA Dropout 子模块切到 eval；保留配置 `lora_dropout: 0.05`、参数与其他模块模式，不对整个模型调用 eval。默认推理行为不变。旧基线记录 438 个活跃 LoRA Dropout（LLM 168、connector 42、DiT 228）；新清单应记录 `model_mode_policy=disable_lora_dropout_v1`、关闭模块清单、`active_dropout_modules=[]`。初始噪声使用独立 generator，保持已有噪声生成顺序；不额外补偿 dropout 的全局 RNG 消耗。

- dropout-on 基线：`outputs_eval/benchmark_v2/exp37_s2_both/checkpoint-6000/test/seed_42/infer_bs8/discrete/`。
- dropout-off 新结果：`outputs_eval/benchmark_v2/exp37_s2_both/checkpoint-6000/test/seed_42/infer_bs8/lora_dropout_off/discrete/`。
- 对比文件：上述 `lora_dropout_off/comparison/` 下的 `comparison.json` 与 `comparison.md`，包含十图宏平均和逐图的 on、off、`off − on` 及改善方向。

`--disable-lora-dropout` 在 Seen runner 中限定为本组 checkpoint-6000／test／gen／batch8／seed42，infer 和 metrics 必须同时带该参数。GPU 编号按运行机器修改。以下依次生成新图片、计算新指标、比较已有基线；任一步失败即不执行后续步骤。推理和评测命令去掉 `--execute` 可预览计划。

```bash
python scripts/run_exp37_seen10.py infer \
  --experiment exp37_s2_both --checkpoint-step 6000 --split test --task gen \
  --test-gen-batch-size 8 --seed 42 --disable-lora-dropout \
  --cuda-devices "$EVAL_GPU" --execute &&
python scripts/run_exp37_seen10.py metrics \
  --experiment exp37_s2_both --checkpoint-step 6000 --split test --task gen \
  --test-gen-batch-size 8 --seed 42 --disable-lora-dropout \
  --cuda-devices "$EVAL_GPU" --metrics-device cuda --execute &&

nohup bash -c '
set -euo pipefail
EVAL_GPU=3
python scripts/compare_exp37_lora_dropout.py \
  --output-dir outputs_eval/benchmark_v2/exp37_s2_both/checkpoint-6000/test/seed_42/infer_bs8/lora_dropout_off/comparison
' >> fst_outs/compare_exp37_lora_dropout.nohup.out 2>&1 < /dev/null &
```

已有两组完整指标后，可单独执行最后一条比较命令；比较脚本不加载生成模型、不重新生成图片或重算图像指标。它先核对 checkpoint 身份、split、seed、batch、样本顺序、资产摘要、模式记录及逐图评测口径与覆盖，再计算差值；缺失新结果时明确报错，不生成虚构对比。

当前 dropout-on 十图宏平均（dropout-off 待运行）：

| 指标 | dropout-on | 改善方向 |
| --- | ---: | --- |
| PSNR | 13.737802 | 越高越好 |
| SSIM | 0.405471 | 越高越好 |
| Boundary_F1 | 0.509182 | 越高越好 |
| LPIPS | 0.623842 | 越低越好 |
| Pixel_MAE_255 | 41.324009 | 越低越好 |
| FID | 35.840201 | 越低越好 |
| CLIP | 0.832762 | 越高越好 |

此对比只描述固定权重、seed42 下关闭推理 LoRA dropout 的变化，不代表多 seed 显著性或训练阶段 dropout 的影响。尽量沿用旧实验的 GPU、依赖与评测模型；旧基线没有完整的软件／硬件及最终权重指纹记录，不能仅凭路径相同断言所有环境因素已排除。

<a id="exp37-s2-both-b1-2026-11-01"></a>

### exp37_s2_both_b1：Seen-10 Stage 2 独立 P3+U2 候选（仅手动执行；2026-11-01）

**2026-11-09完成记录：** 训练local6000/6000（累计25550），根、checkpoint-4000／6000模型结构与文件长度已核验。实际双卡micro4、GAS16，有效batch128；本组计划save_steps=1000，低于下方原设计的2000，plan记录从checkpoint-4000恢复。B1与B2来源计划记录同一个exp37@19550路径／SHA，训练配方的辅助开关区别为perception attention=true／false。validation@4000／6000定位、离散和test@6000定位、离散、连续共7份摘要齐全；实际loc batch32、gen batch16，生成指标CUDA计算。完整数值与来源见[B1完成记录](CSGO_BENCHMARK_V2_EXP37_SEEN10.md#exp37-s2-both-b1-results-20261109)。当前所有设计的Seen-10评测节点均已完成，以下保留原设计与手动命令，不需重复执行；未启动任何新实验。

本组在原五组之外新增；六次新训练的总数为 Stage 1 一次、Stage 2 五次。配置为 [`csgo_configs/exp37_s2_both_b1.yaml`](csgo_configs/exp37_s2_both_b1.yaml)，协议见 [`CSGO_BENCHMARK_V2_EXP37_SEEN10.md`](CSGO_BENCHMARK_V2_EXP37_SEEN10.md)。首次运行只从同一个新 `exp37` 完整 Stage 1 实际 final 加载模型权重；optimizer、scheduler、Trainer local step 和 RNG 全新建立。不得以 `--resume` 从 Stage 1 或旧三图 B1 启动。此组与 `exp37_s2_both` 同为 joint、αloc=8、P/U ramp local [0,400]→0.05/1、U2 candidate_tau=1；唯一训练配方差异是 perception attention=true（原 both=false），实验身份和训练状态也分别独立。保留普通组 LR=2e-5、Action connector/norm/projector LR=1e-4、AdamW、cosine min_lr_rate=0.1、warmup 200、有效 batch=128。训练 local 0→6000，完整 checkpoint @2000/4000/6000，validation @4000/6000 定位＋离散，test @6000 定位＋离散＋连续；指标已按上方完成记录登记，不预先指定最终 Ours。

以下是一段独立 nohup 顺序命令，训练成功后才依次执行 4000 validation infer/metrics、6000 validation infer/metrics、6000 test infer/metrics；`--task all` 使用本组 joint 三任务路由。默认 minimal 资产；首次全量训练将 train 行 `--asset-mode minimal` 改为 `--asset-mode full --data-dir /path/to/preprocessed_data`，infer/metrics 从本组 `resolved_config.yaml` 读取同一后端和路径。`TRAIN_GPUS`／`EVAL_GPU` 可按空闲卡修改；保持有效 batch 和恢复布局。建议端口 29686 在写入时无监听，实际启动前再查占用。本模板不会自行启动。

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
TRAIN_GPUS=1,3
EVAL_GPU=1
MASTER_PORT=29686
EXPERIMENT=exp37_s2_both_b1
python scripts/run_exp37_seen10.py train --experiment "$EXPERIMENT" --stop-after-step 0 --micro-batch 4 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --asset-mode minimal --execute --resume
for STEP in 4000 6000; do
  python scripts/run_exp37_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --cuda-devices "$EVAL_GPU" --execute
  python scripts/run_exp37_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --cuda-devices "$EVAL_GPU" --execute
done
python scripts/run_exp37_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step 6000 --split test --task all --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp37_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step 6000 --split test --task all --cuda-devices "$EVAL_GPU" --execute
' >> fst_outs/exp37_s2_both_b1.nohup.out 2>&1 < /dev/null &
```


<a id="exp37-s1-19550-unseen4-manual"></a>

### exp37_s1_fs_joint exp37@19550：Stage 1 直接迁移 zero-shot／few-shot（2026-11-16；仅手动执行）

独立family为 `exp37_s1_fs_joint`，入口仍是 `scripts/run_exp37_unseen4.py`，配置见 `csgo_configs/benchmark_v2_exp37_unseen4.yaml` 的同名family。直接来源固定为 `outputs/csgo_1b/exp37/checkpoint-19550/model.safetensors`，须有同目录 `trainer_state.json`，以及exp37根目录的 `resolved_config.yaml`／`experiment_plan.json`。来源必须完成19550/19550；检查来源配置、计划指纹、模型结构和哈希。本组不经过Seen Stage 2，与 `exp37_fs_joint`（exp37_s2@6000）分别保存。2026-11-17已同步16个few-shot终点、48份单图指标及12份汇总；zero-shot三项数值已齐，定位／离散清单一致，连续计时元数据待对齐。见[完整结果](CSGO_BENCHMARK_V2_EXP37_UNSEEN4.md#exp37-s1-19550-unseen4-results-20261117)与[zero-shot核验](CSGO_BENCHMARK_V2_EXP37_UNSEEN4.md#exp37-s1-19550-zero-shot-results-20261117)。以下命令保留供手动复现。

四图为 `cs_office/de_golden/de_palacio/de_vertigo`，三项任务均执行：定位、离散生成使用 `crossmap_query_test`（每图各2,000，四图各8,000）；连续生成使用 `crossmap_continuous`（每图20×64帧，四图5,120帧）。zero-shot直接推理父模型；few-shot四图×100／50／20／10-shot共16个独立适配模型，各自从父模型新建optimizer／scheduler／local step并训练400步。support_seed=0、train/infer seed=42。沿用无辅助joint适配：αloc=8，所有辅助loss关闭，LoRA r32/alpha64/dropout0.05，普通／LoRA LR=2e-5、Action connector/norm/projector LR=1e-4、AdamW、cosine min_lr_rate=0.1、warmup_ratio=0.003。

每组单GPU、microbatch4／GAS32，实际每次更新基础样本数为100／48／20／8（对应四档shots），与原joint协议一致；保留尾样本轮换和现有Dropout策略，不改成名义batch128。显式指定定位batch16、生成batch32，指标batch1；默认minimal资产，retention暂停。16份完整模型仅 `model.safetensors` 已约68 GiB，还需其他模型导出文件、图片与指标缓存空间，先确认容量和inode余量。

模型输出：`outputs/csgo_1b/exp37_s1_fs_joint_${MAP}/shot_${SHOTS}/seed_0/`。定位评测写到 `outputs_loc/benchmark_v2/`，生成评测写到 `outputs_eval/benchmark_v2/`，后缀均按新family／地图／shot／seed保存，定位为 `infer_bs16`、生成为 `infer_bs32/{discrete,continuous}`。zero-shot使用 `exp37_s1_fs_joint/zero_shot/seed_42/`；四图few-shot汇总使用 `exp37_s1_fs_joint/shot_N/seed_0/infer_bs{16,32}/map_models/`。

#### 执行前检查：保留终端并记录错误

在项目根目录、UniLIP环境执行。本块只读、仅CPU，不启动实验。需要迁移基础模型路径时，在首次zero-shot infer和每组首次train的COMMON数组中加入 `--model-path /path/to/UniLIP-1B --pi05-path /path/to/pi05_base`；后续同组infer／metrics／aggregate沿用快照与相同路径参数。全量资产只在首次运行改为 `--asset-mode full --data-dir /path/to/preprocessed_data`，后续保持一致。

```bash
set +e
set +u
set +o pipefail
if PRECHECK_LOG=$(mktemp /tmp/exp37_s1_unseen4_precheck.XXXXXX); then
  bash -Eeuo pipefail <<'BASH_EXP37_S1_PRECHECK' 2>&1 | tee "$PRECHECK_LOG"
trap 'printf "\n[ERROR] precheck line=%s exit=%s\n" "$LINENO" "$?" >&2' ERR
df -h . outputs/csgo_1b outputs_eval/benchmark_v2 outputs_loc/benchmark_v2
df -i . outputs/csgo_1b outputs_eval/benchmark_v2 outputs_loc/benchmark_v2
python -u scripts/run_exp37_unseen4.py validate --experiment exp37_s1_fs_joint
python -u scripts/run_exp37_unseen4.py source-check --experiment exp37_s1_fs_joint
python -u scripts/run_exp37_unseen4.py train --experiment exp37_s1_fs_joint --map cs_office --shots 100 --master-port 0 --test-loc-batch-size 16 --test-gen-batch-size 32 --asset-mode minimal
python -u scripts/run_exp37_unseen4.py infer --experiment exp37_s1_fs_joint --zero-shot --task all --test-loc-batch-size 16 --test-gen-batch-size 32 --asset-mode minimal
BASH_EXP37_S1_PRECHECK
  PRECHECK_STATUS=("${PIPESTATUS[@]}")
  printf '预检退出码=%s；日志写入退出码=%s；日志=%s\n' "${PRECHECK_STATUS[0]}" "${PRECHECK_STATUS[1]}" "$PRECHECK_LOG"
else
  printf '[FAILED] 无法创建预检日志，先处理 /tmp 空间或权限。\n'
fi
```

只有预检两个退出码均为0、且输出盘空间充足时再提交下面队列。后台子Bash开启失败即停，父终端保持交互；各日志单独保存，成功末尾写入 `[DONE]`。每段仅提交一次。

#### Zero-shot：直接评测19550父模型

以下单卡顺序执行三项任务，默认GPU0；先等待该卡空闲。zero-shot全部完成并出现 `[DONE]` 后，再启动两条few-shot队列。zero-shot定位指标在infer时生成；metrics／aggregate负责检查定位摘要并完成生成指标及四图等权汇总。

```bash
set +e
set +u
set +o pipefail
if mkdir -p fst_outs; then
  nohup bash -euo pipefail -c '
GPU=2
COMMON=(--experiment exp37_s1_fs_joint --zero-shot --split query --task gen --test-loc-batch-size 16 --test-gen-batch-size 32 --asset-mode minimal --seed 42 --support-seed 0 --cuda-device "$GPU" --report-to none)
python -u scripts/run_exp37_unseen4.py source-check --experiment exp37_s1_fs_joint
python -u scripts/run_exp37_unseen4.py infer "${COMMON[@]}" --execute
python -u scripts/run_exp37_unseen4.py metrics "${COMMON[@]}" --execute
python -u scripts/run_exp37_unseen4.py aggregate "${COMMON[@]}" --execute
printf "\n[DONE] exp37_s1_fs_joint zero-shot completed\n"
' >> fst_outs/exp37_s1_fs_joint_zero_shot_loc16_gen32_discrete.nohup.out 2>&1 < /dev/null &
  printf 'zero-shot队列PID=%s\n' "$!"
fi
```
```bash
set +e
set +u
set +o pipefail
if mkdir -p fst_outs; then
  nohup bash -euo pipefail -c '
GPU=2
COMMON=(--experiment exp37_s1_fs_joint --zero-shot --split query --task gen_continuous --test-loc-batch-size 16 --test-gen-batch-size 32 --asset-mode minimal --seed 42 --support-seed 0 --cuda-device "$GPU" --report-to none)
python -u scripts/run_exp37_unseen4.py source-check --experiment exp37_s1_fs_joint
python -u scripts/run_exp37_unseen4.py infer "${COMMON[@]}" --execute
python -u scripts/run_exp37_unseen4.py metrics "${COMMON[@]}" --execute
python -u scripts/run_exp37_unseen4.py aggregate "${COMMON[@]}" --execute
printf "\n[DONE] exp37_s1_fs_joint zero-shot completed\n"
' >> fst_outs/exp37_s1_fs_joint_zero_shot_loc16_gen32_continuous.nohup.out 2>&1 < /dev/null &
  printf 'zero-shot队列PID=%s\n' "$!"
fi
```
```bash
set +e
set +u
set +o pipefail
if mkdir -p fst_outs; then
  nohup bash -euo pipefail -c '
GPU=3
while true; do
  ACTIVE_PIDS=$(nvidia-smi --id="$GPU" --query-compute-apps=pid --format=csv,noheader)
  if [[ -z "$ACTIVE_PIDS" ]]; then break; fi
  printf "[wait] GPU=%s busy; check again in 60s\n" "$GPU"
  sleep 60
done
COMMON=(--experiment exp37_s1_fs_joint --zero-shot --split query --task all --test-loc-batch-size 16 --test-gen-batch-size 32 --asset-mode minimal --seed 42 --support-seed 0 --cuda-device "$GPU" --report-to none)
python -u scripts/run_exp37_unseen4.py source-check --experiment exp37_s1_fs_joint
python -u scripts/run_exp37_unseen4.py infer "${COMMON[@]}" --execute
python -u scripts/run_exp37_unseen4.py metrics "${COMMON[@]}" --execute
python -u scripts/run_exp37_unseen4.py aggregate "${COMMON[@]}" --execute
printf "\n[DONE] exp37_s1_fs_joint zero-shot completed\n"
' >> fst_outs/exp37_s1_fs_joint_zero_shot_loc16_gen32.nohup.out 2>&1 < /dev/null &
  printf 'zero-shot队列PID=%s\n' "$!"
fi
```

#### Few-shot：两张GPU各顺序执行8组

GPU0负责office／golden，GPU1负责palacio／vertigo。每个点严格按train→三项infer→metrics执行；两个队列均使用 `--master-port 0` 的独立单节点rendezvous，避免共用固定端口。每组只有最终400步模型，训练不提供 `--resume`；已完成训练时直接补缺失推理／指标，不重新train。

```bash
for SHOTS in 100 50 20 10; do

set +e
set +u
set +o pipefail
if mkdir -p fst_outs; then
  nohup bash -euo pipefail -c '
GPU=3
COMMON=(--experiment exp37_s1_fs_joint --split query --task all --test-loc-batch-size 16 --test-gen-batch-size 32 --asset-mode minimal --seed 42 --support-seed 0 --cuda-device "$GPU" --report-to none)
python -u scripts/run_exp37_unseen4.py source-check --experiment exp37_s1_fs_joint
for MAP in de_golden; do
  for SHOTS in 10; do
    printf "\n[train] map=%s shots=%s GPU=%s\n" "$MAP" "$SHOTS" "$GPU"
    python -u scripts/run_exp37_unseen4.py train --map "$MAP" --shots "$SHOTS" --master-port 29749 "${COMMON[@]}" --execute
    printf "\n[infer] map=%s shots=%s\n" "$MAP" "$SHOTS"
    python -u scripts/run_exp37_unseen4.py infer --map "$MAP" --shots "$SHOTS" "${COMMON[@]}" --execute
    printf "\n[metrics] map=%s shots=%s\n" "$MAP" "$SHOTS"
    python -u scripts/run_exp37_unseen4.py metrics --map "$MAP" --shots "$SHOTS" "${COMMON[@]}" --execute
  done
done
printf "\n[DONE] exp37_s1_fs_joint GPU0 golden completed\n"
' >> fst_outs/exp37_s1_fs_joint_golden.nohup.out 2>&1 < /dev/null &
  printf 'GPU0 few-shot队列PID=%s\n' "$!"
fi
```

```bash
set +e
set +u
set +o pipefail
if mkdir -p fst_outs; then
  nohup bash -euo pipefail -c '
GPU=3
while true; do
  ACTIVE_PIDS=$(nvidia-smi --id="$GPU" --query-compute-apps=pid --format=csv,noheader)
  if [[ -z "$ACTIVE_PIDS" ]]; then break; fi
  printf "[wait] GPU=%s busy; check again in 60s\n" "$GPU"
  sleep 60
done
COMMON=(--experiment exp37_s1_fs_joint --split query --task all --test-loc-batch-size 16 --test-gen-batch-size 32 --asset-mode minimal --seed 42 --support-seed 0 --cuda-device "$GPU" --report-to none)
python -u scripts/run_exp37_unseen4.py source-check --experiment exp37_s1_fs_joint
for MAP in cs_office de_golden; do
  for SHOTS in 100 50 20 10; do
    printf "\n[train] map=%s shots=%s GPU=%s\n" "$MAP" "$SHOTS" "$GPU"
    python -u scripts/run_exp37_unseen4.py train --map "$MAP" --shots "$SHOTS" --master-port 29746 "${COMMON[@]}" --execute
    printf "\n[infer] map=%s shots=%s\n" "$MAP" "$SHOTS"
    python -u scripts/run_exp37_unseen4.py infer --map "$MAP" --shots "$SHOTS" "${COMMON[@]}" --execute
    printf "\n[metrics] map=%s shots=%s\n" "$MAP" "$SHOTS"
    python -u scripts/run_exp37_unseen4.py metrics --map "$MAP" --shots "$SHOTS" "${COMMON[@]}" --execute
  done
done
printf "\n[DONE] exp37_s1_fs_joint GPU0 office/golden completed\n"
' >> fst_outs/exp37_s1_fs_joint_office_golden.nohup.out 2>&1 < /dev/null &
  printf 'GPU0 few-shot队列PID=%s\n' "$!"
fi
```

```bash
  for SHOTS in 100 50 20 10; do

set +e
set +u
set +o pipefail
if mkdir -p fst_outs; then
  nohup bash -euo pipefail -c '
GPU=2
COMMON=(--experiment exp37_s1_fs_joint --split query --task all --test-loc-batch-size 16 --test-gen-batch-size 32 --asset-mode minimal --seed 42 --support-seed 0 --cuda-device "$GPU" --report-to none)
python -u scripts/run_exp37_unseen4.py source-check --experiment exp37_s1_fs_joint
for MAP in de_vertigo; do
  for SHOTS in 10; do
    printf "\n[train] map=%s shots=%s GPU=%s\n" "$MAP" "$SHOTS" "$GPU"
    python -u scripts/run_exp37_unseen4.py train --map "$MAP" --shots "$SHOTS" --master-port 29748 "${COMMON[@]}" --execute
    printf "\n[infer] map=%s shots=%s\n" "$MAP" "$SHOTS"
    python -u scripts/run_exp37_unseen4.py infer --map "$MAP" --shots "$SHOTS" "${COMMON[@]}" --execute
    printf "\n[metrics] map=%s shots=%s\n" "$MAP" "$SHOTS"
    python -u scripts/run_exp37_unseen4.py metrics --map "$MAP" --shots "$SHOTS" "${COMMON[@]}" --execute
  done
done
printf "\n[DONE] exp37_s1_fs_joint GPU1 vertigo completed\n"
' >> fst_outs/exp37_s1_fs_joint_vertigo.nohup.out 2>&1 < /dev/null &
  printf 'GPU1 few-shot队列PID=%s\n' "$!"
fi
```

```bash
set +e
set +u
set +o pipefail
if mkdir -p fst_outs; then
  nohup bash -euo pipefail -c '
GPU=1
while true; do
  ACTIVE_PIDS=$(nvidia-smi --id="$GPU" --query-compute-apps=pid --format=csv,noheader)
  if [[ -z "$ACTIVE_PIDS" ]]; then break; fi
  printf "[wait] GPU=%s busy; check again in 60s\n" "$GPU"
  sleep 60
done
COMMON=(--experiment exp37_s1_fs_joint --split query --task all --test-loc-batch-size 16 --test-gen-batch-size 32 --asset-mode minimal --seed 42 --support-seed 0 --cuda-device "$GPU" --report-to none)
python -u scripts/run_exp37_unseen4.py source-check --experiment exp37_s1_fs_joint
for MAP in de_palacio de_vertigo; do
  for SHOTS in 100 50 20 10; do
    printf "\n[train] map=%s shots=%s GPU=%s\n" "$MAP" "$SHOTS" "$GPU"
    python -u scripts/run_exp37_unseen4.py train --map "$MAP" --shots "$SHOTS" --master-port 29747 "${COMMON[@]}" --execute
    printf "\n[infer] map=%s shots=%s\n" "$MAP" "$SHOTS"
    python -u scripts/run_exp37_unseen4.py infer --map "$MAP" --shots "$SHOTS" "${COMMON[@]}" --execute
    printf "\n[metrics] map=%s shots=%s\n" "$MAP" "$SHOTS"
    python -u scripts/run_exp37_unseen4.py metrics --map "$MAP" --shots "$SHOTS" "${COMMON[@]}" --execute
  done
done
printf "\n[DONE] exp37_s1_fs_joint GPU1 palacio/vertigo completed\n"
' >> fst_outs/exp37_s1_fs_joint_palacio_vertigo.nohup.out 2>&1 < /dev/null &
  printf 'GPU1 few-shot队列PID=%s\n' "$!"
fi
```

#### 四图结果齐全后单独聚合

两条few-shot队列均出现 `[DONE]`，且四图结果位于同一服务器后，再手动执行。按各shot聚合四个地图模型的query结果；定位、离散和连续分别做等地图宏平均，FID／FVD不混池重算。

```bash
set +e
set +u
set +o pipefail
if AGG_LOG=$(mktemp /tmp/exp37_s1_unseen4_aggregate.XXXXXX); then
  bash -Eeuo pipefail <<'BASH_EXP37_S1_AGGREGATE' 2>&1 | tee "$AGG_LOG"
trap 'printf "\n[ERROR] aggregate line=%s exit=%s\n" "$LINENO" "$?" >&2' ERR
for SHOTS in 100 50 20 10; do
  python -u scripts/run_exp37_unseen4.py aggregate --experiment exp37_s1_fs_joint \
    --shots "$SHOTS" --split query --task all --test-loc-batch-size 16 \
    --test-gen-batch-size 32 --asset-mode minimal --seed 42 --support-seed 0 --execute
done
BASH_EXP37_S1_AGGREGATE
  AGG_STATUS=("${PIPESTATUS[@]}")
  printf '聚合退出码=%s；日志写入退出码=%s；日志=%s\n' "${AGG_STATUS[0]}" "${AGG_STATUS[1]}" "$AGG_LOG"
else
  printf '[FAILED] 无法创建聚合日志，先处理 /tmp 空间或权限。\n'
fi
```

**中断处理。** 模型或任务推理目录非空时入口拒绝覆盖。先核对源计划、Trainer400/400与模型完整性，再决定只补缺失任务还是归档不完整目录。单项推理可用同一入口的 `infer/metrics --experiment exp37_s1_fs_joint --map MAP --shots N --task loc`、`--task gen` 或 `--task gen_continuous`，同时保留定位16／生成32参数；zero-shot补单项时用 `--zero-shot` 替代地图／shots。已经完成的任务保留；只有失败的非空任务目录先归档，随后从该任务第一个样本重跑，保留原seed和batch策略。再次中断后先检查进度，不原样重提完整训练队列。

<a id="exp37-unseen4-fewshot-20261103"></a>

### exp37 Unseen-4：每图独立 few-shot（2026-11-03；仅手动执行）

2026-11-06 批量推理更新：下列 exp37 infer/metrics 命令现在默认定位 batch=32、生成 batch=16，并写入独立 `infer_bs{B}` 目录。只评测已有旧结果时显式加 `--test-loc-batch-size 1 --test-gen-batch-size 1`；训练参数不变。新参数、旧结果兼容与单点模板见[批量推理说明](#exp37-batched-inference-20261106)。

后续预算安排已暂停所有剩余 retention 推理／评测。下列当前模板只执行 query；已有 retention 产物保留，不补跑、不记作完成。

2026-11-13完成记录：gen／loc／joint／both的64个final400模型均已同步；定位bs16／生成bs32下，9项四图zero-shot、144份few-shot逐图指标与36份正式汇总全部齐全。loc的16个bs16 few-shot点及4份汇总、gen／loc／joint的对齐batch zero-shot、both 20／10-shot的6份正式汇总已补齐。旧bs1产物保留，both_b1排除在本轮范围外，retention继续暂停。当前无需补跑这些已完成命令；完整数值见[专题](CSGO_BENCHMARK_V2_EXP37_UNSEEN4.md#exp37-unseen4-aligned-results-20261113)、[分析](CSGO_BENCHMARK_V2_EXP37_UNSEEN4.md#exp37-unseen4-aligned-analysis-20261113)及[总结果表](csgo_benchmark_v2_experiments_results.md#exp37-unseen4-results-20261103)。部分旧服务器路径元数据仍需在本机重跑严格aggregate前迁移，不视为实验缺失。

2026-11-12历史完成记录：`exp37_fs_joint`从`exp37_s2@6000`独立适配四图×100／50／20／10-shot共16个final400模型（400/400）；joint定位16、离散16、连续16共48份逐图query指标，及四档×三任务12份正式`map-models`汇总均已同步。few-shot定位`infer_bs16`、生成`infer_bs32`；joint历史zero-shot仍为batch1，不据此计算跨batch适配增益。gen／loc／joint／both现合计64个final400训练终点；Seen-retention继续暂停。joint 20／10-shot的24份逐图指标与6份正式汇总仍含旧根路径元数据；只读核对已确认内容与宏平均一致，本机原样重跑严格aggregate前需迁移metadata，不视为缺失或需重跑推理。结果见[总表](csgo_benchmark_v2_experiments_results.md#exp37-unseen4-results-20261103)和[专题](CSGO_BENCHMARK_V2_EXP37_UNSEEN4.md#exp37-joint-results-20261112)。以下旧续跑命令仅保留复现，无需再运行。

协议见 [CSGO_BENCHMARK_V2_EXP37_UNSEEN4.md](CSGO_BENCHMARK_V2_EXP37_UNSEEN4.md)，配置矩阵见 [benchmark_v2_exp37_unseen4.yaml](csgo_configs/benchmark_v2_exp37_unseen4.yaml)。2026-11-09历史核验：exp37_fs_gen／exp37_fs_loc各16组、exp37_fs_both四图四档16组，共48个final400训练终点均有正式模型及Trainer状态400/400；单图query共96份、三类任务各32份，both zero-shot三项齐，query结果无缺失。100／50-shot正式map-models汇总各三项齐；10／20-shot正式汇总JSON未同步，四图macro已由单图复算。joint／both_b1 few-shot无本机完成证据；retention按用户决定暂停，已有定位部分结果保留。旧gen／loc及joint zero-shot使用batch=1，both定位infer_bs16、生成infer_bs32；生成含438个activeDropout及stochastic_layers_batch_dependent=true，跨batch不能严格归因辅助loss。见[完整结果](CSGO_BENCHMARK_V2_EXP37_UNSEEN4.md#exp37-both-results-20261109)、[分析](CSGO_BENCHMARK_V2_EXP37_UNSEEN4.md#exp37-both-analysis-20261109)及[总结果表](csgo_benchmark_v2_experiments_results.md#exp37-unseen4-results-20261103)。以下命令保留供手动复现，已同步的gen／loc／both训练和query无需重跑；只补已有结果的metrics／aggregate时，旧gen／loc和joint zero-shot须指定batch=1；joint few-shot与both须指定 `--test-loc-batch-size 16 --test-gen-batch-size 32`，与其infer路径一致。本次只整理文档，不启动实验。

| FAMILY | 直接Seen来源 | 任务 | 固定αloc／aux／perception | attention | 四图×四shot |
|---|---|---|---|---|---:|
| exp37_fs_gen | exp37_s2_gen@6000 | gen | —／0／0 | — | 16 |
| exp37_fs_loc | exp37_s2_loc@6000 | loc | 1／0／0 | — | 16 |
| exp37_fs_joint | exp37_s2@6000 | joint | 8／0／0 | — | 16 |
| exp37_fs_both | exp37_s2_both@6000 | joint P4＋U2 | 8／1／0.05 | false | 16 |
| exp37_fs_both_b1 | exp37_s2_both_b1@6000 | joint P3＋U2 | 8／1／0.05 | true | 16 |

每次独立加载对应Seen模型权重，重新建立optimizer/scheduler/local step；每图100/50/20/10-shot、support_seed=0、train/infer seed42。固定400 optimizer steps，最后只保存根目录final400模型/Trainer状态，没有中间完整checkpoint，**不支持训练 --resume**。输出模型为 `outputs/csgo_1b/${FAMILY}_${MAP}/shot_${SHOTS}/seed_0/`。不得跨地图/shot加载适配权重。五个family总计80次适配；若在看Unseen结果前依据Seen validation选定一个both，只运行四个family、64次。

普通／LoRA LR=2e-5，Action connector/norm/projector LR=1e-4，AdamW β=(.9,.999)、eps1e-8、WD0、clip1，cosine min_lr_rate=.1、warmup_ratio=.003（约2步）；固定成熟loss，无400步ramp。只使用单GPU；joint micro4/GAS32，单任务micro=SHOTS/GAS1。joint实际每update为100/48/20/8个base样本，不能写成128。新适配开启 `csgo_forward_sampler_epoch=true`，使50/10-shot每epoch丢弃的尾样本轮换；历史默认不变。

来源需同步根目录 `resolved_config.yaml`、`experiment_plan.json`，以及 `checkpoint-6000/model.safetensors`、`trainer_state.json`。执行前校验实际完成性、recipe和指纹，缺失则拒绝；不会退回Stage1或4000步。2026-11-07本机已核实gen／loc／joint的Seen来源及其zero-shot评测；exp37_s2_both的checkpoint-6000模型／Trainer状态和根目录配置／计划现已同步，具备exp37_fs_both所需来源文件；该family当前zero-shot及few-shot同步状态见[专题](CSGO_BENCHMARK_V2_EXP37_UNSEEN4.md#exp37-both-results-20261109)。exp37_s2_both_b1来源仍未同步，不据此推断远端状态。默认minimal；首次train或zero-shot infer改用全量时传 `--asset-mode full --data-dir /path/to/preprocessed_data`，后续infer/metrics读取已保存后端。远端基础模型路径不同可首次传 `--model-path /path/to/UniLIP-1B --pi05-path /path/to/pi05_base`。

#### 只检查规划

以下无 `--execute`，不训练、不推理、不评测、不写实验产物。

```bash
python scripts/run_exp37_unseen4.py validate
python scripts/run_exp37_unseen4.py train --experiment exp37_fs_both --map cs_office --shots 100 --cuda-device 0
python scripts/run_exp37_unseen4.py infer --experiment exp37_fs_both --map cs_office --shots 100 --split query --task all --cuda-device 0
```

#### 第一步：zero-shot 五个未适配Seen父模型的Unseen-4

2026-11-13：本轮选定gen／loc／joint／both四个来源的全部9项zero-shot已完成，实际批量为定位16／生成32。下列历史及对齐batch命令均保留复现，已完成任务无需重跑；both_b1仍排除。

每个父模型一次覆盖四图，无训练，不传 `--map`。gen路由只执行两类生成，loc只定位，joint执行三类。若选择四个family，从列表删去未选择的both；必须在看Unseen结果前完成选择。下面均需用户手动粘贴执行。

<!-- FAMILIES=(exp37_fs_gen exp37_fs_loc exp37_fs_joint exp37_fs_both exp37_fs_both_b1) -->
```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EVAL_GPU=0
FAMILIES=(exp37_fs_gen exp37_fs_loc)
for FAMILY in "${FAMILIES[@]}"; do
  python scripts/run_exp37_unseen4.py infer --experiment "$FAMILY" --zero-shot --split query --task all --cuda-device "$EVAL_GPU" --execute
  python scripts/run_exp37_unseen4.py metrics --experiment "$FAMILY" --zero-shot --split query --task all --cuda-device "$EVAL_GPU" --execute
done
' >> fst_outs/exp37_unseen4_zero_shot.nohup.out 2>&1 < /dev/null &

# 默认loc bs16 gen bs32 重新推理评测
nohup bash -c '
set -euo pipefail
GPU=0
ARGS=(--experiment exp37_fs_gen --zero-shot --split query --task all --test-loc-batch-size 16 --test-gen-batch-size 32 --cuda-device "$GPU" --execute)

python scripts/run_exp37_unseen4.py infer "${ARGS[@]}"
python scripts/run_exp37_unseen4.py metrics "${ARGS[@]}"
' >> fst_outs/exp37_fs_gen_zero_shot_bs32.nohup.out 2>&1 < /dev/null &

# 默认loc bs16 gen bs32 重新推理评测
nohup bash -c '
set -euo pipefail
GPU=3
ARGS=(--experiment exp37_fs_loc --zero-shot --split query --task loc --test-loc-batch-size 16 --test-gen-batch-size 32 --cuda-device "$GPU" --execute)

python scripts/run_exp37_unseen4.py infer "${ARGS[@]}"
python scripts/run_exp37_unseen4.py metrics "${ARGS[@]}"
' >> fst_outs/exp37_fs_loc_zero_shot_bs16.nohup.out 2>&1 < /dev/null &
```

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EVAL_GPU=0
FAMILIES=(exp37_fs_joint)
for FAMILY in "${FAMILIES[@]}"; do
  python scripts/run_exp37_unseen4.py infer --experiment "$FAMILY" --zero-shot --split query --task all --cuda-device "$EVAL_GPU" --execute
  python scripts/run_exp37_unseen4.py metrics --experiment "$FAMILY" --zero-shot --split query --task all --cuda-device "$EVAL_GPU" --execute
done
' >> fst_outs/exp37_unseen4_zero_shot_exp37_fs_joint.nohup.out 2>&1 < /dev/null &

# 默认loc bs16 gen bs32 重新推理评测
nohup bash -c '
set -euo pipefail
GPU=1
ARGS=(--experiment exp37_fs_joint --zero-shot --split query --task all --test-loc-batch-size 16 --test-gen-batch-size 32 --cuda-device "$GPU" --execute)
python scripts/run_exp37_unseen4.py infer "${ARGS[@]}"
python scripts/run_exp37_unseen4.py metrics "${ARGS[@]}"
' >> fst_outs/exp37_fs_joint_zero_shot_loc16_gen32.nohup.out 2>&1 < /dev/null &
```

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EVAL_GPU=0
FAMILIES=(exp37_fs_both)
for FAMILY in "${FAMILIES[@]}"; do
  python scripts/run_exp37_unseen4.py infer --experiment "$FAMILY" --zero-shot --split query --test-loc-batch-size 16 --test-gen-batch-size 32 --task all --cuda-device "$EVAL_GPU" --execute
  python scripts/run_exp37_unseen4.py metrics --experiment "$FAMILY" --zero-shot --split query --test-loc-batch-size 16 --test-gen-batch-size 32 --task all --cuda-device "$EVAL_GPU" --execute
done
' >> fst_outs/exp37_unseen4_zero_shot_exp37_fs_both.nohup.out 2>&1 < /dev/null &
```

```bash
# 最终选定exp37_fs_both作为baseline。
# 暂不执行。
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EVAL_GPU=0
FAMILIES=(exp37_fs_both_b1)
for FAMILY in "${FAMILIES[@]}"; do
  python scripts/run_exp37_unseen4.py infer --experiment "$FAMILY" --zero-shot --split query --test-loc-batch-size 16 --test-gen-batch-size 32 --task all --cuda-device "$EVAL_GPU" --execute
  python scripts/run_exp37_unseen4.py metrics --experiment "$FAMILY" --zero-shot --split query --test-loc-batch-size 16 --test-gen-batch-size 32 --task all --cuda-device "$EVAL_GPU" --execute
done
' >> fst_outs/exp37_unseen4_zero_shot_exp37_fs_both_b1.nohup.out 2>&1 < /dev/null &
```

##### exp32_fs_loc：exp32_loc@16000 定位 zero-shot（2026-11-15）

直接加载定位单任务模型 `outputs/csgo_1b/exp32_loc/checkpoint-16000/model.safetensors`，使用其定位测试配置 `csgo_configs/test/exp32_loc_loc.yaml`。`exp32_fs_loc` 是本次输出标识；四图为 `cs_office/de_golden/de_palacio/de_vertigo`，split 为 `crossmap_query_test`，推理 seed=42、batch=16，使用 minimal 资产包，每图2000条、合计8000条。zero-shot 不传 support seed 或 shots。

以下片段在项目根目录、UniLIP 环境内执行，`GPU=0` 可改为空闲卡。定位推理同时计算各图与四图等权宏平均，写入 `$LOC_ROOT/benchmark_csgo_v2_loc.json` 和 `inference_manifest.json`，无需另跑 metrics 或 aggregate。

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
GPU=1
CKPT=outputs/csgo_1b/exp32_loc/checkpoint-16000/model.safetensors
LOC_ROOT=outputs_loc/benchmark_v2/exp32_fs_loc/zero_shot/seed_42/infer_bs16
CROSS_MAPS=(cs_office de_golden de_palacio de_vertigo)
test -f "$CKPT"

CUDA_VISIBLE_DEVICES="$GPU" python eval_csgo_loc.py \
  --csgo_config csgo_configs/test/exp32_loc_loc.yaml \
  --output_dir "$LOC_ROOT" --ckpt_path "$CKPT" --seed 42 \
  --benchmark_v2_split crossmap_query_test \
  --benchmark_v2_maps "${CROSS_MAPS[@]}" \
  --benchmark_v2_asset_manifest data/csgo_benchmark_v2/minimal_dataset_report.json \
  --test-loc-batch-size 16
' >> fst_outs/exp32_fs_loc_zero_shot_step16000_bs16.nohup.out 2>&1 < /dev/null &
```

<a id="exp32-loc-19500-zero-shot"></a>

##### exp32_fs_loc_19500：exp32_loc@19500 定位 zero-shot（2026-11-16设计；2026-11-17完成）

2026-11-17完成记录：19500来源模型／配置／Trainer状态已同步，source global_step=max_steps=19500。四图zero-shot定位8000条及每图2000条结果齐全，推理batch16、seed42；四图macro为XY=338.2925、Z=19.7141、Pitch=8.0874、Yaw=91.4164。原始摘要与来源核对见[专题结果](CSGO_BENCHMARK_V2_EXP37_UNSEEN4.md#exp32-loc-19500-unseen4-results-20261117)。下方命令保留供复现，当前完成结果无需重跑。

参数修复：初版入口漏接了下方命令使用的`--split query`，会在参数解析时退出。现已补齐，默认也为query；不支持retention。远程拉取修复后可原样使用下方zero-shot、few-shot和聚合命令；暂不更新代码时，可仅删除命令中的`--split query`。这次参数解析失败发生在推理启动之前。

新增独立family `exp32_fs_loc_19500`，精确加载 `outputs/csgo_1b/exp32_loc/checkpoint-19500/model.safetensors`；原`exp32_fs_loc`继续表示@16000，原命令、权重与结果目录保留。入口为 `scripts/run_exp32_loc_unseen4.py`，固定矩阵为 `csgo_configs/benchmark_v2_exp32_loc_unseen4.yaml`。来源检查要求同目录 `trainer_state.json`（global_step=19500）、`config.json`及定位单任务LoRA结构一致，不自动使用根目录final、16000、19550或exp37_s2_loc替代；2026-11-16初次设计时本机尚缺19500来源，现已补齐并完成核验；换执行机时仍须保存完整来源三文件。训练使用的UniLIP-1B与π0.5基础资产仍须可用。

zero-shot覆盖`cs_office/de_golden/de_palacio/de_vertigo`四图，每图2000条query，共8000条；seed=42、默认定位推理batch=16，不传support seed／shots到评测器。模型只输出定位，不运行生成或retention。`infer`调用`eval_csgo_loc.py`，同时计算逐图指标和四图等权macro；`metrics`只在CPU核对已保存的推理来源、batch和定位摘要，`aggregate --zero-shot`验证现有四图结果，不重新进行GPU推理。输出根目录：`outputs_loc/benchmark_v2/exp32_fs_loc_19500/zero_shot/seed_42/infer_bs16/`，主要结果为`benchmark_csgo_v2_loc.json`。

默认minimal资产；全量资产用`--asset-mode full --data-dir /实际全量preprocessed_data路径`。首次生成快照时，如需覆盖基础模型或π0.5目录，传入`--model-path /实际UniLIP-1B路径 --pi05-path /实际pi05_base路径`；后续按同一快照执行。资源后端切换不改变split、地图或样本数。

**执行前检查。** `validate`与不带`--execute`的命令只生成内存计划；`source-check`只读验证来源。以下命令不启动实验；source-check失败时先同步19500来源，再执行后续命令。

```bash
python scripts/run_exp32_loc_unseen4.py validate --experiment exp32_fs_loc_19500
python scripts/run_exp32_loc_unseen4.py infer --experiment exp32_fs_loc_19500 --zero-shot --split query --task loc --test-loc-batch-size 16 --asset-mode minimal
python scripts/run_exp32_loc_unseen4.py train --experiment exp32_fs_loc_19500 --map cs_office --shots 100 --split query --master-port 0 --asset-mode minimal
python scripts/run_exp32_loc_unseen4.py source-check --experiment exp32_fs_loc_19500
```

**手动启动zero-shot。** `GPU=1`可改为空闲卡；输出非空时拒绝覆盖，不自动重启已有推理。此块带`--execute`，仅供用户手动运行。

```bash
mkdir -p fst_outs
nohup bash -euo pipefail -c '
FAMILY=exp32_fs_loc_19500
GPU=0
ASSETS=(--asset-mode minimal)
# 全量资产：将上一行替换为 ASSETS=(--asset-mode full --data-dir /实际全量preprocessed_data路径)
COMMON=(--experiment "$FAMILY" --zero-shot --split query --task loc --test-loc-batch-size 16 --cuda-device "$GPU" --seed 42 --report-to none "${ASSETS[@]}")
python -u scripts/run_exp32_loc_unseen4.py source-check --experiment "$FAMILY"
python -u scripts/run_exp32_loc_unseen4.py infer "${COMMON[@]}" --execute
python -u scripts/run_exp32_loc_unseen4.py metrics "${COMMON[@]}" --execute
python -u scripts/run_exp32_loc_unseen4.py aggregate "${COMMON[@]}" --execute
' >> fst_outs/exp32_fs_loc_19500_zero_shot_bs16.nohup.out 2>&1 < /dev/null &
echo "exp32_fs_loc_19500 zero-shot PID=$!"
```

#### 第二步：单个family／地图／shot，顺序训练与query评测（retention暂停）

模板适用于上述任意family；四图为 `cs_office/de_golden/de_palacio/de_vertigo`，shot为100/50/20/10。训练成功后先目标图query，再全Seen-10 retention；query定位/离散各2000、连续1280帧；retention定位/离散各20000、连续12800帧。端口只是建议，手动启动前检查占用。



##### exp32_fs_loc：exp32_loc@16000 定位 few-shot（2026-11-15）

四张地图 `cs_office/de_golden/de_palacio/de_vertigo` 各自执行100／50／20／10-shot，共16次独立定位适配；每次重新加载 `outputs/csgo_1b/exp32_loc/checkpoint-16000/model.safetensors`，新建optimizer／scheduler，训练400步，support seed=0、训练／推理seed=42。训练microbatch=shot、GAS=1，定位query推理batch=16。每个模型仅训练自己的support，评测自己的2000条query；retention继续暂停。

普通／活动LoRA LR=2e-5，Action connector／norm／projector LR=1e-4；AdamW β=(0.9,0.999)、eps=1e-8、WD=0、clip=1，cosine min_lr_rate=0.1，warmup_ratio=0.003（400步约2步）。固定αloc=1，全部辅助loss关闭，生成分支冻结；沿用 `exp37_fs_loc` 的定位适配配方，初始化来源为exp32_loc@16000。来源与目标均为定位单任务结构，使用 `finetune_init_strict=true` 检查完整模型权重及形状。不能套用exp37入口的固定checkpoint-6000来源检查。

执行服务器须具备 `outputs/csgo_1b/exp32_loc/checkpoint-16000/model.safetensors`；few-shot还须保留同目录 `trainer_state.json`，其global_step必须为16000。2026-11-15本机核对时未见这两项来源文件，命令执行前需同步到上述路径，不自动改用最终模型或其他step。

**先在项目根目录、UniLIP环境的同一个Bash终端定义以下函数。** 调用格式为 `run_exp32_fs_loc 地图 shot GPU master_port`。函数按顺序生成本次配置、训练、检查final400、执行query定位与指标计算；最后只保存根目录final模型，无中间optimizer checkpoint，不支持训练断点恢复。若输出模型目录已非空会拒绝覆盖；中断后须先人工归档不完整目录。GPU和端口按空闲资源调整；若另开终端，需要重新执行函数定义。

```bash
run_exp32_fs_loc() (
  set -euo pipefail
  MAP="$1"
  SHOTS="$2"
  GPU="$3"
  MASTER_PORT="$4"
  [[ "$GPU" =~ ^[0-9]+$ ]] || { echo "GPU must be one numeric CUDA device index" >&2; exit 2; }
  # Serialize training and query for maps assigned to the same GPU.
  mkdir -p fst_outs/.locks
  exec {GPU_LOCK_FD}>"fst_outs/.locks/exp32_fs_loc_cuda${GPU}.lock"
  flock "$GPU_LOCK_FD"
  MODEL_DIR="outputs/csgo_1b/exp32_fs_loc_${MAP}/shot_${SHOTS}/seed_0"
  LOC_ROOT="outputs_loc/benchmark_v2/exp32_fs_loc_${MAP}/shot_${SHOTS}/seed_0/infer_bs16"

  python - "$MAP" "$SHOTS" "$MODEL_DIR" "$LOC_ROOT" <<'PY'
from pathlib import Path
import copy
import hashlib
import json
import sys
import yaml

map_name, shots, model_dir, loc_root = sys.argv[1:]
shots = int(shots)
assert map_name in ("cs_office", "de_golden", "de_palacio", "de_vertigo")
assert shots in (100, 50, 20, 10)
source = Path("outputs/csgo_1b/exp32_loc/checkpoint-16000/model.safetensors")
assert source.is_file(), source
source_state = json.loads((source.parent / "trainer_state.json").read_text())
assert source_state["global_step"] == 16000, "source must be exp32_loc@16000"
out, evaluation = Path(model_dir), Path(loc_root)
if out.exists() and any(out.iterdir()):
    raise SystemExit(f"Refusing to overwrite existing training output: {out}")
if evaluation.exists() and any(evaluation.iterdir()):
    raise SystemExit(f"Refusing to overwrite existing query output: {evaluation}")

# Reuse the localization recipe; the only loaded parent is exp32_loc@16000.
cfg = yaml.safe_load(Path("csgo_configs/exp37_s2_loc.yaml").read_text())
for key in ("exp37_experiment", "resume_ckpt_path", "base_init_ckpt_path",
            "gen_init_ckpt_path", "loc_init_ckpt_path", "pretrain_path",
            "warmup_steps", "training_stop_after_step"):
    cfg.pop(key, None)
for stem in ("alpha_loc", "alpha_loc_aux", "alpha_loc_perception"):
    cfg.pop(stem + "_schedule_steps", None)
    cfg.pop(stem + "_schedule_values", None)
cfg.update({
    "benchmark_v2_experiment": "exp32_fs_loc",
    "model_name_or_path": "UniLIP-1B",
    "finetune_init_ckpt_path": source.as_posix(),
    "finetune_init_strict": True,
    "benchmark_v2_manifest": "data/csgo_benchmark_v2/benchmark_manifest.json",
    "benchmark_v2_asset_manifest": "data/csgo_benchmark_v2/minimal_dataset_report.json",
    "benchmark_v2_split": "crossmap_support",
    "benchmark_v2_support_seed": 0, "benchmark_v2_shots_per_map": shots,
    "train_maps": [map_name], "val_maps": [map_name], "test_maps": [map_name],
    "seed": 42, "alpha_loc_loss": 1.0,
    "warmup_ratio": 0.003, "weight_decay": 0.0,
    "lr_scheduler_type": "cosine_with_min_lr",
    "lr_scheduler_kwargs": {"min_lr_rate": 0.1},
    "csgo_loss_per_microbatch_mean": True, "csgo_forward_sampler_epoch": True,
    "save_final_model_at_output_root": True,
})
for key in ("learning_rate", "mm_projector_lr", "action_dit_lr", "llm_lora_lr",
            "llm_connector_lora_lr", "gen_dit_lora_lr", "action_dit_lora_lr", "action_io_mlp_lr"):
    cfg[key] = 2e-5
for key in ("action_dit_connector_lr", "action_dit_norm_lr", "action_dit_projector_lr"):
    cfg[key] = 1e-4
assert (cfg["task_mix_ratio"], cfg["is_multi_task_balanced"],
        cfg["enable_gen_head_lora"], cfg["enable_loc_head_lora"],
        cfg["freeze_inactive_head"]) == (1.0, False, False, True, True)
assert all(cfg[key] is False for key in (
    "is_loc_aux_loss", "is_aux_loc_em_loss", "is_aux_loc_uncertainty_loss",
    "is_aux_loc_combined_em_unc_loss", "is_loc_perception_loss",
    "is_loc_repa_loss", "is_repa_loss", "is_gen_aux_loss"))
out.mkdir(parents=True, exist_ok=True)
evaluation.mkdir(parents=True, exist_ok=True)
(out / "resolved_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
plan = {"family": "exp32_fs_loc", "map": map_name, "shots": shots,
        "support_seed": 0, "seed": 42, "max_steps": 400,
        "micro_batch": shots, "gradient_accumulation_steps": 1,
        "source": {"path": source.as_posix(), "step": 16000},
        "config_sha256": hashlib.sha256(yaml.safe_dump(cfg, sort_keys=True).encode()).hexdigest()}
(out / "experiment_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
ecfg = copy.deepcopy(cfg)
ecfg.update({"ckpt_path": (out / "model.safetensors").as_posix(),
             "benchmark_v2_split": "crossmap_query_test",
             "benchmark_v2_allow_map_subset_summary": True, "test_loc_batch_size": 16})
(evaluation / "evaluation_config.yaml").write_text(yaml.safe_dump(ecfg, sort_keys=False))
PY

  CUDA_VISIBLE_DEVICES="$GPU" python -m torch.distributed.run \
    --nproc_per_node=1 --master_port="$MASTER_PORT" train_csgo.py \
    --csgo_config "$MODEL_DIR/resolved_config.yaml" \
    --deepspeed deepspeed_scripts/zero0.json \
    --model_name_or_path UniLIP-1B --unilip_factor 10.6 \
    --mllm_hf_path OpenGVLab/InternVL3-1B-hf --version internvl --data_type mix \
    --csgo_image_folder data/preprocessed_data --output_dir "$MODEL_DIR" \
    --num_train_epochs 10 --max_steps 400 \
    --per_device_train_batch_size "$SHOTS" --per_device_eval_batch_size "$SHOTS" \
    --gradient_accumulation_steps 1 --eval_strategy no --save_strategy no \
    --seed 42 --learning_rate 2e-5 --weight_decay 0 --warmup_ratio 0.003 \
    --lr_scheduler_type cosine_with_min_lr --model_max_length 1024 \
    --logging_steps 1 --dataloader_num_workers 4 --n_query 256 --n_und_query 0 \
    --report_to none --lora_r 32 --lora_alpha 64 \
    --optim adamw_torch --adam_beta1 0.9 --adam_beta2 0.999 \
    --adam_epsilon 1e-8 --max_grad_norm 1.0 \
    --mm_use_im_start_end False --mm_use_im_patch_token False \
    --bf16 True --tf32 True --gradient_checkpointing True --lazy_preprocess True \
    --fix_vit True --fix_llm False --fix_connect True --fix_dit True \
    --benchmark_v2_support_seed 0 --benchmark_v2_shots_per_map "$SHOTS" \
    --benchmark_v2_asset_manifest data/csgo_benchmark_v2/minimal_dataset_report.json

  python - "$MODEL_DIR" <<'PY'
from pathlib import Path
import json
import sys
p = Path(sys.argv[1])
state = json.loads((p / "trainer_state.json").read_text())
assert state["global_step"] == state["max_steps"] == 400, state
assert (p / "model.safetensors").is_file(), p
PY

  CUDA_VISIBLE_DEVICES="$GPU" python eval_csgo_loc.py \
    --csgo_config "$LOC_ROOT/evaluation_config.yaml" \
    --output_dir "$LOC_ROOT" --ckpt_path "$MODEL_DIR/model.safetensors" --seed 42 \
    --benchmark_v2_split crossmap_query_test --benchmark_v2_maps "$MAP" \
    --benchmark_v2_support_seed 0 --benchmark_v2_shots_per_map "$SHOTS" \
    --benchmark_v2_asset_manifest data/csgo_benchmark_v2/minimal_dataset_report.json \
    --test-loc-batch-size 16
)
export -f run_exp32_fs_loc
```

**按地图启动四档shot队列。** 每段开头的 `GPU` 可独立选择：默认cs_office／de_golden使用cuda1，de_palacio／de_vertigo使用cuda3，GPU参数通过Bash位置参数传入后台进程。可以一次提交四段；函数使用Linux `flock` 为每张GPU加锁，同GPU每次仅运行一个map／shot的训练＋query，其余等待，不同GPU可并行。每段只有一层shot循环，日志按地图保存；master_port也可按需修改。

```bash
mkdir -p fst_outs
GPU=1
nohup bash -c '
set -euo pipefail
GPU="$1"
for SHOTS in 100 50 20 10; do
  run_exp32_fs_loc cs_office "$SHOTS" "$GPU" 29730
done
' _ "$GPU" >> fst_outs/exp32_fs_loc_cs_office.nohup.out 2>&1 < /dev/null &
```

```bash
mkdir -p fst_outs
GPU=1
nohup bash -c '
set -euo pipefail
GPU="$1"
for SHOTS in 100 50 20 10; do
  run_exp32_fs_loc de_golden "$SHOTS" "$GPU" 29731
done
' _ "$GPU" >> fst_outs/exp32_fs_loc_de_golden.nohup.out 2>&1 < /dev/null &
```

```bash
mkdir -p fst_outs
GPU=3
nohup bash -c '
set -euo pipefail
GPU="$1"
for SHOTS in 100 50 20 10; do
  run_exp32_fs_loc de_palacio "$SHOTS" "$GPU" 29732
done
' _ "$GPU" >> fst_outs/exp32_fs_loc_de_palacio.nohup.out 2>&1 < /dev/null &
```

```bash
mkdir -p fst_outs
GPU=3
nohup bash -c '
set -euo pipefail
GPU="$1"
for SHOTS in 100 50 20 10; do
  run_exp32_fs_loc de_vertigo "$SHOTS" "$GPU" 29733
done
' _ "$GPU" >> fst_outs/exp32_fs_loc_de_vertigo.nohup.out 2>&1 < /dev/null &
```

定位指标由 `eval_csgo_loc.py` 同时写入每个 `infer_bs16/benchmark_csgo_v2_loc.json`，无需额外metrics命令。四张地图均完成且结果已同步到同一台服务器后，再运行以下四图等权聚合；本family使用通用聚合器，不传给只识别exp37 family的入口。

```bash
set -euo pipefail
for SHOTS in 100 50 20 10; do
  python scripts/aggregate_csgo_benchmark_v2_metrics.py map-models \
    --manifest data/csgo_benchmark_v2/benchmark_manifest.json \
    --split crossmap_query_test --kind localization \
    --input_pattern "outputs_loc/benchmark_v2/exp32_fs_loc_{map}/shot_${SHOTS}/seed_0/infer_bs16/benchmark_csgo_v2_loc.json" \
    --output "outputs_loc/benchmark_v2/exp32_fs_loc/shot_${SHOTS}/seed_0/infer_bs16/map_models/benchmark_v2_localization_crossmap.json"
done
```

本段仅提供手动命令，尚未运行或登记为完成；原exp37系列配置和结果保持原身份。


<a id="exp32-loc-19500-few-shot"></a>

##### exp32_fs_loc_19500：exp32_loc@19500 定位 few-shot（2026-11-16设计；2026-11-17完成）

2026-11-17完成记录：四图×100／50／20／10-shot共16/16个final400模型、16份2000条query摘要和4份正式四图汇总全部齐全。batch16、seed42、support0与19500来源核对通过；100-shot macro为XY=184.9319、Z=13.1148、Pitch=4.2167、Yaw=76.0969。11月17日06:41全队列日志记录最后一档聚合写入。旧磁盘写满／OOM产物与当前活动目录分开记录；retention暂停，当前query没有待补项。见[完整结果](CSGO_BENCHMARK_V2_EXP37_UNSEEN4.md#exp32-loc-19500-unseen4-results-20261117)和[总表](csgo_benchmark_v2_experiments_results.md#exp32-loc-19500-unseen4-results-20261117)。以下原命令作为设计／复现记录保留，不要重新提交已完成点。

使用[同一19500来源与入口](#exp32-loc-19500-zero-shot)，四张Unseen地图分别按100／50／20／10-shot独立适配，共16次训练。每次从`exp32_loc/checkpoint-19500/model.safetensors`仅加载模型，新建optimizer／scheduler／RNG及local step；不加载原@16000的few-shot模型，也不继承来源optimizer。除父checkpoint和独立family身份外，沿用原`exp32_fs_loc@16000`的定位适配设置。

| 配置项 | 本组设置 |
|---|---|
| Family／父模型 | `exp32_fs_loc_19500`／`exp32_loc@19500` |
| 地图与shot | cs_office、de_golden、de_palacio、de_vertigo；100／50／20／10 |
| 更新与有效batch | 400步；单卡microbatch=shots、GAS=1；每个模型只训练自己的support |
| 学习率 | 普通／活动LoRA 2e-5；Action connector／norm／projector 1e-4 |
| 优化器 | AdamW；β=(0.9,0.999)，eps=1e-8，WD=0，clip=1 |
| 调度 | cosine_with_min_lr，min_lr_rate=0.1，warmup_ratio=0.003 |
| 训练目标 | loc-only；固定αloc=1；全部辅助loss关闭；冻结生成分支 |
| LoRA与种子 | r=32，alpha=64，dropout=0.05；support seed=0，训练／推理seed=42 |
| 保存与评测节点 | 仅final400模型；训练过程中不验证；final400做query定位与四图macro |
| Query与retention | 每图2000条；定位batch=16；retention暂停 |

模型目录：`outputs/csgo_1b/exp32_fs_loc_19500_<map>/shot_<N>/seed_0/`。逐图query目录：`outputs_loc/benchmark_v2/exp32_fs_loc_19500_<map>/shot_<N>/seed_0/infer_bs16/`。四图正式汇总：`outputs_loc/benchmark_v2/exp32_fs_loc_19500/shot_<N>/seed_0/infer_bs16/map_models/benchmark_v2_localization_crossmap.json`。`infer`同时生成定位指标，`metrics`是来源与完整性的CPU验证，不额外运行GPU。训练只保存final400，没有用于断点恢复的中间optimizer checkpoint；不支持`--resume`，已完成的map／shot不要重新执行train。

**手动训练与query队列。** 默认GPU1负责office／golden、GPU3负责palacio／vertigo；按空闲资源修改各块`GPU`即可。每条队列只用一张GPU，内部依次执行两图×四档shot；`--master-port 0`使用单节点自动端口。先结束占用这些GPU的zero-shot或其他队列，再启动相应块。命令使用minimal资产；切换全量时，替换每块的`ASSETS`行，train／infer／metrics共用同一数组。需要基础模型路径覆盖时，在`COMMON`中追加`--model-path`／`--pi05-path`，由训练快照保存。

```bash
mkdir -p fst_outs
nohup bash -euo pipefail -c '
FAMILY=exp32_fs_loc_19500
GPU=0
MAPS=(cs_office de_golden)
SHOTS=(100 50 20 10)
ASSETS=(--asset-mode minimal)
# 全量资产：将上一行替换为 ASSETS=(--asset-mode full --data-dir /实际全量preprocessed_data路径)
python -u scripts/run_exp32_loc_unseen4.py source-check --experiment "$FAMILY"
for MAP in "${MAPS[@]}"; do
  for SHOT in "${SHOTS[@]}"; do
    COMMON=(--experiment "$FAMILY" --map "$MAP" --shots "$SHOT" --split query --task loc --test-loc-batch-size 16 --cuda-device "$GPU" --seed 42 --support-seed 0 --report-to none "${ASSETS[@]}")
    python -u scripts/run_exp32_loc_unseen4.py train "${COMMON[@]}" --master-port 29744 --execute
    python -u scripts/run_exp32_loc_unseen4.py infer "${COMMON[@]}" --execute
    python -u scripts/run_exp32_loc_unseen4.py metrics "${COMMON[@]}" --execute
  done
done
' >> fst_outs/exp32_fs_loc_19500_office_golden.nohup.out 2>&1 < /dev/null &
echo "exp32_fs_loc_19500 office_golden PID=$!"
```

```bash
mkdir -p fst_outs
nohup bash -euo pipefail -c '
FAMILY=exp32_fs_loc_19500
GPU=0
MAPS=(de_palacio de_vertigo)
SHOTS=(100 50 20 10)
ASSETS=(--asset-mode minimal)
# 全量资产：将上一行替换为 ASSETS=(--asset-mode full --data-dir /实际全量preprocessed_data路径)
python -u scripts/run_exp32_loc_unseen4.py source-check --experiment "$FAMILY"
for MAP in "${MAPS[@]}"; do
  for SHOT in "${SHOTS[@]}"; do
    COMMON=(--experiment "$FAMILY" --map "$MAP" --shots "$SHOT" --split query --task loc --test-loc-batch-size 16 --cuda-device "$GPU" --seed 42 --support-seed 0 --report-to none "${ASSETS[@]}")
    python -u scripts/run_exp32_loc_unseen4.py train "${COMMON[@]}" --master-port 29745 --execute
    python -u scripts/run_exp32_loc_unseen4.py infer "${COMMON[@]}" --execute
    python -u scripts/run_exp32_loc_unseen4.py metrics "${COMMON[@]}" --execute
  done
done
' >> fst_outs/exp32_fs_loc_19500_palacio_vertigo.nohup.out 2>&1 < /dev/null &
echo "exp32_fs_loc_19500 palacio_vertigo PID=$!"
```

**两队列的16组query全部完成并同步到同一服务器后，再执行四图聚合。** 只合并相同shot、seed、推理batch的四图结果；任一图缺失或来源／配置不符会停止，不把缺失图按0补入。

```bash
bash -euo pipefail <<'BASH_EXP32_FS_LOC_19500_AGGREGATE'
for SHOT in 100 50 20 10; do
  python scripts/run_exp32_loc_unseen4.py aggregate --experiment exp32_fs_loc_19500 --shots "$SHOT" --split query --task loc --test-loc-batch-size 16 --execute
done
BASH_EXP32_FS_LOC_19500_AGGREGATE
```

##### exp32_fs_gen：exp32_gen@12000 生成 zero-shot／few-shot（2026-11-15设计；2026-11-16结果同步）

<a id="exp32-gen-12000-crossmap-manual"></a>

2026-11-16结果记录：zero-shot两类生成8份逐图指标和2份summary、四图四档few-shot的32份逐图指标和8份正式汇总均已同步，batch32／seed42／support0及四图宏平均已核对；query评测产物无缺失。截至2026-11-16 15:06:15 +08，本机14/16组训练模型与状态完整，2组仍在同步：de_vertigo／50／20-shot；已有指标不因此记为未评测，不自动重训。数值、逐图来源及同步清单见[专题](CSGO_BENCHMARK_V2_EXP37_UNSEEN4.md#exp32-gen-12000-unseen4-results-20261116)和[总表](csgo_benchmark_v2_experiments_results.md#exp32-gen-12000-unseen4-results-20261116)。以下命令及磁盘写满恢复块保留历史复现，已完成的训练／query无需重跑；尤其不要原样重新执行旧故障归档块。

以下为2026-11-15设计与初次实现时的手动方案；当时仅作规划与CPU验证，实际同步状态现以2026-11-16完成记录为准。使用独立入口 `scripts/run_exp32_gen_unseen4.py` 和配置 `csgo_configs/benchmark_v2_exp32_gen_unseen4.yaml`。命令接口：`{validate,source-check,status,train,infer,metrics,aggregate}`；`--experiment exp32_fs_gen`（原基线、默认；新增`exp32_fs_gen_lr1e5`／`exp32_fs_gen_lr5e6`见[学习率消融](#exp32-fs-gen-lr-ablation-20261116)）、`--map`、`--shots`（默认100）、`--zero-shot`、`--split query`（唯一）、`--task {all,gen,gen_continuous}`（默认all）、`--test-gen-batch-size`（默认32）、`--asset-mode {minimal,full}`（默认minimal）、`--data-dir`、`--model-path`、`--pi05-path`、`--seed 42`、`--support-seed 0`、`--cuda-device 0`、`--master-port 29642`（正整数固定端口，0为自动选择）、`--report-to none`、`--execute`。`validate`／`source-check`／`status`永远只读；train/infer/metrics/aggregate省略`--execute`时只做dry-run，显式加入才会写文件或运行。

父模型来源必须严格为 `outputs/csgo_1b/exp32_gen/checkpoint-12000/model.safetensors`，并有同目录 `trainer_state.json` 和 `config.json`；检查Trainer步数、生成单任务配置与LoRA张量结构，其中`global_step`必须等于12000。`max_steps`允许13650，不要求final checkpoint。禁止使用final或其他step兜底；来源未通过检查就停止。few-shot每个任务只加载父模型权重并新建optimizer／scheduler，不恢复父训练状态。

Zero-shot一次覆盖`cs_office/de_golden/de_palacio/de_vertigo`四图，每图query离散2000条、连续1280帧，仅评测两个生成任务，不含定位。Few-shot为四图×100／50／20／10-shot共16次独立生成适配，每次400步，仅训练该图support；microbatch=shots、GAS=1，support seed=0、train/infer seed=42。各流程仅涉及生成任务，few-shot全部辅助loss关闭；普通／活动LoRA LR=2e-5、cosine min_lr_rate=0.1、warmup_ratio=0.003。单GPU顺序执行；generation推理batch=32、metric batch=1。保持旧生成推理Dropout策略，以匹配`exp37_fs_gen`。来源训练预算与其不同，不能称作等预算消融。默认minimal资产；retention评测暂停。

模型输出为`outputs/csgo_1b/exp32_fs_gen_${MAP}/shot_${SHOTS}/seed_0`。zero评测根目录为`outputs_eval/benchmark_v2/exp32_fs_gen/zero_shot/seed_42/infer_bs32/{discrete,continuous}`；few评测目录使用相同family/map/shot/seed层级及`infer_bs32`。四图宏平均文件写至`outputs_eval/benchmark_v2/exp32_fs_gen/shot_N/seed_0/infer_bs32/map_models/benchmark_v2_{discrete,continuous}_crossmap.json`。`benchmark_v2_core`沿用现有 LPIPS／CLIP／FID／FVD 等指标依赖，不调用 full profile 的外部定位器。若模型或π05路径与默认配置不同，首次命令传`--model-path`／`--pi05-path`以保存本地快照；默认`/home/jiahao/...`路径须在执行机确实存在，否则覆盖为实际路径。

###### 执行前只读检查与dry-run

在项目根目录、UniLIP环境运行。下列命令不会执行训练或评测：

```bash
set -euo pipefail
python scripts/run_exp32_gen_unseen4.py validate --experiment exp32_fs_gen --zero-shot --task all --test-gen-batch-size 32 --asset-mode minimal
python scripts/run_exp32_gen_unseen4.py train --experiment exp32_fs_gen --map cs_office --shots 100 --task all --test-gen-batch-size 32 --asset-mode minimal
python scripts/run_exp32_gen_unseen4.py infer --experiment exp32_fs_gen --zero-shot --task all --test-gen-batch-size 32 --asset-mode minimal
python scripts/run_exp32_gen_unseen4.py status --experiment exp32_fs_gen --zero-shot
```

等运行服务器的checkpoint-12000保存完整后先运行来源检查。失败即停止，不要继续后续块：

```bash
set -euo pipefail
python scripts/run_exp32_gen_unseen4.py source-check --experiment exp32_fs_gen
```

###### Zero-shot：四图推理、指标和聚合

仅在source-check通过后运行。单GPU默认`GPU=0`；按空闲设备修改即可。此块会执行命令，建议前台顺序完成后再启动few-shot，避免GPU争用。必要时首次加入正确的`--model-path`／`--pi05-path`覆盖。

```bash
set -euo pipefail
GPU=1
COMMON=(--experiment exp32_fs_gen --zero-shot --task all --split query --test-gen-batch-size 32 --asset-mode minimal --seed 42 --cuda-device "$GPU" --report-to none)
python scripts/run_exp32_gen_unseen4.py infer "${COMMON[@]}" --execute
python scripts/run_exp32_gen_unseen4.py metrics "${COMMON[@]}" --execute
python scripts/run_exp32_gen_unseen4.py aggregate "${COMMON[@]}" --execute
```
```bash
set -euo pipefail
GPU=1
COMMON=(--experiment exp32_fs_gen --zero-shot --task continuous --split query --test-gen-batch-size 32 --asset-mode minimal --seed 42 --cuda-device "$GPU" --report-to none)
python scripts/run_exp32_gen_unseen4.py infer "${COMMON[@]}" --execute
python scripts/run_exp32_gen_unseen4.py metrics "${COMMON[@]}" --execute
python scripts/run_exp32_gen_unseen4.py aggregate "${COMMON[@]}" --execute
```

###### Few-shot：两张GPU各自顺序执行8组

先确认对应GPU上的zero-shot任务已经结束，再手动启动以下队列。GPU0负责 `cs_office/de_golden`，GPU1负责 `de_palacio/de_vertigo`；每图按100／50／20／10-shot依次train→infer→metrics。`PORT=0` 使用本入口的自动端口模式，转换为单节点 `torchrun --standalone`；各队列独立选择端口。需要固定端口时，给每个同时运行的队列选择不同的空闲正整数端口，不能仅因GPU不同就共用29740。

后台子shell由 `nohup bash -euo pipefail -c` 启动，任何一步失败即退出；外层终端的 `set -e` 默认不会传入新的Bash。四图聚合单独放在两队列之后，等四张地图结果都完成并同步到同一服务器后手动执行。训练仍要求空的新目录；推理也拒绝覆盖非空任务目录。已有完整模型只补infer／metrics，部分推理先归档失败的discrete或continuous目录，再用对应 `--task gen` 或 `--task gen_continuous` 单独补跑。

2026-11-15 远程端口冲突记录：`EADDRINUSE port29740` 发生在torchrun建立rendezvous阶段，训练尚未启动；后续 `Missing completed 400-step adaptation` 是缺少适配模型引起的连带报错。原两个队列复用29740且未在子shell启用失败即停，还在单图后过早要求四图聚合。同步新版runner后按下方自动端口命令执行；不自动重启远程任务。

**端口冲突后的占位目录处理。** 此次torchrun启动失败前，runner已写入 `resolved_config.yaml` 和 `experiment_plan.json`。重试前在远程执行下列检查；只归档恰好为空或仅含这两个占位文件的目录，其他有训练／模型产物的目录保持原样并报错。此段不恢复或覆盖已有模型。若另一个队列尚在运行，先等它结束，再检查其对应目录。

```bash
python - <<'PY_ARCHIVE'
from datetime import datetime
from pathlib import Path

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
for map_name in ("de_palacio", "de_vertigo"):
    for shots in (100, 50, 20, 10):
        path = Path(f"outputs/csgo_1b/exp32_fs_gen_{map_name}/shot_{shots}/seed_0")
        if not path.exists():
            continue
        entries = list(path.iterdir())
        allowed = {"resolved_config.yaml", "experiment_plan.json"}
        if any(not item.is_file() or item.name not in allowed for item in entries):
            raise SystemExit(f"保留含训练或模型产物的目录，请单独检查: {path}")
        target = path.with_name(f"seed_0.port_failed_{stamp}")
        if target.exists():
            raise SystemExit(f"归档目标已存在: {target}")
        path.rename(target)
        print(f"已归档: {path} -> {target}")
PY_ARCHIVE
```

**队列1：office／golden，GPU0。** 若此队列已经在运行或已完成，按实际进度保留，不重复启动；仅在两地图均待运行时使用下面完整队列。

```bash
mkdir -p fst_outs
nohup bash -euo pipefail -c '
GPU=0
PORT=0
COMMON=(--experiment exp32_fs_gen --task all --split query --test-gen-batch-size 32 --asset-mode minimal --seed 42 --support-seed 0 --cuda-device "$GPU" --report-to none)
python -u scripts/run_exp32_gen_unseen4.py source-check --experiment exp32_fs_gen
for MAP in cs_office de_golden; do
  for SHOTS in 100 50 20 10; do
    printf "\n[train] map=%s shots=%s GPU=%s\n" "$MAP" "$SHOTS" "$GPU"
    python -u scripts/run_exp32_gen_unseen4.py train --map "$MAP" --shots "$SHOTS" --master-port "$PORT" "${COMMON[@]}" --execute
    printf "\n[infer] map=%s shots=%s\n" "$MAP" "$SHOTS"
    python -u scripts/run_exp32_gen_unseen4.py infer --map "$MAP" --shots "$SHOTS" "${COMMON[@]}" --execute
    printf "\n[metrics] map=%s shots=%s\n" "$MAP" "$SHOTS"
    python -u scripts/run_exp32_gen_unseen4.py metrics --map "$MAP" --shots "$SHOTS" "${COMMON[@]}" --execute
  done
done
' >> fst_outs/exp32_fs_gen_12000_office_golden.nohup.out 2>&1 < /dev/null &
```

**队列2：palacio／vertigo，GPU1。** 两张地图在该队列内顺序执行；可以与GPU0队列独立运行。

```bash
mkdir -p fst_outs
nohup bash -euo pipefail -c '
GPU=1
PORT=29741
COMMON=(--experiment exp32_fs_gen --task all --split query --test-gen-batch-size 32 --asset-mode minimal --seed 42 --support-seed 0 --cuda-device "$GPU" --report-to none)
python -u scripts/run_exp32_gen_unseen4.py source-check --experiment exp32_fs_gen
for MAP in de_palacio de_vertigo; do
  for SHOTS in 100 50 20 10; do
    printf "\n[train] map=%s shots=%s GPU=%s\n" "$MAP" "$SHOTS" "$GPU"
    python -u scripts/run_exp32_gen_unseen4.py train --map "$MAP" --shots "$SHOTS" --master-port "$PORT" "${COMMON[@]}" --execute
    printf "\n[infer] map=%s shots=%s\n" "$MAP" "$SHOTS"
    python -u scripts/run_exp32_gen_unseen4.py infer --map "$MAP" --shots "$SHOTS" "${COMMON[@]}" --execute
    printf "\n[metrics] map=%s shots=%s\n" "$MAP" "$SHOTS"
    python -u scripts/run_exp32_gen_unseen4.py metrics --map "$MAP" --shots "$SHOTS" "${COMMON[@]}" --execute
  done
done
' >> fst_outs/exp32_fs_gen_12000_palacio_vertigo.nohup.out 2>&1 < /dev/null &
```

**两队列完成后再聚合。** 四图结果须位于同一服务器；只完成palacio／vertigo时先不运行以下四图宏平均。该命令读取已有指标，不启动训练或推理。

```bash
set -euo pipefail
for SHOTS in 100 50 20 10; do
  python scripts/run_exp32_gen_unseen4.py aggregate \
    --experiment exp32_fs_gen --shots "$SHOTS" --task all --split query \
    --test-gen-batch-size 32 --asset-mode minimal --seed 42 --support-seed 0 --execute
done
```

若模型训练已完成，只需补做某一组的推理和指标，可用下面单点示例（不启动训练）；按实际`MAP`、`SHOTS`替换值。`source-check`仍须先通过。

```bash
set -euo pipefail
GPU=0
MAP=cs_office
SHOTS=100
COMMON=(--experiment exp32_fs_gen --task all --split query --test-gen-batch-size 32 --asset-mode minimal --seed 42 --support-seed 0 --cuda-device "$GPU" --report-to none)
python scripts/run_exp32_gen_unseen4.py source-check --experiment exp32_fs_gen
python scripts/run_exp32_gen_unseen4.py infer --map "$MAP" --shots "$SHOTS" "${COMMON[@]}" --execute
python scripts/run_exp32_gen_unseen4.py metrics --map "$MAP" --shots "$SHOTS" "${COMMON[@]}" --execute
```


###### Few-shot：磁盘写满后的历史续跑命令（2026-11-16；query现已补齐）

依据远程服务器 `2026-11-15 23:55 +08:00` 的检查结果安排以下队列。此次日志中的明确失败是 `No space left on device`：`de_palacio/20-shot` 在保存模型时中断；`cs_office/100-shot` 在保存推理图片时中断。这里的 resume 指继续实验队列；本入口没有训练 `--resume`，每个 few-shot 只保存 final400，不保存可恢复的中间 optimizer／scheduler／RNG。

| GPU | 地图／shots | 已有状态 | 本次处理 |
| --- | --- | --- | --- |
| 0 | cs_office／100 | 模型完整，Trainer 400/400；离散1856/2000且无manifest，连续目录非空但0图 | 保留模型，归档该组中断推理目录，重新完成两类推理和指标 |
| 0 | cs_office／50、20、10；de_golden／100、50、20、10 | 尚未开始 | 7组依次 train→infer→metrics |
| 1 | de_palacio／100、50 | 模型、离散／连续推理和指标均已完成 | 跳过并保留 |
| 1 | de_palacio／20 | Trainer虽为400/400，但模型只有663 MiB且文件大小校验失败；完整模型约4338 MiB | 归档整个损坏模型目录，从父模型@12000重新训练400步，再做推理和指标 |
| 1 | de_palacio／10；de_vertigo／100、50、20、10 | 尚未开始 | 5组依次 train→infer→metrics |

**先处理磁盘空间，再执行准备和队列。** 13个待重训／新训模型的 `model.safetensors` 合计还需要约55.1 GiB，另需各组其他模型文件、生成图片、指标缓存和临时文件空间；建议输出盘至少预留100 GiB，并确认inode余量。同盘改名归档不会释放磁盘空间；需要释放容量时，将选定的归档或其他文件迁往有空间的磁盘。本节不包含自动删除命令。检查时GPU0上还有Seen-10 test推理（PID1495442），以下GPU0队列会等待该卡空闲，保留现有进程；GPU1队列可独立提交，也会先等待对应卡空闲。

**准备：在远程项目根目录、UniLIP环境执行一次。** 容量检查后确认已解决空间不足，再执行source-check和归档块。归档只针对本次确认中断的 `cs_office/100-shot/infer_bs32` 和 `de_palacio/20-shot/seed_0`，保留原始产物；归档前同时检查office模型完整性和palacio20模型确实不完整。若现场状态已变化，检查会停止，应重新核对进度。

2026-11-16修正交互终端退出：此前最外层的 `set -euo pipefail` 会让当前Bash在命令失败时退出。下列前台命令先取消当前终端的严格模式，把失败即停放入独立子Bash；报错只停止该块工作，终端保留。准备块将完整标准输出和错误输出同时显示并保存至 `/tmp/exp32_fs_gen_recovery.*`，末尾分别报告子进程和 `tee` 的退出码；两者均为0才可提交后续队列。日志创建或写入失败也会明确提示。请原样复制代码块并保留实际换行，Python中的 `<Q`、`*`、`__metadata__` 不需要添加反斜杠。

```bash
set +e
set +u
set +o pipefail
bash -Eeuo pipefail <<'BASH_FS_GEN_DISK_CHECK'
trap 'printf "\n[ERROR] disk check line=%s exit=%s\n" "$LINENO" "$?" >&2' ERR
df -h . outputs/csgo_1b outputs_eval/benchmark_v2 fst_outs
df -i . outputs/csgo_1b outputs_eval/benchmark_v2 fst_outs
BASH_FS_GEN_DISK_CHECK
FS_GEN_DISK_STATUS=$?
printf '容量检查退出码=%s；非0时先处理上方错误。\n' "$FS_GEN_DISK_STATUS"
```

```bash
# 清除之前在当前终端设置的严格模式；严格检查只在下面的子Bash内启用。
set +e
set +u
set +o pipefail
if FS_GEN_RECOVERY_LOG=$(mktemp /tmp/exp32_fs_gen_recovery.XXXXXX); then
  printf '错误日志：%s\n' "$FS_GEN_RECOVERY_LOG"
  bash -Eeuo pipefail <<'BASH_FS_GEN_RECOVERY' 2>&1 | tee "$FS_GEN_RECOVERY_LOG"
trap 'printf "\n[ERROR] recovery line=%s exit=%s\n" "$LINENO" "$?" >&2' ERR
python -u scripts/run_exp32_gen_unseen4.py source-check --experiment exp32_fs_gen
python -u - <<'PY_FS_GEN_RECOVERY'
import json
import struct
from datetime import datetime
from pathlib import Path

def weight_complete(path):
    if not path.is_file():
        print(f"[CHECK] missing: {path}", flush=True)
        return False
    try:
        size = path.stat().st_size
        with path.open("rb") as f:
            length = struct.unpack("<Q", f.read(8))[0]
            if not 0 < length < min(size, 16 * 1024 * 1024):
                print(f"[CHECK] invalid header length: {path}", flush=True)
                return False
            header = json.loads(f.read(length))
        end = max(v["data_offsets"][1] for k, v in header.items() if k != "__metadata__")
        expected = 8 + length + end
        print(f"[CHECK] {path}: actual={size}, expected={expected}", flush=True)
        return size == expected
    except (ValueError, KeyError, TypeError, struct.error) as exc:
        print(f"[CHECK] invalid weights: {path}: {exc!r}", flush=True)
        return False

office = Path("outputs/csgo_1b/exp32_fs_gen_cs_office/shot_100/seed_0")
state = json.loads((office / "trainer_state.json").read_text())
if (state.get("global_step"), state.get("max_steps")) != (400, 400) or not weight_complete(office / "model.safetensors"):
    raise SystemExit("cs_office/100模型不完整，停止；请重新核对状态。")
inference = Path("outputs_eval/benchmark_v2/exp32_fs_gen_cs_office/shot_100/seed_0/infer_bs32")
broken = Path("outputs/csgo_1b/exp32_fs_gen_de_palacio/shot_20/seed_0")
if inference.exists() and (any(inference.rglob("inference_manifest.json")) or any(inference.rglob("benchmark_csgo_v2*.json"))):
    raise SystemExit("office/100已出现manifest或指标，保留现场并重新核对，避免归档完成项。")
if broken.exists() and weight_complete(broken / "model.safetensors"):
    raise SystemExit("palacio/20模型现已完整，保留模型并重新核对，不自动重训。")
stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
moves = [(p, p.with_name(p.name + ".interrupted_" + stamp))
         for p in (inference, broken) if p.exists()]
if any(target.exists() for _, target in moves):
    raise SystemExit("归档目标已存在，停止。")
for path, target in moves:
    path.rename(target)
    print(f"归档: {path} -> {target}", flush=True)
print("[OK] 恢复准备完成。", flush=True)
PY_FS_GEN_RECOVERY
BASH_FS_GEN_RECOVERY
  FS_GEN_RECOVERY_STATUS=("${PIPESTATUS[@]}")
  printf '\n子进程退出码=%s；日志写入退出码=%s；日志=%s\n' \
    "${FS_GEN_RECOVERY_STATUS[0]}" "${FS_GEN_RECOVERY_STATUS[1]}" "$FS_GEN_RECOVERY_LOG"
  if [[ "${FS_GEN_RECOVERY_STATUS[0]}" == 0 && "${FS_GEN_RECOVERY_STATUS[1]}" == 0 ]]; then
    printf '[OK] 准备成功，可以按记录提交后续队列。\n'
  else
    printf '[FAILED] 准备或日志写入失败，请保留上述错误，暂不提交后续队列。\n'
  fi
else
  printf '[FAILED] 无法在 /tmp 创建日志文件，未执行恢复准备。\n'
fi
```

`cs_office/100-shot` 两类推理从各自第一个样本重新生成，保持seed42、batch32和原Dropout策略；不把1856张旧图与新一轮生成混合。`de_palacio/20-shot` 从同一父模型@12000新建optimizer／scheduler训练，不能从截断权重接续。两个队列均使用自动端口 `--master-port 0`，每组仍为单卡适配，support_seed=0、400步、microbatch=shots、GAS=1，minimal资产和metric batch1不变。

**续跑队列1：GPU0，保留office100模型，补推理后完成其余7组。** 先完成上方准备，再提交一次。等待GPU0现有进程全部结束后才开始工作；`nvidia-smi`查询失败或任一步骤失败均退出。独立日志与原始失败日志分开保存。

```bash
mkdir -p fst_outs
printf "\n[reuse model; infer+metrics] cs_office shots=100 GPU=%s\n" "$GPU"
python -u scripts/run_exp32_gen_unseen4.py infer --map cs_office --shots 100 "${COMMON[@]}" --execute
python -u scripts/run_exp32_gen_unseen4.py metrics --map cs_office --shots 100 "${COMMON[@]}" --execute

nohup bash -euo pipefail -c '
GPU=0
PORT=29740
while true; do
  ACTIVE_PIDS=$(nvidia-smi --id="$GPU" --query-compute-apps=pid --format=csv,noheader)
  if [[ -z "$ACTIVE_PIDS" ]]; then break; fi
  printf "[wait] GPU=%s busy; check again in 60s\n" "$GPU"
  sleep 60
done
COMMON=(--experiment exp32_fs_gen --task all --split query --test-gen-batch-size 32 --asset-mode minimal --seed 42 --support-seed 0 --cuda-device "$GPU" --report-to none)
python -u scripts/run_exp32_gen_unseen4.py source-check --experiment exp32_fs_gen

for MAP in cs_office de_golden; do
  for SHOTS in 100 50 20 10; do
    if [[ "$MAP" == cs_office && "$SHOTS" == 100 ]]; then continue; fi
    printf "\n[train] map=%s shots=%s GPU=%s\n" "$MAP" "$SHOTS" "$GPU"
    python -u scripts/run_exp32_gen_unseen4.py train --map "$MAP" --shots "$SHOTS" --master-port "$PORT" "${COMMON[@]}" --execute
    printf "\n[infer] map=%s shots=%s\n" "$MAP" "$SHOTS"
    python -u scripts/run_exp32_gen_unseen4.py infer --map "$MAP" --shots "$SHOTS" "${COMMON[@]}" --execute
    printf "\n[metrics] map=%s shots=%s\n" "$MAP" "$SHOTS"
    python -u scripts/run_exp32_gen_unseen4.py metrics --map "$MAP" --shots "$SHOTS" "${COMMON[@]}" --execute
  done
done
printf "\n[DONE] GPU0 office/golden resume queue completed\n"
' >> fst_outs/exp32_fs_gen_12000_office_golden.resume_20261116.nohup.out 2>&1 < /dev/null &
echo "GPU0 resume queue PID=$!"
```

**续跑队列2：GPU1，跳过palacio100／50，重训palacio20后完成其余5组。** 先完成上方准备，再提交一次；可与GPU0等待／运行中的队列并行。此队列仅训练palacio20／10和vertigo四档，共6组。

```bash
mkdir -p fst_outs
nohup bash -euo pipefail -c '
GPU=1
PORT=29741
while true; do
  ACTIVE_PIDS=$(nvidia-smi --id="$GPU" --query-compute-apps=pid --format=csv,noheader)
  if [[ -z "$ACTIVE_PIDS" ]]; then break; fi
  printf "[wait] GPU=%s busy; check again in 60s\n" "$GPU"
  sleep 60
done
COMMON=(--experiment exp32_fs_gen --task all --split query --test-gen-batch-size 32 --asset-mode minimal --seed 42 --support-seed 0 --cuda-device "$GPU" --report-to none)
python -u scripts/run_exp32_gen_unseen4.py source-check --experiment exp32_fs_gen
for MAP in de_palacio de_vertigo; do
  for SHOTS in 100 50 20 10; do
    if [[ "$MAP" == de_palacio && ( "$SHOTS" == 100 || "$SHOTS" == 50 ) ]]; then continue; fi
    printf "\n[train] map=%s shots=%s GPU=%s\n" "$MAP" "$SHOTS" "$GPU"
    python -u scripts/run_exp32_gen_unseen4.py train --map "$MAP" --shots "$SHOTS" --master-port "$PORT" "${COMMON[@]}" --execute
    printf "\n[infer] map=%s shots=%s\n" "$MAP" "$SHOTS"
    python -u scripts/run_exp32_gen_unseen4.py infer --map "$MAP" --shots "$SHOTS" "${COMMON[@]}" --execute
    printf "\n[metrics] map=%s shots=%s\n" "$MAP" "$SHOTS"
    python -u scripts/run_exp32_gen_unseen4.py metrics --map "$MAP" --shots "$SHOTS" "${COMMON[@]}" --execute
  done
done
printf "\n[DONE] GPU1 palacio/vertigo resume queue completed\n"
' >> fst_outs/exp32_fs_gen_12000_palacio_vertigo.resume_20261116.nohup.out 2>&1 < /dev/null &
echo "GPU1 resume queue PID=$!"
```

**两队列均出现 `[DONE]` 后，单独执行四图聚合。** 沿用已有palacio100／50指标，与本次补齐结果共同计算100／50／20／10-shot的离散和连续四图宏平均。任一队列失败就先停止聚合，按最新状态补缺；以上队列是针对本次快照的续跑方案，再次中断后不要原样重复提交或重新归档已完成产物。

```bash
set +e
set +u
set +o pipefail
bash -Eeuo pipefail <<'BASH_FS_GEN_AGGREGATE'
trap 'printf "\n[ERROR] aggregate line=%s exit=%s\n" "$LINENO" "$?" >&2' ERR
for SHOTS in 100 50 20 10; do
  python scripts/run_exp32_gen_unseen4.py aggregate \
    --experiment exp32_fs_gen --shots "$SHOTS" --task all --split query \
    --test-gen-batch-size 32 --asset-mode minimal --seed 42 --support-seed 0 --execute
done
BASH_FS_GEN_AGGREGATE
FS_GEN_AGGREGATE_STATUS=$?
printf '聚合退出码=%s；非0时按上方错误补缺。\n' "$FS_GEN_AGGREGATE_STATUS"
```

<a id="exp32-fs-gen-lr-ablation-20261116"></a>

###### Few-shot：学习率消融（2026-11-16新增；仅准备，不启动）

在原`exp32_fs_gen`（LR=2e-5）基础上增加下列两个独立family。每组均为Unseen-4每图独立的100／50／20／10-shot，四图×四档共16次适配，两组共32次；不能从原few-shot final400继续训练。每个map／shot均重新加载同一份`outputs/csgo_1b/exp32_gen/checkpoint-12000/model.safetensors`，新建optimizer／scheduler与local step，只改变学习率，不改变训练目标、样本或推理设置。

| Family | 主／活动LoRA LR | 定位私有连接层LR（不活动） | 训练与评测节点 | 状态 |
|---|---|---|---|---|
| `exp32_fs_gen` | 2e-5 | 1e-4 | final400，query离散＋连续 | 原基线；结果已记录 |
| `exp32_fs_gen_lr1e5` | 1e-5 | 1e-4 | final400，query离散＋连续 | 未启动 |
| `exp32_fs_gen_lr5e6` | 5e-6 | 1e-4 | final400，query离散＋连续 | 未启动 |

LR替换范围为`learning_rate`、`mm_projector_lr`、`llm_lora_lr`、`llm_connector_lora_lr`、`gen_dit_lora_lr`及原LOW_LR组中的Action相关项；冻结的定位分支仍不参与生成单任务更新，HIGH_LR组保持1e-4。训练启动CLI与保存的resolved_config使用同一个family学习率，避免被旧入口的2e-5默认值覆盖。

其余设置沿用原基线：400次更新；microbatch=shots、GAS=1；AdamW（betas=0.9／0.999、eps=1e-8、weight_decay=0、max_grad_norm=1）；cosine_with_min_lr、min_lr_rate=0.1、warmup_ratio=0.003；LoRA r=32、alpha=64、dropout=0.05；support seed=0、训练／推理seed=42；仅生成、辅助loss全部关闭。仅保存final400模型，不增加中间checkpoint；训练结束后在final400做query离散与连续推理、metric和四图等权聚合。生成推理batch=32、metric batch=1，保持现有Dropout模式，retention暂停。两个新family复用原`exp32_fs_gen`的zero-shot结果，不重复zero-shot；新family不接受`--zero-shot`。

通过`csgo_configs/benchmark_v2_exp32_gen_unseen4.yaml`的family学习率矩阵和同一入口`scripts/run_exp32_gen_unseen4.py --experiment <family>`选择配方。模型路径为`outputs/csgo_1b/<family>_<map>/shot_<N>/seed_0`，query路径为`outputs_eval/benchmark_v2/<family>_<map>/shot_<N>/seed_0/infer_bs32/{discrete,continuous}`，四图汇总路径为`outputs_eval/benchmark_v2/<family>/shot_<N>/seed_0/infer_bs32/map_models/benchmark_v2_{discrete,continuous}_crossmap.json`。family、配方和路径独立，不覆盖原基线及另一学习率的产物。

**先作CPU配方检查与训练dry-run。** 以下命令均不启动训练；`source-check`会只读检查同一份父模型及其来源。若本机尚未同步来源，在实际训练服务器完成来源检查。

```bash
python scripts/run_exp32_gen_unseen4.py validate --experiment exp32_fs_gen_lr1e5
python scripts/run_exp32_gen_unseen4.py validate --experiment exp32_fs_gen_lr5e6
python scripts/run_exp32_gen_unseen4.py train --experiment exp32_fs_gen_lr1e5 --map cs_office --shots 100 --master-port 0 --asset-mode minimal
python scripts/run_exp32_gen_unseen4.py train --experiment exp32_fs_gen_lr5e6 --map cs_office --shots 100 --master-port 0 --asset-mode minimal
python scripts/run_exp32_gen_unseen4.py source-check --experiment exp32_fs_gen
```

**手动执行方式。** 每个family分为两条队列：GPU0负责`cs_office/de_golden`，GPU1负责`de_palacio/de_vertigo`；同一队列每图按100／50／20／10-shot执行train→infer→metrics。按实际空闲设备修改每块的`GPU`。下面两组都使用GPU0／1，先完成一组再启动另一组；若并行则另选空闲GPU。`--master-port 0`沿用自动端口模式。以下块显式带`--execute`，由用户手动启动；任一步失败即停止该队列。训练与推理要求新的空输出目录，已经完成的map／shot不要原样重复执行train。

默认最小数据集：每块保留`ASSETS=(--asset-mode minimal)`。使用全量资产时，将该行替换为`ASSETS=(--asset-mode full --data-dir /实际全量preprocessed_data路径)`；train／infer／metrics共用此数组，split、四图、shot与样本数不变。模型或π05路径需覆盖时，可在`COMMON`追加`--model-path /实际UniLIP-1B路径 --pi05-path /实际pi05_base路径`，由训练快照保存。后面的聚合不指定资产覆盖，直接读取每个训练快照。

**LR=1e-5：`exp32_fs_gen_lr1e5`。**

```bash
mkdir -p fst_outs
nohup bash -euo pipefail -c '
FAMILY=exp32_fs_gen_lr1e5
GPU=0
MAPS=(cs_office de_golden)
SHOTS=(100 50 20 10)
ASSETS=(--asset-mode minimal)
# 全量资产：将上一行替换为 ASSETS=(--asset-mode full --data-dir /实际全量preprocessed_data路径)
for MAP in "${MAPS[@]}"; do
  for SHOT in "${SHOTS[@]}"; do
    COMMON=(--experiment "$FAMILY" --map "$MAP" --shots "$SHOT" --task all --test-gen-batch-size 32 --cuda-device "$GPU" --seed 42 --support-seed 0 --report-to none "${ASSETS[@]}")
    python -u scripts/run_exp32_gen_unseen4.py train "${COMMON[@]}" --master-port 29740 --execute
    python -u scripts/run_exp32_gen_unseen4.py infer "${COMMON[@]}" --split query --execute
    python -u scripts/run_exp32_gen_unseen4.py metrics "${COMMON[@]}" --split query --execute
  done
done
' >> fst_outs/exp32_fs_gen_lr1e5_office_golden.nohup.out 2>&1 < /dev/null &
echo "exp32_fs_gen_lr1e5 office_golden PID=$!"
```

```bash
mkdir -p fst_outs
nohup bash -euo pipefail -c '
FAMILY=exp32_fs_gen_lr1e5
GPU=1
MAPS=(de_palacio de_vertigo)
SHOTS=(100 50 20 10)
ASSETS=(--asset-mode minimal)
# 全量资产：将上一行替换为 ASSETS=(--asset-mode full --data-dir /实际全量preprocessed_data路径)
for MAP in "${MAPS[@]}"; do
  for SHOT in "${SHOTS[@]}"; do
    COMMON=(--experiment "$FAMILY" --map "$MAP" --shots "$SHOT" --task all --test-gen-batch-size 32 --cuda-device "$GPU" --seed 42 --support-seed 0 --report-to none "${ASSETS[@]}")
    python -u scripts/run_exp32_gen_unseen4.py train "${COMMON[@]}" --master-port 29741 --execute
    python -u scripts/run_exp32_gen_unseen4.py infer "${COMMON[@]}" --split query --execute
    python -u scripts/run_exp32_gen_unseen4.py metrics "${COMMON[@]}" --split query --execute
  done
done
' >> fst_outs/exp32_fs_gen_lr1e5_palacio_vertigo.nohup.out 2>&1 < /dev/null &
echo "exp32_fs_gen_lr1e5 palacio_vertigo PID=$!"
```

**该family两队列全部完成并同步到同一服务器后，再单独执行四图聚合。** 不在单张地图结束时调用聚合。

```bash
bash -euo pipefail <<'BASH_EXP32_FS_GEN_LR1E5_AGGREGATE'
for SHOT in 100 50 20 10; do
  python scripts/run_exp32_gen_unseen4.py aggregate --experiment exp32_fs_gen_lr1e5 --shots "$SHOT" --split query --task all --test-gen-batch-size 32 --execute
done
BASH_EXP32_FS_GEN_LR1E5_AGGREGATE
```

**LR=5e-6：`exp32_fs_gen_lr5e6`。**

```bash
mkdir -p fst_outs
nohup bash -euo pipefail -c '
FAMILY=exp32_fs_gen_lr5e6
GPU=0
MAPS=(cs_office de_golden)
SHOTS=(100 50 20 10)
ASSETS=(--asset-mode minimal)
# 全量资产：将上一行替换为 ASSETS=(--asset-mode full --data-dir /实际全量preprocessed_data路径)
for MAP in "${MAPS[@]}"; do
  for SHOT in "${SHOTS[@]}"; do
    COMMON=(--experiment "$FAMILY" --map "$MAP" --shots "$SHOT" --task all --test-gen-batch-size 32 --cuda-device "$GPU" --seed 42 --support-seed 0 --report-to none "${ASSETS[@]}")
    python -u scripts/run_exp32_gen_unseen4.py train "${COMMON[@]}" --master-port 29742 --execute
    python -u scripts/run_exp32_gen_unseen4.py infer "${COMMON[@]}" --split query --execute
    python -u scripts/run_exp32_gen_unseen4.py metrics "${COMMON[@]}" --split query --execute
  done
done
' >> fst_outs/exp32_fs_gen_lr5e6_office_golden.nohup.out 2>&1 < /dev/null &
echo "exp32_fs_gen_lr5e6 office_golden PID=$!"
```

```bash
mkdir -p fst_outs
nohup bash -euo pipefail -c '
FAMILY=exp32_fs_gen_lr5e6
GPU=1
MAPS=(de_palacio de_vertigo)
SHOTS=(100 50 20 10)
ASSETS=(--asset-mode minimal)
# 全量资产：将上一行替换为 ASSETS=(--asset-mode full --data-dir /实际全量preprocessed_data路径)
for MAP in "${MAPS[@]}"; do
  for SHOT in "${SHOTS[@]}"; do
    COMMON=(--experiment "$FAMILY" --map "$MAP" --shots "$SHOT" --task all --test-gen-batch-size 32 --cuda-device "$GPU" --seed 42 --support-seed 0 --report-to none "${ASSETS[@]}")
    python -u scripts/run_exp32_gen_unseen4.py train "${COMMON[@]}" --master-port 29743 --execute
    python -u scripts/run_exp32_gen_unseen4.py infer "${COMMON[@]}" --split query --execute
    python -u scripts/run_exp32_gen_unseen4.py metrics "${COMMON[@]}" --split query --execute
  done
done
' >> fst_outs/exp32_fs_gen_lr5e6_palacio_vertigo.nohup.out 2>&1 < /dev/null &
echo "exp32_fs_gen_lr5e6 palacio_vertigo PID=$!"
```

**该family两队列全部完成并同步到同一服务器后，再单独执行四图聚合。** 不在单张地图结束时调用聚合。

```bash
bash -euo pipefail <<'BASH_EXP32_FS_GEN_LR5E6_AGGREGATE'
for SHOT in 100 50 20 10; do
  python scripts/run_exp32_gen_unseen4.py aggregate --experiment exp32_fs_gen_lr5e6 --shots "$SHOT" --split query --task all --test-gen-batch-size 32 --execute
done
BASH_EXP32_FS_GEN_LR5E6_AGGREGATE
```


##### exp37_fs_gen bs32

2026-11-13补充：bs32 zero-shot离散／连续及四图正式summary已齐，与原四档32份query及8份汇总构成同batch完整曲线。下方2026-11-11记录为历史起点。

**2026-11-11完成记录：原剩余队列已补齐，以下命令保留供复现，无需重跑。**

本机已核对 `exp37_fs_gen` 原有16个final400适配模型的batch32生成query：四图×四档shot×离散／连续共32/32项推理、32/32份逐图指标，以及100／50／20／10-shot各离散／连续8/8份正式`map-models`汇总。`cs_office / 50-shot`两项已完成并纳入正式汇总；没有新增训练、zero-shot batch32或Seen-retention。数值和逐图来源见[2026-11-11专题结果](CSGO_BENCHMARK_V2_EXP37_UNSEEN4.md#exp37-gen-bs32-results-20261111)。

**历史补跑起点（2026-11-11截图）：**

用户提供的远程进度截图显示：`exp37_fs_gen` 的四图 × 四档 shot × 离散／连续生成共 32 个 query 推理任务中，30 个已完成，仅 `cs_office / 50-shot` 的离散生成停在 `32/2000`，连续生成停在 `0/1280`。当时本机已同步的 batch 32 单图指标为30/32，缺失项与这两个推理任务一致。下表只记录补跑前的历史状态，现已全部完成。

| 剩余范围 | 当前推理进度 | 单图指标 | 后续操作 |
| --- | --- | --- | --- |
| `cs_office / 50-shot / discrete` | `32/2000` | 未见 | 重新推理该任务并评测 |
| `cs_office / 50-shot / continuous` | `0/1280` | 未见 | 推理该任务并评测 |
| 其余 15 个 map／shot 组合 | 30 个推理任务已完成 | 30 份指标已同步，覆盖数量符合预期 | 保留现有结果 |

补跑前本机尚未发现100／50／20／10-shot的 `infer_bs32/map_models/` 正式汇总；现8份均已同步。下列命令记录当时补齐office两项并依次生成四档shot离散／连续宏平均的操作。`aggregate` 会校验四图的现有结果，不启动模型推理或指标计算。

以下为当时的执行说明：先停止原 `cs_office / 50-shot` 任务，`GPU=3` 随 Slurm 设备分配调整。生成推理没有逐图跳过或断点续推功能，重执行离散推理会从第 1 张开始生成并覆盖已有的 32 张图片。保留原 `evaluation_config.yaml`、`evaluation_plan.json` 和 `inference_execution_plan.json`，由脚本校验同一 checkpoint、split、seed 和 batch 配置。该命令只进行 query 生成推理、评测及汇总，不包含训练、定位或 retention；当前已完成，无需执行。

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
FAMILY=exp37_fs_gen
GPU=3

# 仅补跑 cs_office / 50-shot；all 在 gen family 下包括离散和连续生成。
python scripts/run_exp37_unseen4.py infer \
    --experiment "$FAMILY" --map cs_office --shots 50 \
    --split query --task all --cuda-device "$GPU" \
    --test-loc-batch-size 16 --test-gen-batch-size 32 --execute

python scripts/run_exp37_unseen4.py metrics \
    --experiment "$FAMILY" --map cs_office --shots 50 \
    --split query --task all --cuda-device "$GPU" \
    --test-loc-batch-size 16 --test-gen-batch-size 32 --execute

# 每档 shot 汇总四张地图；复用已完成的单图指标。
for SHOTS in 100 50 20 10; do
    python scripts/run_exp37_unseen4.py aggregate \
        --experiment "$FAMILY" --shots "$SHOTS" --split query --task all \
        --test-loc-batch-size 16 --test-gen-batch-size 32 --execute
done
' >> fst_outs/exp37_unseen4_exp37_fs_gen_bs32_fs50_remaining.nohup.out 2>&1 < /dev/null &
```

查看补跑日志：

```bash
tail -f fst_outs/exp37_unseen4_exp37_fs_gen_bs32_fs50_remaining.nohup.out
```

目前query已为32/32个推理任务、32/32份单图指标；8份正式汇总已写入 `outputs_eval/benchmark_v2/exp37_fs_gen/shot_<N>/seed_0/infer_bs32/map_models/benchmark_v2_{discrete,continuous}_crossmap.json`。

**历史执行命令（保留记录，已完成无需重跑）**

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
FAMILY=exp37_fs_gen
MAPS=(de_golden de_palacio de_vertigo)
SHOTS=100
GPU=3
MASTER_PORT=29701
for MAP in "${MAPS[@]}"; do
    for SPLIT in query; do
        python scripts/run_exp37_unseen4.py infer --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split "$SPLIT" --task all --cuda-device "$GPU" --execute --test-loc-batch-size 16 --test-gen-batch-size 32
        python scripts/run_exp37_unseen4.py metrics --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split "$SPLIT" --task all --cuda-device "$GPU" --execute --test-loc-batch-size 16 --test-gen-batch-size 32
    done
done
python scripts/run_exp37_unseen4.py aggregate --experiment "$FAMILY" --shots "$SHOTS" --task all --execute --test-loc-batch-size 16 --test-gen-batch-size 32
' >> fst_outs/exp37_unseen4_exp37_fs_gen_bs32.nohup.out 2>&1 < /dev/null &
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
FAMILY=exp37_fs_gen
GPU=3
python scripts/run_exp37_unseen4.py infer \
    --experiment "$FAMILY" --map cs_office --shots 100 \
    --split query --task all --cuda-device "$GPU" \
    --test-loc-batch-size 16 --test-gen-batch-size 32 --execute
python scripts/run_exp37_unseen4.py metrics \
    --experiment "$FAMILY" --map cs_office --shots 100 \
    --split query --task all --cuda-device "$GPU" \
    --test-loc-batch-size 16 --test-gen-batch-size 32 --execute
python scripts/run_exp37_unseen4.py aggregate \
    --experiment "$FAMILY" --shots 100 --task all \
    --test-loc-batch-size 16 --test-gen-batch-size 32 --execute
' >> fst_outs/exp37_unseen4_exp37_fs_gen_bs32.nohup.out 2>&1 < /dev/null &
```

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
FAMILY=exp37_fs_gen
MAPS=(de_golden de_palacio de_vertigo)
SHOTS=50
GPU=3
MASTER_PORT=29702
for MAP in "${MAPS[@]}"; do
    for SPLIT in query; do
        python scripts/run_exp37_unseen4.py infer --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split "$SPLIT" --task all --cuda-device "$GPU" --execute --test-loc-batch-size 16 --test-gen-batch-size 32
        python scripts/run_exp37_unseen4.py metrics --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split "$SPLIT" --task all --cuda-device "$GPU" --execute --test-loc-batch-size 16 --test-gen-batch-size 32
    done
done
python scripts/run_exp37_unseen4.py aggregate --experiment "$FAMILY" --shots "$SHOTS" --task all --execute --test-loc-batch-size 16 --test-gen-batch-size 32
' >> fst_outs/exp37_unseen4_exp37_fs_gen_bs32_fs50.nohup.out 2>&1 < /dev/null &
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
FAMILY=exp37_fs_gen
GPU=3
python scripts/run_exp37_unseen4.py infer \
    --experiment "$FAMILY" --map cs_office --shots 50 \
    --split query --task all --cuda-device "$GPU" \
    --test-loc-batch-size 16 --test-gen-batch-size 32 --execute
python scripts/run_exp37_unseen4.py metrics \
    --experiment "$FAMILY" --map cs_office --shots 50 \
    --split query --task all --cuda-device "$GPU" \
    --test-loc-batch-size 16 --test-gen-batch-size 32 --execute
python scripts/run_exp37_unseen4.py aggregate \
    --experiment "$FAMILY" --shots 50 --task all \
    --test-loc-batch-size 16 --test-gen-batch-size 32 --execute
' >> fst_outs/exp37_unseen4_exp37_fs_gen_bs32_fs50.nohup.out 2>&1 < /dev/null &
```

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
FAMILY=exp37_fs_gen
MAPS=(de_golden de_palacio de_vertigo)
SHOTS=20
GPU=1
MASTER_PORT=29703
for MAP in "${MAPS[@]}"; do
    for SPLIT in query; do
        python scripts/run_exp37_unseen4.py infer --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split "$SPLIT" --task all --cuda-device "$GPU" --execute --test-loc-batch-size 16 --test-gen-batch-size 32
        python scripts/run_exp37_unseen4.py metrics --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split "$SPLIT" --task all --cuda-device "$GPU" --execute --test-loc-batch-size 16 --test-gen-batch-size 32
    done
done
python scripts/run_exp37_unseen4.py aggregate --experiment "$FAMILY" --shots "$SHOTS" --task all --execute --test-loc-batch-size 16 --test-gen-batch-size 32
' >> fst_outs/exp37_unseen4_exp37_fs_gen_bs32_fs20.nohup.out 2>&1 < /dev/null &
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
FAMILY=exp37_fs_gen
GPU=1
python scripts/run_exp37_unseen4.py infer \
    --experiment "$FAMILY" --map cs_office --shots 20 \
    --split query --task all --cuda-device "$GPU" \
    --test-loc-batch-size 16 --test-gen-batch-size 32 --execute
python scripts/run_exp37_unseen4.py metrics \
    --experiment "$FAMILY" --map cs_office --shots 20 \
    --split query --task all --cuda-device "$GPU" \
    --test-loc-batch-size 16 --test-gen-batch-size 32 --execute
python scripts/run_exp37_unseen4.py aggregate \
    --experiment "$FAMILY" --shots 20 --task all \
    --test-loc-batch-size 16 --test-gen-batch-size 32 --execute
' >> fst_outs/exp37_unseen4_exp37_fs_gen_bs32_fs20.nohup.out 2>&1 < /dev/null &
```

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
FAMILY=exp37_fs_gen
MAPS=(de_golden de_palacio de_vertigo)
SHOTS=10
GPU=1
MASTER_PORT=29704
for MAP in "${MAPS[@]}"; do
    for SPLIT in query; do
        python scripts/run_exp37_unseen4.py infer --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split "$SPLIT" --task all --cuda-device "$GPU" --execute --test-loc-batch-size 16 --test-gen-batch-size 32
        python scripts/run_exp37_unseen4.py metrics --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split "$SPLIT" --task all --cuda-device "$GPU" --execute --test-loc-batch-size 16 --test-gen-batch-size 32
    done
done
python scripts/run_exp37_unseen4.py aggregate --experiment "$FAMILY" --shots "$SHOTS" --task all --execute --test-loc-batch-size 16 --test-gen-batch-size 32
' >> fst_outs/exp37_unseen4_exp37_fs_gen_bs32_fs10.nohup.out 2>&1 < /dev/null &
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
FAMILY=exp37_fs_gen
GPU=1
python scripts/run_exp37_unseen4.py infer \
    --experiment "$FAMILY" --map cs_office --shots 10 \
    --split query --task all --cuda-device "$GPU" \
    --test-loc-batch-size 16 --test-gen-batch-size 32 --execute
python scripts/run_exp37_unseen4.py metrics \
    --experiment "$FAMILY" --map cs_office --shots 10 \
    --split query --task all --cuda-device "$GPU" \
    --test-loc-batch-size 16 --test-gen-batch-size 32 --execute
python scripts/run_exp37_unseen4.py aggregate \
    --experiment "$FAMILY" --shots 10 --task all \
    --test-loc-batch-size 16 --test-gen-batch-size 32 --execute
' >> fst_outs/exp37_unseen4_exp37_fs_gen_bs32_fs10.nohup.out 2>&1 < /dev/null &
```

##### exp37_fs_gen exp37_fs_loc

2026-11-13补充：loc的zero-shot bs16及四图×四shot共16份定位query、4份正式四图汇总均完成。原16个final400模型复用；旧bs1 query与已有bs1 retention保留。以下bs16补跑及聚合命令保留复现，无需再执行已完成任务。

```bash
# 默认loc bs16 gen bs32 重新推理评测
nohup bash -c '
set -euo pipefail
GPU=1
ARGS=(--experiment exp37_fs_loc --map cs_office --split query --task loc --test-loc-batch-size 16 --cuda-device "$GPU" --execute)

for SHOTS in 100 50 20 10; do
    python scripts/run_exp37_unseen4.py infer "${ARGS[@]}" --shots "$SHOTS"
    python scripts/run_exp37_unseen4.py metrics "${ARGS[@]}" --shots "$SHOTS"
done
' >> fst_outs/exp37_fs_loc_cs_office_bs16.nohup.out 2>&1 < /dev/null &

nohup bash -c '
set -euo pipefail
GPU=1
ARGS=(--experiment exp37_fs_loc --map de_golden --split query --task loc --test-loc-batch-size 16 --cuda-device "$GPU" --execute)

for SHOTS in 100 50 20 10; do
    python scripts/run_exp37_unseen4.py infer "${ARGS[@]}" --shots "$SHOTS"
    python scripts/run_exp37_unseen4.py metrics "${ARGS[@]}" --shots "$SHOTS"
done
' >> fst_outs/exp37_fs_loc_de_golden_bs16.nohup.out 2>&1 < /dev/null &

nohup bash -c '
set -euo pipefail
GPU=3
ARGS=(--experiment exp37_fs_loc --map de_palacio --split query --task loc --test-loc-batch-size 16 --cuda-device "$GPU" --execute)

for SHOTS in 100 50 20 10; do
    python scripts/run_exp37_unseen4.py infer "${ARGS[@]}" --shots "$SHOTS"
    python scripts/run_exp37_unseen4.py metrics "${ARGS[@]}" --shots "$SHOTS"
done
' >> fst_outs/exp37_fs_loc_de_palacio_bs16.nohup.out 2>&1 < /dev/null &

nohup bash -c '
set -euo pipefail
GPU=3
ARGS=(--experiment exp37_fs_loc --map de_vertigo --split query --task loc --test-loc-batch-size 16 --cuda-device "$GPU" --execute)

for SHOTS in 100 50 20 10; do
    python scripts/run_exp37_unseen4.py infer "${ARGS[@]}" --shots "$SHOTS"
    python scripts/run_exp37_unseen4.py metrics "${ARGS[@]}" --shots "$SHOTS"
done
' >> fst_outs/exp37_fs_loc_de_vertigo_bs16.nohup.out 2>&1 < /dev/null &


python scripts/run_exp37_unseen4.py aggregate --experiment exp37_fs_loc --shots 100 --task loc --test-loc-batch-size 16 --execute
python scripts/run_exp37_unseen4.py aggregate --experiment exp37_fs_loc --shots 50 --task loc --test-loc-batch-size 16 --execute
python scripts/run_exp37_unseen4.py aggregate --experiment exp37_fs_loc --shots 20 --task loc --test-loc-batch-size 16 --execute
python scripts/run_exp37_unseen4.py aggregate --experiment exp37_fs_loc --shots 10 --task loc --test-loc-batch-size 16 --execute
```

<!-- FAMILIES=(exp37_fs_gen exp37_fs_loc exp37_fs_joint exp37_fs_both exp37_fs_both_b1) -->
<!-- MAPS=(cs_office de_golden de_palacio de_vertigo) -->
<!-- for SPLIT in query; do -->

<!-- python scripts/run_exp37_unseen4.py infer --experiment exp37_fs_gen --map cs_office --shots 100 --split query --task all --cuda-device 1 --execute
python scripts/run_exp37_unseen4.py metrics --experiment exp37_fs_gen --map cs_office --shots 100 --split query --task all --cuda-device 1 --execute -->
```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail

FAMILY=exp37_fs_gen
MAPS=(de_golden de_palacio de_vertigo)
SHOTS=100
GPU=1
MASTER_PORT=29700
for MAP in "${MAPS[@]}"; do
    python scripts/run_exp37_unseen4.py train --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --cuda-device "$GPU" --master-port "$MASTER_PORT" --asset-mode minimal --execute
    for SPLIT in query; do
        python scripts/run_exp37_unseen4.py infer --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split "$SPLIT" --task all --cuda-device "$GPU" --execute
        python scripts/run_exp37_unseen4.py metrics --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split "$SPLIT" --task all --cuda-device "$GPU" --execute
    done
done
python scripts/run_exp37_unseen4.py aggregate --experiment "$FAMILY" --shots "$SHOTS" --task all --execute
' >> fst_outs/exp37_unseen4_exp37_fs_gen.nohup.out 2>&1 < /dev/null &
```

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
FAMILY=exp37_fs_loc
MAPS=(de_vertigo)
SHOTS=100
GPU=3
MASTER_PORT=29701
for MAP in "${MAPS[@]}"; do
    python scripts/run_exp37_unseen4.py train --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --cuda-device "$GPU" --master-port "$MASTER_PORT" --asset-mode minimal --execute
    for SPLIT in query; do
        python scripts/run_exp37_unseen4.py infer --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split "$SPLIT" --task all --cuda-device "$GPU" --execute
        python scripts/run_exp37_unseen4.py metrics --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split "$SPLIT" --task all --cuda-device "$GPU" --execute
    done
done
python scripts/run_exp37_unseen4.py aggregate --experiment "$FAMILY" --shots "$SHOTS" --task all --execute
' >> fst_outs/exp37_unseen4_exp37_fs_loc.nohup.out 2>&1 < /dev/null &
```

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
FAMILY=exp37_fs_gen
MAPS=(de_golden de_palacio de_vertigo)
SHOTS=50
GPU=1
MASTER_PORT=29702
for MAP in "${MAPS[@]}"; do
    python scripts/run_exp37_unseen4.py train --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --cuda-device "$GPU" --master-port "$MASTER_PORT" --asset-mode minimal --execute
    for SPLIT in query; do
        python scripts/run_exp37_unseen4.py infer --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split "$SPLIT" --task all --cuda-device "$GPU" --execute
        python scripts/run_exp37_unseen4.py metrics --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split "$SPLIT" --task all --cuda-device "$GPU" --execute
    done
done
python scripts/run_exp37_unseen4.py aggregate --experiment "$FAMILY" --shots "$SHOTS" --task all --execute
' >> fst_outs/exp37_unseen4_exp37_fs_gen_fs50.nohup.out 2>&1 < /dev/null &
```

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
FAMILY=exp37_fs_loc
MAPS=(de_vertigo)
SHOTS=50
GPU=3
MASTER_PORT=29703
for MAP in "${MAPS[@]}"; do
    python scripts/run_exp37_unseen4.py train --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --cuda-device "$GPU" --master-port "$MASTER_PORT" --asset-mode minimal --execute
    for SPLIT in query; do
        python scripts/run_exp37_unseen4.py infer --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split "$SPLIT" --task all --cuda-device "$GPU" --execute
        python scripts/run_exp37_unseen4.py metrics --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split "$SPLIT" --task all --cuda-device "$GPU" --execute
    done
done
python scripts/run_exp37_unseen4.py aggregate --experiment "$FAMILY" --shots "$SHOTS" --task all --execute
' >> fst_outs/exp37_unseen4_exp37_fs_loc_fs50.nohup.out 2>&1 < /dev/null &
```

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
FAMILY=exp37_fs_gen
MAPS=(de_golden de_palacio de_vertigo)
SHOTS=20
GPU=1
MASTER_PORT=29704
for MAP in "${MAPS[@]}"; do
    python scripts/run_exp37_unseen4.py train --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --cuda-device "$GPU" --master-port "$MASTER_PORT" --asset-mode minimal --execute
    for SPLIT in query; do
        python scripts/run_exp37_unseen4.py infer --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split "$SPLIT" --task all --cuda-device "$GPU" --execute
        python scripts/run_exp37_unseen4.py metrics --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split "$SPLIT" --task all --cuda-device "$GPU" --execute
    done
done
python scripts/run_exp37_unseen4.py aggregate --experiment "$FAMILY" --shots "$SHOTS" --task all --execute
' >> fst_outs/exp37_unseen4_exp37_fs_gen_fs20.nohup.out 2>&1 < /dev/null &
```

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
FAMILY=exp37_fs_loc
MAPS=(de_vertigo)
SHOTS=20
GPU=3
MASTER_PORT=29705
for MAP in "${MAPS[@]}"; do
    python scripts/run_exp37_unseen4.py train --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --cuda-device "$GPU" --master-port "$MASTER_PORT" --asset-mode minimal --execute
    for SPLIT in query; do
        python scripts/run_exp37_unseen4.py infer --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split "$SPLIT" --task all --cuda-device "$GPU" --execute
        python scripts/run_exp37_unseen4.py metrics --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split "$SPLIT" --task all --cuda-device "$GPU" --execute
    done
done
python scripts/run_exp37_unseen4.py aggregate --experiment "$FAMILY" --shots "$SHOTS" --task all --execute
' >> fst_outs/exp37_unseen4_exp37_fs_loc_fs20.nohup.out 2>&1 < /dev/null &
```

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
FAMILY=exp37_fs_gen
MAPS=(de_golden de_palacio de_vertigo)
SHOTS=10
GPU=1
MASTER_PORT=29706
for MAP in "${MAPS[@]}"; do
    python scripts/run_exp37_unseen4.py train --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --cuda-device "$GPU" --master-port "$MASTER_PORT" --asset-mode minimal --execute
    for SPLIT in query; do
        python scripts/run_exp37_unseen4.py infer --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split "$SPLIT" --task all --cuda-device "$GPU" --execute
        python scripts/run_exp37_unseen4.py metrics --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split "$SPLIT" --task all --cuda-device "$GPU" --execute
    done
done
python scripts/run_exp37_unseen4.py aggregate --experiment "$FAMILY" --shots "$SHOTS" --task all --execute
' >> fst_outs/exp37_unseen4_exp37_fs_gen_fs10.nohup.out 2>&1 < /dev/null &
```

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
FAMILY=exp37_fs_loc
MAPS=(de_vertigo)
SHOTS=10
GPU=3
MASTER_PORT=29707
for MAP in "${MAPS[@]}"; do
    python scripts/run_exp37_unseen4.py train --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --cuda-device "$GPU" --master-port "$MASTER_PORT" --asset-mode minimal --execute
    for SPLIT in query; do
        python scripts/run_exp37_unseen4.py infer --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split "$SPLIT" --task all --cuda-device "$GPU" --execute
        python scripts/run_exp37_unseen4.py metrics --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split "$SPLIT" --task all --cuda-device "$GPU" --execute
    done
done
python scripts/run_exp37_unseen4.py aggregate --experiment "$FAMILY" --shots "$SHOTS" --task all --execute
' >> fst_outs/exp37_unseen4_exp37_fs_loc_fs10.nohup.out 2>&1 < /dev/null &
```

同family同shot四图全部完成后，再执行下面的 `map-models` 宏平均。retention在每个模型内覆盖全Seen10，不跨四个模型伪装单模型结果。

```bash
python scripts/run_exp37_unseen4.py aggregate --experiment exp37_fs_both --shots 100 --task all --execute
```

##### exp37_fs_joint

2026-11-13补充：joint的zero-shot定位bs16、离散／连续生成bs32及四图汇总均已补齐，现与原四档48份query、12份正式汇总构成同batch完整曲线。下方2026-11-12及更早记录按历史时点保留。

2026-11-12完成：四图×四档16个final400模型均为400/400；定位／离散／连续各16份逐图query指标共48份，四档×三任务12份正式汇总均已同步。来源为`exp37_s2@6000`；few-shot定位`infer_bs16`、生成`infer_bs32`。Seen-retention暂停。下方2026-11-11截图与各GPU、日志名的续跑命令保留为历史复现记录，已完成任务无需再运行。数值见[总表](csgo_benchmark_v2_experiments_results.md#exp37-unseen4-results-20261103)，逐图与正式汇总见[专题](CSGO_BENCHMARK_V2_EXP37_UNSEEN4.md#exp37-joint-results-20261112)。

2026-11-11 截图状态（仅作为本续跑命令的起点，非本机重新核验）：

| shot | `cs_office` 训练 | `cs_office` query | 其余三图 |
| ---: | --- | --- | --- |
| 100 / 50 / 20 | final400 已完成 | 三任务推理与指标待做 | 训练、query 推理与指标待做 |
| 10 | final400 已完成 | 三任务推理已完成、定位指标已完成；离散与连续生成指标待做 | 训练、query 推理与指标待做 |

以下四段是2026-11-11历史续跑队列，现仅供复现：先补 `cs_office`，再串行处理 `de_golden`、`de_palacio`、`de_vertigo`，最后以相同推理批量对四图 `aggregate --task all`。Seen-retention 已暂停，不在队列中。仅在该 shot 原队列已停止后启动对应续跑段；这是基于上述截图的续跑清单，不是可自动识别任意断点的通用恢复脚本。默认 GPU 1 用于 100/10、GPU 3 用于 50/20，会争用设备；按实际空闲资源调整 GPU，或依次运行，并确认端口可用。命令只供执行，本文档更新未启动实验。

```bash
# 67单独训练三个未训练地图
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
FAMILY=exp37_fs_joint
SHOTS=100
GPU=0
MASTER_PORT=29708
for MAP in de_golden de_palacio de_vertigo; do
    python scripts/run_exp37_unseen4.py train --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --cuda-device "$GPU" --master-port "$MASTER_PORT" --asset-mode minimal --execute
    python scripts/run_exp37_unseen4.py infer --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split query --test-loc-batch-size 16 --test-gen-batch-size 32 --task all --cuda-device "$GPU" --execute
    python scripts/run_exp37_unseen4.py metrics --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split query --test-loc-batch-size 16 --test-gen-batch-size 32 --task all --cuda-device "$GPU" --execute
done
' >> fst_outs/exp37_unseen4_exp37_fs_joint.nohup.out 2>&1 < /dev/null &
# fst 只推理已训练完成的office
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
FAMILY=exp37_fs_joint
SHOTS=100
GPU=1
MASTER_PORT=29708
MAP=cs_office
python scripts/run_exp37_unseen4.py infer --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split query --test-loc-batch-size 16 --test-gen-batch-size 32 --task all --cuda-device "$GPU" --execute
python scripts/run_exp37_unseen4.py metrics --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split query --test-loc-batch-size 16 --test-gen-batch-size 32 --task all --cuda-device "$GPU" --execute
' >> fst_outs/exp37_unseen4_exp37_fs_joint.nohup.out 2>&1 < /dev/null &
# 同步完结果后在一台机器上聚合所有跨地图结果
python scripts/run_exp37_unseen4.py aggregate --experiment exp37_fs_joint --shots 100 --test-loc-batch-size 16 --test-gen-batch-size 32 --task all --execute
```

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
FAMILY=exp37_fs_joint
SHOTS=50
GPU=0
MASTER_PORT=29709
for MAP in de_golden de_palacio de_vertigo; do
    python scripts/run_exp37_unseen4.py train --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --cuda-device "$GPU" --master-port "$MASTER_PORT" --asset-mode minimal --execute
    python scripts/run_exp37_unseen4.py infer --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split query --test-loc-batch-size 16 --test-gen-batch-size 32 --task all --cuda-device "$GPU" --execute
    python scripts/run_exp37_unseen4.py metrics --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split query --test-loc-batch-size 16 --test-gen-batch-size 32 --task all --cuda-device "$GPU" --execute
done
' >> fst_outs/exp37_unseen4_exp37_fs_joint_fs50.nohup.out 2>&1 < /dev/null &

mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
FAMILY=exp37_fs_joint
SHOTS=50
GPU=0
MASTER_PORT=29709
MAP=cs_office
python scripts/run_exp37_unseen4.py infer --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split query --test-loc-batch-size 16 --test-gen-batch-size 32 --task all --cuda-device "$GPU" --execute
python scripts/run_exp37_unseen4.py metrics --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split query --test-loc-batch-size 16 --test-gen-batch-size 32 --task all --cuda-device "$GPU" --execute
' >> fst_outs/exp37_unseen4_exp37_fs_joint_fs50.nohup.out 2>&1 < /dev/null &

python scripts/run_exp37_unseen4.py aggregate --experiment exp37_fs_joint --shots 50 --test-loc-batch-size 16 --test-gen-batch-size 32 --task all --execute
```

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
FAMILY=exp37_fs_joint
SHOTS=20
GPU=3
MASTER_PORT=29710
MAP=cs_office
python scripts/run_exp37_unseen4.py infer --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split query --test-loc-batch-size 16 --test-gen-batch-size 32 --task all --cuda-device "$GPU" --execute
python scripts/run_exp37_unseen4.py metrics --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split query --test-loc-batch-size 16 --test-gen-batch-size 32 --task all --cuda-device "$GPU" --execute
for MAP in de_golden de_palacio de_vertigo; do
    python scripts/run_exp37_unseen4.py train --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --cuda-device "$GPU" --master-port "$MASTER_PORT" --asset-mode minimal --execute
    python scripts/run_exp37_unseen4.py infer --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split query --test-loc-batch-size 16 --test-gen-batch-size 32 --task all --cuda-device "$GPU" --execute
    python scripts/run_exp37_unseen4.py metrics --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split query --test-loc-batch-size 16 --test-gen-batch-size 32 --task all --cuda-device "$GPU" --execute
done
python scripts/run_exp37_unseen4.py aggregate --experiment "$FAMILY" --shots "$SHOTS" --test-loc-batch-size 16 --test-gen-batch-size 32 --task all --execute
' >> fst_outs/exp37_unseen4_exp37_fs_joint_fs20.nohup.out 2>&1 < /dev/null &
```

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
FAMILY=exp37_fs_joint
SHOTS=10
GPU=1
MASTER_PORT=29711
MAP=cs_office
python scripts/run_exp37_unseen4.py metrics --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split query --test-loc-batch-size 16 --test-gen-batch-size 32 --task all --cuda-device "$GPU" --execute
for MAP in de_golden de_palacio de_vertigo; do
    python scripts/run_exp37_unseen4.py train --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --cuda-device "$GPU" --master-port "$MASTER_PORT" --asset-mode minimal --execute
    python scripts/run_exp37_unseen4.py infer --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split query --test-loc-batch-size 16 --test-gen-batch-size 32 --task all --cuda-device "$GPU" --execute
    python scripts/run_exp37_unseen4.py metrics --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split query --test-loc-batch-size 16 --test-gen-batch-size 32 --task all --cuda-device "$GPU" --execute
done
python scripts/run_exp37_unseen4.py aggregate --experiment "$FAMILY" --shots "$SHOTS" --test-loc-batch-size 16 --test-gen-batch-size 32 --task all --execute
' >> fst_outs/exp37_unseen4_exp37_fs_joint_fs10.nohup.out 2>&1 < /dev/null &
```



##### exp37_fs_both

2026-11-13补充：20／10-shot三类共6份正式汇总已同步，both四档12份正式汇总齐全，并与原48份逐图指标一致；zero-shot三项与few-shot均为loc16／gen32。下方2026-11-09缺少正式汇总的说明为历史记录。

2026-11-09 本机已核验四图四档16个final400训练终点与48份query指标，query无缺失；10／20-shot正式汇总JSON尚未同步，macro已由单图复算。下列命令为保留的手动复现记录，状态与源JSON见[专题](CSGO_BENCHMARK_V2_EXP37_UNSEEN4.md#exp37-both-results-20261109)及[分析](CSGO_BENCHMARK_V2_EXP37_UNSEEN4.md#exp37-both-analysis-20261109)。

```bash
python scripts/run_exp37_unseen4.py infer --experiment "$FAMILY" --map cs_office --shots "$SHOTS" --split query --test-loc-batch-size 16 --test-gen-batch-size 32 --task all --cuda-device "$GPU" --execute
python scripts/run_exp37_unseen4.py metrics --experiment "$FAMILY" --map cs_office --shots "$SHOTS" --split query --test-loc-batch-size 16 --test-gen-batch-size 32 --task all --cuda-device "$GPU" --execute

mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
FAMILY=exp37_fs_both
MAPS=(de_golden de_palacio de_vertigo)
SHOTS=100
GPU=1
MASTER_PORT=29712
for MAP in "${MAPS[@]}"; do
    python scripts/run_exp37_unseen4.py train --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --cuda-device "$GPU" --master-port "$MASTER_PORT" --asset-mode minimal --execute
    for SPLIT in query; do
        python scripts/run_exp37_unseen4.py infer --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split "$SPLIT" --test-loc-batch-size 16 --test-gen-batch-size 32 --task all --cuda-device "$GPU" --execute
        python scripts/run_exp37_unseen4.py metrics --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split "$SPLIT" --test-loc-batch-size 16 --test-gen-batch-size 32 --task all --cuda-device "$GPU" --execute
    done
done
python scripts/run_exp37_unseen4.py aggregate --experiment "$FAMILY" --shots "$SHOTS" --test-loc-batch-size 16 --test-gen-batch-size 32 --task all --execute
' >> fst_outs/exp37_unseen4_exp37_fs_both.nohup.out 2>&1 < /dev/null &
```

```bash
python scripts/run_exp37_unseen4.py infer --experiment "$FAMILY" --map cs_office --shots "$SHOTS" --split query --test-loc-batch-size 16 --test-gen-batch-size 32 --task all --cuda-device "$GPU" --execute
python scripts/run_exp37_unseen4.py metrics --experiment "$FAMILY" --map cs_office --shots "$SHOTS" --split query --test-loc-batch-size 16 --test-gen-batch-size 32 --task all --cuda-device "$GPU" --execute

mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
FAMILY=exp37_fs_both
MAPS=(de_golden de_palacio de_vertigo)
SHOTS=50
GPU=3
MASTER_PORT=29713
for MAP in "${MAPS[@]}"; do
    python scripts/run_exp37_unseen4.py train --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --cuda-device "$GPU" --master-port "$MASTER_PORT" --asset-mode minimal --execute
    for SPLIT in query; do
        python scripts/run_exp37_unseen4.py infer --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split "$SPLIT" --test-loc-batch-size 16 --test-gen-batch-size 32 --task all --cuda-device "$GPU" --execute
        python scripts/run_exp37_unseen4.py metrics --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split "$SPLIT" --test-loc-batch-size 16 --test-gen-batch-size 32 --task all --cuda-device "$GPU" --execute
    done
done
python scripts/run_exp37_unseen4.py aggregate --experiment "$FAMILY" --shots "$SHOTS" --test-loc-batch-size 16 --test-gen-batch-size 32 --task all --execute
' >> fst_outs/exp37_unseen4_exp37_fs_both_fs50.nohup.out 2>&1 < /dev/null &
```

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
FAMILY=exp37_fs_both
MAPS=(cs_office de_golden de_palacio de_vertigo)
SHOTS=20
GPU=0
MASTER_PORT=29714
for MAP in "${MAPS[@]}"; do
    python scripts/run_exp37_unseen4.py train --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --cuda-device "$GPU" --master-port "$MASTER_PORT" --asset-mode minimal --execute
    for SPLIT in query; do
        python scripts/run_exp37_unseen4.py infer --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split "$SPLIT" --test-loc-batch-size 16 --test-gen-batch-size 32 --task all --cuda-device "$GPU" --execute
        python scripts/run_exp37_unseen4.py metrics --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split "$SPLIT" --test-loc-batch-size 16 --test-gen-batch-size 32 --task all --cuda-device "$GPU" --execute
    done
done
python scripts/run_exp37_unseen4.py aggregate --experiment "$FAMILY" --shots "$SHOTS" --test-loc-batch-size 16 --test-gen-batch-size 32 --task all --execute
' >> fst_outs/exp37_unseen4_exp37_fs_both_fs20.nohup.out 2>&1 < /dev/null &
```

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
FAMILY=exp37_fs_both
MAPS=(cs_office de_golden de_palacio de_vertigo)
SHOTS=10
GPU=1
MASTER_PORT=29715
for MAP in "${MAPS[@]}"; do
    python scripts/run_exp37_unseen4.py train --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --cuda-device "$GPU" --master-port "$MASTER_PORT" --asset-mode minimal --execute
    for SPLIT in query; do
        python scripts/run_exp37_unseen4.py infer --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split "$SPLIT" --test-loc-batch-size 16 --test-gen-batch-size 32 --task all --cuda-device "$GPU" --execute
        python scripts/run_exp37_unseen4.py metrics --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split "$SPLIT" --test-loc-batch-size 16 --test-gen-batch-size 32 --task all --cuda-device "$GPU" --execute
    done
done
python scripts/run_exp37_unseen4.py aggregate --experiment "$FAMILY" --shots "$SHOTS" --test-loc-batch-size 16 --test-gen-batch-size 32 --task all --execute
' >> fst_outs/exp37_unseen4_exp37_fs_both_fs10.nohup.out 2>&1 < /dev/null &
```






#### 可选：顺序执行全部80个适配点

先完成zero-shot；此段依次100→50→20→10，每个shot依次完成所有family，训练和评测均串行。不与单点模板重复执行同一训练；入口拒绝覆盖已有训练目录。失败后整个队列停止，需要手动定位未完成步骤；不自动跳过缺失父模型。剩余Seen-retention已暂停，本模板只运行query；nohup不能延长Slurm资源配额。

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
GPU=0
MASTER_PORT=29712
FAMILIES=(exp37_fs_gen exp37_fs_loc exp37_fs_joint exp37_fs_both exp37_fs_both_b1)
MAPS=(cs_office de_golden de_palacio de_vertigo)
for SHOTS in 100 50 20 10; do
  for FAMILY in "${FAMILIES[@]}"; do
    for MAP in "${MAPS[@]}"; do
      python scripts/run_exp37_unseen4.py train --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --cuda-device "$GPU" --master-port "$MASTER_PORT" --asset-mode minimal --execute
      for SPLIT in query; do
        python scripts/run_exp37_unseen4.py infer --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split "$SPLIT" --task all --cuda-device "$GPU" --execute
        python scripts/run_exp37_unseen4.py metrics --experiment "$FAMILY" --map "$MAP" --shots "$SHOTS" --split "$SPLIT" --task all --cuda-device "$GPU" --execute
      done
    done
    python scripts/run_exp37_unseen4.py aggregate --experiment "$FAMILY" --shots "$SHOTS" --task all --execute
  done
done
' >> fst_outs/exp37_unseen4_fewshot.nohup.out 2>&1 < /dev/null &
```

#### 训练已完成，只补缺失推理／指标

不再执行train，不传Seen的 `--checkpoint-step`，本入口固定本次根目录final400。下例只补连续生成；`--task loc`只定位，`--task gen`只离散生成，`--task gen_continuous`只连续生成。若推理已完整，只执行metrics；infer不承诺逐图片断点续跑。若训练本身中断，需人工保留/归档不完整输出目录后从同一Seen来源重跑该400步适配点。

```bash
python scripts/run_exp37_unseen4.py infer --experiment exp37_fs_both --map cs_office --shots 100 --split query --task gen_continuous --cuda-device 0 --execute
python scripts/run_exp37_unseen4.py metrics --experiment exp37_fs_both --map cs_office --shots 100 --split query --task gen_continuous --cuda-device 0 --execute
```

query/continuous只报告，不用于调参或早停。记录逐图checkpoint身份与四图macro，数值填入[新结果专区](csgo_benchmark_v2_experiments_results.md#exp37-unseen4-results-20261103)。本节存在不表示任何实验已经运行。




<a id="exp37-batched-inference-20261106"></a>

## exp37 Seen-10／Unseen-4 批量推理（仅手动执行）

推理新增 `--test-loc-batch-size`（默认32）和 `--test-gen-batch-size`（默认16）。分别控制同时推理的样本数，适用于 `infer/metrics`，Unseen四图 `aggregate` 也接受同一参数来选择结果。训练有效batch、步数、seed、来源权重和指标计算器自身的batch不变。旧3maps及历史benchmark runner显式使用batch=1以保持原结果路径；本节针对exp37入口。

B>1结果在原seed目录后增加 `infer_bs{B}`：定位直接写在其中，生成再分为 `discrete/continuous`。B=1保留原路径和单样本模式。批量不同的结果隔离保存；不能用batch16的metrics去评batch1或batch8的图片。当前GPU已被既有任务占用，此次仅完成CPU回归，真实权重的小批数值、32／16显存和加速比例仍待验证。出现OOM会退出，不自动缩小batch；显式降低相应参数会写入另一个目录。同一infer重跑会重算该任务，不会自动跳过已生成图片。

生成推理的既存加载流程会在注入LoRA后保留部分Dropout为training模式（当前PEFT小模型CPU实测确认）。本次不自动改变该模式；B>1清单记录active Dropout模块。初始噪声仍按旧顺序抽取，但Dropout mask会随batch改变，输出差异不能只归因于浮点误差。因此新旧结果分目录保存，新对比固定相同batch；统一关闭Dropout应作为独立的推理协议修正评估。

### Seen-10：最终checkpoint上的test

以下六条命令均针对 **`exp37`**，`--checkpoint-step final` 由runner核对实际完成step（当前为19550）。定位batch=32，离散／连续生成batch=16；默认使用GPU 0，需要时逐条修改 `--cuda-devices`。每个评测命令读取与对应推理相同batch的结果目录。若只补旧单样本结果的评测，将该条metrics命令的batch参数改为1。

`--task localization`只定位；`--task gen`只离散生成；`--task gen_continuous`只连续生成，后者仅支持test。原 `--task generation`仍同时执行离散和连续生成，`--task all`仍按模型支持的任务全部执行。

1. 定位推理（同时计算定位指标）：

```bash
python scripts/run_exp37_seen10.py infer --experiment exp37 --checkpoint-step final --split test --task localization --test-loc-batch-size 32 --cuda-devices 0 --execute
```

2. 定位评测（校验推理已产出的定位摘要，不重复推理或计算）：

```bash
python scripts/run_exp37_seen10.py metrics --experiment exp37 --checkpoint-step final --split test --task localization --test-loc-batch-size 32 --cuda-devices 0 --execute
```

3. 离散生成推理：

```bash
python scripts/run_exp37_seen10.py infer --experiment exp37 --checkpoint-step final --split test --task gen --test-gen-batch-size 64 --cuda-devices 0 --execute &&
python scripts/run_exp37_seen10.py metrics --experiment exp37 --checkpoint-step final --split test --task gen --test-gen-batch-size 64 --cuda-devices 0 --execute
```

4. 离散生成评测（含十图汇总）：

```bash
python scripts/run_exp37_seen10.py metrics --experiment exp37 --checkpoint-step final --split test --task gen --test-gen-batch-size 16 --cuda-devices 0 --execute
```

5. 连续生成推理：

```bash
python scripts/run_exp37_seen10.py infer --experiment exp37 --checkpoint-step final --split test --task gen_continuous --test-gen-batch-size 64 --cuda-devices 1 --execute &&
python scripts/run_exp37_seen10.py metrics --experiment exp37 --checkpoint-step final --split test --task gen_continuous --test-gen-batch-size 64 --cuda-devices 1 --execute
```

6. 连续生成评测（含十图汇总）：

```bash
python scripts/run_exp37_seen10.py metrics --experiment exp37 --checkpoint-step final --split test --task gen_continuous --test-gen-batch-size 16 --cuda-devices 0 --execute
```

三个任务可分别补跑，各自先infer、后metrics；已完成对应推理时只执行该项metrics即可。未在本次文档更新中执行上述命令。

### Unseen-4：定位＋单张地图，不补retention

下例要求对应400步训练已完成。更换 `MAP` 和 `SHOTS` 即可选择其他单点；没有训练完成时仍按原训练模板训练，不能用infer代替train。`metrics`对定位仅校验已有定位摘要。

```bash
MAP=de_palacio
SHOTS=100
GPU=0
python scripts/run_exp37_unseen4.py infer --experiment exp37_fs_loc --map "$MAP" --shots "$SHOTS" --split query --task loc --test-loc-batch-size 32 --cuda-device "$GPU" --execute
python scripts/run_exp37_unseen4.py metrics --experiment exp37_fs_loc --map "$MAP" --shots "$SHOTS" --split query --task loc --test-loc-batch-size 32 --cuda-device "$GPU" --execute
```

### Unseen-4：生成＋单张地图，不补retention

`exp37_fs_gen --task all`只执行离散和连续生成。若只缺其中一项，将task改为 `gen` 或 `gen_continuous`。例如显存不足将16改为8时，infer和metrics两行均须修改。

```bash
MAP=de_golden
SHOTS=100
GPU=0
python scripts/run_exp37_unseen4.py infer --experiment exp37_fs_gen --map "$MAP" --shots "$SHOTS" --split query --task all --test-gen-batch-size 16 --cuda-device "$GPU" --execute
python scripts/run_exp37_unseen4.py metrics --experiment exp37_fs_gen --map "$MAP" --shots "$SHOTS" --split query --task all --test-gen-batch-size 16 --cuda-device "$GPU" --execute
```

四张地图在同一shot、同一批量下全部完成对应query后，再分别聚合。下面两个命令独立执行；某family尚未完成四图时不要执行它的aggregate。

```bash
python scripts/run_exp37_unseen4.py aggregate --experiment exp37_fs_loc --shots 100 --task loc --test-loc-batch-size 32 --execute
python scripts/run_exp37_unseen4.py aggregate --experiment exp37_fs_gen --shots 100 --task all --test-gen-batch-size 16 --execute
```

### 已完成的旧batch=1结果：只补指标或汇总

旧结果不需要因为新增功能全部重跑。以下示例显式读取旧目录；删除 `--execute` 可先查看解析后的命令，不写文件、不启动评测。若某张地图尚未完成旧推理，应选择继续batch1补齐该组，或为整组四图使用新的相同batch重跑，不能混合汇总。

```bash
python scripts/run_exp37_unseen4.py metrics --experiment exp37_fs_gen --map cs_office --shots 100 --split query --task all --test-gen-batch-size 1 --cuda-device 0 --execute
python scripts/run_exp37_unseen4.py aggregate --experiment exp37_fs_gen --shots 100 --task all --test-gen-batch-size 1 --execute
python scripts/run_exp37_seen10.py metrics --experiment exp37_s2 --checkpoint-step final --split test --task all --test-loc-batch-size 1 --test-gen-batch-size 1 --cuda-devices 0 --execute
```

执行日志按batch显示进度，同时显示已完成样本数；结束时报告samples/s与CUDA peak allocated显存。`inference_manifest.json`在B>1记录实际batch、样本顺序哈希和噪声策略，配合独立的 `evaluation_config.yaml` 防止误用结果。连续生成仍逐帧独立条件生成，不增加历史帧输入，不改变64帧clip或FVD窗口。未执行训练、完整推理或指标计算。
批量推理功能初次验收：55项相关CPU回归全部通过，18个改动Python文件语法检查通过，当时新增的5段bash命令通过bash -n；record.md保留CRLF。真实权重的GPU数值、默认batch显存和吞吐未验证。

<a id="exp38-seen10-20261107"></a>

## exp38 Seen-10：S2 joint／both（手动执行）

设计与来源约束见 [CSGO_BENCHMARK_V2_EXP38_SEEN10.md](CSGO_BENCHMARK_V2_EXP38_SEEN10.md)。两组均从 `exp37@12000` 仅加载模型权重，分别新建优化器、scheduler、Trainer状态与RNG；Stage 2各训练local7550步，warmup252、P4/U2 ramp503。累计更新数为12000+local step：local4000对应16000，local7550对应19550。`exp38_s2_joint` 不启用辅助损失；`exp38_s2_both` 启用P4+U2，attention=false。两组仅保存完整checkpoint `checkpoint-4000` 与 `checkpoint-7550`，不保存其他中间点或根目录完整模型。

下列每段是独立nohup任务，先完成训练至4000及该节点test三任务推理与指标；后续由用户单独执行从本组4000 checkpoint恢复至7550、final test三任务推理与指标的命令。没有validation。定位batch=32，离散与连续生成batch=16；`--task all`覆盖定位、离散生成和连续生成。默认资产为minimal。执行前由用户选择空闲GPU和端口；以下训练和评测各使用同一GPU，并行执行两组时应分别分配GPU和端口。每组恢复时须保持该组首次训练的GPU数和microbatch；下面joint模板使用microbatch=64，both模板使用microbatch=4，目标有效batch均为128。`29690`、`29691`只是示例端口，不代表已检查空闲。移除 `--execute` 可查看计划而不执行。

### exp38_s2_joint

```bash
python scripts/run_exp38_seen10.py train --experiment "$EXPERIMENT" --stop-after-step 4000 --micro-batch 64 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --asset-mode minimal --execute

mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EXPERIMENT=exp38_s2_joint
TRAIN_GPUS=0
EVAL_GPU=0
MASTER_PORT=29690
python scripts/run_exp38_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step 4000 --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp38_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step 4000 --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --cuda-devices "$EVAL_GPU" --execute
' >> fst_outs/exp38_s2_joint.nohup.out 2>&1 < /dev/null &

python scripts/run_exp38_seen10.py train --resume --experiment "$EXPERIMENT" --stop-after-step 0 --micro-batch 64 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --execute
python scripts/run_exp38_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step 7550 --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp38_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step 7550 --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --cuda-devices "$EVAL_GPU" --execute
```

### exp38_s2_both

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EXPERIMENT=exp38_s2_both
TRAIN_GPUS=0,1
EVAL_GPU=0
MASTER_PORT=29691
python scripts/run_exp38_seen10.py train --experiment "$EXPERIMENT" --stop-after-step 4000 --micro-batch 4 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --asset-mode minimal --execute
python scripts/run_exp38_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step 4000 --split test --task all --test-loc-batch-size 16 --test-gen-batch-size 8 --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp38_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step 4000 --split test --task all --test-loc-batch-size 16 --test-gen-batch-size 8 --cuda-devices "$EVAL_GPU" --execute
' >> fst_outs/exp38_s2_both.nohup.out 2>&1 < /dev/null &

python scripts/run_exp38_seen10.py train --resume --experiment "$EXPERIMENT" --stop-after-step 0 --micro-batch 4 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --execute
python scripts/run_exp38_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step 7550 --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp38_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step 7550 --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --cuda-devices "$EVAL_GPU" --execute
```

首次训练改用full资产时，只将该组首次train行的 `--asset-mode minimal` 改为 `--asset-mode full --data-dir /path/to/preprocessed_data`；恢复、infer和metrics从该实验保存的配置继承资产后端与路径。两组使用相同资产模式和目标有效batch，恢复时保持各自首次训练的布局。

中断后按最后完整checkpoint处理：若尚未到4000且没有本实验checkpoint，从该组首次train命令重新启动，不加 `--resume`；若已有4000 checkpoint，先补做4000节点尚缺的infer／metrics，再单独执行该组的 `train --resume --stop-after-step 0`，随后补做7550节点尚缺的test推理／指标；若已到7550，只补对应节点缺失的推理或指标，不从exp37源头重训。infer重跑会重算所选任务，不保证跳过已有样本。不要从另一实验恢复优化器状态。上述命令仅为手动模板，本记录不表示训练或评测已经启动。


<a id="constloc4-stage1-stage2-20261109"></a>

## 2026-11-09：Stage 1／Stage 2 独立 constloc4 对照

exp38_s2_joint_constloc4检验Stage 2主定位权重从8降至4；exp39从原始初始化开始，全程使用主定位权重4，与全程权重8的exp37对照。两组独立运行，均关闭perception、aux-loc及其他辅助损失，seed42。设计见[EXP38 Seen-10设计文档](CSGO_BENCHMARK_V2_EXP38_SEEN10.md#constloc4-stage1-stage2-20261109)。

| 实验 | 初始化／定位权重 | 训练与保存节点 | 对照用途 |
|---|---|---|---|
| exp38_s2_joint_constloc4 | exp37@12000仅加载模型权重；Stage 1 αloc=8，Stage 2 αloc=4 | local7550；保存local4000、7550（累计16000、19550） | 同local节点对照exp38_s2_joint，仅改变Stage 2 αloc |
| exp39 | 原始初始化，不加载exp37；全程αloc=4 | 固定19550更新；保存12000、16000、19550 | 16000与final对照同节点exp37 |

两组单卡microbatch均为64，目标有效基础batch为128（梯度累积2）。同一实验resume须保持GPU数量和microbatch。exp38 Stage 1来源αloc=8切换为Stage 2的4；exp39从头至尾为4。exp39默认运行完整19550步；可选在12000暂停以保留未来Stage 2来源，scheduler horizon仍是19550，不压缩。exp39只保留12000、16000、19550。未来以exp39为来源的实验不能直接冒用当前exp38固定exp37初始化的身份。

默认首次训练用minimal资产。若切换full，只改首次train中的--asset-mode minimal为--asset-mode full --data-dir /path/to/preprocessed_data；resume、infer、metrics沿用保存配置，不在同一实验切换资产。以下GPU和端口可分别提交，运行前确认端口空闲。

### exp38_s2_joint_constloc4：Stage 2 local4000与7550

独立后台任务：训练至local7550，再逐个评测两个节点的test三任务。日志写入fst_outs/exp38_s2_joint_constloc4.nohup.out。

```bash
python scripts/run_exp38_seen10.py train --experiment "$EXPERIMENT" --stop-after-step 4000 --micro-batch 64 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --asset-mode minimal --execute
python scripts/run_exp38_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step 4000 --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute

mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EXPERIMENT=exp38_s2_joint_constloc4
TRAIN_GPUS=3
EVAL_GPU=3
MASTER_PORT=29692

python scripts/run_exp38_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step 4000 --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
done
' >> fst_outs/exp38_s2_joint_constloc4.nohup.out 2>&1 < /dev/null &

python scripts/run_exp38_seen10.py train --experiment "$EXPERIMENT" --stop-after-step 0 --micro-batch 64 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --asset-mode minimal --execute --resume
python scripts/run_exp38_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step 7550 --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp38_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step 7550 --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute

```

有本实验完整checkpoint时可执行此独立resume命令，再用上方对应STEP行补缺推理或指标。首次无checkpoint或保存前中断，不加--resume，从头重启。

```bash
python scripts/run_exp38_seen10.py train --experiment exp38_s2_joint_constloc4 --resume --stop-after-step 0 --micro-batch 64 --cuda-devices 0 --master-port 29692 --execute
```

### exp39：从头训练Stage 1 αloc=4

独立后台任务默认训练至19550，并自动保留12000、16000、19550三个checkpoint，再在16000和19550逐个执行validation（定位与离散生成）及test（三任务）推理和指标。若要在12000提前暂停以便分叉未来Stage 2实验，可用下方独立train命令替代完整nohup任务；不要运行完整nohup任务中的评测循环。horizon仍为19550。日志写入fst_outs/exp39.nohup.out。

```bash
    python scripts/run_exp37_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
    python scripts/run_exp37_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute

mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EXPERIMENT=exp39
TRAIN_GPUS=1,3
EVAL_GPU=1
MASTER_PORT=29693
python scripts/run_exp37_seen10.py train --experiment "$EXPERIMENT" --stop-after-step 0 --micro-batch 64 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --asset-mode minimal --execute
for STEP in 16000 19550; do
    python scripts/run_exp37_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
    python scripts/run_exp37_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
done
' >> fst_outs/exp39.nohup.out 2>&1 < /dev/null &
```

可选：若需在12000提前暂停、保留未来Stage 2来源，用此命令替代上方完整nohup任务的train及评测队列。它只训练并保存12000 checkpoint，不会自动执行16000／19550评测；之后可resume至19550，并按上方STEP行补齐评测。完整nohup默认也会保留12000 checkpoint。

```bash
python scripts/run_exp37_seen10.py train --experiment exp39 --stop-after-step 12000 --micro-batch 64 --cuda-devices 1 --master-port 29693 --asset-mode minimal --execute
```

有exp39完整checkpoint时执行下方resume，再用对应STEP行补齐评测；首次无checkpoint或保存前中断，不加--resume，从头重启。恢复保持GPU数量及microbatch。

```bash
python scripts/run_exp37_seen10.py train --experiment exp39 --resume --stop-after-step 0 --micro-batch 64 --cuda-devices 1 --master-port 29693 --execute
```

### exp37同batch对照（仅推理与评测）

本片段不训练exp37；对16000和final执行validation定位／离散生成及test三任务推理／指标。使用定位batch32、生成batch16、seed42；已有同batch产物可跳过对应行，仅补缺项。

```bash
set -euo pipefail
EXPERIMENT=exp37
GPU=0
for STEP in 16000 final; do
    python scripts/run_exp37_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$GPU" --execute
    python scripts/run_exp37_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$GPU" --execute
done
for STEP in 16000 final; do
    python scripts/run_exp37_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$GPU" --execute
    python scripts/run_exp37_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$GPU" --execute
done
```

以上均为手动模板，不表示训练、推理或评测已经启动。


<a id="constloc12-stage1-stage2-20261109"></a>

## 2026-11-09：Stage 1／Stage 2 独立 constloc12 对照（仅手动执行）

设计见[EXP38实验文档](CSGO_BENCHMARK_V2_EXP38_SEEN10.md#constloc12-stage1-stage2-20261109)。`exp38_s2_joint_constloc12`继承constloc4的Stage 2配方，仅将主定位权重改为12，模型仍从exp37@12000（αloc=8）初始化；`exp39_consloc12`继承exp39的Stage 1配方，仅将主定位权重改为12，从原始UniLIP＋π0.5初始化，不加载exp39权重。实验名按用户指定使用`exp39_consloc12`，不是`exp39_constloc12`。

两组辅助损失均关闭，seed42；定位推理batch32、生成batch16，metrics参数与infer相同。首次默认minimal；full切换仅将首次train的`--asset-mode minimal`替换为`--asset-mode full --data-dir /path/to/preprocessed_data`，后续恢复和评测继承保存配置。下列示例Stage 2为单卡micro64／GAS2，Stage 1为双卡micro64／GAS1，有效基础batch均128。GPU编号与端口由用户按服务器选择，同组resume保持首次训练的GPU数量和microbatch。

### exp38_s2_joint_constloc12：Stage 2 αloc=12

依次训练到local4000、完成该点test、恢复到7550并完成final test；两份checkpoint对应累计16000／19550次更新。首次训练不使用`--resume`，第二段训练恢复本实验完整状态，scheduler horizon始终7550、warmup252。

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EXPERIMENT=exp38_s2_joint_constloc12
TRAIN_GPUS=1,3
EVAL_GPU=1
MASTER_PORT=29694
python scripts/run_exp38_seen10.py train --experiment "$EXPERIMENT" --stop-after-step 4000 --micro-batch 64 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --asset-mode minimal --execute
python scripts/run_exp38_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step 4000 --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp38_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step 4000 --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
' >> fst_outs/exp38_s2_joint_constloc12.nohup.out 2>&1 < /dev/null &

python scripts/run_exp38_seen10.py train --experiment "$EXPERIMENT" --resume --stop-after-step 0 --micro-batch 64 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --execute
python scripts/run_exp38_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step 7550 --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp38_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step 7550 --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
```

若中断时已保存local4000，先补缺失的4000推理／指标，再独立恢复训练，之后补7550推理／指标；不要重跑不带resume的首次训练。恢复命令如下（示例沿用首次单卡micro64）：

```bash
python scripts/run_exp38_seen10.py train --experiment exp38_s2_joint_constloc12 --resume --stop-after-step 0 --micro-batch 64 --cuda-devices 0 --master-port 29694 --execute
```

### exp39_consloc12：Stage 1 全程αloc=12

固定19550步，精确保留12000、16000、19550三个完整checkpoint，普通LR=1e-4、action connector／norm／projector LR=5e-4、warmup ratio=0.003，其他设置继承exp39。下面默认训练到final，再在16000和19550做test三任务推理／评测。12000权重自动保留供未来Stage 2，不需要为了保留它而暂停；本轮不自动创建新的Stage 2。

```bash
python scripts/run_exp37_seen10.py train --experiment "$EXPERIMENT" --stop-after-step 0 --micro-batch 64 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --asset-mode minimal --execute

mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EXPERIMENT=exp39_consloc12
TRAIN_GPUS=1,3
EVAL_GPU=1
MASTER_PORT=29695
for STEP in 16000 19550; do
  python scripts/run_exp37_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
  python scripts/run_exp37_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
done
' >> fst_outs/exp39_consloc12.nohup.out 2>&1 < /dev/null &
```

validation（定位＋离散生成）单列，已有对应checkpoint后按需执行；不包含连续生成：

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EXPERIMENT=exp39_consloc12
EVAL_GPU=1
for STEP in 16000 19550; do
  python scripts/run_exp37_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
  python scripts/run_exp37_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
done
' >> fst_outs/exp39_consloc12.validation.nohup.out 2>&1 < /dev/null &
```

若希望12000时暂停以提前分叉，用以下独立训练命令替代完整nohup队列；它不触发16000／final评测，也不缩短19550-step调度：

```bash
python scripts/run_exp37_seen10.py train --experiment exp39_consloc12 --stop-after-step 12000 --micro-batch 64 --cuda-devices 1,3 --master-port 29695 --asset-mode minimal --execute
```

保存完整checkpoint后独立恢复（示例沿用首次双卡micro64），训练结束再补缺失节点的推理／指标：

```bash
python scripts/run_exp37_seen10.py train --experiment exp39_consloc12 --resume --stop-after-step 0 --micro-batch 64 --cuda-devices 1,3 --master-port 29695 --execute
```

exp39_consloc12首个checkpoint为12000；exp38新组首个为local4000。保存前中断且没有本实验checkpoint时，从首次训练命令重启，不加resume；到达final后只补缺失评测。所有resume均恢复本组状态，不能跨α4／α8／α12实验恢复。以上仅为可执行命令模板，未启动任何实验。

<a id="exp39-exp40-seen10-20261113"></a>

## 2026-11-13：exp39_consloc2 与 exp40 Seen-10 辅助目标消融（手动执行）

设计与进度见[EXP40 Seen-10实验文档](CSGO_BENCHMARK_V2_EXP40_SEEN10.md)。本轮只新增四组，不启动任何实验。exp39_consloc2 是主定位 alpha_loc_loss=2、全部辅助关闭的独立Stage 1；三个exp40均从原 exp39@12000（主α4）初始化，主α保持4，分别开启P4、U2、P4＋U2，不依赖新α2实验。

| 实验 | 训练入口 | 模型来源 | 保存节点 | validation／test节点 | 累计final |
|---|---|---|---|---|---|
| exp39_consloc2 | run_exp37_seen10.py | 原始UniLIP＋π0.5 | 4000／8000／12000／16000／19550（滚动keep2） | 16000／19550 | 19550 |
| exp40_s2_P4 | run_exp40_seen10.py | exp39@12000 | local4000／7550 | local4000／7550 | 19550 |
| exp40_s2_U2 | run_exp40_seen10.py | 同上 | local2000／4000／6000／7550＋自定义暂停点 | local4000／7550 | 19550 |
| exp40_s2_U2_imageonly（12月3日新增） | run_exp40_seen10.py | exp39@12000 | local2000／4000／6000／7550＋自定义暂停点 | local4000／7550 | 19550 |
| exp40_s2_both | run_exp40_seen10.py | 同上 | local4000／7550 | local4000／7550 | 19550 |
| [exp40_s2_U5](#exp40-s2-u5) | run_exp40_seen10.py | exp39@12000 | local2000／4000／6000／7550＋自定义暂停点 | local4000／7550 | 19550 |
| [exp40_s2_U4](#exp40-s2-u4) | run_exp40_seen10.py | exp39@12000 | local1500／3000／4000／5500／7000／7550＋自定义暂停点 | local4000／7550 | 19550 |
| [exp40_s2_U2_decay](#exp40-s2-u2-decay) | run_exp40_seen10.py | 标准 U2@local4000（累计16000）完整状态 | 复用4000，新增6000／7550＋自定义暂停点 | 复用4000，新评7550 | 19550 |

定位推理batch32、生成batch16、seed42，metrics参数与infer一致；validation的all只包含定位＋离散生成，test的all额外包含连续生成。定位infer已计算指标，metrics验证定位摘要；生成metrics计算并汇总指标。指标计算batch为1，与推理batch不同。

首次默认使用minimal资产。切换全量资产时，仅在首次train将 --asset-mode minimal 替换为 --asset-mode full --data-dir /path/to/preprocessed_data；resume／infer／metrics读取已保存的配置，不中途改后端。可用 --model-path /path/to/UniLIP-1B --pi05-path /path/to/pi05_base 指定迁移服务器的基础模型路径。从 exp39@12000 初始化的 exp40 首次训练还需要原exp39的 checkpoint-12000/model.safetensors、该checkpoint的 trainer_state.json 以及exp39根目录 resolved_config.yaml／experiment_plan.json；来源验证不要求加载exp39 final。[U2_decay](#exp40-s2-u2-decay) 直接使用标准 U2 的完整状态，保持父实验的数据后端和路径。

下方每个bash片段自带实验名、GPU与端口变量，必须在UniLIP项目根目录及已配置依赖的环境中执行。按实际服务器修改GPU编号，避免多个片段同时占用同一GPU。Stage 1示例单卡micro64／GAS2；Stage 2示例单卡micro4／GAS32，目标有效batch均128。恢复时保持首次GPU数量、microbatch与seed。可先只读检查配置：

```bash
python scripts/run_exp37_seen10.py validate --experiment exp39_consloc2
python scripts/run_exp40_seen10.py validate
```


### exp39_consloc2：Stage 1主αloc=2，无辅助

**2026-11-19同步状态**。训练已完成19550/19550，保留16000和19550两个权重。16000／19550 两节点的 validation 定位／离散和 test 定位／离散／连续共10份十图摘要已核对。下方11-18截图与命令用于追溯当时的补跑安排，继续补测以最新产物为准。见[指标与核对依据](CSGO_BENCHMARK_V2_EXP40_SEEN10.md#exp39-consloc2-results-20261119)。

从原始初始化训练到19550；2026-11-16改为每4000步保存完整checkpoint，即4000／8000／12000／16000，另存final=19550，最多保留最近2份。训练结束后仅保留16000／19550；12000会在final保存时清理。之后仍只评测16000与final两个节点，4000／8000／12000仅作中间保存。普通LR=1e-4，action connector／norm／projector LR=5e-4，warmup ratio=0.003，其他优化设置继承exp39。

保存节点不触发自动暂停或评测，现有 --stop-after-step 0 命令仍连续训练到final；显式设置 --stop-after-step 4000／8000／12000／16000 可在对应保存点暂停。新设置在使用更新后入口启动或恢复时生效，正在运行的进程不会热更新，也不会补回已经错过的4000／8000权重。

```bash
set -euo pipefail
mkdir -p fst_outs
nohup bash -c '
EXPERIMENT=exp39_consloc2
TRAIN_GPUS=0,1
EVAL_GPU=1
MASTER_PORT=29696
python scripts/run_exp37_seen10.py train --experiment "$EXPERIMENT" --stop-after-step 0 --micro-batch 64 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --asset-mode minimal --execute
for STEP in 16000 final; do
  python scripts/run_exp37_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
  python scripts/run_exp37_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
done
' >> fst_outs/exp39_consloc2.nohup.out 2>&1 < /dev/null &

python scripts/run_exp37_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp37_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
```


若训练在4000／8000／12000／16000保存之后中断，恢复最新完整状态，再补上述评测循环。若已经完成19550，只执行缺失的infer／metrics，不再执行train：

```bash
python scripts/run_exp37_seen10.py train --experiment exp39_consloc2 --resume --stop-after-step 0 --micro-batch 64 --cuda-devices 0 --master-port 29696 --execute
```


#### 2026-11-18：按远端截图补齐剩余推理／评测

以下状态来自用户提供的远端截图，不代表结果已同步并在本机核验。训练已完成`19550/19550, epoch=50`；保留checkpoint-16000和checkpoint-19550，两者恢复文件检查通过。训练为2卡×micro64×GAS1、seed42、keep2；本次仅使用一张GPU补评测，不恢复训练。

| checkpoint | validation定位 | validation离散生成 | test定位 | test离散生成 | test连续生成 |
|---|---|---|---|---|---|
| 16000 | 未见完成产物 | 未见完成产物 | 已完成 | 已完成 | 已完成 |
| 19550（final） | 未见完成产物 | 未见完成产物 | 已完成 | 中断于5504/20000，尚无指标 | 0/12800，尚无指标 |

本次执行下面一个片段即可：先完成final test离散／连续生成，再补16000和19550的validation定位＋离散生成。跳过16000全部test和final test定位。`--resume`只用于train，此处不传该参数；本节前面的训练及训练恢复片段不用于此次补跑。

当前生成入口不跳过已有图片：final离散生成会从首批重新推理全部20000张，并覆盖现有5504张；不是从第5505张接着生成。保留原推理batch16和seed42，沿用现有输出目录及其`inference_execution_plan.json`身份校验。若入口提示部分图片缺少该计划或配置不一致，先停止核对，不手改manifest绕过检查。

截图中`CUDA_VISIBLE_DEVICES=0,1`；下面默认使用已分配的GPU 0，若需要可将`EVAL_GPU=0`改为`1`。在有效Slurm GPU分配内、UniLIP环境和项目根目录执行。日志追加到原`fst_outs/exp39_consloc2.nohup.out`；队列顺序执行，任一步失败即停止。本次仅提供并核对命令，未启动实验。

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
export PYTHONUNBUFFERED=1
EXPERIMENT=exp39_consloc2
EVAL_GPU=0
COMMON=(--experiment "$EXPERIMENT" --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute)

# final test：离散生成（完整重跑20000张）及评测
python scripts/run_exp37_seen10.py infer "${COMMON[@]}" --checkpoint-step 19550 --split test --task gen
python scripts/run_exp37_seen10.py metrics "${COMMON[@]}" --checkpoint-step 19550 --split test --task gen

# final test：连续生成及评测
python scripts/run_exp37_seen10.py infer "${COMMON[@]}" --checkpoint-step 19550 --split test --task gen_continuous
python scripts/run_exp37_seen10.py metrics "${COMMON[@]}" --checkpoint-step 19550 --split test --task gen_continuous

# 两个节点的validation：定位＋离散生成，各5000条
for STEP in 16000 19550; do
  python scripts/run_exp37_seen10.py infer "${COMMON[@]}" --checkpoint-step "$STEP" --split validation --task all
  python scripts/run_exp37_seen10.py metrics "${COMMON[@]}" --checkpoint-step "$STEP" --split validation --task all
done
' >> fst_outs/exp39_consloc2.nohup.out 2>&1 < /dev/null &
```

查看统一日志：`tail -f fst_outs/exp39_consloc2.nohup.out`。全部完成后，16000和19550两节点均应有test三项及validation两项的完整产物；定位指标由定位infer生成，metrics进行完整性校验。


### exp40_s2_P4：exp39@12000 → Stage 2

仅perception：0～503步ramp到0.05，attention=false；aux-loc关闭。主定位αloc=4，普通LR=2e-5、action connector／norm／projector LR=1e-4、warmup252、cosine minimum ratio=0.1。首次仅加载Stage 1模型权重，重新建立optimizer／scheduler／RNG。

**第一段：训练到local4000，保存后停止，再做该节点的validation与test。** 全程scheduler horizon仍为7550，不压缩为4000；local4000对应累计16000。此片段不会自动继续训练至final。

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EXPERIMENT=exp40_s2_P4
TRAIN_GPUS=0,1
EVAL_GPU=0
MASTER_PORT=29697
python scripts/run_exp40_seen10.py train --experiment "$EXPERIMENT" --stop-after-step 4000 --micro-batch 4 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --asset-mode minimal --execute
python scripts/run_exp40_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step 4000 --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp40_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step 4000 --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
' >> fst_outs/exp40_s2_P4.nohup.out 2>&1 < /dev/null &

python scripts/run_exp40_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step 4000 --split validation --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp40_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step 4000 --split validation --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
```


**第二段：需要继续时，从本实验4000完整状态恢复到final=7550，再做final的validation与test。** 这段单独手动执行，不与第一段并发；累计final=12000＋7550=19550，保留4000和7550两个完整checkpoint。

```bash
python scripts/run_exp40_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step 4000 --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp40_seen10.py train --experiment "$EXPERIMENT" --resume --stop-after-step 0 --micro-batch 4 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --execute

mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EXPERIMENT=exp40_s2_P4
TRAIN_GPUS=2,3
EVAL_GPU=2
MASTER_PORT=29697
python scripts/run_exp40_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step final --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp40_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step final --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
' >> fst_outs/exp40_s2_P4.nohup.out 2>&1 < /dev/null &

python scripts/run_exp40_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step final --split validation --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp40_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step final --split validation --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
```


<a id="exp40-s2-u2-checkpoints"></a>

### exp40_s2_U2：exp39@12000 → Stage 2

仅aux-loc：0～503步ramp到1，combined、2候选、candidate_tau=1；perception关闭。主定位αloc=4，普通LR=2e-5、action connector／norm／projector LR=1e-4、warmup252、cosine minimum ratio=0.1。首次仅加载Stage 1模型权重，重新建立optimizer／scheduler／RNG。

**2026-12-10 保存设置。** 两组 U2 在 local 2000、4000、6000、7550（final）自动保存完整 checkpoint。6000 对应累计 18000 步，训练保存后继续，除非显式指定 `--stop-after-step 6000`。validation 和 test 的推理评测节点为 local 4000、7550。`--stop-after-step` 可选任意 1～7550 的绝对 local optimizer step，到达时额外保存模型、optimizer、scheduler、RNG 和 Trainer 状态后暂停。当指定步数也是固定保存点时只保存一次。`--stop-after-step 0` 训练到7550。各段都按7550步计算学习率调度，自定义暂停点和固定点均保留。

**首次完整 test 队列。** 从头训练至4000，中途在2000保存后继续。4000保存后做 test 三项，然后恢复训练，在6000保存后继续至7550并做 final test 三项。日志追加到 `fst_outs/exp40_s2_U2.nohup.out`，任一步失败会停止队列。训练示例使用GPU 0、2，有效基础batch为2×4×16＝128。已有 checkpoint 时用下方恢复命令。

```bash
python scripts/run_exp40_seen10.py train "${TRAIN_ARGS[@]}" --stop-after-step 4000 --asset-mode minimal --resume
python scripts/run_exp40_seen10.py infer "${EVAL_ARGS[@]}" --checkpoint-step 4000
python scripts/run_exp40_seen10.py metrics "${EVAL_ARGS[@]}" --checkpoint-step 4000

mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
export PYTHONUNBUFFERED=1
EXPERIMENT=exp40_s2_U2
TRAIN_GPUS=1,2
EVAL_GPU=1
MASTER_PORT=29698
COMMON=(--experiment "$EXPERIMENT" --seed 42 --execute)
TRAIN_ARGS=("${COMMON[@]}" --micro-batch 4 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT")
EVAL_ARGS=("${COMMON[@]}" --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --cuda-devices "$EVAL_GPU")

python scripts/run_exp40_seen10.py train "${TRAIN_ARGS[@]}" --resume --stop-after-step 0
python scripts/run_exp40_seen10.py infer "${EVAL_ARGS[@]}" --checkpoint-step final
python scripts/run_exp40_seen10.py metrics "${EVAL_ARGS[@]}" --checkpoint-step final
' >> fst_outs/exp40_s2_U2.nohup.out 2>&1 < /dev/null &
```

**单独指定暂停点。** 下例从本实验最近的完整 checkpoint 恢复，在 `STOP_AFTER_STEP=3000` 保存后退出。恢复时令目标步数大于最新 checkpoint；设为 `0` 可继续至final。首次启动可去掉 `--resume`。本片段只运行训练，评测使用后面的单节点命令。恢复时使用原 GPU 数、microbatch 和 seed，资产路径继承已保存配置。使用更新后的入口恢复旧配方时，训练到6000便会保存对应 checkpoint。若已越过6000，则保留已有 checkpoint 并继续训练。

```bash
EXPERIMENT=exp40_s2_U2
TRAIN_GPUS=0,2
MASTER_PORT=29698
STOP_AFTER_STEP=3000
python scripts/run_exp40_seen10.py train --experiment "$EXPERIMENT" --resume --stop-after-step "$STOP_AFTER_STEP" --micro-batch 4 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --seed 42 --execute
```

**单独评测。** `STEP` 可为4000或final，`SPLIT` 可为test或validation。test 包含定位、离散生成和连续生成，validation 包含前两项。

```bash
EXPERIMENT=exp40_s2_U2
STEP=4000
SPLIT=test
EVAL_GPU=2
EVAL_ARGS=(--experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split "$SPLIT" --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute)
python scripts/run_exp40_seen10.py infer "${EVAL_ARGS[@]}"
python scripts/run_exp40_seen10.py metrics "${EVAL_ARGS[@]}"
```


<a id="exp40-s2-u2-imageonly"></a>

### exp40_s2_U2_imageonly：仅通过生成 FPV 回传 U2 梯度

从 `exp39@12000` 的模型权重开始，新建 AdamW 与 scheduler。对两张生成 FPV 求辅助定位损失的像素梯度，再传回生成分支。主定位 α=4，perception 关闭，U2 权重在 local 0～503 从 0 升至 1。与标准 U2 对比梯度路由，与 `exp39@19550` 对比相同累计步数下的训练路线。[配置](csgo_configs/exp40_s2_U2_imageonly.yaml) · [实验设计与验收](CSGO_BENCHMARK_V2_EXP40_SEEN10.md#exp40-s2-u2-imageonly)

**首次训练及两次评测。** 在项目根目录的 UniLIP 环境执行。示例用 2 张卡、microbatch 4、梯度累积 16，有效源 batch 128。按分配的设备设置 `TRAIN_GPUS` 和 `EVAL_GPU`。训练在 local 2000 保存后继续，在 4000 暂停并完成 validation 和 test，再从本组 4000 恢复训练，6000 保存后继续到 7550，完成第二次 validation 和 test。两次评测对应累计 16000 和 19550 步。首次使用完整数据资产时，把 `--asset-mode minimal` 换成 `--asset-mode full --data-dir /path/to/preprocessed_data`。

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
export PYTHONUNBUFFERED=1
EXPERIMENT=exp40_s2_U2_imageonly
TRAIN_GPUS=0,1
EVAL_GPU=1
MASTER_PORT=29741
RUN=(python scripts/run_exp40_seen10.py)
COMMON=(--experiment "$EXPERIMENT" --seed 42 --execute)
TRAIN=("${COMMON[@]}" --micro-batch 4 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT")
EVAL=("${COMMON[@]}" --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --cuda-devices "$EVAL_GPU")

for STEP in 7550; do
  for SPLIT in test; do
    "${RUN[@]}" infer "${EVAL[@]}" --checkpoint-step "$STEP" --split "$SPLIT"
    "${RUN[@]}" metrics "${EVAL[@]}" --checkpoint-step "$STEP" --split "$SPLIT"
  done
done
' >> fst_outs/exp40_s2_U2_imageonly.nohup.out 2>&1 < /dev/null &

  for SPLIT in validation test; do
  for STEP in 4000 7550; do
    if [[ "$STEP" == 4000 ]]; then
    "${RUN[@]}" train "${TRAIN[@]}" --asset-mode minimal --stop-after-step 4000 --resume
    else
        "${RUN[@]}" train "${TRAIN[@]}" --resume --stop-after-step 0
    fi
```

**单独恢复训练。** 从本组最新的完整 checkpoint 恢复，GPU 数、microbatch、seed 与首次训练一致。`STOP_AFTER_STEP=0` 直达 final。设为大于当前步数且不超过 7550 的绝对 local 步数，可在该步额外保存并暂停。若要先补 4000 的评测，请先在 4000 暂停，或对已保存的 4000 直接执行下方评测。

```bash
EXPERIMENT=exp40_s2_U2_imageonly
TRAIN_GPUS=0,1
MASTER_PORT=29741
STOP_AFTER_STEP=0
python scripts/run_exp40_seen10.py train --experiment "$EXPERIMENT" --resume --stop-after-step "$STOP_AFTER_STEP" --micro-batch 4 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --seed 42 --execute
```

**单独推理与评测。** 设 `STEP=4000` 或 `7550`（也可写 `final`），`SPLIT=validation` 或 `test`。validation 的 `all` 包含定位和离散生成，test 还包含连续生成。可单独选择 `localization`、`gen`（离散）、`gen_continuous`（连续 test）。已完成推理时直接执行 metrics 行。

```bash
EXPERIMENT=exp40_s2_U2_imageonly
STEP=7550
SPLIT=test
TASK=all
EVAL_GPU=0
EVAL_ARGS=(--experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split "$SPLIT" --task "$TASK" --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute)
python scripts/run_exp40_seen10.py infer "${EVAL_ARGS[@]}"
python scripts/run_exp40_seen10.py metrics "${EVAL_ARGS[@]}"
```


**2026-12-19：U2 后续消融。** [实验设计](CSGO_BENCHMARK_V2_EXP40_SEEN10.md#exp40-u2-next-20261219) · [P0 梯度诊断](CSGO_BENCHMARK_V2_GRADIENT_DIAGNOSTICS.md#exp40-u2-p0-20261219)。以下三组均沿用标准 U2 的 `legacy` 梯度路径、主 αloc=4、两候选，关闭 perception。示例均使用双卡 micro4／GAS16、seed42、定位 batch32、生成 batch16。按可用 GPU 逐组启动，避免同时占用同一组卡。U5 和 U4 首次使用全量数据时，将 `--asset-mode minimal` 改为 `--asset-mode full --data-dir /path/to/preprocessed_data`。

<a id="exp40-s2-u5"></a>

### exp40_s2_U5：aux-loc 终值 0.5

从 `exp39@12000` 重新开始 Stage 2。相比标准 U2，仅将 aux-loc 在 local0～503 的 ramp 终值从 1 降为 0.5，之后恒定为 0.5，`candidate_tau=1`。 [配置](csgo_configs/exp40_s2_U5.yaml)

**首次训练与两次评测。** 省略 `--stop-after-step` 时默认在 2000 保存后暂停。下例先训到 4000，完成 validation 和 test，再从本组 4000 恢复到 7550 并评测。2000 和 6000 只保存，训练继续。

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
export PYTHONUNBUFFERED=1
EXPERIMENT=exp40_s2_U5
TRAIN_GPUS=1,2
EVAL_GPU=1
MASTER_PORT=29750
RUN=(python scripts/run_exp40_seen10.py)
COMMON=(--experiment "$EXPERIMENT" --seed 42 --execute)
TRAIN=("${COMMON[@]}" --micro-batch 4 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT")
EVAL=("${COMMON[@]}" --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --cuda-devices "$EVAL_GPU")
for STEP in final; do
  if [[ "$STEP" == 4000 ]]; then
    "${RUN[@]}" train "${TRAIN[@]}" --asset-mode minimal --stop-after-step 4000 --resume
  else
    "${RUN[@]}" train "${TRAIN[@]}" --resume --stop-after-step 0
  fi
  for SPLIT in test; do
    "${RUN[@]}" infer "${EVAL[@]}" --checkpoint-step "$STEP" --split "$SPLIT"
    "${RUN[@]}" metrics "${EVAL[@]}" --checkpoint-step "$STEP" --split "$SPLIT"
  done
done
' >> fst_outs/exp40_s2_U5.nohup.out 2>&1 < /dev/null &

for STEP in 4000 final; do

  for SPLIT in validation test; do
```

**单独恢复训练。** 本组已有完整 checkpoint 时使用。0 直达 final，也可指定大于当前步数的绝对 local 暂停点。

```bash
EXPERIMENT=exp40_s2_U5
TRAIN_GPUS=0,1
MASTER_PORT=29750
STOP_AFTER_STEP=0
python scripts/run_exp40_seen10.py train --experiment "$EXPERIMENT" --resume --stop-after-step "$STOP_AFTER_STEP" --micro-batch 4 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --seed 42 --execute
```

**单节点推理与评测。** `STEP=4000` 或 `final`，`SPLIT=validation` 或 `test`。

```bash
EXPERIMENT=exp40_s2_U5
STEP=4000
SPLIT=test
EVAL_GPU=1
EVAL_ARGS=(--experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split "$SPLIT" --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute)
python scripts/run_exp40_seen10.py infer "${EVAL_ARGS[@]}" &&
  python scripts/run_exp40_seen10.py metrics "${EVAL_ARGS[@]}"
```

<a id="exp40-s2-u4"></a>

### exp40_s2_U4：candidate_tau=0.001

从 `exp39@12000` 重新开始 Stage 2。相比标准 U2，仅将 `aux_loc_combined_candidate_tau` 从 1 改为 0.001，`unc_tau=1`，aux-loc 仍在 local0～503 升至 1。 [配置](csgo_configs/exp40_s2_U4.yaml)

**2026-12-22 更新。** 在 [U4 YAML](csgo_configs/exp40_s2_U4.yaml) 修改以下两项。步数按 Stage 2 的 optimizer 更新次数计算，`final` 等于 7550。

```yaml
training_checkpoint_steps: [1500, 3000, 4000, 5500, 7000, final]
evaluation_steps: [4000, final]
```

- 两个列表均可自定义，允许省略 4000 或 final。显式评测节点也会保存完整 checkpoint。`evaluation_steps: []` 关闭计划评测。若两个列表均为空且不另设暂停点，训练不会保存可恢复权重。
- 省略保存列表时，默认每 2000 步及 final 保存。省略评测列表时，默认评测保存计划中的 4000 和 final。两项都省略时，U4 保存 2000／4000／6000／7550，评测 4000／7550。
- 单独首次执行 train，省略 `--stop-after-step` 会在首个保存点暂停（当前为 1500）。设为 0 可训练到结束，指定其他暂停点会额外保存。旧版 U4 用 `--resume` 后沿用原模型、优化器和训练进度，并按新 YAML 保存后续节点，不补存之前错过的步数。

**首次训练与评测。** 下例从 YAML 读取评测节点。当前先训至 local4000（累计16000），完成 validation 和 test 的推理与评测，再恢复至 final（累计19550）并重复评测。其余节点只保存。若最后一次评测早于 final，命令会继续训练至结束。可先用 `python scripts/run_exp40_seen10.py eval-steps --experiment exp40_s2_U4` 查看评测节点。

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
export PYTHONUNBUFFERED=1
EXPERIMENT=exp40_s2_U4
TRAIN_GPUS=0,1
EVAL_GPU=1
MASTER_PORT=29751
RUN=(python scripts/run_exp40_seen10.py)
COMMON=(--experiment "$EXPERIMENT" --seed 42 --execute)
TRAIN=("${COMMON[@]}" --micro-batch 4 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT")
EVAL=("${COMMON[@]}" --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --cuda-devices "$EVAL_GPU")
EVAL_STEPS=$("${RUN[@]}" eval-steps --experiment "$EXPERIMENT")
START=(--asset-mode minimal)
LAST_STEP=""
for STEP in $EVAL_STEPS; do
  STOP=$STEP
  if [[ "$STEP" == final ]]; then STOP=0; fi
  "${RUN[@]}" train "${TRAIN[@]}" "${START[@]}" --stop-after-step "$STOP"
  START=(--resume)
  for SPLIT in test; do
    "${RUN[@]}" infer "${EVAL[@]}" --checkpoint-step "$STEP" --split "$SPLIT"
    "${RUN[@]}" metrics "${EVAL[@]}" --checkpoint-step "$STEP" --split "$SPLIT"
  done
  LAST_STEP=$STEP
done
if [[ "$LAST_STEP" != final ]]; then
  "${RUN[@]}" train "${TRAIN[@]}" "${START[@]}" --stop-after-step 0
fi
' >> fst_outs/exp40_s2_U4.nohup.out 2>&1 < /dev/null &

  for SPLIT in validation test; do
```

**单独恢复训练。** 本组已有完整 checkpoint 时使用。0 直达 final，也可指定大于当前步数的绝对 local 暂停点。

```bash
EXPERIMENT=exp40_s2_U4
TRAIN_GPUS=0,1
MASTER_PORT=29751
STOP_AFTER_STEP=0
python scripts/run_exp40_seen10.py train --experiment "$EXPERIMENT" --resume --stop-after-step "$STOP_AFTER_STEP" --micro-batch 4 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --seed 42 --execute
```

**单节点推理与评测。** 从当前 YAML 评测列表选择已有 checkpoint，当前为 `STEP=4000` 或 `final`，`SPLIT=validation` 或 `test`。

```bash
EXPERIMENT=exp40_s2_U4
STEP=4000
SPLIT=test
EVAL_GPU=1
EVAL_ARGS=(--experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split "$SPLIT" --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute)
python scripts/run_exp40_seen10.py infer "${EVAL_ARGS[@]}" &&
  python scripts/run_exp40_seen10.py metrics "${EVAL_ARGS[@]}"
```

<a id="exp40-s2-u2-decay"></a>

### exp40_s2_U2_decay：复用标准 U2 的 local4000，后半程减权

训练从标准 `exp40_s2_U2` 的 local4000（累计16000）分叉，继续 **3550 步**。保持 `candidate_tau=1`，aux-loc 从 local4000 的 1 线性降至 local7550 的 0.5。保留原 7550 步学习率调度，恢复模型、optimizer、scheduler、各 rank 的 RNG 和 Trainer 状态。

**2026-12-27 保存与评测。** 省略 `training_checkpoint_steps`，按默认规则每 2000 步保存，另存 final。从 local4000 续训后新增 6000 和 7550 两份 checkpoint。`evaluation_steps: [4000, final]`，6000 仅用于恢复训练。

首次在训练服务器准备 `outputs/csgo_1b/exp40_s2_U2/` 下的 `resolved_config.yaml`、`experiment_plan.json` 和**完整** `checkpoint-4000/`（含 `global_step4000/`），无需另备 `exp39` 权重。入口将父 checkpoint 复制到 `outputs/csgo_1b/exp40_s2_U2_decay/checkpoint-4000/`，复制额外占约 9.5 GiB。新训练和评测使用独立目录。保持父实验的两卡、micro4、GAS16、seed42、minimal 后端及数据路径。 [配置](csgo_configs/exp40_s2_U2_decay.yaml)

**首次续训和 final 评测。** 首次不加 `--resume`，入口固定从父组 local4000 恢复。省略 `--stop-after-step` 会在 6000 保存后暂停，下例显式设为 0，经过 6000 保存后继续到 7550。4000 直接引用[标准 U2](#exp40-s2-u2-checkpoints) 的同节点结果，缺少的 split 可用父组的单节点命令补齐。这里只对 final 做新的 validation 和 test。

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
export PYTHONUNBUFFERED=1
EXPERIMENT=exp40_s2_U2_decay
TRAIN_GPUS=0,1
EVAL_GPU=1
MASTER_PORT=29752
RUN=(python scripts/run_exp40_seen10.py)
COMMON=(--experiment "$EXPERIMENT" --seed 42 --execute)
TRAIN=("${COMMON[@]}" --micro-batch 4 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT")
EVAL=("${COMMON[@]}" --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --cuda-devices "$EVAL_GPU")
"${RUN[@]}" train "${TRAIN[@]}" --asset-mode minimal --stop-after-step 0
for SPLIT in validation test; do
  "${RUN[@]}" infer "${EVAL[@]}" --checkpoint-step final --split "$SPLIT"
  "${RUN[@]}" metrics "${EVAL[@]}" --checkpoint-step final --split "$SPLIT"
done
' >> fst_outs/exp40_s2_U2_decay.nohup.out 2>&1 < /dev/null &
```

**单独恢复训练。** 子目录已有完整 checkpoint 后加 `--resume`，从本组最近的完整状态继续。0 直达 final，可在 4001～7550 中指定大于当前步数的暂停点。

```bash
EXPERIMENT=exp40_s2_U2_decay
TRAIN_GPUS=0,1
MASTER_PORT=29752
STOP_AFTER_STEP=0
python scripts/run_exp40_seen10.py train --experiment "$EXPERIMENT" --resume --stop-after-step "$STOP_AFTER_STEP" --micro-batch 4 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --seed 42 --execute
```

**单节点推理与评测。** `STEP=final` 即 7550，`SPLIT=validation` 或 `test`。

```bash
EXPERIMENT=exp40_s2_U2_decay
STEP=final
SPLIT=test
EVAL_GPU=1
EVAL_ARGS=(--experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split "$SPLIT" --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute)
python scripts/run_exp40_seen10.py infer "${EVAL_ARGS[@]}" &&
  python scripts/run_exp40_seen10.py metrics "${EVAL_ARGS[@]}"
```

### exp40_s2_both：exp39@12000 → Stage 2

P4＋U2：0～503步分别ramp到perception0.05／aux-loc1，attention=false、candidate_tau=1。主定位αloc=4，普通LR=2e-5、action connector／norm／projector LR=1e-4、warmup252、cosine minimum ratio=0.1。首次仅加载Stage 1模型权重，重新建立optimizer／scheduler／RNG。

**第一段：训练到local4000，保存后停止，再做该节点的validation与test。** 全程scheduler horizon仍为7550，不压缩为4000；local4000对应累计16000。此片段不会自动继续训练至final。

```bash
python scripts/run_exp40_seen10.py train --experiment "$EXPERIMENT" --stop-after-step 4000 --micro-batch 4 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --asset-mode minimal --execute

mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EXPERIMENT=exp40_s2_both
MASTER_PORT=29699
python scripts/run_exp40_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step 4000 --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices 0 --execute
python scripts/run_exp40_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step 4000 --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices 0 --execute
' >> fst_outs/exp40_s2_both_eval4000_cuda0.nohup.out 2>&1 < /dev/null &

python scripts/run_exp40_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step 4000 --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices 1 --execute
python scripts/run_exp40_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step 4000 --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices 1 --execute
python scripts/run_exp40_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step final --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices 1 --execute

mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EXPERIMENT=exp40_s2_both
MASTER_PORT=29699

python scripts/run_exp40_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step final --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices 1 --execute
' >> fst_outs/exp40_s2_both_eval4000_eval7550_cuda1.nohup.out 2>&1 < /dev/null &

python scripts/run_exp40_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step 4000 --split validation --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp40_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step 4000 --split validation --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
```


**第二段：需要继续时，从本实验4000完整状态恢复到final=7550，再做final的validation与test。** 这段单独手动执行，不与第一段并发；累计final=12000＋7550=19550，保留4000和7550两个完整checkpoint。

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EXPERIMENT=exp40_s2_both
TRAIN_GPUS=0
EVAL_GPU=0
MASTER_PORT=29699
python scripts/run_exp40_seen10.py train --experiment "$EXPERIMENT" --resume --stop-after-step 0 --micro-batch 4 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --execute
python scripts/run_exp40_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step final --split validation --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp40_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step final --split validation --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp40_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step final --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp40_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step final --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
' >> fst_outs/exp40_s2_both.nohup.out 2>&1 < /dev/null &
```


#### 中断恢复与结果解释

- exp40第一次保存前中断，没有可恢复checkpoint时，从首次train重新开始；有4000后不重跑首次train，先补缺失的4000评测，再按需运行第二段。7550训练完成后若只剩评测未完成，仅执行对应infer／metrics；不要对已完成训练再次调用resume train。
- 上述4000与final均保存完整optimizer／scheduler／RNG。恢复只接续本实验，不能把Stage 1或另一个辅助分支当作resume来源。所有首次初始化、恢复、评测均有实验身份与产物配置检查。
- 只需要单任务评测时，将同一节点infer和metrics中的 --task all 同步改为localization、gen或gen_continuous。最后一项只用于test。validation与test使用不同样本与输出目录，即使checkpoint相同也不是重复推理。
- exp39单阶段与exp40两阶段可以比较完整方案在相近更新预算下的表现；差异同时包含学习率路径、优化器重置与辅助目标。严格的辅助净增量仍需以后补同来源无辅助续训对照；本轮未额外创建该实验。
- 新预算按用户决定优先投入本节四组；旧exp38 final命令保留供历史复现，本次不自动运行或删改旧产物。

<a id="exp40-1-s2-both-20261113"></a>

## 2026-11-13：exp40_1_s2_both（exp39@16000，Stage 2 6000步）

已批准设计见[EXP40实验文档](CSGO_BENCHMARK_V2_EXP40_SEEN10.md#exp40-1-s2-both-20261113)。主定位αloc=4，P4 perception终值0.05／attention=false，U2 aux-loc终值1／candidate_tau=1；普通／活动LoRA LR=3e-5，action connector／norm／projector LR=1.5e-4；AdamW及其他设置继承原both。固定horizon6000、warmup200、辅助ramp400、cosine minimum ratio=0.1。有效基础batch128、seed42。

首次只加载 exp39/checkpoint-16000/model.safetensors，重建optimizer／scheduler／RNG；source仍属于原19550步调度。须同步该模型、checkpoint内trainer_state.json，以及exp39根目录resolved_config.yaml和experiment_plan.json。旧exp40的12000来源和7550调度保持不变。本组仅保存2000／4000／6000三个完整checkpoint，keep3，不重复导出根模型。

| Stage 2 checkpoint | 累计更新数 | validation | test |
|---|---:|---|---|
| 2000 | 18000 | 定位＋离散生成 | 定位＋离散＋连续生成 |
| 4000 | 20000 | 同上 | 同上 |
| 6000／final | **22000** | 同上 | 同上 |

本组累计22000比19550多2450步（12.53%），不能视为原19500／19550允许的50步误差。对比原both时同时改变来源、学习率和训练长度，只评价整体路线，辅助净收益仍需同来源／同调度的无辅助对照。

默认minimal资产；首次train可将 --asset-mode minimal 替换为 --asset-mode full --data-dir /path/to/preprocessed_data；后续resume／infer／metrics继承保存设置。基础模型迁移可在首次train附加 --model-path /path/to/UniLIP-1B --pi05-path /path/to/pi05_base。单卡micro4／GAS32；更改GPU数量时runner自动保持有效batch128，恢复须保持首次GPU数量、microbatch与seed。推理默认定位32／生成16，指标计算batch1；infer和metrics的batch参数需一致。

只读配置检查：

```bash
python scripts/run_exp40_seen10.py validate --experiment exp40_1_s2_both
```


### 首次完整串行流程：2000 → 4000 → 6000

在项目根目录和已配置依赖的环境执行。下面一次输入后，依次训练／保存2000并评测，再恢复到4000并评测，最后恢复到6000并评测。各训练段仍使用同一个6000步scheduler，不重新warmup；任一步失败将停止队列。GPU与端口按实际服务器调整，不与其他任务争用。本次仅提供命令，未运行。

此片段用于尚无本组checkpoint的首次启动；已有checkpoint时使用下方恢复片段。

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EXPERIMENT=exp40_1_s2_both
TRAIN_GPUS=1,3
EVAL_GPU=3
MASTER_PORT=29740
python scripts/run_exp40_seen10.py train --experiment "$EXPERIMENT" --stop-after-step 2000 --micro-batch 4 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --asset-mode minimal --execute
for STEP in 2000 4000 6000; do
  if [ "$STEP" -gt 2000 ]; then
    python scripts/run_exp40_seen10.py train --experiment "$EXPERIMENT" --resume --stop-after-step "$STEP" --micro-batch 4 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --execute
  fi
  python scripts/run_exp40_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
  python scripts/run_exp40_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
done
' >> fst_outs/exp40_1_s2_both.nohup.out 2>&1 < /dev/null &

python scripts/run_exp40_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp40_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
```


### 2026-11-18：补齐 local 2000 的评测并恢复训练

远端截图显示最新完整权重为 `checkpoint-2000`，Stage 2 已保存 2000/6000 步，累计 18000 步。早期日志曾记录 local 2290，恢复以落盘的 2000 步 checkpoint 为准。2000 步的 validation 定位／离散生成及 test 定位已完成。test 离散／连续预测已覆盖 20000 张／12800 帧，推理清单检查通过，但逐图指标检查分别为 4/10 和 0/10，两项汇总均为 `CHECK`。

下面先复用现有图片，执行 2000 步 test 的离散和连续 `metrics`。入口按任务计算全部十图的指标并汇总，离散已有的四图指标也会重算。之后从 `checkpoint-2000` 恢复到 local 4000，完成该节点的 validation 和 test，再从 `checkpoint-4000` 恢复到 local 6000／final 并评测。两个训练段均沿用原 6000 步调度及完整优化器状态。

在有效 Slurm GPU 分配内、UniLIP 环境和项目根目录执行。`TRAIN_GPUS=1,3`、`EVAL_GPU=1` 沿用本节示例，按实际分配调整编号，训练保持两卡、每卡 microbatch 4、GAS 16、seed 42；评测使用一张卡，定位 batch32、生成 batch16。日志追加到 `fst_outs/exp40_1_s2_both.nohup.out`，任一步报错即停止队列。

```bash
# local 2000：复用已有 test 图片，补齐两种生成评测
python scripts/run_exp40_seen10.py metrics "${EVAL_ARGS[@]}" --checkpoint-step 2000 --split test --task gen
python scripts/run_exp40_seen10.py metrics "${EVAL_ARGS[@]}" --checkpoint-step 2000 --split test --task gen_continuous
for STEP in 4000 6000; do

mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
export PYTHONUNBUFFERED=1
EXPERIMENT=exp40_1_s2_both
TRAIN_GPUS=3,5
EVAL_GPU=5
MASTER_PORT=29740
COMMON=(--experiment "$EXPERIMENT" --seed 42 --execute)
EVAL_ARGS=("${COMMON[@]}" --test-loc-batch-size 32 --test-gen-batch-size 16 --cuda-devices "$EVAL_GPU")

# 从本实验最新 checkpoint 分段恢复，并评测新节点
for STEP in 6000; do
  python scripts/run_exp40_seen10.py train "${COMMON[@]}" --resume --stop-after-step "$STEP" --micro-batch 4 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT"
  for SPLIT in test; do
    python scripts/run_exp40_seen10.py infer "${EVAL_ARGS[@]}" --checkpoint-step "$STEP" --split "$SPLIT" --task all
    python scripts/run_exp40_seen10.py metrics "${EVAL_ARGS[@]}" --checkpoint-step "$STEP" --split "$SPLIT" --task all
  done
done
' >> fst_outs/exp40_1_s2_both.nohup.out 2>&1 < /dev/null &


for SPLIT in validation test; do
```

查看进度可用 `tail -f fst_outs/exp40_1_s2_both.nohup.out`。若任务再次中断，按最新完整 checkpoint 和已有评测产物选择剩余命令。


### Slurm中断后：从已保存节点补评测并继续

先把 SAVED_STEP 设置为本组**最新完整checkpoint**的local step（2000、4000或6000），并保持首次训练的GPU数量和microbatch。片段先执行该checkpoint的评测，然后继续后续节点。若已经完成6000，只会执行6000的infer／metrics，不再调用train；如果第一次2000保存前中断且没有完整checkpoint，重新使用首次启动片段。

该片段不自动判断哪些评测已经完成，可按实际完成情况删去对应infer／metrics行。不要与首次队列同时运行，也不要跨实验恢复。

```bash
mkdir -p fst_outs
nohup bash -c '
set -euo pipefail
EXPERIMENT=exp40_1_s2_both
TRAIN_GPUS=1,3
EVAL_GPU=1
MASTER_PORT=29740
SAVED_STEP=2000
case "$SAVED_STEP" in
  2000|4000|6000) ;;
  *) echo "SAVED_STEP must be 2000, 4000, or 6000" >&2; exit 1 ;;
esac
for STEP in 2000 4000 6000; do
  if [ "$STEP" -lt "$SAVED_STEP" ]; then
    continue
  fi
  if [ "$STEP" -gt "$SAVED_STEP" ]; then
    python scripts/run_exp40_seen10.py train --experiment "$EXPERIMENT" --resume --stop-after-step "$STEP" --micro-batch 4 --cuda-devices "$TRAIN_GPUS" --master-port "$MASTER_PORT" --execute
  fi
  python scripts/run_exp40_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
  python scripts/run_exp40_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
  python scripts/run_exp40_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
  python scripts/run_exp40_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
done
' >> fst_outs/exp40_1_s2_both.nohup.out 2>&1 < /dev/null &
```


### 单独补指定节点的推理／评测

把 STEP 设置为2000、4000或final（本实验final=6000）。下面四条命令只评测，不训练；可按缺失项单独执行。validation与test使用不同样本和输出目录，二者不是重复推理。若只需单任务，将对应infer和metrics中的 --task all 同步改为localization、gen或gen_continuous；最后一项仅用于test。

```bash
EXPERIMENT=exp40_1_s2_both
EVAL_GPU=0
STEP=final
python scripts/run_exp40_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp40_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split validation --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp40_seen10.py infer --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
python scripts/run_exp40_seen10.py metrics --experiment "$EXPERIMENT" --checkpoint-step "$STEP" --split test --task all --test-loc-batch-size 32 --test-gen-batch-size 16 --seed 42 --cuda-devices "$EVAL_GPU" --execute
```


## B3 supplementary 的 Unseen-4 定位推理（2026-11-24）

在 10.119.46.67 上调用以下入口。zero-shot 使用本机的 exp37_s2_both/checkpoint-6000。100-shot 使用四个地图各自 support seed 0、适配 400 步的 checkpoint。备用服务器的权重卷通过只读 SSHFS 挂载到 `ours_recovery/weights`，本次挂载使用工作站转发的 SSH agent。首次使用 Hugging Face 模型 ID 的离线尝试在 tokenizer 查询 model_info 时退出，未产生预测。正式入口将原配置中的模型 ID 解析到已缓存的同一 revision `014c0583a0d4bedf29fbe2dbff4f865eb998e171`。

```bash
cd /home/jiahao/task/UniLIP/supp_vis_20261124/ours_recovery
CUDA_VISIBLE_DEVICES=0 bash ./run_loc_supp_vis.sh zero_shot
CUDA_VISIBLE_DEVICES=0 bash ./run_loc_supp_vis.sh cs_office
CUDA_VISIBLE_DEVICES=0 bash ./run_loc_supp_vis.sh de_golden
CUDA_VISIBLE_DEVICES=0 bash ./run_loc_supp_vis.sh de_palacio
CUDA_VISIBLE_DEVICES=0 bash ./run_loc_supp_vis.sh de_vertigo
```

实际调度在同一张 GPU 上启动 zero-shot 和逐图 100-shot 队列，后者依次调用四张地图。脚本从以上入口切到 `/home/jiahao/task/UniLIP` 运行原始 `eval_csgo_loc.py`，采用 crossmap_query_test、inference seed 42、batch 16 及冻结的 minimal asset manifest。展开后的 YAML 位于 `configs_supp_vis/`，逐帧预测和指标位于 `predictions/exp37_fs_both_zero_shot_supp_vis/` 与 `predictions/exp37_fs_both_<map>_100shot_supp_vis/`，日志位于 `logs/`。

### B3 只读权重挂载与验收命令

在已通过 SSH agent 转发获得备用服务器认证的 10.119.46.67 会话中，先挂载权重卷，并确认输出带 ro。四组 100-shot 推理及核验完成后再运行卸载命令。

```bash
cd /home/jiahao/task/UniLIP/supp_vis_20261124/ours_recovery
mkdir -p weights
mountpoint -q "$PWD/weights" || sshfs -o ro jiahao@10.119.46.65:/data/jiahao/UniLIP_outputs/outputs/csgo_1b "$PWD/weights"
findmnt -n -o SOURCE,OPTIONS -T "$PWD/weights"
```

在 ours_recovery 中运行下列 CPU 核验。首次取历史参考、首次记录允许误差的命令分别为 `verify_supp_vis.py freeze` 和 `audit_drift_supp_vis.py freeze`，保存文件为 `verification_reference_supp_vis.json` 和 `accepted_drift_criteria_supp_vis.json`。已存在的冻结文件可直接用于复查。严格核验单独记录数值一致性；允许误差的核验另写报告。需要核对数值偏差时，即使前者退出 1，仍运行后者。

```bash
cd /home/jiahao/task/UniLIP/supp_vis_20261124/ours_recovery
py=/home/jiahao/miniconda3/envs/UniLIP/bin/python
"$py" verify_supp_vis.py sanity10
for target in zero cs_office de_golden de_palacio de_vertigo; do
    "$py" verify_supp_vis.py "$target"
    "$py" audit_drift_supp_vis.py "$target"
done
"$py" audit_drift_supp_vis.py publish
```

逐帧预测为每个 `predictions/exp37_fs_both_*_supp_vis/loc_results.json`，对应的分图评价为同目录 `benchmark_csgo_v2_loc.json`。各目标的核验明细在 `verification_<target>_supp_vis.json` 与 `accepted_drift_<target>_supp_vis.json`，五组汇总在 `final_acceptance_supp_vis.json`。全部权重访问结束后执行：

```bash
cd /home/jiahao/task/UniLIP/supp_vis_20261124/ours_recovery
fusermount -u "$PWD/weights"
```

B3 最终核验：五组均完成，0-shot 有 8,000 行，四组 100-shot 各 2,000 行。同一查询集逐行匹配，无重复，GT 和协议一致。0-shot 四图的 16 个指标全精度复现历史值；100-shot 各图的四个指标均有环境差异，按允许误差复核后用于可视化，论文原指标保持原值。Office、Golden、Palacio、Vertigo 的四指标最大相对偏差分别为 0.29970538%、0.38889790%、0.16035889%、0.47929945%。`final_acceptance_supp_vis.json` 的 SHA-256 为 37c193d439db10a28d02df320c8e8e71776b744c6046ce42337a09847eea31b2。恢复图为父目录的 `ours_loc_unseen4.pdf`，预览为 `../preview/ours_loc_unseen4.png`。四图 0-shot 均无预测越界，仅 Office 100-shot 有 25/2,000 个预测位置超出像素边界 [0,1023]；12 个 yaw 直方图均覆盖 2,000 帧。其余逐图差值和来源见 `../REPORT.md`。

### Unseen-4 四组 50-shot 定位补齐（2026-11-24）

在主机 10.119.46.67 的已授权会话中使用同一张共享 GPU 0。四份已有 checkpoint 均来自 10.119.46.65 的只读挂载，分别使用地图独立的 50-shot、support seed 0 和第 400 步权重。冻结查询清单为 crossmap_query_test，每图 2,000 帧。推理采用 seed 42 和 batch 16，入口会生成带 `_50shot_supp_vis` 后缀的工作配置。已缓存 backbone revision 为 `014c0583a0d4bedf29fbe2dbff4f865eb998e171`。在具有备用机 SSH 认证或已转发 agent 的主机会话中先挂载并核对 ro 标记。

```bash
cd /home/jiahao/task/UniLIP/supp_vis_20261124/ours_recovery
mkdir -p weights
mountpoint -q "$PWD/weights" || sshfs -o ro jiahao@10.119.46.65:/data/jiahao/UniLIP_outputs/outputs/csgo_1b "$PWD/weights"
findmnt -n -o SOURCE,OPTIONS -T "$PWD/weights"
```

实际执行两条并行队列，各自按顺序运行两张地图。第一条队列为 Office → Palacio：

```bash
cd /home/jiahao/task/UniLIP/supp_vis_20261124/ours_recovery
CUDA_VISIBLE_DEVICES=0 bash ./run_loc_supp_vis.sh cs_office 50 &&
CUDA_VISIBLE_DEVICES=0 bash ./run_loc_supp_vis.sh de_palacio 50
```

第二条队列为 Golden → Vertigo：

```bash
cd /home/jiahao/task/UniLIP/supp_vis_20261124/ours_recovery
CUDA_VISIBLE_DEVICES=0 bash ./run_loc_supp_vis.sh de_golden 50 &&
CUDA_VISIBLE_DEVICES=0 bash ./run_loc_supp_vis.sh de_vertigo 50
```

四组输出分别位于 `predictions/exp37_fs_both_<map>_50shot_supp_vis/`。文件 `loc_results.json` 保存逐帧预测，`benchmark_csgo_v2_loc.json` 保存模型输出的汇总。两条队列和读取 checkpoint 的核验均结束后，可执行 `cd /home/jiahao/task/UniLIP/supp_vis_20261124/ours_recovery && fusermount -u "$PWD/weights"`。

50-shot CPU 核验使用下列入口。首次 `verify_50shot_supp_vis.py freeze` 将历史参考存入 `verification_reference_50shot_supp_vis.json`。该参考及 `accepted_drift_criteria_50shot_supp_vis.json` 在读取本批预测之前冻结。复查已有预测时，逐图保留严格核验和独立的允许误差审计；即使严格核验判为历史数值未完全复现，也读取第二级核验的详细结果。

```bash
cd /home/jiahao/task/UniLIP/supp_vis_20261124/ours_recovery
py=/home/jiahao/miniconda3/envs/UniLIP/bin/python
for map in cs_office de_golden de_palacio de_vertigo; do
    if ! "$py" verify_50shot_supp_vis.py "$map"; then
        echo "Strict audit requires review: $map"
    fi
    "$py" audit_drift_50shot_supp_vis.py "$map" || exit 1
done
"$py" audit_drift_50shot_supp_vis.py publish
```

四图共 8,000 条预测，样本顺序、真值、权重和协议通过；16 项模型汇总与按逐帧文件独立重算的值全部一致。相对历史，四个 run 的严格数值复现均未通过，全部应用既有授权误差标准，状态为 `accepted_environment_drift`。16 项偏差均小于各自历史均值的 0.5%，最大为 Golden pitch，4.358093738555908° → 4.336394309997559°，相对差 0.497911%。完整四图逐指标复算值、历史值和差值见父目录 `REPORT.md`，原始参考继续保留。最终 `final_acceptance_50shot_supp_vis.json` SHA-256 为 `ab98e17189e2230700bf43ad749953ee2444a859b09d359c3dcad7a4ea07a238`。
