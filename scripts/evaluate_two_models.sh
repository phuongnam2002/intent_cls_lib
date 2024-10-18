export WANDB_ENTITY="va_team"
export WANDB_PROJECT="intent-cls"
export PYTHONPATH=./
export CUDA_VISIBLE_DEVICES=0

python eval_two_models.py \
    --train_file /home/namdp/intent_cls/data/train/data_binary.json \
    --validation_file data/benchmark/bm_binary.json \
    --test_file /home/namdp/intent_cls/data/benchmark/bm_binary.json \
    --text_column_names question \
    --label_column_name intent \
    --model_name_or_path /home/namdp/intent_cls/bge \
    --model_binary_name_or_path /home/namdp/intent_cls/bge_binary \
    --model_six_name_or_path /home/namdp/intent_cls/bge_six \
    --max_seq_length 128 \
    --per_device_train_batch_size 128 \
    --gradient_accumulation_steps 1 \
    --do_train \
    --do_eval \
    --do_predict \
    --bf16 \
    --num_train_epochs 20 \
    --learning_rate 1e-5 \
    --warmup_ratio 0.05 \
    --weight_decay 0.01 \
    --logging_strategy steps \
    --logging_steps 10 \
    --eval_steps 23 \
    --evaluation_strategy steps \
    --save_steps 23 \
    --save_strategy steps \
    --save_total_limit 1 \
    --metric_for_best_model f1 \
    --load_best_model_at_end \
    --early_stopping_patience 12 \
    --output_dir bge_binary \
    --run_name namdp_UAE_M10  \
    --overwrite_output_dir \
    --logging_first_step True \
    --report_to wandb
