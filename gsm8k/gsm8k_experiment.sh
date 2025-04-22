
pip install -r requirements.txt

# train the model (finetune)
export CUDA_VISIBLE_DEVICES=0 && nohup python run_gsm8k_finetune_loftq.py \
--optimizer adarankgrad \
--lora_all_modules \
--output_dir results_adarankgrad_phi_2_lr_xi \
--pad_to_max_length \
--with_tracking &> results_adarankgrad_phi_2_lr_xi.txt &

# test the finetuend model:
export CUDA_VISIBLE_DEVICES=1 && nohup python test_gsm8K.py \
    --full_precision true \
    --batch_size 128 &> test_result.txt &
