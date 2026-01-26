#!/bin/bash

python process.py \
    --data_dir original_data/Thebe_npz \
    --output_dir processed_data \
    --patch_size 96 \
    --step_size 48 \
    --mask_percentage 0.03 \
    --partition_method predefined \
    --figures_output_dir figures 