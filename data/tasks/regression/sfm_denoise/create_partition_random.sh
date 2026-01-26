#!/bin/bash

python process.py \
    --root_dir original_data/Denoise \
    --partition_method random \
    --val_ratio 0.1 \
    --seed 42 \
    --figures_output_dir figures