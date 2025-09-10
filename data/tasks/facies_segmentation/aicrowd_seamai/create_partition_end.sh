#!/bin/bash

python process.py \
    --data_dir original_data \
    --output_dir processed_data \
    --partition_method end \
    --val_ratio 0.1 \
    --test_ratio 0.1 \
    --seed 42