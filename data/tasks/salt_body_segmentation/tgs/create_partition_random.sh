#!/bin/bash

python process.py \
    --data_dir original_data/tgs \
    --output_dir processed_data \
    --partition_method random \
    --val_ratio 0.1 \
    --test_ratio 0.2 \
    --seed 42