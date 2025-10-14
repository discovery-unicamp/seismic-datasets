#!/bin/bash

FIGURES_DIR=figures
rm -rf ${FIGURES_DIR}

python process.py \
    --data_dir original_data \
    --output_dir processed_data \
    --figures_output_dir ${FIGURES_DIR} \
    --partition_method end \
    --val_ratio 0.1 \
    --test_ratio 90 \
    --step 2 \
    --seed 42