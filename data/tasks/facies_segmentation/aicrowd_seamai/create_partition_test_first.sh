#!/bin/bash

FIGURES_DIR=figures
rm -rf ${FIGURES_DIR}

python process.py \
    --data_dir original_data \
    --output_dir processed_data \
    --partition_method test_first \
    --n_val_samples 51 \
    --n_test_samples 200 \
    --figures_output_dir ${FIGURES_DIR}