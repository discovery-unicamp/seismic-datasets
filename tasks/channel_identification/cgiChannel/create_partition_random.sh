#!/bin/bash

python create_dataset.py \
    --data_dir ../../../data/original/cgiChannel/Assorted_Channel_Seismic_300-349/ ../../../data/original/cgiChannel/Assorted_Channel_Seismic_350-399/ \
    --label_dir ../../../data/original/cgiChannel/Assorted_Channel_Label_300-349/ ../../../data/original/cgiChannel/Assorted_Channel_Label_350-399/ \
    --output_dir processed_data \
    --partition_method random \
    --val_ratio 0.1 \
    --test_ratio 0.2 \
    --seed 42