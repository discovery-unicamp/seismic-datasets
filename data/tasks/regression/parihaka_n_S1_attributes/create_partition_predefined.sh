#!/bin/bash

python process.py \
    --data_dir original_data/Parihaka.n/S1/data/ \
    --attributes_dir original_data/Parihaka.n/S1/attributes/ \
    --output_dir processed_data \
    --partition_method predefined