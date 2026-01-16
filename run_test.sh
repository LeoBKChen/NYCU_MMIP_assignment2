#!/bin/bash
source activate_env.sh

echo "--- 執行測試編碼 (Quality=10) ---"
python3 codec.py encode --input ./Test_Data/I0 --output ./output/test_output.bkmic --quality 10

echo -e "\n--- 執行測試解碼 ---"
python3 codec.py decode --input ./output/test_output.bkmic --output ./output/test_recon

echo -e "\n--- 執行品質評估 ---"
python3 codec.py eval --input ./output/test_recon.npy --output ./output --ref ./Test_Data/I0 --quality 10
