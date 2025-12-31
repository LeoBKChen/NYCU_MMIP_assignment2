#!/bin/bash

# --- 設定路徑 ---
SKULL_DCM="/ssd8/bangkangchen/HW2/2_skull_ct/DICOM/I10"
MRI_DCM="/ssd8/bangkangchen/HW2/MRI-DIR/1.3.6.1.4.1.14519.5.2.1.1706.4996.104717277025543278085158071579/1-15.dcm"

# --- 執行 Skull CT 消融實驗 ---
# 假設 ROI 座標為 150,150,350,350 (覆蓋骨頭區域)
echo "正在計算 Skull CT 數據..."
python ablation_study.py --input $SKULL_DCM --quality 50 --roi "auto"

# --- 執行 MRI-DIR 消融實驗 ---
# 假設 ROI 座標為 100,100,400,400 (覆蓋腦部區域)
echo -e "\n正在計算 MRI-DIR 數據..."
python ablation_study.py --input $MRI_DCM --quality 50 --roi "auto"

echo -e "\n計算完成。請將上方輸出的數值填入 LaTeX 表格中。"