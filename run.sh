#!/bin/bash

# === 參數設定 ===
INPUT_DICOM="/ssd8/bangkangchen/HW2/2_skull_ct/DICOM/I0"
OUTPUT_DIR="./output"
# ROI 座標範例 (x1,y1,x2,y2) - 針對 Skull CT 建議設定在頭骨中心
ROI_COORD="150,150,350,350"

# 定義多個品質點進行 R-D 曲線測試
QUALITIES=(10 50 100 250 500 1000)

# 建立輸出目錄
mkdir -p $OUTPUT_DIR

echo "=== 開始標準率失真 (Rate-Distortion) 實驗 ==="
echo "Quality,Size(Bytes),bpp,PSNR,RMSE"
echo "--------------------------------"

for Q in "${QUALITIES[@]}"
do
    MIC_FILE="$OUTPUT_DIR/skull_q$Q.bkmic"
    NPY_FILE="$OUTPUT_DIR/skull_q$Q.npy"
    
    # 1. 編碼 (不帶 ROI)
    # 程式現在會自動輸出原始大小、編碼大小與壓縮率
    ENCODE_OUT=$(python codec.py encode --input "$INPUT_DICOM" --output "$MIC_FILE" --quality "$Q")
    
    # 從輸出日誌中抓取數據
    BPP=$(echo "$ENCODE_OUT" | grep "位元率" | awk '{print $3}')
    SIZE=$(stat -c%s "$MIC_FILE")
    
    # 2. 執行解碼 (會輸出解碼後的檔案大小統計)
    python codec.py decode --input "$MIC_FILE" --output "$NPY_FILE" > /dev/null 2>&1
    
    # 3. 執行評估
    EVAL_OUT=$(python codec.py eval --input "$NPY_FILE" --output "$OUTPUT_DIR" --ref "$INPUT_DICOM" --quality "$Q")
    
    # 抓取 PSNR 與 RMSE
    PSNR=$(echo "$EVAL_OUT" | grep "PSNR" | awk '{print $2}')
    RMSE=$(echo "$EVAL_OUT" | grep "RMSE" | awk '{print $2}')
    
    # 4. 輸出 CSV 結果
    echo "$Q,$SIZE,$BPP,$PSNR,$RMSE"
done

echo ""
echo "=== 開始 ROI 消融實驗 (Ablation Study) ==="
echo "測試 Quality=100 下的 ROI 表現..."

ROI_MIC="$OUTPUT_DIR/skull_q100_ROI.bkmic"
ROI_NPY="$OUTPUT_DIR/skull_q100_ROI.npy"

# 1. 執行帶 ROI 的編碼
python codec.py encode --input "$INPUT_DICOM" --output "$ROI_MIC" --quality 100 --roi "$ROI_COORD"

# 2. 檢查 Header 資訊 (使用 BKMIC 標誌)
python codec.py inspect --input "$ROI_MIC"

# 3. 執行解碼與評估
python codec.py decode --input "$ROI_MIC" --output "$ROI_NPY" > /dev/null 2>&1
python codec.py eval --input "$ROI_NPY" --output "$OUTPUT_DIR" --ref "$INPUT_DICOM" --quality "100_ROI"

echo "實驗完成。請檢查 $OUTPUT_DIR 目錄下的數據與 png 圖表。"
