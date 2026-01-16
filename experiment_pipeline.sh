#!/bin/bash

# === 參數設定 ===
# DATASET_DIR="/ssd8/bangkangchen/HW2/2_skull_ct/DICOM"
DATASET_DIR="/ssd8/bangkangchen/HW2/2_skull_ct/PIPELINE_TEST"

# DATASET_DIR="/ssd8/bangkangchen/HW2/MRI-DIR/1.3.6.1.4.1.14519.5.2.1.1706.4996.104717277025543278085158071579"

# OUTPUT_DIR="./output_dataset/MRI-DIR_experiment"
OUTPUT_DIR="./output_dataset/skull_experiment"

QUALITIES=(10 50 100)

mkdir -p $OUTPUT_DIR

echo "=== 開始資料集批次處理實驗 ==="
echo "資料集路徑: $DATASET_DIR"

# 獲取資料集檔案列表
FILES=$(ls $DATASET_DIR)

for Q in "${QUALITIES[@]}"
do
    echo "------------------------------------------------"
    echo "正在處理品質點: Q=$Q ..."
    CSV_LOG="$OUTPUT_DIR/results_q${Q}_batch_results.csv"
    echo "Quality, Filename,Size,bpp,PSNR,RMSE" > $CSV_LOG
    
    for FILE in $FILES
    do
        IN_PATH="$DATASET_DIR/$FILE"
        [ -f "$IN_PATH" ] || continue 
        
        MIC_FILE="$OUTPUT_DIR/${FILE}_q$Q.bkmic"
        NPY_FILE="$OUTPUT_DIR/${FILE}_q$Q.npy"
        
        echo "[處理檔案: $FILE]"
        
        # 1. 編碼
        CMD_ENC="python3 codec.py encode --input $IN_PATH --output $MIC_FILE --quality $Q"
        echo "執行指令: $CMD_ENC"
        ENC_LOG=$($CMD_ENC)
        BPP=$(echo "$ENC_LOG" | grep "RESULT_BPP" | awk '{print $2}')
        SIZE=$(echo "$ENC_LOG" | grep "RESULT_SIZE" | awk '{print $2}')
        
        # 2. 解碼 (移除重導向以方便除錯)
        CMD_DEC="python3 codec.py decode --input $MIC_FILE --output $NPY_FILE"
        echo "執行指令: $CMD_DEC"
        $CMD_DEC
        
        # 3. 評估 (檢查解碼檔案是否存在)
        if [ -f "$NPY_FILE" ] || [ -f "$NPY_FILE.npy" ]; then
            # NumPy save 可能會自動補上 .npy，修正路徑以確保評估程式能讀取
            ACTUAL_NPY="$NPY_FILE"
            if [ ! -f "$ACTUAL_NPY" ]; then ACTUAL_NPY="$NPY_FILE.npy"; fi
            
            CMD_EVAL="python3 codec.py eval --input $ACTUAL_NPY --output $OUTPUT_DIR --ref $IN_PATH --quality $Q"
            echo "執行指令: $CMD_EVAL"
            EVAL_LOG=$($CMD_EVAL)
            PSNR=$(echo "$EVAL_LOG" | grep "RESULT_PSNR" | awk '{print $2}')
            RMSE=$(echo "$EVAL_LOG" | grep "RESULT_RMSE" | awk '{print $2}')
            
            echo "$Q,$FILE,$SIZE,$BPP,$PSNR,$RMSE" >> $CSV_LOG
            
            # # 刪除暫存編解碼檔案
            rm "$MIC_FILE"
            # rm "$MIC_FILE" "$ACTUAL_NPY"
        else
            echo "警告: 解碼失敗，跳過 $FILE 的評估。"
        fi
        echo ""
    done
done

# === 執行整體分析 ===
echo "=== 執行資料集整體統計分析 ==="
CMD_BATCH="python3 batch_analysis.py --dir $OUTPUT_DIR"
echo "執行指令: $CMD_BATCH"
$CMD_BATCH

echo "實驗結束。結果與圖表位於 $OUTPUT_DIR"