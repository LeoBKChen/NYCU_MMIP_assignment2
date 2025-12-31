#!/bin/bash
echo "Initializing clean environment for BKMIC Codec..."

# 定義本地套件目錄路徑
LOCAL_LIB="$(pwd)/local_lib"
mkdir -p "$LOCAL_LIB"

# 1. 嘗試檢測 python3 是否可用
if ! command -v python3 &> /dev/null; then
    echo "錯誤: 系統未安裝 python3。請先安裝 Python 3.7+。"
    exit 1
fi

# 2. 核心對策：解決缺失 pip 的問題
# 檢查是否有內建 pip，如果沒有，則下載獨立的 pip (Standalone zipapp)
if ! python3 -m pip --version &> /dev/null; then
    echo "系統缺失 pip，正在下載獨立版 pip 以進行引導..."
    # 使用 curl 或 wget 下載獨立運行的 pip
    if command -v curl &> /dev/null; then
        curl -sSL https://bootstrap.pypa.io/pip/pip.pyz -o pip.pyz
    elif command -v wget &> /dev/null; then
        wget -q https://bootstrap.pypa.io/pip/pip.pyz -O pip.pyz
    else
        echo "錯誤: 系統缺失 curl 或 wget，無法下載 pip。請手動下載 https://bootstrap.pypa.io/pip/pip.pyz 並命名為 pip.pyz 放在本目錄。"
        exit 1
    fi
    
    PIP_CMD="python3 pip.pyz"
else
    PIP_CMD="python3 -m pip"
fi

# 3. 執行安裝
echo "正在將套件安裝至本地目錄: $LOCAL_LIB ..."
$PIP_CMD install -r requirements.txt -t "$LOCAL_LIB" --upgrade

# 檢查安裝是否成功
if [ $? -ne 0 ]; then
    echo "錯誤: 套件安裝失敗。請檢查網路連線或 requirements.txt 內容。"
    exit 1
fi

# 清理暫存的獨立版 pip
if [ -f "pip.pyz" ]; then rm pip.pyz; fi

# 4. 產生環境啟用腳本
cat <<EOF > activate_env.sh
#!/bin/bash
# 取得目前腳本所在目錄的絕對路徑
ABS_PATH="\$(cd "\$(dirname "\${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="\$PYTHONPATH:\$ABS_PATH/local_lib"
echo "BKMIC 環境已啟用。PYTHONPATH 已設定。"
EOF

chmod +x activate_env.sh

source activate_env.sh

echo "-------------------------------------------------------"
echo "環境建置成功！"
echo "1. 啟用環境: source activate_env.sh (已啟用)"
echo "2. 一鍵執行測試: ./run_test.sh"
echo ""
echo "終端機手動執行指令範例 (針對指定路徑):"
echo "-------------------------------------------------------"
echo "# 編碼指令"
echo "python3 codec.py encode --input $TEST_PATH --output test.bkmic --quality 10"
echo ""
echo "# 解碼指令"
echo "python3 codec.py decode --input test.bkmic --output test_recon"
echo ""
echo "# 評估指令"
echo "python3 codec.py eval --input test_recon.npy --ref $TEST_PATH"
echo "-------------------------------------------------------"

./run_test.sh