#!/bin/bash
# 取得目前腳本所在目錄的絕對路徑
ABS_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$PYTHONPATH:$ABS_PATH/local_lib"
echo "BKMIC 環境已啟用。PYTHONPATH 已設定。"
