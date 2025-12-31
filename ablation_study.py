import argparse
import pydicom
import numpy as np
import os
import struct
import subprocess
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import bkmic_utils as utils # 用於取得自動 ROI 邏輯

def get_roi_mask(shape, roi):
    """根據 ROI 座標產生遮罩"""
    mask = np.zeros(shape, dtype=bool)
    if roi:
        rx1, ry1, rx2, ry2 = roi
        mask[ry1:ry2, rx1:rx2] = True
    return mask

def calculate_detailed_metrics(orig_hu, recon_hu, roi):
    """計算全域與 ROI 區域的 RMSE"""
    # 全域 RMSE
    global_mse = np.mean((orig_hu - recon_hu)**2)
    global_rmse = np.sqrt(global_mse)
    
    # ROI RMSE (僅計算感興趣區域)
    if roi:
        rx1, ry1, rx2, ry2 = roi
        # 確保邊界不溢出
        h, w = orig_hu.shape
        rx1, rx2 = max(0, rx1), min(w, rx2)
        ry1, ry2 = max(0, ry1), min(h, ry2)
        
        roi_orig = orig_hu[ry1:ry2, rx1:rx2]
        roi_recon = recon_hu[ry1:ry2, rx1:rx2]
        roi_rmse = np.sqrt(np.mean((roi_orig - roi_recon)**2))
    else:
        roi_rmse = global_rmse
        
    return global_rmse, roi_rmse

def visualize_ablation_results(orig_hu, b_recon, r_recon, roi, output_path, quality):
    """視覺化消融實驗結果：對照原始圖、重建圖與誤差圖"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    # 計算誤差熱圖
    b_error = np.abs(orig_hu - b_recon)
    r_error = np.abs(orig_hu - r_recon)
    
    titles = [
        "Original HU Image", "Baseline Reconstruction", "ROI-Aware Reconstruction",
        "ROI Area Visualization", "Baseline Error Map", "ROI-Aware Error Map"
    ]
    
    imgs = [orig_hu, b_recon, r_recon, orig_hu, b_error, r_error]
    cmaps = ['gray', 'gray', 'gray', 'gray', 'hot', 'hot']
    
    for i, ax in enumerate(axes.flat):
        # 誤差圖設定顯示上限以利對照
        vmax = 150 if i >= 4 else None
        im = ax.imshow(imgs[i], cmap=cmaps[i], vmax=vmax)
        ax.set_title(titles[i], fontsize=12)
        ax.axis('off')
        
        # 在特定子圖上繪製紅框標示 ROI
        if roi and i in [0, 1, 2, 3]:
            rx1, ry1, rx2, ry2 = roi
            rect = patches.Rectangle((rx1, ry1), rx2-rx1, ry2-ry1, linewidth=2, edgecolor='r', facecolor='none', label='ROI')
            ax.add_patch(rect)
        
        if i >= 4: # 為誤差圖添加 Colorbar
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label('HU Error')

    plt.suptitle(f"Ablation Analysis: Global Baseline vs ROI-Aware (Delta={quality})", fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"[視覺化] 消融對照圖已儲存至: {output_path}")

def run_test(dicom_path, quality, roi_str, mode_name):
    """執行單次編解碼測試，回傳位元率與重建影像數據"""
    temp_bin = f"temp_{mode_name}.bkmic"
    temp_npy = f"temp_{mode_name}.npy"
    
    # 1. 執行編碼
    cmd_enc = ["python", "codec.py", "encode", "--input", dicom_path, "--output", temp_bin, "--quality", str(quality)]
    if roi_str:
        cmd_enc.extend(["--roi", roi_str])
    
    subprocess.run(cmd_enc, capture_output=True)
    
    # 計算 bpp
    ds = pydicom.dcmread(dicom_path)
    h, w = ds.pixel_array.shape
    file_size = os.path.getsize(temp_bin)
    bpp = (file_size * 8) / (w * h)
    
    # 2. 執行解碼
    cmd_dec = ["python", "codec.py", "decode", "--input", temp_bin, "--output", temp_npy]
    subprocess.run(cmd_dec, capture_output=True)
    
    # 3. 讀取重建數據 (HU Domain)
    if os.path.exists(temp_npy):
        recon_hu = np.load(temp_npy).astype(np.float64)
    else:
        # 若解碼失敗則傳回空陣列
        recon_hu = np.zeros((h, w))
    
    # 清理暫存檔
    if os.path.exists(temp_bin): os.remove(temp_bin)
    
    return bpp, recon_hu, temp_npy

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BKMIC ROI 消融實驗分析工具")
    parser.add_argument("--input", required=True, help="DICOM 檔案路徑")
    parser.add_argument("--quality", default="50", help="量化步長 Delta")
    parser.add_argument("--roi", required=True, help="指定 ROI 座標 (x1,y1,x2,y2) 或 'auto'")
    args = parser.parse_args()

    # 1. 準備原始影像數據
    ds = pydicom.dcmread(args.input)
    slope = getattr(ds, 'RescaleSlope', 1)
    intercept = getattr(ds, 'RescaleIntercept', 0)
    orig_hu = ds.pixel_array.astype(np.float64) * slope + intercept
    
    # 2. 處理 ROI 座標邏輯 (支援 auto)
    roi_coords = None
    if args.roi == "auto":
        print("[偵測] 執行自動 ROI 偵測...")
        # 呼叫與編碼器相同的偵測邏輯
        roi_coords = utils.get_auto_roi(ds.pixel_array) 
    else:
        roi_coords = tuple(map(int, args.roi.split(',')))

    print(f"\n[實驗開始] 檔案: {os.path.basename(args.input)} (Quality Δ={args.quality})")
    print(f"[ROI 座標] {'自動' if args.roi == 'auto' else '手動'}: {roi_coords}")
    print("-" * 80)
    print(f"{'編碼模式':<18} | {'位元率 (bpp)':<12} | {'全域 RMSE':<12} | {'ROI 區域 RMSE':<10}")
    print("-" * 80)

    # 3. 測試 Global Baseline (不使用 ROI 參數)
    b_bpp, b_recon, b_npy = run_test(args.input, args.quality, None, "baseline")
    b_g_rmse, b_r_rmse = calculate_detailed_metrics(orig_hu, b_recon, roi_coords)
    print(f"{'Global Baseline':<18} | {b_bpp:>12.4f} | {b_g_rmse:>12.4f} | {b_r_rmse:>10.4f}")

    # 4. 測試 ROI-Aware (使用傳入的 ROI 參數)
    r_bpp, r_recon, r_npy = run_test(args.input, args.quality, args.roi, "roi")
    r_g_rmse, r_r_rmse = calculate_detailed_metrics(orig_hu, r_recon, roi_coords)
    print(f"{'ROI-Aware':<18} | {r_bpp:>12.4f} | {r_g_rmse:>12.4f} | {r_r_rmse:>10.4f} (精準保護)")
    print("-" * 80)

    # 5. 執行視覺化對照
    vis_filename = f"ablation_vis_{os.path.basename(args.input)}_Q{args.quality}.png"
    visualize_ablation_results(orig_hu, b_recon, r_recon, roi_coords, vis_filename, args.quality)

    # 清理殘留 npy
    if os.path.exists(b_npy): os.remove(b_npy)
    if os.path.exists(r_npy): os.remove(r_npy)
    
    print("\n[分析完成] 數據與視覺化結果已備妥。")