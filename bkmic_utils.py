import numpy as np
import matplotlib.pyplot as plt
import pydicom
import os

# def get_auto_roi(img, threshold=200):
#     """基於 HU 門檻值的自動 ROI 偵測"""
#     coords = np.argwhere(img > threshold)
#     if coords.size == 0: return None
#     y_min, x_min = coords.min(axis=0)
#     y_max, x_max = coords.max(axis=0)
#     padding = 10
#     h, w = img.shape
#     x_min, y_min = max(0, x_min - padding), max(0, y_min - padding)
#     x_max, y_max = min(w, x_max + padding), min(h, y_max + padding)
#     return (int(x_min), int(y_min), int(x_max), int(y_max))

def get_auto_roi(img, base_threshold=500):
    """
    1. 提高 HU 門檻至 500 (聚焦骨骼/高密度組織)。
    2. 結合百分位數，避免因為全域數值偏高導致 ROI 失效。
    """
    # 結合絕對門檻與相對強度 (取前 5% 強度的像素點)
    percentile_threshold = np.percentile(img, 95)
    effective_threshold = max(base_threshold, percentile_threshold)
    
    coords = np.argwhere(img > effective_threshold)
    
    if coords.size == 0:
        # 如果找不到特高密度區，退而求其次使用中間 50% 區域
        h, w = img.shape
        return (int(w*0.25), int(h*0.25), int(w*0.75), int(h*0.75))
    
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)
    
    # 加入邊界緩衝並限制在影像範圍內
    padding = 15
    h, w = img.shape
    x_min, y_min = max(0, x_min - padding), max(0, y_min - padding)
    x_max, y_max = min(w, x_max + padding), min(h, y_max + padding)
    
    # 檢查：如果 ROI 幾乎佔滿整張圖 (超過 80%)，則強行縮小範圍
    if (x_max - x_min) * (y_max - y_min) > (w * h * 0.8):
        # 取得最強度中心的 40% 區域
        center_y, center_x = (y_max + y_min) // 2, (x_max + x_min) // 2
        half_w, half_h = w // 4, h // 4
        return (max(0, center_x-half_w), max(0, center_y-half_h), 
                min(w, center_x+half_w), min(h, center_y+half_h))

    return (int(x_min), int(y_min), int(x_max), int(y_max))


def calculate_metrics(orig, recon):
    """計算 PSNR 與 RMSE"""
    mse = np.mean((orig.astype(np.float64) - recon.astype(np.float64))**2)
    psnr = 10 * np.log10((65535**2) / mse) if mse > 0 else 100
    rmse = np.sqrt(mse)
    return psnr, rmse


def save_qualitative_plot(orig, recon, output_path, tag):
    """
    產生定性分析三拼圖，並額外儲存三張獨立的子圖。
    
    Args:
        orig (np.ndarray): 原始影像數據 (HU 域)
        recon (np.ndarray): 重建影像數據 (HU 域)
        output_path (str): 合併圖檔的儲存路徑
        tag (str): 品質標籤 (例如 "Quality 10")
    """
    # 計算絕對誤差
    diff = np.abs(orig.astype(np.float64) - recon.astype(np.float64))
    
    # 1. 產生並儲存三合一對照圖
    plt.figure(figsize=(15, 5))
    
    plt.subplot(131)
    plt.imshow(orig, cmap='gray')
    plt.title("Original (16-bit)")
    plt.axis('off')
    
    plt.subplot(132)
    plt.imshow(recon, cmap='gray')
    plt.title(f"Reconstructed ({tag})")
    plt.axis('off')
    
    plt.subplot(133)
    # 固定刻度以利實驗對照 (vmin=0, vmax=200 代表 HU 差異)
    plt.imshow(diff, cmap='hot', vmin=0, vmax=200)
    plt.title("Absolute Error Map")
    plt.colorbar(label='HU Difference')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    
    # 2. 分別儲存三張獨立的子圖
    base_path, ext = os.path.splitext(output_path)
    
    # 儲存 Original
    plt.figure(figsize=(5, 5))
    plt.imshow(orig, cmap='gray')
    plt.axis('off')
    plt.savefig(f"{base_path}_orig{ext}", dpi=200, bbox_inches='tight', pad_inches=0)
    plt.close()
    
    # 儲存 Reconstructed
    plt.figure(figsize=(5, 5))
    plt.imshow(recon, cmap='gray')
    plt.axis('off')
    plt.savefig(f"{base_path}_recon{ext}", dpi=200, bbox_inches='tight', pad_inches=0)
    plt.close()
    
    # 儲存 Absolute Error Map (包含 colorbar 方便讀取數值)
    plt.figure(figsize=(6, 5))
    plt.imshow(diff, cmap='hot', vmin=0, vmax=200)
    plt.axis('off')
    plt.colorbar(label='HU Difference')
    plt.savefig(f"{base_path}_error{ext}", dpi=200, bbox_inches='tight', pad_inches=0.1)
    plt.close()

    print(f"視覺化結果已儲存至: {output_path} 以及對應的獨立子圖檔案。")