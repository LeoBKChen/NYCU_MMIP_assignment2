import numpy as np
import matplotlib.pyplot as plt
import pydicom
import os

def get_auto_roi(img, threshold=200):
    """基於 HU 門檻值的自動 ROI 偵測"""
    coords = np.argwhere(img > threshold)
    if coords.size == 0: return None
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)
    padding = 10
    h, w = img.shape
    x_min, y_min = max(0, x_min - padding), max(0, y_min - padding)
    x_max, y_max = min(w, x_max + padding), min(h, y_max + padding)
    return (int(x_min), int(y_min), int(x_max), int(y_max))

def calculate_metrics(orig, recon):
    """計算 PSNR 與 RMSE"""
    mse = np.mean((orig.astype(np.float64) - recon.astype(np.float64))**2)
    psnr = 10 * np.log10((65535**2) / mse) if mse > 0 else 100
    rmse = np.sqrt(mse)
    return psnr, rmse

def save_qualitative_plot(orig, recon, output_path, tag):
    """產生定性分析三拼圖"""
    diff = np.abs(orig.astype(np.float64) - recon.astype(np.float64))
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
    # 固定刻度以利實驗對照
    plt.imshow(diff, cmap='hot', vmin=0, vmax=200)
    plt.title("Absolute Error Map")
    plt.colorbar(label='HU Difference')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()