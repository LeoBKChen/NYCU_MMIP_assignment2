import os
import pandas as pd
import matplotlib.pyplot as plt
import argparse

def analyze_dataset(results_dir):
    """
    讀取實驗目錄下的所有 CSV 結果，計算平均值並繪圖。
    """
    files = [f for f in os.listdir(results_dir) if f.endswith('_batch_results.csv')]
    if not files:
        print("找不到批次結果檔案。")
        return

    all_data = []
    for f in files:
        df = pd.read_csv(os.path.join(results_dir, f))
        all_data.append(df)
    
    summary = pd.concat(all_data).groupby('Quality').mean().reset_index()
    summary.to_csv(os.path.join(results_dir, 'final_dataset_summary.csv'), index=False)
    
    print("\n--- 資料集整體平均結果 ---")
    print(summary)

    # 繪製 R-D 曲線 (Rate-Distortion Curve)
    plt.figure(figsize=(10, 6))
    plt.plot(summary['bpp'], summary['PSNR'], marker='o', linestyle='-', color='b', linewidth=2)
    plt.title('Dataset Average Rate-Distortion Curve')
    plt.xlabel('Bitrate (bpp)')
    plt.ylabel('Average PSNR (dB)')
    plt.grid(True)
    plt.savefig(os.path.join(results_dir, 'dataset_rd_curve.png'))
    plt.close()
    print(f"\n整體 R-D 曲線已儲存至: {os.path.join(results_dir, 'dataset_rd_curve.png')}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, help="結果儲存目錄")
    args = parser.parse_args()
    analyze_dataset(args.dir)