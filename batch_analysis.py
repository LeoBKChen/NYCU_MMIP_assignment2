import os
import pandas as pd
import matplotlib.pyplot as plt
import argparse

def analyze_dataset(results_dir, dataset_name):
    """
    讀取實驗目錄下的所有 CSV 結果，計算平均值並繪圖，同時輸出 LaTeX 格式表格。
    """
    if not os.path.exists(results_dir):
        print(f"錯誤：找不到目錄 {results_dir}")
        return

    # 匹配批次結果檔案
    files = [f for f in os.listdir(results_dir) 
             if f.endswith('_batch_results.csv') and f != 'final_dataset_summary.csv']
    
    if not files:
        print(f"在 {results_dir} 中找不到批次結果檔案 (*_batch_results.csv)。")
        return

    print(f"找到 {len(files)} 個批次結果檔案，開始彙整 {dataset_name} 數據...")

    all_data = []
    for f in files:
        try:
            df = pd.read_csv(os.path.join(results_dir, f))
            if not df.empty:
                all_data.append(df)
        except Exception as e:
            print(f"讀取 {f} 失敗: {e}")
    
    if not all_data:
        print("沒有有效的數據可供分析。")
        return

    # 計算平均值
    summary = pd.concat(all_data).groupby('Quality').mean(numeric_only=True).reset_index()
    
    # 儲存 CSV 摘要
    summary_path = os.path.join(results_dir, f'{dataset_name.lower().replace("-", "_")}_summary.csv')
    summary.to_csv(summary_path, index=False)
    
    print(f"\n--- {dataset_name} 資料集整體平均結果 ---")
    print(summary)

    # --- 生成 LaTeX 表格內容 ---
    try:
        tex_rows = []
        for _, row in summary.sort_values('Quality').iterrows():
            # 假設 CSV 欄位名稱為 Quality, Compressed_Size, bpp, RMSE, PSNR
            # 如果您的 CSV 欄位名稱不同，請在此處調整
            delta = int(row['Quality'])
            avg_size = f"{row.get('Size', 0):,.0f}" # 加上千分位
            bpp = f"{row['bpp']:.2f}"
            rmse = f"{row['RMSE']:.2f}"
            psnr = f"{row['PSNR']:.2f}"
            tex_rows.append(f"        {delta:<4} & {avg_size:<14} & {bpp:<18} & {rmse:<14} & {psnr:<15} \\\\")

        table_body = "\n".join(tex_rows)
        
        latex_template = f"""\\subsubsection{{Dataset: {dataset_name} Results}}
\\begin{{table}}[H]
    \\centering
    \\caption{{Average R-D Performance for {dataset_name}.}}
    \\label{{tab:{dataset_name.lower().replace("-", "_")}_rd}}
    \\begin{{tabular}}{{@{{}}lllll@{{}}}}
        \\toprule
        $\\Delta$ & Avg. Size (Bytes) & Avg. Bitrate (bpp) & Avg. RMSE & Avg. PSNR (dB) \\\\ \\midrule
{table_body}
        \\bottomrule
    \\end{{tabular}}
\\end{{table}}"""

        tex_path = os.path.join(results_dir, f'{dataset_name.lower().replace("-", "_")}_results.tex')
        with open(tex_path, 'w', encoding='utf-8') as f:
            f.write(latex_template)
        print(f"LaTeX 表格已儲存至: {tex_path}")

    except Exception as e:
        print(f"生成 LaTeX 表格失敗: {e}")

    # 繪圖
    try:
        plt.figure(figsize=(10, 6))
        plot_data = summary.sort_values('bpp')
        plt.plot(plot_data['bpp'], plot_data['PSNR'], marker='o', color='b', linewidth=2, label=f'{dataset_name} Avg')
        plt.title(f'{dataset_name} Average Rate-Distortion Curve')
        plt.xlabel('Bitrate (bpp)')
        plt.ylabel('Average PSNR (dB)')
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.legend()
        save_path = os.path.join(results_dir, f'{dataset_name.lower().replace("-", "_")}_rd_curve.png')
        plt.savefig(save_path, dpi=200)
        plt.close()
        print(f"圖表已儲存至: {save_path}")
    except Exception as e:
        print(f"繪圖失敗: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, help="結果 CSV 檔案所在的目錄")
    parser.add_argument("--name", default="Skull-CT", help="資料集名稱 (例如: MRI-DIR 或 Skull-CT)")
    args = parser.parse_args()
    
    analyze_dataset(args.dir, args.name)