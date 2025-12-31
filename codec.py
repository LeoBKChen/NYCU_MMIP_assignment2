import argparse
import pydicom
import numpy as np
import struct
import os
from collections import Counter
import bkmic_core as core
import bkmic_utils as utils

def inspect_header(input_path, output_dir=None):
    """讀取標頭資訊並顯示"""
    if not os.path.exists(input_path):
        print(f"錯誤: 找不到檔案 {input_path}"); return
    try:
        with open(input_path, 'rb') as f:
            valid, err = core.verify_bkmic_header(f)
            if not valid:
                print(f"驗證失敗: {err}"); return
            
            w, h, depth = struct.unpack('<HHB', f.read(5))
            rx1, ry1, rx2, ry2 = struct.unpack('<HHHH', f.read(8))
            q_base, b_size, slope, intercept, padding = struct.unpack('<HBffB', f.read(12))
            num_freqs = struct.unpack('<I', f.read(4))[0]
            
            print(f"--- BKMIC Header: {w}x{h}, Q={q_base}, ROI=({rx1},{ry1}) to ({rx2},{ry2}) ---")
            print(f"Block Size: {b_size}, Slope: {slope}, Intercept: {intercept}, Padding: {padding} bits")
    except Exception as e:
        print(f"解析失敗: {e}")

def run_encode(args):
    """執行編碼：僅處理原始像素域，將臨床參數存於標頭"""
    if not os.path.exists(args.input):
        print(f"SKIP_FILE: {args.input} (原因: 檔案不存在)"); return

    try:
        ds = pydicom.dcmread(args.input)
        if 'PixelData' not in ds:
            raise ValueError("檔案不含影像數據 (PixelData)")
    except Exception as e:
        print(f"SKIP_FILE: {args.input} (原因: {e})")
        return

    # 1. 取得原始像素值，不在此處套用 intercept/slope
    img = ds.pixel_array.astype(np.float64)
    print(f"Raw image range: {img.min()} to {img.max()}")

    # 2. 取得參數僅用於存入標頭
    intercept = getattr(ds, 'RescaleIntercept', 0)
    slope = getattr(ds, 'RescaleSlope', 1)
    print(f"Rescale Slope/Intercept (for header): {slope}/{intercept}")
    
    h, w = img.shape
    roi = None
    if args.roi == "auto": roi = utils.get_auto_roi(img)
    elif args.roi: roi = tuple(map(int, args.roi.split(',')))

    q_base = max(1, int(args.quality))
    T = core.get_dct_matrix(8)
    ph_pad, pw_pad = (8 - h % 8) % 8, (8 - w % 8) % 8
    img_padded = np.pad(img, ((0, ph_pad), (0, pw_pad)), mode='edge')
    
    q_list = []
    for i in range(0, img_padded.shape[0], 8):
        for j in range(0, img_padded.shape[1], 8):
            block = img_padded[i:i+8, j:j+8]
            q_step = max(1, q_base // 2) if core.is_block_in_roi(i, j, 8, roi) else q_base * 2
            q_block = np.round(core.block_dct_2d(block, T) / q_step).astype(np.int32)
            q_list.extend(q_block.flatten().tolist())
            
    freqs = Counter(q_list)
    root = core.build_huffman_tree(freqs)
    codes = core.generate_huffman_codes(root)
    bits = "".join(codes[val] for val in q_list)
    payload, padding = core.pack_bits(bits)

    with open(args.output, 'wb') as f:
        f.write(b'BKMIC')
        f.write(struct.pack('<B', 1))
        f.write(struct.pack('<HHB', w, h, 16))
        rc = roi if roi else (0, 0, 0, 0)
        f.write(struct.pack('<HHHH', *rc))
        f.write(struct.pack('<HBffB', q_base, 8, float(slope), float(intercept), padding))
        f.write(struct.pack('<I', len(freqs)))
        for s, fr in freqs.items(): f.write(struct.pack('<ii', int(s), int(fr)))
        f.write(payload)

    enc_size = os.path.getsize(args.output)
    print(f"RESULT_BPP: {(enc_size * 8) / (w * h):.4f}")
    print(f"RESULT_SIZE: {enc_size}")

def run_decode(args):
    """執行解碼：還原 Raw Pixels 後，最後才轉換為臨床 HU 數值"""
    if not os.path.exists(args.input):
        print(f"解碼錯誤: 找不到輸入檔案 {args.input}"); return

    try:
        with open(args.input, 'rb') as f:
            valid, err = core.verify_bkmic_header(f)
            if not valid: print(err); return
            w, h, depth = struct.unpack('<HHB', f.read(5))
            rx1, ry1, rx2, ry2 = struct.unpack('<HHHH', f.read(8))
            roi = (rx1, ry1, rx2, ry2) if (rx1+ry1+rx2+ry2) > 0 else None
            q_base, b_size, slope, intercept, padding = struct.unpack('<HBffB', f.read(12))
            num_freqs = struct.unpack('<I', f.read(4))[0]
            
            freqs = {}
            for _ in range(num_freqs):
                sym, freq = struct.unpack('<ii', f.read(8))
                freqs[sym] = freq
            
            root = core.build_huffman_tree(freqs)
            bits = "".join(f"{b:08b}" for b in f.read())
            if padding > 0: bits = bits[:-padding]
            
        syms = []
        curr = root
        for b in bits:
            curr = curr.left if b == '0' else curr.right
            if curr.symbol is not None:
                syms.append(curr.symbol); curr = root

        pad_h, pad_w = (b_size-h%b_size)%b_size, (b_size-w%b_size)%b_size
        ph, pw = h+pad_h, w+pad_w
        if len(syms) != ph * pw: 
            print(f"Data Mismatch: Expected {ph*pw}, got {len(syms)}"); return

        recon_raw = np.zeros((ph, pw))
        T = core.get_dct_matrix(b_size)
        it = iter(syms)
        for i in range(0, ph, b_size):
            for j in range(0, pw, b_size):
                q_block = np.array([next(it) for _ in range(b_size*b_size)]).reshape((b_size, b_size))
                qs = max(1, q_base // 2) if core.is_block_in_roi(i, j, b_size, roi) else q_base * 2
                recon_raw[i:i+b_size, j:j+b_size] = core.block_idct_2d(q_block.astype(np.float64)*qs, T)

        # 核心修正：解碼後才轉換為 HU 域儲存
        final_hu = (recon_raw[:h, :w] * slope) + intercept
        
        out_path = args.output
        if out_path.endswith('.npy'): out_path = out_path[:-4]
        # 以 float32 儲存 HU 數值，避免 uint16 無法表達負數的問題
        np.save(out_path, final_hu.astype(np.float32))
        print(f"Decoded image range (HU): {final_hu.min():.2f} to {final_hu.max():.2f}")
    except Exception as e:
        print(f"解碼錯誤: {e}")

def run_eval(args):
    """品質評估：統一在 HU 域進行指標計算"""
    if not os.path.exists(args.ref):
        print(f"評估錯誤: 找不到原始檔案 {args.ref}"); return

    ds = pydicom.dcmread(args.ref)
    intercept = getattr(ds, 'RescaleIntercept', 0)
    slope = getattr(ds, 'RescaleSlope', 1)
    
    # 原始影像轉為 HU 域
    orig_hu = (ds.pixel_array.astype(np.float64) * slope) + intercept
    
    target_npy = args.input
    if not os.path.exists(target_npy) and os.path.exists(target_npy + ".npy"):
        target_npy += ".npy"
        
    if not os.path.exists(target_npy):
        print(f"錯誤: 找不到重建檔案 {target_npy}"); return
        
    # 重建影像（已於解碼時存為 HU 域）
    recon_hu = np.load(target_npy).astype(np.float64)
    
    # 計算指標
    psnr, rmse = utils.calculate_metrics(orig_hu, recon_hu)
    print(f"RESULT_PSNR: {psnr:.2f} (HU Domain)")
    print(f"RESULT_RMSE: {rmse:.4f} (HU Domain)")
    
    # if "I0" in args.ref or "slice1" in args.ref or "1-01.dcm" in args.ref:
    os.makedirs(args.output, exist_ok=True)
    plot_p = os.path.join(args.output, f"eval_{args.quality}.png")
    # 繪圖時也使用 HU 域數據
    utils.save_qualitative_plot(orig_hu, recon_hu, plot_p, args.quality)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["encode", "decode", "eval", "inspect"])
    parser.add_argument("--input", required=True)
    parser.add_argument("--output")
    parser.add_argument("--ref")
    parser.add_argument("--quality", default="100")
    parser.add_argument("--roi")
    args = parser.parse_args()
    
    if args.mode == "encode": run_encode(args)
    elif args.mode == "decode": run_decode(args)
    elif args.mode == "eval": run_eval(args)
    elif args.mode == "inspect": inspect_header(args.input, args.output)