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
    except Exception as e:
        print(f"解析失敗: {e}")

def run_encode(args):
    """執行編碼並輸出統計，加入非 DICOM 檔案排除邏輯"""
    if not os.path.exists(args.input):
        print(f"SKIP_FILE: {args.input} (原因: 檔案不存在)"); return

    try:
        # 使用 force=True 嘗試讀取，若非 DICOM 則會拋出異常
        ds = pydicom.dcmread(args.input)
        if 'PixelData' not in ds:
            raise ValueError("檔案不含影像數據 (PixelData)")
    except Exception as e:
        # 輸出特定標記供 shell 腳本辨識跳過
        print(f"SKIP_FILE: {args.input} (原因: {e})")
        return

    img = ds.pixel_array.astype(np.float64)
    intercept = getattr(ds, 'RescaleIntercept', 0)
    slope = getattr(ds, 'RescaleSlope', 1)
    img = img * slope + intercept
    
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
    """執行解碼，增加檔案存在檢查"""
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

        recon = np.zeros((ph, pw))
        T = core.get_dct_matrix(b_size)
        it = iter(syms)
        for i in range(0, ph, b_size):
            for j in range(0, pw, b_size):
                q_block = np.array([next(it) for _ in range(b_size*b_size)]).reshape((b_size, b_size))
                qs = max(1, q_base // 2) if core.is_block_in_roi(i, j, b_size, roi) else q_base * 2
                recon[i:i+b_size, j:j+b_size] = core.block_idct_2d(q_block.astype(np.float64)*qs, T)

        final = np.clip((recon[:h, :w] - intercept) / slope, 0, 65535).astype(np.uint16)
        
        out_path = args.output
        if out_path.endswith('.npy'): out_path = out_path[:-4]
        np.save(out_path, final)
    except Exception as e:
        print(f"解碼錯誤: {e}")

def run_eval(args):
    """品質評估，修正讀取檔名"""
    if not os.path.exists(args.ref):
        print(f"評估錯誤: 找不到原始檔案 {args.ref}"); return

    ds = pydicom.dcmread(args.ref)
    orig = ds.pixel_array
    
    target_npy = args.input
    if not os.path.exists(target_npy) and os.path.exists(target_npy + ".npy"):
        target_npy += ".npy"
        
    if not os.path.exists(target_npy):
        print(f"錯誤: 找不到重建檔案 {target_npy}"); return
        
    recon = np.load(target_npy)
    psnr, rmse = utils.calculate_metrics(orig, recon)
    print(f"RESULT_PSNR: {psnr:.2f}")
    print(f"RESULT_RMSE: {rmse:.4f}")
    
    if "I0" in args.ref or "slice1" in args.ref or "1-01.dcm" in args.ref:
        os.makedirs(args.output, exist_ok=True)
        plot_p = os.path.join(args.output, f"eval_{args.quality}.png")
        utils.save_qualitative_plot(orig, recon, plot_p, args.quality)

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