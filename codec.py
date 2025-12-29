import numpy as np
import pydicom
import struct
import argparse
import os
import heapq
from collections import Counter
import matplotlib.pyplot as plt

# ==========================================
# 核心轉換邏輯 (手寫 DCT)
# ==========================================

def get_dct_matrix(n=8):
    """產生 n x n 的離散餘弦轉換 (DCT) 變換矩陣"""
    matrix = np.zeros((n, n))
    for u in range(n):
        alpha = np.sqrt(1/n) if u == 0 else np.sqrt(2/n)
        for i in range(n):
            matrix[u, i] = alpha * np.cos((2*i + 1) * u * np.pi / (2*n))
    return matrix

def block_dct_2d(block, T):
    return np.matmul(np.matmul(T, block), T.T)

def block_idct_2d(block, T):
    return np.matmul(np.matmul(T.T, block), T)

# ==========================================
# 熵編碼工具 (哈夫曼編碼)
# ==========================================

class HuffmanNode:
    def __init__(self, symbol, freq):
        self.symbol = symbol
        self.freq = freq
        self.left = None
        self.right = None
    def __lt__(self, other):
        return self.freq < other.freq

def build_huffman_tree(frequencies):
    if not frequencies: return None
    heap = [HuffmanNode(sym, f) for sym, f in frequencies.items()]
    heapq.heapify(heap)
    while len(heap) > 1:
        node1 = heapq.heappop(heap)
        node2 = heapq.heappop(heap)
        merged = HuffmanNode(None, node1.freq + node2.freq)
        merged.left = node1
        merged.right = node2
        heapq.heappush(heap, merged)
    return heap[0]

def generate_huffman_codes(node, current_code="", codes=None):
    if codes is None: codes = {}
    if node is None: return codes
    if node.symbol is not None:
        codes[node.symbol] = current_code
    generate_huffman_codes(node.left, current_code + "0", codes)
    generate_huffman_codes(node.right, current_code + "1", codes)
    return codes

def pack_bits(bit_string):
    padding = 8 - len(bit_string) % 8
    if padding != 8:
        bit_string += "0" * padding
    else:
        padding = 0
    byte_array = bytearray()
    for i in range(0, len(bit_string), 8):
        byte_array.append(int(bit_string[i:i+8], 2))
    return bytes(byte_array), padding

# ==========================================
# 核心驗證與輔助工具
# ==========================================

def verify_file_format(f):
    f.seek(0, os.SEEK_END)
    file_size = f.tell()
    f.seek(0)
    if file_size < 35:
        return False, "檔案大小不足以包含標頭"
    magic = f.read(5)
    if magic != b'BKMIC':
        return False, f"標誌錯誤: {magic}"
    version = struct.unpack('<B', f.read(1))[0]
    if version != 1:
        return False, f"不支援的版本: v{version}"
    return True, None

def is_in_roi(r, c, b_size, roi):
    if roi is None: return False
    rx1, ry1, rx2, ry2 = roi
    return not (r + b_size < ry1 or r > ry2 or c + b_size < rx1 or c > rx2)

def inspect_header(input_path, output_dir=None):
    try:
        with open(input_path, 'rb') as f:
            valid, err = verify_file_format(f)
            if not valid: print(err); return
            w, h, depth = struct.unpack('<HHB', f.read(5))
            rx1, ry1, rx2, ry2 = struct.unpack('<HHHH', f.read(8))
            q_base, b_size, slope, intercept, padding = struct.unpack('<HBffB', f.read(12))
            num_freqs = struct.unpack('<I', f.read(4))[0]
            
            info = [
                f"Format: BKMIC v1 | Resolution: {w}x{h}",
                f"ROI: ({rx1},{ry1}) to ({rx2},{ry2}) | Q: {q_base}",
                f"Rescale: Slope={slope}, Intercept={intercept}"
            ]
            print("\n".join(info))
            if output_dir:
                log_p = os.path.join(output_dir, os.path.basename(input_path) + "_header.txt")
                with open(log_p, 'w') as lf: lf.write("\n".join(info))
    except Exception as e: print(f"Inspect Error: {e}")

# ==========================================
# 編解碼與評估
# ==========================================

def encode(input_path, output_path, quality, roi=None):
    orig_size = os.path.getsize(input_path)
    ds = pydicom.dcmread(input_path)
    img = ds.pixel_array.astype(np.float64)
    intercept = getattr(ds, 'RescaleIntercept', 0)
    slope = getattr(ds, 'RescaleSlope', 1)
    if slope != 1 or intercept != 0: img = img * slope + intercept
    
    h, w = img.shape
    q_base = max(1, int(quality))
    T = get_dct_matrix(8)
    ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
    img_padded = np.pad(img, ((0, ph), (0, pw)), mode='edge')
    
    q_list = []
    for i in range(0, img_padded.shape[0], 8):
        for j in range(0, img_padded.shape[1], 8):
            block = img_padded[i:i+8, j:j+8]
            q_step = max(1, q_base // 2) if is_in_roi(i, j, 8, roi) else q_base * 2
            q_block = np.round(block_dct_2d(block, T) / q_step).astype(np.int32)
            q_list.extend(q_block.flatten().tolist())

    freqs = Counter(q_list)
    root = build_huffman_tree(freqs)
    codes = generate_huffman_codes(root)
    encoded_bits = "".join(codes[val] for val in q_list)
    payload, padding = pack_bits(encoded_bits)

    with open(output_path, 'wb') as f:
        f.write(b'BKMIC')
        f.write(struct.pack('<B', 1))
        f.write(struct.pack('<HHB', w, h, 16))
        r_c = roi if roi else (0, 0, 0, 0)
        f.write(struct.pack('<HHHH', *r_c))
        f.write(struct.pack('<HBffB', q_base, 8, float(slope), float(intercept), padding))
        f.write(struct.pack('<I', len(freqs)))
        for s, fr in freqs.items(): f.write(struct.pack('<ii', int(s), int(fr)))
        f.write(payload)

    enc_size = os.path.getsize(output_path)
    bpp = (enc_size * 8) / (w * h)
    print(f"RESULT_BPP: {bpp:.4f}")
    print(f"RESULT_SIZE: {enc_size}")

def decode(input_path, output_path):
    try:
        with open(input_path, 'rb') as f:
            valid, err = verify_file_format(f)
            if not valid: raise ValueError(err)
            w, h, depth = struct.unpack('<HHB', f.read(5))
            rx1, ry1, rx2, ry2 = struct.unpack('<HHHH', f.read(8))
            roi = (rx1, ry1, rx2, ry2) if (rx1+ry1+rx2+ry2) > 0 else None
            q_base, b_size, slope, intercept, padding = struct.unpack('<HBffB', f.read(12))
            num_freqs = struct.unpack('<I', f.read(4))[0]
            
            # --- 修正後的頻率表讀取邏輯 ---
            freqs = {}
            for _ in range(num_freqs):
                sym, freq = struct.unpack('<ii', f.read(8))
                freqs[sym] = freq
                
            root = build_huffman_tree(freqs)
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
        if len(syms) != ph * pw: raise ValueError(f"數據損壞: 預期 {ph*pw} 符號, 實際解碼 {len(syms)}")

        recon = np.zeros((ph, pw))
        T = get_dct_matrix(b_size)
        it = iter(syms)
        for i in range(0, ph, b_size):
            for j in range(0, pw, b_size):
                q_block = np.array([next(it) for _ in range(b_size*b_size)]).reshape((b_size, b_size))
                q_s = max(1, q_base // 2) if is_in_roi(i, j, b_size, roi) else q_base * 2
                recon[i:i+b_size, j:j+b_size] = block_idct_2d(q_block.astype(np.float64)*q_s, T)

        final = np.clip((recon[:h, :w] - intercept) / slope, 0, 65535).astype(np.uint16)
        np.save(output_path, final)
    except Exception as e: 
        print(f"Decode Error: {e}")
        # 確保出錯時不會留下損壞的檔案
        if os.path.exists(output_path + ".npy"): os.remove(output_path + ".npy")

def evaluate(orig_dcm, recon_npy, output_dir, tag):
    ds = pydicom.dcmread(orig_dcm)
    orig = ds.pixel_array.astype(np.float64)
    # 檢查 npy 檔案是否存在
    if not os.path.exists(recon_npy):
        if not recon_npy.endswith('.npy'): recon_npy += '.npy'
    
    recon = np.load(recon_npy).astype(np.float64)
    mse = np.mean((orig - recon)**2)
    psnr = 10 * np.log10((65535**2) / mse) if mse > 0 else 100
    rmse = np.sqrt(mse)
    print(f"RESULT_PSNR: {psnr:.2f}")
    print(f"RESULT_RMSE: {rmse:.4f}")
    
    if "I0" in orig_dcm:
        plt.figure(figsize=(12, 4))
        plt.subplot(131); plt.imshow(orig, cmap='gray'); plt.title("Original")
        plt.subplot(132); plt.imshow(recon, cmap='gray'); plt.title(f"Recon ({tag})")
        plt.subplot(133); plt.imshow(np.abs(orig-recon), cmap='hot'); plt.title("Error")
        plt.savefig(os.path.join(output_dir, f"eval_{tag}.png"))
        plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["encode", "decode", "eval", "inspect"])
    parser.add_argument("--input", required=True)
    parser.add_argument("--output")
    parser.add_argument("--ref")
    parser.add_argument("--quality", default="100")
    parser.add_argument("--roi")
    args = parser.parse_args()
    
    roi_p = tuple(map(int, args.roi.split(','))) if args.roi and args.roi != "auto" else None
    if args.mode == "encode": encode(args.input, args.output, args.quality, roi_p)
    elif args.mode == "decode": decode(args.input, args.output)
    elif args.mode == "eval": evaluate(args.ref, args.input, args.output, args.quality)
    elif args.mode == "inspect": inspect_header(args.input, args.output)