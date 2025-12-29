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
    """
    產生 n x n 的離散餘弦轉換 (DCT) 變換矩陣。
    這是將影像從空間域轉換到頻率域的基礎。
    """
    matrix = np.zeros((n, n))
    for u in range(n):
        # 計算正交歸一化係數 alpha
        alpha = np.sqrt(1/n) if u == 0 else np.sqrt(2/n)
        for i in range(n):
            # 根據 DCT-II 公式計算每個位置的基底值
            matrix[u, i] = alpha * np.cos((2*i + 1) * u * np.pi / (2*n))
    return matrix

def block_dct_2d(block, T):
    """
    執行 2D DCT 變換：T * B * T^T
    將 8x8 的像素塊轉換為頻率係數。
    """
    return np.matmul(np.matmul(T, block), T.T)

def block_idct_2d(block, T):
    """
    執行 2D 逆 DCT 變換：T^T * B * T
    將頻率係數還原回像素空間。
    """
    return np.matmul(np.matmul(T.T, block), T)

# ==========================================
# 熵編碼工具 (哈夫曼編碼)
# ==========================================

class HuffmanNode:
    """
    哈夫曼樹的節點類別。
    symbol: 原始數值 (如量化後的係數)
    freq: 出現頻率
    """
    def __init__(self, symbol, freq):
        self.symbol = symbol
        self.freq = freq
        self.left = None
        self.right = None
        
    def __lt__(self, other):
        # 用於優先權隊列 (heapq) 的比較基準
        return self.freq < other.freq

def build_huffman_tree(frequencies):
    """
    根據頻率統計表建立哈夫曼樹。
    頻率低的節點優先合併，確保高頻符號擁有較短路徑。
    """
    if not frequencies: return None
    # 將所有符號放入最小堆疊
    heap = [HuffmanNode(sym, f) for sym, f in frequencies.items()]
    heapq.heapify(heap)
    
    # 迭代合併直到只剩下一個根節點
    while len(heap) > 1:
        node1 = heapq.heappop(heap)
        node2 = heapq.heappop(heap)
        merged = HuffmanNode(None, node1.freq + node2.freq)
        merged.left = node1
        merged.right = node2
        heapq.heappush(heap, merged)
    return heap[0]

def generate_huffman_codes(node, current_code="", codes=None):
    """
    遞迴走訪哈夫曼樹，生成每個符號對應的 0/1 編碼表。
    """
    if codes is None: codes = {}
    if node is None: return codes
    if node.symbol is not None:
        codes[node.symbol] = current_code
    generate_huffman_codes(node.left, current_code + "0", codes)
    generate_huffman_codes(node.right, current_code + "1", codes)
    return codes

def pack_bits(bit_string):
    """
    將長串的 0/1 字串轉換為電腦可儲存的 bytes 格式。
    處理 Padding (補齊至 8 bits) 以免資料截斷。
    """
    padding = 8 - len(bit_string) % 8
    if padding != 8:
        bit_string += "0" * padding # 補 0
    else:
        padding = 0
        
    byte_array = bytearray()
    # 每 8 個位元打包成一個 integer 並轉為 byte
    for i in range(0, len(bit_string), 8):
        byte_array.append(int(bit_string[i:i+8], 2))
    return bytes(byte_array), padding

# ==========================================
# 編解碼核心與檢查工具
# ==========================================

def verify_file_format(f):
    """
    驗證檔案是否為有效的 BKMIC 格式。
    檢查 Magic Number 並確保標頭長度足夠。
    """
    # 標頭最小長度: Magic(5) + Ver/W/H/Depth(6) + ROI(8) + Params(12) + FreqCount(4) = 35 bytes
    f.seek(0, os.SEEK_END)
    file_size = f.tell()
    f.seek(0)
    
    if file_size < 35:
        return False, f"錯誤：檔案大小 ({file_size} bytes) 不足以包含有效的 BKMIC 標頭。"

    magic = f.read(5)
    if magic != b'BKMIC':
        return False, f"錯誤：無效的檔案格式標誌 '{magic}'。預期為 'BKMIC'。"
    
    return True, None

def is_in_roi(r, c, b_size, roi):
    """
    判斷當前 8x8 區塊是否在使用者定義的感興趣區域 (ROI) 內。
    """
    if roi is None: return False
    rx1, ry1, rx2, ry2 = roi
    # 區塊範圍檢測
    return not (r + b_size < ry1 or r > ry2 or c + b_size < rx1 or c > rx2)

def inspect_header(input_path):
    """
    讀取編碼檔案並視覺化輸出 Header 資訊。
    """
    print(f"\n{'='*20} 位元流標頭檢查 (Header Inspection) {'='*20}")
    if not os.path.exists(input_path):
        print(f"錯誤：找不到檔案 {input_path}")
        return

    try:
        with open(input_path, 'rb') as f:
            is_valid, error_msg = verify_file_format(f)
            if not is_valid:
                print(error_msg)
                return

            # 檔案指針已在 5 bytes 處 (Magic 已讀取)
            ver, w, h, depth = struct.unpack('<BHHB', f.read(6))
            rx1, ry1, rx2, ry2 = struct.unpack('<HHHH', f.read(8))
            q_base, b_size, slope, intercept, padding = struct.unpack('<HBffB', f.read(12))
            num_freqs = struct.unpack('<I', f.read(4))[0]

            print(f"檔案標誌 (Magic):    BKMIC")
            print(f"格式版本 (Version):  {ver}")
            print(f"影像解析度 (W x H):  {w} x {h}")
            print(f"原始位元深度:        {depth}-bit")
            print(f"ROI 座標 (x1,y1,x2,y2): ({rx1}, {ry1}) 到 ({rx2}, {ry2})")
            print(f"量化基礎步階 (Q):    {q_base}")
            print(f"區塊大小 (Block):    {b_size}x{b_size}")
            print(f"Rescale Slope:      {slope}")
            print(f"Rescale Intercept:  {intercept}")
            print(f"位元補齊長度:        {padding} bits")
            print(f"哈夫曼表符號數量:    {num_freqs}")
    except Exception as e:
        print(f"讀取標頭時發生非預期錯誤: {e}")
    print(f"{'='*60}\n")

def encode(input_path, output_path, quality, roi=None):
    """
    編碼器：DICOM -> 自定義 .bkmic 格式
    """
    # 記錄原始檔案大小
    orig_file_size = os.path.getsize(input_path)

    # 1. 讀取與預處理 (考慮 Rescale Intercept/Slope 以符合 HU 值)
    ds = pydicom.dcmread(input_path)
    img = ds.pixel_array.astype(np.float64)
    intercept = getattr(ds, 'RescaleIntercept', 0)
    slope = getattr(ds, 'RescaleSlope', 1)
    if slope != 1 or intercept != 0:
        img = img * slope + intercept
    
    h, w = img.shape
    block_size = 8
    base_q = max(1, int(quality))
    T = get_dct_matrix(block_size)
    
    # 2. 影像補齊 (Padding) 確保可被 8x8 整除
    pad_h = (block_size - h % block_size) % block_size
    pad_w = (block_size - w % block_size) % block_size
    img_padded = np.pad(img, ((0, pad_h), (0, pad_w)), mode='edge')
    
    # 3. 執行區塊處理 (DCT + 量化)
    quantized_list = []
    for i in range(0, img_padded.shape[0], block_size):
        for j in range(0, img_padded.shape[1], block_size):
            block = img_padded[i:i+block_size, j:j+block_size]
            
            if is_in_roi(i, j, block_size, roi):
                q_step = max(1, base_q // 2)
            else:
                q_step = base_q * 2
                
            dct_block = block_dct_2d(block, T)
            q_block = np.round(dct_block / q_step).astype(np.int32)
            quantized_list.extend(q_block.flatten().tolist())

    # 4. 熵編碼 (哈夫曼)
    freqs = Counter(quantized_list)
    root = build_huffman_tree(freqs)
    huff_codes = generate_huffman_codes(root)
    encoded_bits = "".join(huff_codes[val] for val in quantized_list)
    payload_bytes, padding_len = pack_bits(encoded_bits)

    # 5. 二進制檔案打包
    with open(output_path, 'wb') as f:
        # 標頭資訊 (Header)
        f.write(b'BKMIC') # 更新為 BKMIC 標誌 (5 bytes)
        f.write(struct.pack('<BHHB', 1, w, h, 16)) # 版本, 寬, 高, 位元深度
        r_coords = roi if roi else (0, 0, 0, 0)
        f.write(struct.pack('<HHHH', *r_coords)) # ROI 區域
        f.write(struct.pack('<HBffB', base_q, block_size, float(slope), float(intercept), padding_len))
        
        f.write(struct.pack('<I', len(freqs)))
        for sym, freq in freqs.items():
            f.write(struct.pack('<ii', int(sym), int(freq)))
        f.write(payload_bytes)

    # 記錄並輸出大小資訊
    encoded_file_size = os.path.getsize(output_path)
    print(f"\n--- 編碼統計 ---")
    print(f"原始檔案大小 (DICOM): {orig_file_size:,} Bytes")
    print(f"編碼後檔案大小 (.bkmic): {encoded_file_size:,} Bytes")
    print(f"壓縮率: {(orig_file_size / encoded_file_size):.2f}x")
    print(f"品質設定: {base_q}")
    bpp = (encoded_file_size * 8) / (h * w)
    print(f"位元率 (Rate): {bpp:.4f} bpp")

def decode(input_path, output_path):
    """
    解碼器：.bkmic -> 重建影像 (.npy)
    """
    if not os.path.exists(input_path):
        print(f"錯誤：找不到輸入檔案 {input_path}")
        return

    try:
        with open(input_path, 'rb') as f:
            # 1. 驗證檔案格式
            is_valid, error_msg = verify_file_format(f)
            if not is_valid:
                print(error_msg)
                return

            ver, w, h, depth = struct.unpack('<BHHB', f.read(6))
            rx1, ry1, rx2, ry2 = struct.unpack('<HHHH', f.read(8))
            roi = (rx1, ry1, rx2, ry2) if (rx1+ry1+rx2+ry2) > 0 else None
            q_base, b_size, slope, intercept, padding = struct.unpack('<HBffB', f.read(12))
            
            # 2. 讀取頻率表
            num_freqs_data = f.read(4)
            if not num_freqs_data:
                raise ValueError("無法讀取頻率表大小。")
            num_freqs = struct.unpack('<I', num_freqs_data)[0]
            
            freqs = {}
            for _ in range(num_freqs):
                entry = f.read(8)
                if not entry:
                    raise ValueError("頻率表數據不完整。")
                sym, freq = struct.unpack('<ii', entry)
                freqs[sym] = freq
            
            root = build_huffman_tree(freqs)
            
            # 3. 位元流解碼
            payload = f.read()
            bit_string = "".join(f"{b:08b}" for b in payload)
            if padding > 0: bit_string = bit_string[:-padding]
                
            decoded_symbols = []
            curr = root
            for bit in bit_string:
                curr = curr.left if bit == '0' else curr.right
                if curr.symbol is not None:
                    decoded_symbols.append(curr.symbol)
                    curr = root

        # 4. 影像重建
        pad_h = (b_size - h % b_size) % b_size
        pad_w = (b_size - w % b_size) % b_size
        ph, pw = h + pad_h, w + pad_w
        reconstructed = np.zeros((ph, pw))
        T = get_dct_matrix(b_size)
        
        it = iter(decoded_symbols)
        for i in range(0, ph, b_size):
            for j in range(0, pw, b_size):
                try:
                    block_data = [next(it) for _ in range(b_size*b_size)]
                except StopIteration:
                    raise ValueError("位元流數據不足，無法完成影像重建。")
                
                q_block = np.array(block_data).reshape((b_size, b_size))
                q_step = max(1, q_base // 2) if is_in_roi(i, j, b_size, roi) else q_base * 2
                dct_block = q_block.astype(np.float64) * q_step
                reconstructed[i:i+b_size, j:j+b_size] = block_idct_2d(dct_block, T)

        # 5. 還原原始動態範圍
        final_img = (reconstructed[:h, :w] - intercept) / slope
        final_img = np.clip(final_img, 0, 65535).astype(np.uint16)
        np.save(output_path, final_img)
        
        print(f"\n--- 解碼統計 ---")
        print(f"輸入編碼大小 (.bkmic): {os.path.getsize(input_path):,} Bytes")
        print(f"解碼輸出大小 (.npy): {os.path.getsize(output_path):,} Bytes")
        print(f"解碼完成。")

    except Exception as e:
        print(f"解碼過程中發生錯誤: {e}")

def evaluate(orig_dcm, recon_npy, output_path, quality_label=None, show_plot=True):
    """
    評估工具：計算 RMSE, PSNR 並輸出誤差地圖。
    """
    ds = pydicom.dcmread(orig_dcm)
    orig = ds.pixel_array.astype(np.float64)
    recon = np.load(recon_npy).astype(np.float64)
    
    mse = np.mean((orig - recon)**2)
    psnr = 10 * np.log10((65535**2) / mse) if mse > 0 else 100
    rmse = np.sqrt(mse)
    
    print(f"\n--- 評估結果 ---")
    print(f"RMSE: {rmse:.4f}")
    print(f"PSNR: {psnr:.2f} dB")

    if show_plot:
        diff = np.abs(orig - recon)
        plt.figure(figsize=(15, 5))
        plt.subplot(131); plt.imshow(orig, cmap='gray'); plt.title("Original")
        plt.subplot(132); plt.imshow(recon, cmap='gray'); plt.title(f"Recon (Q={quality_label})")
        plt.subplot(133); plt.imshow(diff, cmap='hot'); plt.title("Error Map")
        plt.colorbar()
        plt.tight_layout()
        
        fname = f'evaluation_results_q{quality_label}.png' if quality_label else 'evaluation_results.png'
        fname = os.path.join(output_path, fname)
        plt.savefig(fname)
        plt.close()
        print(f"視覺化圖表已儲存為: {fname}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["encode", "decode", "eval", "inspect"], help="執行模式")
    parser.add_argument("--input", required=True, help="輸入路徑")
    parser.add_argument("--output", help="輸出路徑")
    parser.add_argument("--ref", help="評估時參考的原始影像")
    parser.add_argument("--quality", default=None, help="壓縮品質設定")
    parser.add_argument("--roi", help="ROI 座標格式: x1,y1,x2,y2")
    args = parser.parse_args()

    roi_tuple = tuple(map(int, args.roi.split(','))) if args.roi else None

    if args.mode == "encode":
        q_val = args.quality if args.quality else "50"
        encode(args.input, args.output, q_val, roi=roi_tuple)
    elif args.mode == "decode":
        decode(args.input, args.output)
    elif args.mode == "eval":
        evaluate(args.ref, args.input, args.output, quality_label=args.quality)
    elif args.mode == "inspect":
        inspect_header(args.input)