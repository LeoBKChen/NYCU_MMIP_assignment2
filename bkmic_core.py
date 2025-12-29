import numpy as np
import struct
import os
import heapq
from collections import Counter

# ==========================================
# 轉換邏輯 (Transform)
# ==========================================

def get_dct_matrix(n=8):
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
# 熵編碼工具 (Huffman)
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
# 檔案格式驗證
# ==========================================

def verify_bkmic_header(f):
    f.seek(0, os.SEEK_END)
    file_size = f.tell()
    f.seek(0)
    if file_size < 35: return False, "Header too short"
    magic = f.read(5)
    if magic != b'BKMIC': return False, "Invalid Magic Number"
    version = struct.unpack('<B', f.read(1))[0]
    if version != 1: return False, f"Unsupported version v{version}"
    return True, None

def is_block_in_roi(r, c, b_size, roi):
    if roi is None: return False
    rx1, ry1, rx2, ry2 = roi
    return not (r + b_size < ry1 or r > ry2 or c + b_size < rx1 or c > rx2)