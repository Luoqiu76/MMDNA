"""
DNA 反向互补工具。

这个文件主要服务于序列增强与链方向处理。
"""

from random import random

STRING_COMPLEMENT_MAP = {
    "A": "T", "C": "G", "G": "C", "T": "A", "a": "t", "c": "g", "g": "c", "t": "a",
    "N": "N", "n": "n",
}

def coin_flip(p=0.5):
    """
    按给定阈值做一次随机布尔采样。

    输入:
        p:
            float。

    输出:
        bool。
    """
    return random() > p


def string_reverse_complement(seq):
    """
    计算 DNA 字符串的反向互补序列。

    输入:
        seq:
            长度为 L 的字符串。

    输出:
        rev_comp:
            长度同样为 L 的字符串。
    """
    rev_comp = ""
    for base in seq[::-1]:
        if base in STRING_COMPLEMENT_MAP:
            rev_comp += STRING_COMPLEMENT_MAP[base]
        # if bp not complement map, use the same bp
        else:
            rev_comp += base
    return rev_comp
