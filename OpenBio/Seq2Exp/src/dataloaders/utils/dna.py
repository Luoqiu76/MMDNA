"""
DNA 编码转换工具。

这个文件只做最底层的两件事：
1. one-hot -> DNA 字符串
2. DNA 字符串 -> one-hot
"""

import numpy as np


def one_hot_to_dna_str(one_hot_seq):
    """
    把 one-hot 编码转回 DNA 字符串。

    输入:
        one_hot_seq:
            shape=(L, 4) 或兼容形状的数组。

    输出:
        长度为 L 的字符串。
        若某一行不是合法 one-hot，则对应位置输出 `'N'`。
    """
    bases = np.array(['A', 'C', 'G', 'T', 'N'])

    max_indices = np.argmax(one_hot_seq, axis=1)

    is_invalid = np.sum(one_hot_seq, axis=1) != 1
    max_indices[is_invalid] = 4

    dna_seq = bases[max_indices]

    return ''.join(dna_seq)


def dna_str_to_one_hot(dna_sequence):
    """
    把 DNA 字符串转成 one-hot 编码。

    输入:
        dna_sequence:
            长度为 L 的字符串，只支持 `A/C/G/T/N`。

    输出:
        one_hot_encoded:
            shape=(L, 4) 的 `numpy.ndarray[bool]`。
    """
    mapping = {
        'A': [True, False, False, False],
        'C': [False, True, False, False],
        'G': [False, False, True, False],
        'T': [False, False, False, True],
        'N': [False, False, False, False]
    }

    one_hot_encoded = np.array([mapping[nucleotide] for nucleotide in dna_sequence], dtype=bool)
    return one_hot_encoded
