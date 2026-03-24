"""
字符级 DNA tokenizer。

这个文件的作用是把 DNA 字符串按单字符切分成 token id，
用于字符级序列模型输入。

核心特点：
1. 输入是字符串，例如 `"ACGTN"`；
2. 输出是离散 token 序列，例如 `[7, 8, 9, 10, 11]`；
3. 兼容 Hugging Face `PreTrainedTokenizer` 接口；
4. 额外维护了碱基互补映射，方便做 reverse-complement 相关处理。
"""
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

from transformers.tokenization_utils import AddedToken, PreTrainedTokenizer


class CharacterTokenizer(PreTrainedTokenizer):
    """
    单字符级 tokenizer。

    它把每个 DNA 字符当作一个 token，因此：
    - 输入文本长度 L
    - 编码后 token 序列长度通常也是 L（若不加特殊 token）
    """
    def __init__(self, characters: Sequence[str], model_max_length: int, padding_side: str = 'left', **kwargs):
        """
        初始化字符级 tokenizer。

        输入:
            characters:
                字符表，例如 `["A", "C", "G", "T", "N"]`。
            model_max_length:
                最大序列长度 L。
            padding_side:
                padding 方向，常见为 `'left'` 或 `'right'`。

        输出:
            无返回值；会构建:
            - 字符到 id 的映射；
            - id 到字符的映射；
            - 碱基互补映射 `complement_map`。
        """
        self.characters = characters
        self.model_max_length = model_max_length
        bos_token = AddedToken("[BOS]", lstrip=False, rstrip=False)
        eos_token = AddedToken("[EOS]", lstrip=False, rstrip=False)
        sep_token = AddedToken("[SEP]", lstrip=False, rstrip=False)
        cls_token = AddedToken("[CLS]", lstrip=False, rstrip=False)
        pad_token = AddedToken("[PAD]", lstrip=False, rstrip=False)
        unk_token = AddedToken("[UNK]", lstrip=False, rstrip=False)

        mask_token = AddedToken("[MASK]", lstrip=True, rstrip=False)

        self._vocab_str_to_int = {
            "[CLS]": 0,
            "[SEP]": 1,
            "[BOS]": 2,
            "[MASK]": 3,
            "[PAD]": 4,
            "[RESERVED]": 5,
            "[UNK]": 6,
            **{ch: i + 7 for i, ch in enumerate(characters)},
        }
        self._vocab_int_to_str = {v: k for k, v in self._vocab_str_to_int.items()}

        # TODO: This should be a parameter passed to __init__
        complement_map = {"A": "T", "C": "G", "G": "C", "T": "A"}
        self.complement_map = {}
        for k, v in self._vocab_str_to_int.items():
            complement_id = self._vocab_str_to_int[complement_map[k]] if k in complement_map.keys() else v
            self.complement_map[self._vocab_str_to_int[k]] = complement_id
        super().__init__(
            bos_token=bos_token,
            eos_token=pad_token,
            sep_token=sep_token,
            cls_token=cls_token,
            pad_token=pad_token,
            mask_token=mask_token,
            unk_token=unk_token,
            add_prefix_space=False,
            model_max_length=model_max_length,
            padding_side=padding_side,
            **kwargs,
        )

    @property
    def vocab_size(self) -> int:
        """返回词表大小。"""
        return len(self._vocab_str_to_int)

    def _tokenize(self, text: str) -> List[str]:
        """
        把字符串切成字符列表。

        输入:
            text: 长度为 L 的字符串。

        输出:
            长度为 L 的字符串列表。
        """
        return list(text)

    def _convert_token_to_id(self, token: str) -> int:
        """把单个 token 转成整数 id。"""
        return self._vocab_str_to_int.get(token, self._vocab_str_to_int["[UNK]"])

    def _convert_id_to_token(self, index: int) -> str:
        """把整数 id 转回 token 字符串。"""
        return self._vocab_int_to_str[index]

    def convert_tokens_to_string(self, tokens):
        """把 token 列表拼回字符串。"""
        return "".join(tokens)

    def build_inputs_with_special_tokens(
            self, token_ids_0: List[int], token_ids_1: Optional[List[int]] = None
    ) -> List[int]:
        """
        给 token 序列加特殊 token。

        输出长度通常为 `L1+2` 或 `L1+L2+3`。
        """
        sep = [self.sep_token_id]
        cls = [self.cls_token_id]
        result = cls + token_ids_0 + sep
        if token_ids_1 is not None:
            result += token_ids_1 + sep
        return result

    def get_special_tokens_mask(
            self,
            token_ids_0: List[int],
            token_ids_1: Optional[List[int]] = None,
            already_has_special_tokens: bool = False,
    ) -> List[int]:
        """
        返回特殊 token 掩码。

        输出:
            长度与最终输入一致的列表，1 表示特殊 token，0 表示普通 token。
        """
        if already_has_special_tokens:
            return super().get_special_tokens_mask(
                token_ids_0=token_ids_0,
                token_ids_1=token_ids_1,
                already_has_special_tokens=True,
            )

        result = [1] + ([0] * len(token_ids_0)) + [1]
        if token_ids_1 is not None:
            result += ([0] * len(token_ids_1)) + [1]
        return result

    def get_vocab(self) -> Dict[str, int]:
        """返回完整词表映射。"""
        return self._vocab_str_to_int

    def create_token_type_ids_from_sequences(
            self, token_ids_0: List[int], token_ids_1: Optional[List[int]] = None
    ) -> List[int]:
        """
        为单句或句对创建 token type ids。

        输出:
            长度与最终输入一致的整数列表。
        """
        sep = [self.sep_token_id]
        cls = [self.cls_token_id]

        result = len(cls + token_ids_0 + sep) * [0]
        if token_ids_1 is not None:
            result += len(token_ids_1 + sep) * [1]
        return result

    def get_config(self) -> Dict:
        """导出 tokenizer 的最小配置。"""
        return {
            "char_ords": [ord(ch) for ch in self.characters],
            "model_max_length": self.model_max_length,
        }

    @classmethod
    def from_config(cls, config: Dict) -> "CharacterTokenizer":
        """从配置字典恢复 tokenizer。"""
        cfg = {}
        cfg["characters"] = [chr(i) for i in config["char_ords"]]
        cfg["model_max_length"] = config["model_max_length"]
        return cls(**cfg)

    def save_pretrained(self, save_directory: Union[str, os.PathLike], **kwargs):
        """保存 tokenizer 配置到目录。"""
        cfg_file = Path(save_directory) / "tokenizer_config.json"
        cfg = self.get_config()
        with open(cfg_file, "w") as f:
            json.dump(cfg, f, indent=4)

    @classmethod
    def from_pretrained(cls, save_directory: Union[str, os.PathLike], **kwargs):
        """从目录读取配置并恢复 tokenizer。"""
        cfg_file = Path(save_directory) / "tokenizer_config.json"
        with open(cfg_file) as f:
            cfg = json.load(f)
        return cls.from_config(cfg)
