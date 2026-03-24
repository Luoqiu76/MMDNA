"""
MLM 样本构造工具。

这个文件负责把一条 token 序列改造成 masked language modeling 训练样本：
- `data` 是被随机 mask/替换后的输入；
- `target` 只在被选中位置保留监督信号。
"""

import torch


def mlm_getitem(seq, mlm_probability=0.15, contains_eos=False, tokenizer=None, eligible_replacements=None):
    """
    把一条 token 序列转成 MLM 输入和标签。

    输入:
        seq:
            shape=(L,) 的 `LongTensor`。
        mlm_probability:
            float，每个位置被选中参与 MLM 的概率。
        contains_eos:
            bool，若为 True，会先去掉最后一个 eos token。
        tokenizer:
            tokenizer 实例，用于获取 mask/pad token id。
        eligible_replacements:
            可选 Tensor，shape 常见为 `(V,)`，表示允许被随机替换的 token 集合。

    输出:
        data:
            shape=(L,) 或 `(L-1,)` 的 `LongTensor`，MLM 输入。
        target:
            与 `data` 同 shape 的 `LongTensor`。
            只有被 mask 的位置保留真实标签，其余位置为 `pad_token_id`。
    """
    data = seq[:-1].clone() if contains_eos else seq.clone()  # remove eos, if applicable
    target = data.clone()
    # We sample a few tokens in each sequence for MLM training (with probability `self.mlm_probability`)
    probability_matrix = torch.full(target.shape, mlm_probability)
    # TODO: Do we need to avoid "masking" special tokens as is done here?
    #  https://github.com/huggingface/transformers/blob/14666775a296a76c88e1aa686a9547f393d322e2/src/transformers/data/data_collator.py#L760-L766
    masked_indices = torch.bernoulli(probability_matrix).bool()
    target[~masked_indices] = tokenizer.pad_token_id  # We only compute loss on masked tokens

    # 80% of the time, we replace masked input tokens with tokenizer.mask_token ([MASK])
    indices_replaced = torch.bernoulli(torch.full(target.shape, 0.8)).bool() & masked_indices
    data[indices_replaced] = tokenizer.convert_tokens_to_ids(tokenizer.mask_token)

    # 10% of the time, we replace masked input tokens with random word
    indices_random = torch.bernoulli(torch.full(target.shape, 0.5)).bool() & masked_indices & ~indices_replaced
    if eligible_replacements is not None:
        rand_choice = torch.randint(eligible_replacements.shape[0], size=target.shape)
        random_words = eligible_replacements[rand_choice]
    else:
        random_words = torch.randint(len(tokenizer), size=target.shape, dtype=torch.long)
    data[indices_random] = random_words[indices_random]
    # The rest of the time (10% of the time) we keep the masked input tokens unchanged
    return data, target
