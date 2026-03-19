import random
import pandas as pd
import torch
import numpy as np


def generate_attention_mask(rna_sequences, pad_token='-'):
    """
    生成RNA序列的attention_mask, 填充位置为0，其他位置为1。

    参数:
    - rna_sequences (list of str): 包含RNA序列的列表
    - pad_token (str): 填充字符，默认是'-'

    返回:
    - attention_masks (list of list of int): 每个序列对应的attention mask
    """
    attention_masks = []
    for seq in rna_sequences:
        mask = [1 if base != pad_token else 0 for base in seq]
        attention_masks.append(mask)
    return attention_masks


def encode_rna_sequence(base_to_id, sequences):
    # 逐个处理序列中的每个字符串
    return [[base_to_id[base] for base in seq] for seq in sequences]

# base_to_id = {'A': 1, 'C': 2, 'G': 3, 'U': 4, '-': 0}
# # 示例RNA序列
# rna_sequences = ["AUG-CU-", "CGAU-AG", "GUCA---"]
# attention_masks = generate_attention_mask(rna_sequences)
# print(attention_masks)


def random_mutate_rna_sequences(file_path, target_column, num_sequences, num_mutations_per_sequence):
    """
    随机修改Excel文件中指定数量的RNA序列，每个序列随机改变指定数量的核苷酸。

    参数:
    - file_path (str): 输入Excel文件的路径。
    - sheet_name (str): 包含目标RNA序列的工作表名称。
    - target_column (str): RNA序列所在的列名。
    - num_sequences (int): 要修改的RNA序列数量。
    - num_mutations_per_sequence (int): 每个序列中要改变的核苷酸数量。

    返回:
    - list: 包含原始序列和新增变异序列的数组。
    """

    # 读取Excel文件
    df = pd.read_excel(file_path)

    if target_column not in df.columns:
        raise ValueError(f"指定的列名 '{target_column}' 不存在于表格中。")

    # 获取所有RNA序列
    sequences = df[target_column].tolist()
    total_sequences = len(sequences)

    if num_sequences > total_sequences:
        raise ValueError("要修改的序列数量不能超过总序列数量")

    # 随机选择要修改的序列索引
    selected_indices = random.sample(range(total_sequences), num_sequences)

    # 定义核苷酸
    nucleotides = ['A', 'U', 'C', 'G']

    # 用于保存原始序列和突变后的序列
    mutated_sequences = sequences.copy()  # 复制原始序列

    # 对每个选择的序列进行随机突变并添加到数组
    for idx in selected_indices:
        sequence = list(sequences[idx])  # 转换为列表便于修改
        sequence_length = len(sequence)

        if num_mutations_per_sequence > sequence_length:
            raise ValueError("要改变的核苷酸数量不能超过序列长度")

        # 随机选择要变异的位置
        mutation_positions = random.sample(range(sequence_length), num_mutations_per_sequence)

        for pos in mutation_positions:
            current_nucleotide = sequence[pos]
            new_nucleotide = random.choice([nuc for nuc in nucleotides if nuc != current_nucleotide])
            sequence[pos] = new_nucleotide

        # 将修改后的序列添加到新的序列列表中
        mutated_sequences.append(''.join(sequence))

    return mutated_sequences


