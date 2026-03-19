import torch
from torch.utils.data import Dataset, DataLoader
from dgl import DGLGraph
from Dataset3D import *
import numpy as np
import dgl
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


# 自定义Dataset类
class MolDataset(Dataset):
    def __init__(self, folder_path):
        super(MolDataset, self).__init__(name='MolDataset')
        self.folder_path = folder_path
        self.data = self._process_files()

    def _process_files(self):
        data = []
        for mol_file in self.folder_path:
            try:
                features = extract_features(mol_file)
                data.append(features)
            except ValueError as e:
                print(e)
        return data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        features = self.data[idx]
        return torch.tensor(features, dtype=torch.float32)  # 返回PyTorch张量


class CombinedDataset(Dataset):
    def __init__(self, rna_data, smiles_data, graph_dataset, smiles_descriptors, labels):
        """
        初始化数据集，加载RNA序列数据，SMILES嵌入数据，小分子图数据集和标签。

        :param rna_data: RNA序列数据，形状为 (1428, 50, 640)
        :param smiles_data: SMILES嵌入数据，形状为 (1428, 768)
        :param graph_dataset: 已经是DGL或PyTorch Geometric数据集的图数据
        :param labels: 标签数据，形状为 (1428,)
        """
        self.rna_data = rna_data
        self.smiles_data = smiles_data
        self.graph_dataset = graph_dataset
        self.smiles_descriptors = smiles_descriptors
        self.labels = labels

    def __len__(self):
        """返回数据集的大小"""
        return len(self.rna_data)

    def __getitem__(self, idx):
        """
        获取指定索引的数据

        :param idx: 数据索引
        :return: RNA序列, SMILES嵌入数据, 图数据, 标签
        """
        rna_sequence = self.rna_data[idx]
        smiles_embedding = self.smiles_data[idx]
        graph = self.graph_dataset[idx]  # 从图数据集中获取图数据
        label = self.labels[idx]
        des = self.smiles_descriptors[idx]

        return rna_sequence, smiles_embedding, graph, des, label


class BertDataset(Dataset):
    def __init__(self, rna_data, mask, smiles_data, mol_dataset, smiles_descriptors, labels):
        """
        初始化数据集，加载RNA序列数据，SMILES嵌入数据，小分子图数据集和标签。

        :param rna_data: RNA序列数据，形状为 (1428, 50, 640)
        :param smiles_data: SMILES嵌入数据，形状为 (1428, 768)
        :param graph_dataset: 已经是DGL或PyTorch Geometric数据集的图数据
        :param labels: 标签数据，形状为 (1428,)
        """
        self.rna_data = rna_data
        self.smiles_data = smiles_data
        self.mol_dataset = mol_dataset
        self.smiles_descriptors = smiles_descriptors
        self.labels = labels
        self.mask = mask

    def __len__(self):
        """返回数据集的大小"""
        return len(self.rna_data)

    def __getitem__(self, idx):
        """
        获取指定索引的数据

        :param idx: 数据索引
        :return: RNA序列, SMILES嵌入数据, 图数据, 标签
        """
        rna_sequence = self.rna_data[idx]
        smiles_embedding = self.smiles_data[idx]
        mol = self.mol_dataset[idx]  # 从图数据集中获取图数据
        label = self.labels[idx]
        des = self.smiles_descriptors[idx]
        mask = self.mask[idx]

        return rna_sequence, mask, smiles_embedding, mol, des, label


class BalanceDataset(Dataset):
    def __init__(self, rna_data, mask, mol_dataset, smiles_descriptors, labels):
        """
        初始化数据集，加载RNA序列数据，SMILES嵌入数据，小分子图数据集和标签。

        :param rna_data: RNA序列数据，形状为 (1428, 50, 640)
        :param smiles_data: SMILES嵌入数据，形状为 (1428, 768)
        :param graph_dataset: 已经是DGL或PyTorch Geometric数据集的图数据
        :param labels: 标签数据，形状为 (1428,)
        """
        self.rna_data = rna_data
        self.mol_dataset = mol_dataset
        self.smiles_descriptors = smiles_descriptors
        self.labels = labels
        self.mask = mask

    def __len__(self):
        """返回数据集的大小"""
        return len(self.rna_data)

    def __getitem__(self, idx):
        """
        获取指定索引的数据

        :param idx: 数据索引
        :return: RNA序列, SMILES嵌入数据, 图数据, 标签
        """
        rna_sequence = self.rna_data[idx]
        mol = self.mol_dataset[idx]  # 从图数据集中获取图数据
        label = self.labels[idx]
        des = self.smiles_descriptors[idx]
        mask = self.mask[idx]

        return rna_sequence, mask, mol, des, label


class GraphDataset(Dataset):
    def __init__(self, rna_data, mask, rna_graph, mol_dataset, smiles_descriptors, labels):
        """
        初始化数据集，加载RNA序列数据，SMILES嵌入数据，小分子图数据集和标签。

        :param rna_data: RNA序列数据，形状为 (1428, 50, 640)
        :param smiles_data: SMILES嵌入数据，形状为 (1428, 768)
        :param graph_dataset: 已经是DGL或PyTorch Geometric数据集的图数据
        :param labels: 标签数据，形状为 (1428,)
        """
        self.rna_data = rna_data
        self.rna_graph = rna_graph
        self.mol_dataset = mol_dataset
        self.smiles_descriptors = smiles_descriptors
        self.labels = labels
        self.mask = mask

    def __len__(self):
        """返回数据集的大小"""
        return len(self.rna_data)

    def __getitem__(self, idx):
        """
        获取指定索引的数据

        :param idx: 数据索引
        :return: RNA序列, SMILES嵌入数据, 图数据, 标签
        """
        rna_sequence = self.rna_data[idx]
        mol = self.mol_dataset[idx]  # 从图数据集中获取图数据
        label = self.labels[idx]
        des = self.smiles_descriptors[idx]
        mask = self.mask[idx]
        rna_g = self.rna_graph[idx]

        return rna_sequence, mask, rna_g, mol, des, label


def custom_collate_fn(batch):
    rna, smiles_seq, smiles_graph, smiles, labels = zip(*batch)

    # 将 rna 和 smiles_seq 转换为张量
    rna = torch.stack([torch.tensor(r) for r in rna], dim=0)
    smiles_seq = torch.stack([torch.tensor(s) for s in smiles_seq], dim=0)
    smiles = torch.stack(smiles)

    # 使用 dgl.batch 将 smiles_graph 批量处理成一个 DGLGraph 对象
    smiles_graph = dgl.batch(smiles_graph)

    # 将 labels 转换为张量
    labels = torch.tensor(labels, dtype=torch.float32)

    return rna, smiles_seq, smiles_graph, smiles, labels


def bert_custom_collate_fn(batch):
    rna, mask, smiles_seq, smiles_mol, smiles, labels = zip(*batch)

    # 将 rna 和 smiles_seq 转换为张量
    rna = torch.stack([r.clone().detach() for r in rna], dim=0)

    smiles_seq = torch.stack([torch.tensor(s) for s in smiles_seq], dim=0)
    mask = torch.stack([m.clone().detach().to(torch.int64) for m in mask])

    smiles = torch.stack(smiles)

    # 计算每个 smiles_mol 的实际长度（不包括填充部分）
    mol_lengths = [m.size(0) for m in smiles_mol]

    # 假设每个 smiles_mol 是一个二维张量，需要对其进行填充
    smiles_mol = pad_sequence([m for m in smiles_mol], batch_first=True)

    # smiles_mol = torch.stack([m.clone().detach() for m in smiles_mol], dim=0)

    # 将 labels 转换为张量
    labels = torch.tensor(labels, dtype=torch.float32)

    return rna, mask, smiles_seq, smiles_mol, mol_lengths, smiles, labels


def balance_custom_collate_fn(batch):
    rna, mask, smiles_mol, smiles, labels = zip(*batch)

    # 将 rna 和 smiles_seq 转换为张量
    rna = torch.stack([r.clone().detach() for r in rna], dim=0)

    mask = torch.stack([m.clone().detach().to(torch.int64) for m in mask])

    smiles = [torch.tensor(s) for s in smiles]

    smiles = torch.stack(smiles)

    # 计算每个 smiles_mol 的实际长度（不包括填充部分）
    mol_lengths = [m.size(0) for m in smiles_mol]

    # 假设每个 smiles_mol 是一个二维张量，需要对其进行填充
    smiles_mol = pad_sequence([m for m in smiles_mol], batch_first=True)

    # smiles_mol = torch.stack([m.clone().detach() for m in smiles_mol], dim=0)

    # 将 labels 转换为张量
    labels = torch.tensor(labels, dtype=torch.float32)

    return rna, mask, smiles_mol, mol_lengths, smiles, labels


def graph_custom_collate_fn(batch):
    rna, mask, g, smiles_mol, smiles, labels = zip(*batch)

    # 将 rna 和 smiles_seq 转换为张量
    rna = torch.stack([r.clone().detach() for r in rna], dim=0)

    mask = torch.stack([m.clone().detach().to(torch.int64) for m in mask])

    smiles = [torch.tensor(s) for s in smiles]

    smiles = torch.stack(smiles)

    # 计算每个 smiles_mol 的实际长度（不包括填充部分）
    mol_lengths = [m.size(0) for m in smiles_mol]

    # 假设每个 smiles_mol 是一个二维张量，需要对其进行填充
    smiles_mol = pad_sequence([m for m in smiles_mol], batch_first=True)

    # smiles_mol = torch.stack([m.clone().detach() for m in smiles_mol], dim=0)

    # 将 labels 转换为张量
    labels = torch.tensor(labels, dtype=torch.float32)

    return rna, mask, g, smiles_mol, mol_lengths, smiles, labels


def batch_graph_custom_collate_fn(batch):
    rna, mask, g, smiles_mol, smiles, labels = zip(*batch)

    # 将 rna 和 smiles_seq 转换为张量
    rna = torch.stack([r.clone().detach() for r in rna], dim=0)

    mask = torch.stack([m.clone().detach().to(torch.int64) for m in mask])

    smiles = [torch.tensor(s) for s in smiles]

    smiles = torch.stack(smiles)

    # 计算每个 smiles_mol 的实际长度（不包括填充部分）
    mol_lengths = [m.size(0) for m in smiles_mol]

    # 假设每个 smiles_mol 是一个二维张量，需要对其进行填充
    smiles_mol = pad_sequence([m for m in smiles_mol], batch_first=True)

    g = dgl.batch(g)

    # smiles_mol = torch.stack([m.clone().detach() for m in smiles_mol], dim=0)

    # 将 labels 转换为张量
    labels = torch.tensor(labels, dtype=torch.float32)

    return rna, mask, g, smiles_mol, mol_lengths, smiles, labels
# 示例数据加载器的使用
# if __name__ == "__main__":
#     # 假设你已经加载了RNA、SMILES、图数据和标签
#     # 例如：rna_data = numpy_array 或 torch_tensor
#     # 假设数据格式是NumPy数组，你可以使用 torch.from_numpy() 转换为Tensor
#     # rna_data = torch.from_numpy(rna_data)
#     # smiles_data = torch.from_numpy(smiles_data)
#     # graph_data = torch.from_numpy(graph_data)
#     # labels = torch.from_numpy(labels)
#
#     # 这里使用随机生成的示例数据
#     rna_data = torch.randn(1428, 50, 640)
#     smiles_data = torch.randn(1428, 768)
#     graph_data = torch.randn(1428, 190, 13)
#     labels = torch.randint(0, 2, (1428,))  # 生成随机的二分类标签
#
#     # 创建数据集
#     dataset = CustomDataset(rna_data, smiles_data, graph_data, labels)
#
#     # 创建数据加载器
#     dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
#
