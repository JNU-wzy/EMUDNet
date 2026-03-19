from collections import defaultdict
from itertools import accumulate

from bert import *
from process_rna import *
import os
import time
import logging
import dgl
import numpy as np
import pandas as pd
from dgl.data import Subset
from torch.utils.data import DataLoader
from model import *
import torch
import dgl
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.model_selection import KFold
import pandas as pd
import pickle
from Dataset_all import *
from process_unbalance import *
import numpy as np
from scipy.stats import spearmanr

model_now = Bert_GRU_DFS01_GAT()


# 计算类别索引区间
def compute_category_ranges(rna_subtype_counts):
    category_ranges = {}
    start_idx = 0
    for category, count in rna_subtype_counts.items():
        category_ranges[category] = (start_idx, start_idx + count)  # (start_index, end_index)
        start_idx += count
    return category_ranges


# 根据索引找到对应的类别
def get_category_by_index(index, category_ranges):
    for category, (start, end) in category_ranges.items():
        if start <= index < end:
            return category
    return 'Unknown'  # 如果超出范围，返回 'Unknown'


# 修改后的评估函数，添加异常检查
def root_mean_squared_error(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def pearson_correlation_coefficient(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # 检查样本数量是否大于1，方差是否为0
    if len(y_true) < 2 or np.var(y_true) == 0 or np.var(y_pred) == 0:
        return 0  # 设置默认值为 0 或者返回其他合理值
    return np.corrcoef(y_true, y_pred)[0, 1]


def spearman_rank_correlation_coefficient(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # 检查样本数量是否大于1，方差是否为0
    if len(y_true) < 2 or np.var(y_true) == 0 or np.var(y_pred) == 0:
        return 0  # 设置默认值为 0 或者返回其他合理值
    return spearmanr(y_true, y_pred).correlation


def mean_absolute_error(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return np.mean(np.abs(y_true - y_pred))


# def train(train_rna, train_mask, train_smiles_seq, train_graph_smiles, train_smiles, train_labels, train_number,
#           device):
#     save = "result/bert"
#     model_filename = f"model_{train_number + 1}.pth"
#     if os.path.exists(os.path.join(save, model_filename)):
#         print("model exists")
#         return
#     model = Bert_GRU_SM().to(device)
#     reset_parameters(model)
#     optimizer = torch.optim.Adam(model.parameters(), lr=0.00001)
#     best_RMSE_loss = 10
#
#     train_dataset = BertDataset(train_rna, train_mask, train_smiles_seq, train_graph_smiles, train_smiles, train_labels)
#     train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True, collate_fn=bert_custom_collate_fn)
#
#     for epoch in range(500):
#         start_time = time.time()
#         model.train()
#         total_loss = 0
#         for rna, ma, s_seq, s_g, s_d, labels in train_loader:
#             rna, ma, s_seq, s_g, s_d, labels = rna.to(device), ma.to(device), s_seq.to(device), s_g.to(device), s_d.to(
#                 device), labels.to(device)
#
#             # 清空梯度
#             optimizer.zero_grad()
#
#             preds = model(rna, ma, s_seq, s_g, s_g.ndata['feat'].to(device), s_d)
#
#             if torch.isnan(preds).any():
#                 print(f"Training stopped: NaN detected in outputs at epoch {epoch}")
#                 return
#
#             loss = mse(labels, preds)
#             loss.backward()
#             optimizer.step()
#             total_loss += loss.item()
#
#         end_time = time.time()
#         epoch_duration = end_time - start_time
#         print(f"Epoch {epoch}: Train Loss: {total_loss / len(train_loader)}, Duration: {epoch_duration:.2f} seconds")
#
#         if total_loss / len(train_loader) < best_RMSE_loss:
#             best_RMSE_loss = total_loss / len(train_loader)
#             torch.save({'model_state_dict': model.state_dict()}, os.path.join(save, model_filename))
#             print("saved model")


def train_(train_rna, train_mask, train_rna_graph, train_graph_smiles, train_smiles, train_labels,
           val_rna, val_mask, val_rna_graph, val_graph_smiles, val_smiles, val_labels, train_number, device,
           model_path):
    save = "result/GAT"
    model_filename = f"balance_model_{train_number + 1}.pth"
    model_filename_best = f"best_balance_model_{train_number + 1}.pth"
    if os.path.exists(os.path.join(save, model_filename_best)):
        print("模型已存在")
        return
    model = model_now.to(device)
    reset_parameters(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00001)
    best_MSE_loss = 10
    rmse_best = 100

    train_dataset = GraphDataset(train_rna, train_mask, train_rna_graph, train_graph_smiles, train_smiles, train_labels)
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True, collate_fn=graph_custom_collate_fn)

    for epoch in range(500):
        start_time = time.time()
        model.train()
        total_loss = 0
        for rna, ma, g, s_g, mol_l, s_d, labels in train_loader:
            rna, ma, s_g, s_d, labels = (rna.to(device), ma.to(device), s_g.to(device),
                                         s_d.to(device), labels.to(device))
            mol_l = torch.Tensor(mol_l).to(device)
            g = g[0].to(device)

            # 清空梯度
            optimizer.zero_grad()

            preds, _, _ = model(rna, ma, s_g, mol_l, s_d, g)

            if torch.isnan(preds).any():
                print(f"Training stopped: NaN detected in outputs at epoch {epoch}")
                return

            loss = rmse(labels, preds)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        end_time = time.time()
        epoch_duration = end_time - start_time
        print(f"Epoch {epoch}: Train Loss: {total_loss / len(train_loader)}, Duration: {epoch_duration:.2f} seconds")

        # 每个epoch结束后进行验证测试
        t_rmse, _, _, _ = val_(val_rna, val_mask, val_rna_graph, val_graph_smiles, val_smiles, val_labels,
                               model, device)
        if t_rmse < rmse_best:
            print("效果提升")
            rmse_best = t_rmse
            torch.save({'model_state_dict': model.state_dict()}, os.path.join(save, model_filename_best))
            print(f"最优RMSE: {t_rmse}")

        # # 比较验证集上的RMSE，若更好则保存模型
        # if total_loss / len(train_loader) < best_MSE_loss:
        #     print("LOSS 下降")
        #     best_MSE_loss = total_loss / len(train_loader)
        #     torch.save({'model_state_dict': model.state_dict()}, os.path.join(save, model_filename))


# def test(test_rna, test_mask, test_smiles_seq, test_smiles_graph, test_smiles, test_labels, model_path, device):
#     # 加载测试数据
#     test_labels = torch.Tensor(test_labels).to(device).float()
#
#     # 加载模型
#     model = Bert_GRU_SM()
#     checkpoint = torch.load(model_path)
#     model.load_state_dict(checkpoint['model_state_dict'])
#     model = model.to(device)
#
#     # 假设 rna, s_seq 是 numpy 数组，s_g 是 DGL 图
#     test_rna = torch.stack([r.clone().detach() for r in test_rna], dim=0).to(device)
#     test_smiles_seq = torch.Tensor(np.array(test_smiles_seq)).float().to(device)  # 转换为 PyTorch tensor，并传输到设备
#     test_mask = torch.stack([m.clone().detach().to(torch.int64) for m in test_mask]).to(device)
#
#     # 如果 s_g 是 DGL 图，只需要处理其中的特征张量
#     # for g in test_smiles_graph:
#     #     g = g.to(device)
#     #     g.ndata['feat'] = torch.Tensor(g.ndata['feat']).float().to(device)
#
#     model.eval()  # 设置为评估模式
#     with torch.no_grad():  # 禁用梯度计算
#         test_preds = [
#             model(rna.to(device).unsqueeze(0), ma.unsqueeze(0), s_g.to(device),
#                   s_g.ndata['feat'].to(device), s_d.to(device))
#             for (rna, ma, s_g, s_d) in zip(test_rna, test_mask, test_smiles_graph, test_smiles)]
#         test_preds = torch.stack(test_preds).squeeze().cpu().numpy()
#         # val_labels = val_labels.cpu().numpy()
#         if isinstance(test_labels, np.ndarray):
#             test_labels = test_labels
#         else:
#             # 如果val_labels是一个PyTorch张量，则转换为NumPy数组
#             test_labels = test_labels.cpu().numpy()
#
#     RMSE = root_mean_squared_error(test_labels, test_preds)
#     PCC = pearson_correlation_coefficient(test_labels, test_preds)
#     SPCC = spearman_rank_correlation_coefficient(test_labels, test_preds)
#     MAE = mean_absolute_error(test_labels, test_preds)
#     print(f"TEST---RMSE: {RMSE}, PCC: {PCC}, SPCC: {SPCC}, MAE: {MAE}")
#
#     return RMSE, PCC, SPCC, MAE


def val_(test_rna, test_mask, test_rna_graph, test_smiles_graph, test_smiles, test_labels, model, device):
    # 加载测试数据集
    test_dataset = GraphDataset(test_rna, test_mask, test_rna_graph, test_smiles_graph, test_smiles, test_labels)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, collate_fn=graph_custom_collate_fn)

    model = model.to(device)

    model.eval()  # 设置为评估模式
    all_preds = []
    all_labels = []

    with torch.no_grad():  # 禁用梯度计算
        for batch in test_loader:
            # 获取batch数据
            rna, mask, g, smiles_mol, mol_length, smiles_des, labels = batch

            rna, mask, smiles_mol, smiles_des, labels = (
                rna.to(device), mask.to(device), smiles_mol.to(device),
                smiles_des.to(device), labels.to(device))
            mol_length = torch.Tensor(mol_length).to(device)
            g = g[0].to(device)

            # 通过模型进行前向传播
            preds, _, _ = model(rna, mask, smiles_mol, mol_length, smiles_des, g)

            all_preds.append(preds.cpu())  # 将预测结果从 GPU 移回 CPU
            all_labels.append(labels.cpu())  # 同样将标签移回 CPU

    # 拼接所有批次的预测结果
    all_preds = torch.cat(all_preds).numpy().flatten()  # 转为一维数组
    all_labels = torch.cat(all_labels).numpy().flatten()  # 转为一维数组

    # 计算评估指标
    RMSE = root_mean_squared_error(all_labels, all_preds)
    PCC = pearson_correlation_coefficient(all_labels, all_preds)
    SPCC = spearman_rank_correlation_coefficient(all_labels, all_preds)
    MAE = mean_absolute_error(all_labels, all_preds)

    print(f"TEST---RMSE: {RMSE}, PCC: {PCC}, SPCC: {SPCC}, MAE: {MAE}")

    return RMSE, PCC, SPCC, MAE


# 定义类别指标的初始化函数
def initialize_category_metrics():
    return {'RMSE': [], 'PCC': [], 'SPCC': [], 'MAE': []}


# 模块化测试函数，按类别统计测试结果
def test_(test_rna, test_mask, test_rna_graph, test_smiles_graph, test_smiles, test_labels, test_categories, model_path,
          device):
    # 加载测试数据集
    test_dataset = GraphDataset(test_rna, test_mask, test_rna_graph, test_smiles_graph, test_smiles, test_labels)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, collate_fn=graph_custom_collate_fn)

    # 加载模型
    model = model_now
    checkpoint = torch.load(model_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)

    model.eval()  # 设置为评估模式
    all_preds = []
    all_labels = []
    all_categories = []  # 保存每个样本对应的类别

    with torch.no_grad():  # 禁用梯度计算
        for i, batch in enumerate(test_loader):
            # 获取batch数据
            rna, mask, g, smiles_mol, mol_length, smiles_des, labels = batch

            rna, mask, smiles_mol, smiles_des, labels = (
                rna.to(device), mask.to(device), smiles_mol.to(device),
                smiles_des.to(device), labels.to(device))
            mol_length = torch.Tensor(mol_length).to(device)
            g = g[0].to(device)

            # 通过模型进行前向传播
            preds, _, _, _ = model(rna, mask, smiles_mol, mol_length, smiles_des, g)

            all_preds.append(preds.cpu())  # 将预测结果从 GPU 移回 CPU
            all_labels.append(labels.cpu())  # 同样将标签移回 CPU
            all_categories.append(test_categories[i])  # 保存样本类别

    # 拼接所有批次的预测结果
    all_preds = torch.cat(all_preds).numpy().flatten()  # 转为一维数组
    all_labels = torch.cat(all_labels).numpy().flatten()  # 转为一维数组

    # 初始化类别评估指标的统计字典
    category_metrics = defaultdict(initialize_category_metrics)

    category_labels = defaultdict(list)
    category_preds = defaultdict(list)
    # 将每个样本的标签和预测值添加到相应类别的列表中
    for i, category in enumerate(all_categories):
        category_labels[category].append(all_labels[i])
        category_preds[category].append(all_preds[i])

    # 计算每个类别的指标
    for category in category_labels:
        # 获取该类别的所有标签和预测值
        labels_for_category = category_labels[category]
        preds_for_category = category_preds[category]

        # 计算该类别的RMSE, PCC, SPCC, MAE
        category_rmse = root_mean_squared_error(labels_for_category, preds_for_category)
        category_pcc = pearson_correlation_coefficient(labels_for_category, preds_for_category)
        category_spcc = spearman_rank_correlation_coefficient(labels_for_category, preds_for_category)
        category_mae = mean_absolute_error(labels_for_category, preds_for_category)

        # 更新每个类别的评估指标
        category_metrics[category]['RMSE'].append(category_rmse)
        category_metrics[category]['PCC'].append(category_pcc)
        category_metrics[category]['SPCC'].append(category_spcc)
        category_metrics[category]['MAE'].append(category_mae)

    # 逐个类别统计
    # for i, category in enumerate(all_categories):
    #     category_rmse = root_mean_squared_error([all_labels[i]], [all_preds[i]])
    #     category_pcc = pearson_correlation_coefficient([all_labels[i]], [all_preds[i]])
    #     category_spcc = spearman_rank_correlation_coefficient([all_labels[i]], [all_preds[i]])
    #     category_mae = mean_absolute_error([all_labels[i]], [all_preds[i]])
    #
    #     # 更新每个类别的评估指标
    #     category_metrics[category]['RMSE'].append(category_rmse)
    #     category_metrics[category]['PCC'].append(category_pcc)
    #     category_metrics[category]['SPCC'].append(category_spcc)
    #     category_metrics[category]['MAE'].append(category_mae)

    # 计算整体测试指标
    RMSE = root_mean_squared_error(all_labels, all_preds)
    PCC = pearson_correlation_coefficient(all_labels, all_preds)
    SPCC = spearman_rank_correlation_coefficient(all_labels, all_preds)
    MAE = mean_absolute_error(all_labels, all_preds)
    print(f"TEST---RMSE: {RMSE}, PCC: {PCC}, SPCC: {SPCC}, MAE: {MAE}")

    # 打印每个类别的评估指标
    for category in rna_subtype_counts.keys():
        if category in category_metrics:
            avg_rmse = np.mean(category_metrics[category]['RMSE'])
            avg_pcc = np.mean([val for val in category_metrics[category]['PCC'] if not np.isnan(val)])  # 忽略nan
            avg_spcc = np.mean([val for val in category_metrics[category]['SPCC'] if not np.isnan(val)])  # 忽略nan
            avg_mae = np.mean(category_metrics[category]['MAE'])
            print(
                f"Category: {category} --- RMSE: {avg_rmse:.4f}, PCC: {avg_pcc:.4f}, SPCC: {avg_spcc:.4f}, MAE: {avg_mae:.4f}")

    return RMSE, PCC, SPCC, MAE, category_metrics


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)
# 定义碱基到ID的映射
base_to_id = {'A': 1, 'C': 2, 'G': 3, 'U': 4, '-': 0}
graphs_seq = dgl.load_graphs(r"D:\Project\bioinformatics_project\binding affinity_2\data\fasttext_k5_d128_rna.bin")
graphs_seq = graphs_seq[0]
rna = r"D:\Project\bioinformatics_project\binding affinity_2\data\ID_smiles_seq_48.xlsx"
data = []
if rna is not None:
    file_path = rna
    # 读取当前文件
    df = pd.read_excel(file_path)
    # 提取Target_RNA_sequence列和pKd列
    data.extend(df['Target_RNA_sequence'].apply(lambda x: x.replace(" ", "")).tolist())

# 标签
labels = np.load(r"D:\Project\bioinformatics_project\binding affinity_2\data\labels.npy")
# smiles大模型
# smiles_seq = np.load(r"/binding affinity_2/data/SMILES_pretrain.npy")
# smiles_graph = torch.load(r"D:\Project\Pytorch_project\binding affinity_2\data\mol_graphdataset_17.pth")

# smiles原子序列  smiles_graph是smiles原子序列
file_path = r'D:\Project\bioinformatics_project\binding affinity_2\data\mol_withH_16.pkl'
with open(file_path, 'rb') as file:
    smiles_graph = pickle.load(file)

# 分子描述符
smiles_descriptors = pd.read_excel(r"D:\Project\bioinformatics_project\binding affinity_2\data\smiles.xlsx")
# 不同类别进行分类
# RNA子类型及其对应的样本数
rna_subtype_counts = {
    'Aptamers': 516,
    'miRNAs': 145,
    'Repeats': 97,
    'Ribosomal RNAs': 292,
    'Riboswitches': 98,
    'Viral RNAs': 280
}
# 计算每个子类型在整个数据集中的起始位置
category_ranges = {}  # 用来存储每个类别的起始和结束位置
start_indices = list(accumulate([0] + list(rna_subtype_counts.values())))  # 起始位置列表
category_names = list(rna_subtype_counts.keys())

# 填充 category_ranges
for idx, category in enumerate(category_names):
    category_ranges[category] = (start_indices[idx], start_indices[idx + 1])

# 输出类别对应的全局起始和结束位置
print("Category Ranges (Start, End):")
for category, (start, end) in category_ranges.items():
    print(f"{category}: ({start}, {end})")
# 初始化字典来存储分类后的数据
rna_subtype_seq = {}
rna_subtype_labels = {}
rna_subtype_smiles_descriptors = {}
rna_subtype_rna_graph = {}
start_idx = 0
for subtype, count in rna_subtype_counts.items():
    end_idx = start_idx + count
    # 将数据按子类型划分
    rna_subtype_seq[subtype] = data[start_idx:end_idx]
    rna_subtype_labels[subtype] = labels[start_idx:end_idx]
    rna_subtype_smiles_descriptors[subtype] = smiles_descriptors[start_idx:end_idx]
    rna_subtype_rna_graph[subtype] = graphs_seq[start_idx:end_idx]
    start_idx = end_idx

# 假设 smiles_graph 是包含不同维度的 tensor 的数据集

# 创建一个字典来存储不同类别的 smiles_graph 数据
rna_subtype_smiles_graph = {
    'Aptamers': [],
    'miRNAs': [],
    'Repeats': [],
    'Ribosomal RNAs': [],
    'Riboswitches': [],
    'Viral RNAs': []
}

# 迭代 smiles_graph 并根据分类将样本分配到不同的列表中
counter = 0  # 用来遍历 smiles_graph 的计数器

for subtype, count in rna_subtype_counts.items():
    for _ in range(count):
        # 将 smiles_graph 中的 tensor 按照类别添加到字典中
        rna_subtype_smiles_graph[subtype].append(smiles_graph[counter])
        counter += 1  # 增加计数器，移动到下一个smiles_graph元素

# # 检查不同类别中的 tensor 是否存储成功，并且维度可能不同
# for subtype in rna_subtype_smiles_graph:
#     print(f"{subtype} has {len(rna_subtype_smiles_graph[subtype])} samples.")

kf = KFold(n_splits=10, shuffle=True, random_state=420)
# 设置过采样或欠采样的策略
oversample_classes = ['miRNAs', 'Repeats', 'Riboswitches']  # 样本数少的类别
undersample_classes = ['Aptamers']  # 样本数多的类别
# # 用于存储组合后的训练集和验证集
# all_train_data_seq, all_val_data_seq = [], []
# all_train_data_smiles_descriptors, all_val_data_smiles_descriptors = [], []
# all_train_data_smiles_graph, all_val_data_smiles_graph = [], []
# all_train_labels, all_val_labels = [], []
total_rmse = []
total_pcc = []
total_spcc = []
total_mae = []
# 全局汇总类别评估指标的字典
category_aggregate_metrics = defaultdict(lambda: {'RMSE': [], 'PCC': [], 'SPCC': [], 'MAE': []})


# 针对每一折进行处理
def get_category_by_global_index(global_index, category_ranges):
    """
    根据样本在整个数据集中的全局索引来判断所属类别。
    """
    for category, (start, end) in category_ranges.items():
        if start <= global_index < end:
            return category
    return 'Unknown'


# 针对每一折进行处理
for fold in range(10):
    fold_train_seq, fold_val_seq = [], []
    fold_train_smiles_descriptors, fold_val_smiles_descriptors = [], []
    fold_train_smiles_graph, fold_val_smiles_graph = [], []
    fold_train_rna_graph, fold_val_rna_graph = [], []
    fold_train_labels, fold_val_labels = [], []
    val_global_indices = []  # 记录验证集样本的全局索引

    # 遍历所有子类型
    for subtype in rna_subtype_seq.keys():
        # 提取子类型数据及全局索引
        subtype_data_seq = np.array(rna_subtype_seq[subtype])
        subtype_labels = np.array(rna_subtype_labels[subtype])
        subtype_smiles_descriptors = np.array(rna_subtype_smiles_descriptors[subtype])
        subtype_smiles_graph = rna_subtype_smiles_graph[subtype]  # 保留为列表
        subtype_rna_graph = rna_subtype_rna_graph[subtype]

        # 获取该子类型样本在全局数据集中的起始索引和结束索引
        start_idx, end_idx = category_ranges[subtype]
        global_indices = np.arange(start_idx, start_idx + len(subtype_data_seq))  # 全局索引

        # 使用 KFold 对每个子类型的数据进行划分
        fold_count = 0
        for train_index, val_index in kf.split(subtype_data_seq):
            if fold_count == fold:  # 当前折作为验证集
                # 记录验证集的全局索引
                val_global_indices.extend(global_indices[val_index])

                X_train_seq, X_val_seq = subtype_data_seq[train_index], subtype_data_seq[val_index]
                X_train_smiles_descriptors, X_val_smiles_descriptors = subtype_smiles_descriptors[train_index], \
                    subtype_smiles_descriptors[val_index]
                X_train_smiles_graph = [subtype_smiles_graph[i] for i in train_index]
                X_val_smiles_graph = [subtype_smiles_graph[i] for i in val_index]
                X_train_rna_graph = [subtype_rna_graph[i] for i in train_index]
                X_val_rna_graph = [subtype_rna_graph[i] for i in val_index]
                y_train, y_val = subtype_labels[train_index], subtype_labels[val_index]

                # 添加到训练集和验证集的列表中
                fold_train_seq.append(X_train_seq)
                fold_val_seq.append(X_val_seq)
                fold_train_smiles_descriptors.append(X_train_smiles_descriptors)
                fold_val_smiles_descriptors.append(X_val_smiles_descriptors)
                fold_train_smiles_graph.extend(X_train_smiles_graph)  # 保持为列表
                fold_val_smiles_graph.extend(X_val_smiles_graph)  # 保持为列表
                fold_train_rna_graph.extend(X_train_rna_graph)
                fold_val_rna_graph.extend(X_val_rna_graph)
                fold_train_labels.append(y_train)
                fold_val_labels.append(y_val)
                break  # 跳出内层循环，因为每次只需要一折作为验证集
            fold_count += 1

    # 将各类别的训练集和验证集组合起来
    fold_train_seq = np.concatenate(fold_train_seq, axis=0)
    fold_val_seq = np.concatenate(fold_val_seq, axis=0)
    fold_train_smiles_descriptors = np.concatenate(fold_train_smiles_descriptors, axis=0)
    fold_val_smiles_descriptors = np.concatenate(fold_val_smiles_descriptors, axis=0)
    fold_train_labels = np.concatenate(fold_train_labels, axis=0)
    fold_val_labels = np.concatenate(fold_val_labels, axis=0)

    train_rna_seq = encode_rna_sequence(base_to_id, fold_train_seq)
    val_rna_seq = encode_rna_sequence(base_to_id, fold_val_seq)
    train_attention_masks = generate_attention_mask(fold_train_seq)
    val_attention_masks = generate_attention_mask(fold_val_seq)
    train_attention_masks = torch.Tensor(train_attention_masks).to(device)
    val_attention_masks = torch.Tensor(val_attention_masks)
    train_rna_seq = torch.Tensor(train_rna_seq).long().to(device)
    val_rna_seq = torch.Tensor(val_rna_seq).long().to(device)

    print(f"Fold {fold + 1}")
    print("采样完成")

    # model_path = f"result/GAT/withoutDFS/balance_model_{fold + 1}.pth"

    test_categories = [get_category_by_global_index(idx, category_ranges) for idx in val_global_indices]

    model_path_best = f"result/best/b_model_{fold + 1}.pth"
    # model_path_best = f"result/best/best_model_{fold + 1}.pth"

    # 调用测试函数并传递类别标签
    RMSE, PCC, SPCC, MAE, category_metrics = test_(
        val_rna_seq, val_attention_masks, fold_val_rna_graph, fold_val_smiles_graph,
        fold_val_smiles_descriptors, fold_val_labels, test_categories, model_path_best, device
    )

    total_rmse.append(RMSE)
    total_pcc.append(PCC)
    total_spcc.append(SPCC)
    total_mae.append(MAE)
    print("Fold End")

    # 将当前折的类别指标合并到全局指标中
    for category, metrics in category_metrics.items():
        category_aggregate_metrics[category]['RMSE'].extend(metrics['RMSE'])
        category_aggregate_metrics[category]['PCC'].extend(metrics['PCC'])
        category_aggregate_metrics[category]['SPCC'].extend(metrics['SPCC'])
        category_aggregate_metrics[category]['MAE'].extend(metrics['MAE'])

# 汇总所有折中的整体指标
average_rmse = np.mean(total_rmse)
average_pcc = np.mean(total_pcc)
average_spcc = np.mean(total_spcc)
average_mae = np.mean(total_mae)
print(f'Average RMSE: {average_rmse}')
print(f'Average PCC: {average_pcc}')
print(f'Average SPCC: {average_spcc}')
print(f'Average MAE: {average_mae}')

# 汇总所有类别在所有折中的表现
print("\nCategory-wise Overall Metrics Across All Folds:")
for category in rna_subtype_counts.keys():
    if category in category_aggregate_metrics:
        overall_avg_rmse = np.mean(category_aggregate_metrics[category]['RMSE'])
        overall_std_rmse = np.std(category_aggregate_metrics[category]['RMSE'])
        overall_avg_pcc = np.mean(
            [val for val in category_aggregate_metrics[category]['PCC'] if not np.isnan(val)])  # 忽略nan
        overall_std_pcc = np.std(
            [val for val in category_aggregate_metrics[category]['PCC'] if not np.isnan(val)])  # 忽略nan
        overall_avg_spcc = np.mean(
            [val for val in category_aggregate_metrics[category]['SPCC'] if not np.isnan(val)])  # 忽略nan
        overall_std_spcc = np.std(
            [val for val in category_aggregate_metrics[category]['SPCC'] if not np.isnan(val)])  # 忽略nan
        overall_avg_mae = np.mean(category_aggregate_metrics[category]['MAE'])
        overall_std_mae = np.std(category_aggregate_metrics[category]['MAE'])
        print(f"Category: {category} --- RMSE: {overall_avg_rmse:.4f}, std:{overall_std_rmse}, "
              f"PCC: {overall_avg_pcc:.4f}, std:{overall_std_pcc}, SPCC: {overall_avg_spcc:.4f}, std:{overall_std_spcc},"
              f"MAE: {overall_avg_mae:.4f}, std:{overall_std_mae:}")
