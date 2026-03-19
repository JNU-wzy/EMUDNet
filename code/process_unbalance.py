from sklearn.cluster import KMeans, DBSCAN
import random
import torch
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import cdist, pdist
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import pairwise_distances
import pandas as pd
import copy
import os
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import pairwise_distances
from sklearn.preprocessing import StandardScaler

os.environ["OMP_NUM_THREADS"] = "1"


def random_undersample_data(X, target_size, random_state=None):
    """
    欠采样：减少数据集大小到目标数据量，返回所选中的样本的索引。

    参数:
    X: 原始数据（可以是DataFrame或numpy数组）
    target_size: 目标数据量
    random_state: 随机种子（可选）

    返回:
    sampled_indices: 选中的样本索引
    """

    original_size = len(X)

    if original_size > target_size:
        # 设置随机种子
        np.random.seed(random_state)
        # 随机选择 target_size 个样本的索引
        sampled_indices = np.random.choice(original_size - 1, size=target_size, replace=False)
    else:
        raise ValueError("原始数据集大小应大于目标数据量才能进行欠采样。")

    return sampled_indices


def random_oversample_data(X, target_size, random_state=None):
    """
    过采样：增加数据集大小到目标数据量，返回所选中的样本的索引。

    参数:
    X: 原始数据（可以是DataFrame或numpy数组）
    target_size: 目标数据量
    random_state: 随机种子（可选）

    返回:
    sampled_indices: 选中的样本索引
    """
    # 确保 X 是 numpy 数组
    if isinstance(X, pd.DataFrame):
        X = X.to_numpy()

    original_size = X.shape[0]

    if original_size < target_size:
        # 设置随机种子
        np.random.seed(random_state)
        # 计算需要复制多少个样本
        additional_samples = target_size - original_size
        # 随机选择原始数据中的样本，并重复选择，直到满足目标大小
        sampled_indices = np.random.choice(original_size - 1, size=additional_samples, replace=True)
        # 将原始数据和采样的新增样本合并，返回索引
        sampled_indices = np.concatenate([np.arange(original_size), sampled_indices])
    else:
        raise ValueError("原始数据集大小应小于目标数据量才能进行过采样。")

    return sampled_indices


def cluster_and_perturb_smiles_descriptors(X_train_smiles_descriptors, X_combined, n_clusters=10, mean=0, std=0.001):
    """
    对每个簇的中心点添加高斯噪声生成新样本，每个簇中心生成10个新样本。

    参数:
    X_train_smiles_descriptors: SMILES描述符矩阵
    n_clusters: 聚类的数量
    mean: 噪声的均值（默认为0）
    std: 噪声的标准差（默认为0.01）

    返回:
    extended_samples: 原始数据加上生成的新样本
    representative_indices: 每个簇中心的索引（长度为簇的数量）
    """
    # 确保 X_train_smiles_descriptors 是一个 numpy 数组
    if isinstance(X_train_smiles_descriptors, pd.DataFrame):
        X_train_smiles_descriptors = X_train_smiles_descriptors.to_numpy()

    # 使用层次聚类
    clustering = AgglomerativeClustering(n_clusters=n_clusters).fit(X_combined)

    # 聚类标签
    labels = clustering.labels_

    # 计算每个簇的中心点
    cluster_centers = []
    representative_indices = []
    for i in range(n_clusters):
        # 找出属于簇 i 的样本
        cluster_points = X_train_smiles_descriptors[labels == i]

        # 计算该簇的中心（平均值）
        center = np.mean(cluster_points, axis=0)
        cluster_centers.append(center)

        # 寻找最接近该簇中心的样本索引（代表性样本）
        distances = np.linalg.norm(X_train_smiles_descriptors - center, axis=1)
        closest_sample_idx = np.argmin(distances)  # 找到与中心点距离最小的样本索引
        representative_indices.append(closest_sample_idx)

    # 为每个聚类中心生成 10 个新样本
    new_samples = []
    for center in cluster_centers:
        for _ in range(20):  # 每个簇中心生成20个新样本
            noise = np.random.normal(mean, std, size=center.shape)
            new_sample = center + noise
            new_samples.append(new_sample)

    # 将生成的新样本与原始样本集成
    extended_samples = np.vstack([X_train_smiles_descriptors, np.array(new_samples)])

    return extended_samples, np.array(representative_indices)


def DBSCAN_cluster_and_perturb_smiles_descriptors(X_train_smiles_descriptors, eps=1.3459, min_samples=10,
                                                  n_new_samples=20,
                                                  mean=0, std=0.001):
    """
    对每个簇的中心点添加高斯噪声生成新样本，每个簇中心生成 n_new_samples 个新样本。
    使用 DBSCAN 聚类算法。

    参数:
    X_train_smiles_descriptors: SMILES描述符矩阵
    eps: DBSCAN中的邻域距离参数（默认为0.5）
    min_samples: DBSCAN中的最小样本数参数（默认为5）
    n_new_samples: 每个簇中心生成的新样本数量（默认为10）
    mean: 噪声的均值（默认为0）
    std: 噪声的标准差（默认为0.001）

    返回:
    extended_samples: 原始数据加上生成的新样本
    representative_indices: 每个簇中心的索引（长度为簇的数量）
    """
    # 确保 X_train_smiles_descriptors 是一个 numpy 数组
    if isinstance(X_train_smiles_descriptors, pd.DataFrame):
        X_train_smiles_descriptors = X_train_smiles_descriptors.to_numpy()

    # 使用 DBSCAN 进行聚类
    clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(X_train_smiles_descriptors)

    # 聚类标签
    labels = clustering.labels_
    # print(labels)

    # DBSCAN可能会识别出噪声样本（标签为-1），我们需要排除这些噪声
    unique_labels = set(labels)
    unique_labels.discard(-1)  # 删除噪声标签

    # 如果没有有效的簇（即所有标签都是-1）
    # 如果没有有效的簇（即所有标签都是-1）
    if len(unique_labels) == 0:
        # 由于没有新样本生成，所以 representative_indices 返回空列表
        return X_train_smiles_descriptors, []

    # 计算每个簇的中心点和代表性样本
    cluster_centers = []
    representative_indices = []
    for i in unique_labels:
        # 找出属于簇 i 的样本
        cluster_points = X_train_smiles_descriptors[labels == i]

        # 计算该簇的中心（平均值）
        center = np.mean(cluster_points, axis=0)
        cluster_centers.append(center)

        # 寻找最接近该簇中心的样本索引（代表性样本）
        distances = np.linalg.norm(X_train_smiles_descriptors - center, axis=1)
        closest_sample_idx = np.argmin(distances)  # 找到与中心点距离最小的样本索引
        representative_indices.append(closest_sample_idx)

    # 为每个聚类中心生成 n_new_samples 个新样本
    new_samples = []
    for center in cluster_centers:
        for _ in range(n_new_samples):  # 每个簇中心生成指定数量的新样本
            noise = np.random.normal(mean, std, size=center.shape)
            new_sample = center + noise
            new_samples.append(new_sample)

    # 将生成的新样本与原始样本集成
    extended_samples = np.vstack([X_train_smiles_descriptors, np.array(new_samples)])

    return extended_samples, np.array(representative_indices)


def KMeans_cluster_and_perturb_smiles_descriptors(X_train_smiles_descriptors, n_clusters=10, n_new_samples=20,
                                                  mean=0, std=0.001, random_sample_size=200):
    """
    对每个簇的中心点添加高斯噪声生成新样本，每个簇中心生成 n_new_samples 个新样本。
    使用 KMeans 聚类算法。

    参数:
    X_train_smiles_descriptors: SMILES描述符矩阵
    n_clusters: KMeans中的簇数量（默认为5）
    n_new_samples: 每个簇中心生成的新样本数量（默认为20）
    mean: 噪声的均值（默认为0）
    std: 噪声的标准差（默认为0.001）
    random_sample_size: 如果没有有效簇，则随机选取的样本数量并添加到原始数据中（默认为200）

    返回:
    extended_samples: 原始数据加上生成的新样本或随机选取的样本
    representative_indices: 每个簇中心的索引（长度为簇的数量）
    random_indices: 随机选取的样本的索引（如果没有有效簇时返回）
    """
    # 确保 X_train_smiles_descriptors 是一个 numpy 数组
    if isinstance(X_train_smiles_descriptors, pd.DataFrame):
        X_train_smiles_descriptors = X_train_smiles_descriptors.to_numpy()

    # 使用 KMeans 进行聚类
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    kmeans.fit(X_train_smiles_descriptors)

    # 聚类标签
    labels = kmeans.labels_
    print(labels)

    # 计算每个簇的中心点
    cluster_centers = kmeans.cluster_centers_
    print(f"Cluster centers: {cluster_centers}")

    # 如果没有有效的簇，随机选择样本
    if len(set(labels)) == 1 and -1 in set(labels):
        print(f"KMeans 没有识别出有效簇，随机选取 {random_sample_size} 个样本并添加到原始数据中。")

        # 计算可以随机选择的样本数量（不超过现有样本数）
        random_sample_size = min(random_sample_size, X_train_smiles_descriptors.shape[0])

        # 随机选取 random_sample_size 个样本
        random_indices = np.random.choice(X_train_smiles_descriptors.shape[0], size=random_sample_size, replace=False)
        random_samples = X_train_smiles_descriptors[random_indices]

        # 将随机选取的样本添加到原始数据中
        extended_samples = np.vstack([X_train_smiles_descriptors, random_samples])

        # 返回扩展后的样本和随机选取的索引
        return extended_samples, [], random_indices

    # 为每个聚类中心生成 n_new_samples 个新样本
    new_samples = []
    representative_indices = []
    for i, center in enumerate(cluster_centers):
        for _ in range(n_new_samples):  # 每个簇中心生成指定数量的新样本
            noise = np.random.normal(mean, std, size=center.shape)
            new_sample = center + noise
            new_samples.append(new_sample)

        # 寻找最接近该簇中心的样本索引（代表性样本）
        distances = np.linalg.norm(X_train_smiles_descriptors - center, axis=1)
        closest_sample_idx = np.argmin(distances)  # 找到与中心点距离最小的样本索引
        representative_indices.append(closest_sample_idx)

    # 转换 new_samples 为 numpy 数组
    new_samples = np.array(new_samples)

    # 检查 new_samples 是否为空或者维度不匹配
    print(f"Shape of X_train_smiles_descriptors: {X_train_smiles_descriptors.shape}")
    print(f"Shape of new_samples: {new_samples.shape}")

    # 确保维度匹配后再堆叠
    if new_samples.shape[1] == X_train_smiles_descriptors.shape[1]:
        extended_samples = np.vstack([X_train_smiles_descriptors, new_samples])
    else:
        raise ValueError(
            f"Dimension mismatch: X_train_smiles_descriptors has {X_train_smiles_descriptors.shape[1]} features, but new_samples has {new_samples.shape[1]} features.")

    # 返回扩展后的样本和代表性样本的索引
    return extended_samples, np.array(representative_indices)


def adaptive_distance_metric_over(X_train_smiles_descriptors):
    """
    根据数据的特性自适应选择距离度量方式。
    - 如果数据的标准差较大，选择欧几里得距离。
    - 如果数据的标准差较小，选择曼哈顿距离。
    - 如果数据的特征相关性较强，选择余弦相似度。

    参数:
    X_train_smiles_descriptors: SMILES描述符矩阵（numpy数组）

    返回:
    distance_metric: 选择的距离度量方式
    """
    if np.any(np.isnan(X_train_smiles_descriptors)):
        print("Warning: Data contains NaN values!")
    if np.any(np.isinf(X_train_smiles_descriptors)):
        print("Warning: Data contains Inf values!")

    # 计算数据的标准差
    std_dev = np.std(X_train_smiles_descriptors, axis=0)
    if np.any(std_dev == 0):
        std_dev[std_dev == 0] = 1e-10

    # 删除标准差为零的列
    X_train_smiles_descriptors = X_train_smiles_descriptors[:, std_dev != 0]

    # 计算特征之间的相关性（皮尔逊相关系数）
    correlation_matrix = np.corrcoef(X_train_smiles_descriptors, rowvar=False)
    if np.any(np.isnan(correlation_matrix)) or np.any(np.isinf(correlation_matrix)):
        print("Warning: Correlation matrix contains NaN or Inf values.")
    avg_correlation = np.mean(np.abs(correlation_matrix))  # 特征之间的平均相关性
    print(np.mean(std_dev), avg_correlation)

    # 自适应选择距离度量方式
    if np.mean(std_dev) >= 0.12:
        # 数据标准差较大，选择欧几里得距离
        distance_metric = 'euclidean'
    elif avg_correlation <= 0.3:
        # 数据的特征相关性较低，选择曼哈顿距离
        distance_metric = 'cityblock'
    else:
        # 数据的特征相关性较强，选择余弦相似度
        distance_metric = 'cosine'

    return distance_metric


def adaptive_hierarchical_clustering(X_train_smiles_descriptors, X_combined, n_clusters=None, mean=0, std=0.0001):
    """
    使用自适应选择距离度量的层次聚类方法，对数据进行聚类，并为每个簇的中心点添加高斯噪声生成新样本。

    参数:
    X_train_smiles_descriptors: SMILES描述符矩阵
    n_clusters: 聚类的数量（可选，如果为空则基于距离阈值自动确定簇的数量）
    mean: 噪声的均值（默认为0）
    std: 噪声的标准差（默认为0.0001）

    返回:
    extended_samples: 原始数据加上生成的新样本
    representative_indices: 每个簇中心的索引（长度为簇的数量）
    """
    # 确保 X_train_smiles_descriptors 是一个 numpy 数组
    if isinstance(X_train_smiles_descriptors, pd.DataFrame):
        X_train_smiles_descriptors = X_train_smiles_descriptors.to_numpy()

    # 根据数据自适应选择距离度量方式
    distance_metric = adaptive_distance_metric_over(X_combined)
    # distance_metric = 'euclidean'
    print(f"Selected distance metric: {distance_metric}")

    distance_matrix = pdist(X_combined, metric=distance_metric)
    if np.any(np.isnan(distance_matrix)) or np.any(np.isinf(distance_matrix)):
        print("Warning: Distance matrix contains NaN or Inf values.")

    # 使用层次聚类方法进行聚类
    Z = linkage(distance_matrix, method='ward')  # Z 是一个形状为 (n-1, 4) 的二维数组，其中 n 是样本的数量，表示原始数据中样本的个数。
    # Z 存储了所有样本（或簇）在层次聚类过程中的合并信息。通过 Z 可以知道在聚类过程中哪个样本或簇是被合并的，以及合并的“距离”或相似度。
    # 如果未指定簇的数量，则使用距离阈值自动确定簇的数量
    if n_clusters is None:
        threshold = np.median(Z[:, 2])  # 选择中位数作为阈值
        labels = fcluster(Z, threshold, criterion='distance')
        n_clusters = len(np.unique(labels))  # 获取生成的簇的数量
    else:
        labels = fcluster(Z, n_clusters, criterion='maxclust')
        # labels 是层次聚类的聚类标签。fcluster 函数使用 Z 聚类结果来为每个样本分配一个簇标签。labels 是一个数组，长度与原始数据相同，表示每个样本所属的簇。labels
        # 是层次聚类的聚类标签。fcluster 函数使用 Z 聚类结果来为每个样本分配一个簇标签。labels 是一个数组，长度与原始数据相同，表示每个样本所属的簇。

    # 计算每个簇的中心点
    cluster_centers = []
    representative_indices = []
    for i in range(1, n_clusters + 1):
        # 找出属于簇 i 的样本
        cluster_points = X_train_smiles_descriptors[labels == i]
        if len(cluster_points) == 0:
            print(f"Warning: Cluster {i} has no samples.")

        # 计算该簇的中心（平均值）
        center = np.mean(cluster_points, axis=0)
        cluster_centers.append(center)

        # 寻找最接近该簇中心的样本索引（代表性样本）
        distances = np.linalg.norm(X_train_smiles_descriptors - center, axis=1)
        closest_sample_idx = np.argmin(distances)  # 找到与中心点距离最小的样本索引
        representative_indices.append(closest_sample_idx)

    # 为每个聚类中心生成 20 个新样本
    new_samples = []
    for center in cluster_centers:
        for _ in range(20):  # 每个簇中心生成20个新样本
            noise = np.random.normal(mean, std, size=center.shape)
            new_sample = center + noise
            new_samples.append(new_sample)

    # 将生成的新样本与原始样本集成
    extended_samples = np.vstack([X_train_smiles_descriptors, np.array(new_samples)])

    return extended_samples, np.array(representative_indices)


# smiles_descriptors = pd.read_excel(r"D:\Project\bioinformatics_project\binding affinity_2\data\smiles.xlsx")


# test = smiles_descriptors.to_numpy()
# # X_train_smiles_descriptors_extended, representative_indices = adaptive_hierarchical_clustering(test,
# #                                                                                                n_clusters=2,
# #                                                                                                mean=0, std=0.0001)
#
# a = adaptive_distance_metric(test)
# # print("扩展后的样本数量:", X_train_smiles_descriptors_extended.shape[0])  # 应该为 300
# from sklearn.neighbors import NearestNeighbors
# import numpy as np
#
# # 假设 X_train_smiles_descriptors 是你的数据
# X = smiles_descriptors
#
# # 选择 k=4 最近邻
# k = 10
# neighbors = NearestNeighbors(n_neighbors=k)
# neighbors.fit(X)
# distances, indices = neighbors.kneighbors(X)
#
# # 获取每个点的 k 个最近邻的距离，并取每个点的第 k 个最近邻的最大距离作为 eps
# kth_distances = distances[:, -1]
#
# # 计算一个合适的 eps，比如取 k 个最近邻距离的均值或 75 百分位数
# eps = np.percentile(kth_distances, 50)  # 选择 75 百分位数作为 eps
# print(f"Recommended eps: {eps}")


# 对RNA序列进行变异
def mutate_rna_sequences_based_on_clusters(X_train_seq, perturbed_indices, N, num_mutations):
    """
    针对指定的索引（由聚类得到的代表性样本）进行RNA序列变异。
    X_train_seq: 原始RNA序列
    perturbed_indices: 经过聚类选出的需要进行变异的样本索引
    N: 需要变异的核苷酸位置数量
    num_mutations: 每个序列生成多少条变异的序列
    """
    # 核苷酸字母表
    nucleotides = ['A', 'U', 'C', 'G']

    mutated_sequences = []
    for idx in perturbed_indices:
        seq = X_train_seq[idx]
        for _ in range(num_mutations):
            seq_list = list(seq)
            mutation_indices = []

            # 选定N个位置，确保不选到'-'的位置
            while len(mutation_indices) < N:
                candidate_idx = random.choice(range(len(seq_list)))
                if seq_list[candidate_idx] != '-':  # 排除填充符号 '-'
                    mutation_indices.append(candidate_idx)

            # 对选中的位置进行变异
            for mutation_idx in mutation_indices:
                original_nucleotide = seq_list[mutation_idx]
                new_nucleotide = random.choice([n for n in nucleotides if n != original_nucleotide])
                seq_list[mutation_idx] = new_nucleotide

            mutated_sequences.append(''.join(seq_list))

    # 将变异后的序列与原始序列拼接
    extended_sequences = np.concatenate([X_train_seq, np.array(mutated_sequences)])

    return extended_sequences


# X_train_seq = rna_subtype_seq['miRNAs']
# X_train_extend = mutate_rna_sequences_based_on_clusters(X_train_seq, representative_indices, N=5, num_mutations=10)

def augment_and_append_samples(X_data, perturbed_indices, num_operations=5, num_new_samples_per_index=20):
    """
    对指定索引的样本进行增强操作，每个样本随机选择一列特征进行删除（置零）或复制已有列，
    每个样本经过num_operations次操作，并为每个索引生成num_new_samples_per_index个新样本，
    并将新样本加入到原始数据集中（适用于PyTorch Tensor）。

    参数:
    X_data: 原始数据，形状为 (样本数, 特征数)，为Tensor类型
    perturbed_indices: 需要进行增强操作的样本索引
    num_operations: 每个样本随机操作的次数（默认10次）
    num_new_samples_per_index: 每个索引生成的新样本数量（默认20个）

    返回:
    extended_data: 增强后的数据集，包含原始数据和生成的新样本
    """
    augmented_data = copy.deepcopy(X_data)  # 深拷贝，避免对原始数据进行修改
    # print("augmented_data", len(augmented_data))
    new_samples = []  # 用于存储新生成的样本

    for idx in perturbed_indices:
        for _ in range(num_new_samples_per_index):  # 每个索引生成多个新样本
            new_sample = augmented_data[idx].clone()  # 从原始样本复制出新样本

            for _ in range(num_operations):  # 对新样本进行多个增强操作
                # 随机选择一个特征列进行操作
                feature_idx = random.choice(range(new_sample.shape[0]))

                # 随机选择操作：删除（置零）或复制现有的另一列
                operation = random.choice(['delete', 'copy'])

                if operation == 'delete':
                    # 删除操作，将该特征列置为0
                    new_sample[feature_idx] = 0
                elif operation == 'copy' and new_sample.shape[0] > 1:
                    # 随机选择另一列并复制其内容
                    other_feature_idx = random.choice([i for i in range(new_sample.shape[0]) if i != feature_idx])
                    new_sample[feature_idx] = new_sample[other_feature_idx]

            # 将增强后的样本加入到新样本列表
            new_samples.append(new_sample)

    # print(len(new_samples))

    # 将新生成的样本与原始数据合并
    extended_data = augmented_data + new_samples

    return extended_data


def extend_labels_based_on_perturbed_samples(y_train, perturbed_indices, num_mutations):
    """
    根据经过扰动的样本索引，扩展标签。
    """
    extended_labels = []
    for idx in perturbed_indices:
        extended_labels.extend([y_train[idx]] * num_mutations)

    # 将新生成的标签与原始标签拼接
    return np.concatenate((y_train, np.array(extended_labels)))


def augment_graph_dataset(graphs, indices, drop_node_prob=0.1, drop_edge_prob=0.1, num_augmentations=20):
    """
    对指定的图数据集中的图进行数据增强，随机丢弃节点或边，为每个指定的图生成多个增强图。
    输出是一个包含原始图和增强图的列表，每次操作后生成的新图基于原始图，而不是之前增强的图。

    :param graphs: 输入的图数据集（列表），每个元素是一个DGLGraph图
    :param indices: 指定需要进行增强的图的索引数组
    :param drop_node_prob: 节点丢弃的概率，默认0.1
    :param drop_edge_prob: 边丢弃的概率，默认0.1
    :param num_augmentations: 为每个图生成的增强图数量，默认3
    :return: 包含原始图和多个增强图的列表
    """

    augmented_graphs = []

    # 记录实际生成的增强图数量
    augmentations_generated = 0

    # 遍历所有图
    for idx, graph in enumerate(graphs):
        # 将原始图加入到增强列表中，保持原始图不变
        augmented_graphs.append(graph.clone())
        augmentations_generated += 1

        # 如果当前图在增强的索引列表中，则对其进行增强
        if idx in indices:
            for _ in range(num_augmentations):
                # 每次增强都基于原始图进行拷贝
                augmented_graph = graph.clone()

                # 随机丢弃节点
                if drop_node_prob > 0:
                    num_nodes = augmented_graph.num_nodes()  # 获取图的节点数量
                    if num_nodes > 0:
                        drop_nodes = [i for i in range(num_nodes) if random.random() < drop_node_prob]
                        if drop_nodes:
                            augmented_graph.remove_nodes(torch.tensor(drop_nodes))

                # 随机丢弃边
                if drop_edge_prob > 0:
                    num_edges = augmented_graph.num_edges()  # 获取图的边数量
                    if num_edges > 0:
                        drop_edges = [i for i in range(num_edges) if random.random() < drop_edge_prob]
                        # 确保边索引在有效范围内
                        drop_edges = [e for e in drop_edges if e < num_edges]
                        if drop_edges:
                            augmented_graph.remove_edges(torch.tensor(drop_edges))

                # 将增强图添加到图列表中
                augmented_graphs.append(augmented_graph)
                augmentations_generated += 1

    # 检查生成的增强图数量是否满足预期
    required_augmentations = len(indices) * num_augmentations + len(graphs)
    if augmentations_generated < required_augmentations:
        # 计算缺少的增强图数量
        missing_augmentations = required_augmentations - augmentations_generated
        # print(f"生成的增强图数量不足，补充 {missing_augmentations} 个图...")

        # 从 `indices` 中随机选取缺少的数量进行补充
        while augmentations_generated < required_augmentations:
            idx = random.choice(indices)  # 随机选择需要增强的图的索引
            graph = graphs[idx]

            # 直接将原始图添加到增强图列表中，无需再进行增强
            augmented_graphs.append(graph.clone())
            augmentations_generated += 1

    return augmented_graphs


# y_train = rna_subtype_labels['miRNAs']
# y_train_extended = extend_labels_based_on_perturbed_samples(y_train, representative_indices, num_mutations=10)

# 欠采样
def hierarchical_clustering_and_select_samples(X_data, X_combined, num_clusters=10, num_samples_per_cluster=30,
                                               target_samples=388):
    """
    进行层次聚类，并根据聚类中心选择样本，若样本数量不足，则随机补全。

    X_data: 输入数据
    num_clusters: 聚类数量
    num_samples_per_cluster: 每个聚类选取的样本数量
    target_samples: 目标总样本数量
    """
    # 执行层次聚类
    clustering = AgglomerativeClustering(n_clusters=num_clusters)
    labels = clustering.fit_predict(X_combined)

    selected_samples = []
    selected_indices = []

    for cluster in range(num_clusters):
        cluster_indices = np.where(labels == cluster)[0]
        if len(cluster_indices) > 0:
            # 计算聚类中心
            cluster_samples = X_data[cluster_indices]
            cluster_center = np.mean(cluster_samples, axis=0)
            distances = pairwise_distances(cluster_samples, [cluster_center]).flatten()

            # 获取离聚类中心最近的样本
            closest_indices = np.argsort(distances)[:num_samples_per_cluster]
            selected_samples.extend(cluster_samples[closest_indices])
            selected_indices.extend(cluster_indices[closest_indices])

    # 检查是否达到目标样本数量
    current_sample_count = len(selected_samples)
    if current_sample_count < target_samples:
        remaining_indices = np.setdiff1d(np.arange(len(X_data)), selected_indices)
        remaining_samples = X_data[remaining_indices]

        # 从剩余样本中随机选取补全
        num_additional_samples = target_samples - current_sample_count
        additional_indices = np.random.choice(remaining_indices, num_additional_samples, replace=True)
        additional_samples = X_data[additional_indices]

        selected_samples.extend(additional_samples)
        selected_indices.extend(additional_indices)

    return np.array(selected_samples), np.array(selected_indices)


def DBSCAN_clustering_and_select_samples(X_data, eps=1.3459, min_samples=10, num_samples_per_cluster=30,
                                         target_samples=350):
    """
    使用 DBSCAN 聚类，并根据聚类中心选择样本，若样本数量不足，则随机补全。

    X_data: 输入数据
    eps: DBSCAN中的邻域距离参数
    min_samples: DBSCAN中的最小样本数参数
    num_samples_per_cluster: 每个聚类选取的样本数量
    target_samples: 目标总样本数量
    """
    # 执行 DBSCAN 聚类
    clustering = DBSCAN(eps=eps, min_samples=min_samples)
    labels = clustering.fit_predict(X_data)

    selected_samples = []
    selected_indices = []

    # 获取每个簇的标签，排除噪声簇（标签为 -1）
    unique_labels = set(labels)
    unique_labels.discard(-1)  # 删除噪声标签

    for cluster in unique_labels:
        cluster_indices = np.where(labels == cluster)[0]
        if len(cluster_indices) > 0:
            # 计算聚类中心
            cluster_samples = X_data[cluster_indices]
            cluster_center = np.mean(cluster_samples, axis=0)
            distances = pairwise_distances(cluster_samples, [cluster_center]).flatten()

            # 获取离聚类中心最近的样本
            closest_indices = np.argsort(distances)[:num_samples_per_cluster]
            selected_samples.extend(cluster_samples[closest_indices])
            selected_indices.extend(cluster_indices[closest_indices])

    # 检查是否达到目标样本数量
    current_sample_count = len(selected_samples)
    if current_sample_count < target_samples:
        remaining_indices = np.setdiff1d(np.arange(len(X_data)), selected_indices)
        remaining_samples = X_data[remaining_indices]

        # 从剩余样本中随机选取补全
        num_additional_samples = target_samples - current_sample_count
        additional_indices = np.random.choice(remaining_indices, num_additional_samples, replace=True)
        additional_samples = X_data[additional_indices]

        selected_samples.extend(additional_samples)
        selected_indices.extend(additional_indices)

    return np.array(selected_samples), np.array(selected_indices)


def adaptive_distance_metric_un(X_data):
    """
    根据数据的特性自适应选择距离度量方式。
    - 如果数据的标准差较大，选择欧几里得距离。
    - 如果数据的标准差较小，选择曼哈顿距离。
    - 如果数据的特征相关性较强，选择余弦相似度。

    参数:
    X_data: 输入数据（numpy数组）

    返回:
    distance_metric: 选择的距离度量方式
    """
    # 标准化数据

    # 计算数据的标准差
    std_dev = np.std(X_data, axis=0)

    # 计算特征之间的相关性（皮尔逊相关系数）
    correlation_matrix = np.corrcoef(X_data, rowvar=False)
    avg_correlation = np.mean(np.abs(correlation_matrix))  # 特征之间的平均相关性
    print(np.mean(std_dev), avg_correlation)

    # 自适应选择距离度量方式
    if np.mean(std_dev) >= 0.12:
        # 数据标准差较大，选择欧几里得距离
        distance_metric = 'euclidean'
    elif avg_correlation <= 0.3:
        # 数据的特征相关性较低，选择曼哈顿距离
        distance_metric = 'manhattan'
    else:
        # 数据的特征相关性较强，选择余弦相似度
        distance_metric = 'cosine'

    return distance_metric


"""
a. 标准差较大 → 选择欧几里得距离（euclidean）
欧几里得距离衡量的是两个点之间的直线距离，适合用来度量差异较大的数据。通常，标准差较大的数据在各个维度上的变化较大，欧几里得距离能较好地反映这些变化。
b. 标准差较小 → 选择曼哈顿距离（manhattan）
曼哈顿距离是计算点与点之间按坐标轴分量的总绝对差异，适用于维度较高且标准差较小的数据。曼哈顿距离计算较为简单，尤其适合数据差异较小或数据变化不大的情况。
c. 特征相关性较高 → 选择余弦相似度（cosine）
余弦相似度通过计算两个向量夹角的余弦值来衡量它们的相似性，而不依赖于数据的大小。如果数据中的各个特征之间高度相关，那么余弦相似度能更好地反映它们的方向性差异，而不受大小的影响。
"""


def adaptive_hierarchical_clustering_and_select_samples(X_data, X_c, num_clusters=10, num_samples_per_cluster=30,
                                                        target_samples=350):
    """
    进行自适应层次聚类，并根据聚类中心选择样本，若样本数量不足，则随机补全。

    X_data: 输入数据
    num_clusters: 聚类数量
    num_samples_per_cluster: 每个聚类选取的样本数量
    target_samples: 目标总样本数量
    """
    # 根据数据自适应选择距离度量方式
    distance_metric = adaptive_distance_metric_un(X_c)
    print(f"Selected distance metric: {distance_metric}")

    # 执行层次聚类
    clustering = AgglomerativeClustering(n_clusters=num_clusters, metric=distance_metric, linkage='average')
    labels = clustering.fit_predict(X_c)

    selected_samples = []
    selected_indices = []

    for cluster in range(num_clusters):
        cluster_indices = np.where(labels == cluster)[0]
        if len(cluster_indices) > 0:
            # 计算聚类中心
            cluster_samples = X_data[cluster_indices]
            cluster_center = np.mean(cluster_samples, axis=0)
            distances = pairwise_distances(cluster_samples, [cluster_center], metric=distance_metric).flatten()

            # 获取离聚类中心最近的样本
            closest_indices = np.argsort(distances)[:num_samples_per_cluster]
            selected_samples.extend(cluster_samples[closest_indices])
            selected_indices.extend(cluster_indices[closest_indices])

    # 检查是否达到目标样本数量
    current_sample_count = len(selected_samples)
    if current_sample_count < target_samples:
        remaining_indices = np.setdiff1d(np.arange(len(X_data)), selected_indices)
        remaining_samples = X_data[remaining_indices]

        # 从剩余样本中随机选取补全
        num_additional_samples = target_samples - current_sample_count
        additional_indices = np.random.choice(remaining_indices, num_additional_samples, replace=True)
        additional_samples = X_data[additional_indices]

        selected_samples.extend(additional_samples)
        selected_indices.extend(additional_indices)

    return np.array(selected_samples), np.array(selected_indices)


def extract_samples_by_indices(X_data, indices):
    """
    根据提供的索引从原始数据中提取样本。

    参数:
    X_data: 原始数据 (样本数, 特征数)
    indices: 要提取样本的索引列表

    返回:
    extracted_samples: 提取的样本
    """
    extracted_samples = X_data[indices]
    return extracted_samples


def KMeans_clustering_and_select_samples(X_data, num_clusters=10, num_samples_per_cluster=30, target_samples=350):
    """
    使用 KMeans 聚类，并根据聚类中心选择样本，若样本数量不足，则随机补全。

    X_data: 输入数据
    num_clusters: 聚类数量
    num_samples_per_cluster: 每个聚类选取的样本数量
    target_samples: 目标总样本数量
    """
    # 执行 KMeans 聚类
    kmeans = KMeans(n_clusters=num_clusters, random_state=42)
    kmeans.fit(X_data)

    labels = kmeans.labels_
    cluster_centers = kmeans.cluster_centers_

    selected_samples = []
    selected_indices = []

    for cluster in range(num_clusters):
        cluster_indices = np.where(labels == cluster)[0]
        if len(cluster_indices) > 0:
            # 获取该簇的样本
            cluster_samples = X_data[cluster_indices]
            cluster_center = cluster_centers[cluster]

            # 计算该簇内所有样本到簇中心的距离
            distances = pairwise_distances(cluster_samples, [cluster_center]).flatten()

            # 获取离聚类中心最近的样本
            closest_indices = np.argsort(distances)[:num_samples_per_cluster]
            selected_samples.extend(cluster_samples[closest_indices])
            selected_indices.extend(cluster_indices[closest_indices])

    # 检查是否达到目标样本数量
    current_sample_count = len(selected_samples)
    if current_sample_count < target_samples:
        remaining_indices = np.setdiff1d(np.arange(len(X_data)), selected_indices)
        remaining_samples = X_data[remaining_indices]

        # 从剩余样本中随机选取补全
        num_additional_samples = target_samples - current_sample_count
        additional_indices = np.random.choice(remaining_indices, num_additional_samples, replace=True)
        additional_samples = X_data[additional_indices]

        selected_samples.extend(additional_samples)
        selected_indices.extend(additional_indices)

    return np.array(selected_samples), np.array(selected_indices)
