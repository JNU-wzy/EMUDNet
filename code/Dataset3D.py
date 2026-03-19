import glob
import os
import dgl
import torch
from dgl import save_graphs
from dgl.nn.pytorch import EdgeWeightNorm
from rdkit import Chem
from dgl.data import DGLDataset
import re
import torch
import dgl
from rdkit import Chem
import torch


def extract_number(filename):
    # 正则表达式查找文件名中的数字部分
    match = re.search(r'_(\d+)\.mol$', filename)
    if match:
        number = int(match.group(1))  # 提取到的数字
        # print(f"Extracted number {number} from {filename}")  # 调试输出
        return number
    else:
        print(f"No number found in {filename}")  # 调试输出
        return 0


# 原子类型列表
atom_types = ['C', 'O', 'H', 'N', 'S', 'Cl', 'P', 'Co', 'F', 'I', 'Br', 'Ru']

# 扩展原子属性数据
properties = {
    'C': {'atomic_radius': 0.77, 'mass': 12.01, 'electronegativity': 2.55, 'valence': 4, 'period': 2, 'group': 14,
          'ionic_radius': 0.16, 'ionization_energy': 11.26, 'electron_affinity': 1.26},
    'O': {'atomic_radius': 0.73, 'mass': 16.00, 'electronegativity': 3.44, 'valence': 2, 'period': 2, 'group': 16,
          'ionic_radius': 1.40, 'ionization_energy': 13.62, 'electron_affinity': 1.46},
    'H': {'atomic_radius': 0.37, 'mass': 1.008, 'electronegativity': 2.20, 'valence': 1, 'period': 1, 'group': 1,
          'ionic_radius': 0.08, 'ionization_energy': 13.60, 'electron_affinity': 0.75},
    'N': {'atomic_radius': 0.75, 'mass': 14.01, 'electronegativity': 3.04, 'valence': 3, 'period': 2, 'group': 15,
          'ionic_radius': 0.13, 'ionization_energy': 14.53, 'electron_affinity': -0.07},
    'S': {'atomic_radius': 1.02, 'mass': 32.06, 'electronegativity': 2.58, 'valence': 2, 'period': 3, 'group': 16,
          'ionic_radius': 1.84, 'ionization_energy': 10.36, 'electron_affinity': 2.07},
    'Cl': {'atomic_radius': 0.99, 'mass': 35.45, 'electronegativity': 3.16, 'valence': 1, 'period': 3, 'group': 17,
           'ionic_radius': 1.81, 'ionization_energy': 12.97, 'electron_affinity': 3.61},
    'P': {'atomic_radius': 1.06, 'mass': 30.97, 'electronegativity': 2.19, 'valence': 3, 'period': 3, 'group': 15,
          'ionic_radius': 0.38, 'ionization_energy': 10.49, 'electron_affinity': 0.74},
    'Co': {'atomic_radius': 1.16, 'mass': 58.93, 'electronegativity': 1.88, 'valence': 2, 'period': 4, 'group': 9,
           'ionic_radius': 0.745, 'ionization_energy': 7.86, 'electron_affinity': 0.66},
    'F': {'atomic_radius': 0.72, 'mass': 18.998, 'electronegativity': 3.98, 'valence': 1, 'period': 2, 'group': 17,
          'ionic_radius': 1.33, 'ionization_energy': 17.42, 'electron_affinity': 3.40},
    'I': {'atomic_radius': 1.33, 'mass': 126.90, 'electronegativity': 2.66, 'valence': 1, 'period': 5, 'group': 17,
          'ionic_radius': 2.20, 'ionization_energy': 10.45, 'electron_affinity': 3.06},
    'Br': {'atomic_radius': 1.14, 'mass': 79.904, 'electronegativity': 2.96, 'valence': 1, 'period': 4, 'group': 17,
           'ionic_radius': 1.96, 'ionization_energy': 11.81, 'electron_affinity': 3.36},
    'Ru': {'atomic_radius': 1.34, 'mass': 101.07, 'electronegativity': 2.2, 'valence': 3, 'period': 5, 'group': 8,
           'ionic_radius': 0.68, 'ionization_energy': 7.36, 'electron_affinity': 1.05}
}

max_values = {
    'atomic_radius': max([properties[el]['atomic_radius'] for el in properties]),
    'mass': max([properties[el]['mass'] for el in properties]),
    'electronegativity': max([properties[el]['electronegativity'] for el in properties]),
    'valence': max([properties[el]['valence'] for el in properties]),
    'period': max([properties[el]['period'] for el in properties]),
    'group': max([properties[el]['group'] for el in properties]),
    'ionic_radius': max([properties[el]['ionic_radius'] for el in properties]),
    'ionization_energy': max([properties[el]['ionization_energy'] for el in properties]),
    'electron_affinity': max([properties[el]['electron_affinity'] for el in properties])
}

# Applying MaxAbs Scaling
for element in properties:
    for prop in properties[element]:
        properties[element][prop] /= max_values[prop]


# 输出归一化后的属性
# print(properties)


def build_graph_from_mol(mol, max_nodes=190):
    atoms = [atom for atom in mol.GetAtoms()]  # 提取所有原子
    bonds = [(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), bond.GetBondTypeAsDouble()) for bond in
             mol.GetBonds()]  # 提取化学键信息

    current_node_count = len(atoms)

    # 如果原子数量超过 max_nodes，我们截断多余的原子
    if current_node_count > max_nodes:
        atoms = atoms[:max_nodes]
        current_node_count = max_nodes

    G = dgl.graph(([], []))  # 创建空图

    features = []
    for atom in atoms:
        # 获取原子的各种信息
        atomic_num = atom.GetAtomicNum()  # 原子序数
        is_in_ring = int(atom.IsInRing())  # 是否在环中
        formal_charge = atom.GetFormalCharge()  # 形式电荷
        num_free_electrons = atom.GetNumImplicitHs()  # 隐含氢原子数

        # 对隐含氢原子数进行归一化（假设你已经知道最小值和最大值）
        min_hs, max_hs = 0, 4  # 这里假设最小为0，最大为4，根据你的数据进行调整
        normalized_hs = (num_free_electrons - min_hs) / (max_hs - min_hs) if max_hs > min_hs else 0.0

        # 构建节点特征向量
        atom_features = [
                            atomic_num,
                            is_in_ring,
                            formal_charge,
                            normalized_hs,
                        ] + [properties[atom.GetSymbol()][prop] for prop in
                             ['atomic_radius', 'mass', 'electronegativity', 'valence', 'period',
                              'group', 'ionic_radius', 'ionization_energy', 'electron_affinity']]

        features.append(atom_features)

    # 将节点特征转换为tensor
    features_tensor = torch.tensor(features, dtype=torch.float32)

    # 如果节点数少于max_nodes, 进行padding
    if current_node_count < max_nodes:
        padding_size = max_nodes - current_node_count

        # 创建填充特征 (可以是全0或其他值)
        padding_tensor = torch.zeros((padding_size, features_tensor.shape[1]), dtype=torch.float32)

        # 在原始特征后面追加padding
        features_tensor = torch.cat([features_tensor, padding_tensor], dim=0)

    # 添加节点并更新特征
    G.add_nodes(max_nodes, {'feat': features_tensor})

    # 添加边
    if len(bonds) > 0:
        # 过滤边信息，确保不超过 max_nodes
        filtered_bonds = [(start, end, bond_type) for start, end, bond_type in bonds if
                          start < max_nodes and end < max_nodes]
        if filtered_bonds:
            src, dst, weights = zip(*filtered_bonds)
            G.add_edges(src, dst)

            # 将边的权重转化为张量并归一化
            weight_tensor = torch.tensor(weights, dtype=torch.float32)
            norm = EdgeWeightNorm(norm='both')
            norm_weight = norm(G, weight_tensor)
            G.edata['weight'] = norm_weight

    # 创建mask，标记实际的节点和填充节点
    mask = torch.zeros(max_nodes, dtype=torch.float32)
    mask[:current_node_count] = 1.0  # 实际的节点标记为1，填充节点为0
    G.ndata['mask'] = mask

    return G


class MolDataset(DGLDataset):

    def __init__(self, root_dir, name='mol_3d'):
        self.root_dir = root_dir  # 目录，包含所有 MOL 文件
        self.graphs = []
        super(MolDataset, self).__init__(name='mol_3d')

    def process(self):
        # 遍历目录中的所有 MOL 文件
        f_g = glob.glob(self.root_dir)

        # 对文件路径列表进行排序，根据文件名中的数字
        file_paths = sorted(f_g, key=extract_number)

        # 遍历排序后的文件路径列表
        for file_path in file_paths:
            print("Processing:", file_path)
        for mol_file in file_paths:
            mol = Chem.MolFromMolFile(mol_file)
            if mol is not None:
                # print(mol_file)
                # 创建图
                G = build_graph_from_mol(mol)
                self.graphs.append(G)

    def __getitem__(self, idx):
        return self.graphs[idx]

    def __len__(self):
        return len(self.graphs)


# class MolDataset_dynamic(DGLDataset):
#     def __init__(self, root_dir, name='mol_3d'):
#         self.root_dir = root_dir  # 目录，包含所有MOL文件
#         self.graphs = []
#         super(MolDataset_dynamic, self).__init__(name=name)
#
#     def process(self):
#         # 遍历目录中的所有MOL文件
#         mol_files = glob.glob(os.path.join(self.root_dir))
#         for mol_file in mol_files:
#             mol = Chem.MolFromMolFile(mol_file)
#             if mol is not None:
#                 # 创建图
#                 G = self.build_graph_from_mol(mol)
#                 self.graphs.append(G)
#
#     def build_graph_from_mol(self, mol):
#         atoms = [atom for atom in mol.GetAtoms()]  # 提取所有原子
#         bonds = [(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), bond.GetBondTypeAsDouble()) for bond in
#                  mol.GetBonds()]  # 提取化学键信息
#
#         G = dgl.graph(([], []))  # 创建空图
#
#         features = []
#         for atom in atoms:
#             # 获取原子的各种信息
#             atomic_num = atom.GetAtomicNum()  # 原子序数
#             is_in_ring = int(atom.IsInRing())  # 是否在环中
#             formal_charge = atom.GetFormalCharge()  # 形式电荷
#             num_free_electrons = atom.GetNumImplicitHs()  # 隐含氢原子数
#
#             # 对隐含氢原子数进行归一化
#             min_hs, max_hs = 0, 4  # 这里假设最小为0，最大为4，根据你的数据进行调整
#             normalized_hs = (num_free_electrons - min_hs) / (max_hs - min_hs) if max_hs > min_hs else 0.0
#
#             # 构建节点特征向量
#             atom_features = [
#                                 atomic_num,
#                                 is_in_ring,
#                                 formal_charge,
#                                 normalized_hs,
#                             ] + [properties[atom.GetSymbol()][prop] for prop in
#                                  ['atomic_radius', 'mass', 'electronegativity', 'valence', 'period',
#                                   'group', 'ionic_radius', 'ionization_energy', 'electron_affinity']]
#
#             features.append(atom_features)
#
#         # 将节点特征转换为tensor
#         features_tensor = torch.tensor(features, dtype=torch.float32)
#         G.add_nodes(len(atoms), {'feat': features_tensor})
#
#         # 添加边
#         if len(bonds) > 0:
#             src, dst, weights = zip(*bonds)
#             G.add_edges(src, dst)
#             weight_tensor = torch.tensor(weights, dtype=torch.float32)
#             norm = dgl.nn.EdgeWeightNorm(norm='both')
#             norm_weight = norm(G, weight_tensor)
#             G.edata['weight'] = norm_weight
#
#         return G
#
#     def __getitem__(self, idx):
#         return self.graphs[idx]
#
#     def __len__(self):
#         return len(self.graphs)
#
#     def collate_fn(self, samples):
#         batched_graph = dgl.batch(samples)  # 动态批处理，不进行填充
#         return batched_graph


file_name = ["/Viral_RNA_processed_*.mol", "/Aptamers_processed_*.mol", "/miRNA_processed_*.mol",
             "/Repeats_processed_*.mol", "/Ribosomal_processed_*.mol", "/Riboswitch_processed_*.mol"]

file_names = ["/mol_graph_Viral_RNA.bin", "/mol_graph_Aptamers.bin", "/mol_graph_miRNA.bin", "/mol_graph_Repeats.bin",
              "/mol_graph_Ribosomal.bin", "/mol_graph_Riboswitch.bin"]

# for j in range(6):
#     dataset = MolDataset(
#         root_dir=r'D:\Project\Pytorch_project\binding affinity_2\code\SMILE_3D\3D_structure' + file_name[j])
#     print(f"Total graphs: {len(dataset)}")
#     # for i, graph in enumerate(dataset):
#     #     print(f"Graph {i} has {graph.num_nodes()} nodes and {graph.num_edges()} edges")
#
#     # 假设 `dataset` 是你已经创建好的 DGLDataset 对象
#     # 保存数据集到文件
#     # 将所有图保存到一个文件中
#     # 使用正则表达式提取关键部分
#     main_parts = file_name[j].split('/')[-1].split('_processed')[0]
#
#     print(main_parts)
#     torch.save(dataset, fr"D:\Project\Pytorch_project\binding affinity_2\code\SMILE_3D\graph\mol_graphs_{main_parts}.pt")

# dataset = MolDataset(
#     root_dir=r'D:\Project\Pytorch_project\binding affinity\features\3D_structure' + "\*.mol")
# print(f"Total graphs: {len(dataset)}")
# torch.save(dataset, fr"D:\Project\Pytorch_project\binding affinity_2\data\mol_graphs_all.pt")
