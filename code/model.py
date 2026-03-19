import torch
import torch.nn as nn
import torch
import torch.nn as nn
import dgl
from dgl.nn import GATConv
from dgl.nn.pytorch import GraphConv
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
import torch
import torch.nn as nn
import torch.nn as nn
import torch.nn.functional as F
import dgl.function as fn
import dgl.nn.pytorch as dglnn
from bert import *


def reset_parameters(model):
    for module in model.modules():
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            print(f"Initialized Linear layer weights")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
                print(f"Initialized Linear layer bias with zeros_")

        elif isinstance(module, nn.Conv2d) or isinstance(module, nn.Conv1d):
            nn.init.xavier_uniform_(module.weight)
            print(f"Initialized Conv layer weights")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
                print(f"Initialized Conv layer bias with zeros_")

        elif isinstance(module, dglnn.GATConv):
            # 初始化 GATConv 层中的权重
            nn.init.xavier_uniform_(module.fc.weight)
            print(f"Initialized GATConv layer weights with xavier_uniform_")
            if module.fc.bias is not None:
                nn.init.zeros_(module.fc.bias)
                print(f"Initialized GATConv layer bias with zeros_")


class RNAConvNet(nn.Module):  # 处理RNA_FM
    def __init__(self):
        super(RNAConvNet, self).__init__()
        # 使用不同的卷积核大小，不使用 padding
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=256, kernel_size=(13, 640))
        self.conv2 = nn.Conv2d(in_channels=1, out_channels=256, kernel_size=(25, 640))
        self.conv3 = nn.Conv2d(in_channels=1, out_channels=256, kernel_size=(50, 640))
        self.relu = nn.ReLU()
        # 自适应平均池化层，将所有输出调整到相同的特征长度
        self.pool1 = nn.AdaptiveAvgPool1d(1)
        self.pool2 = nn.AdaptiveAvgPool1d(1)
        self.pool3 = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        # (batch, 50, 640) -> (batch, 1, 50, 640)
        x = x.unsqueeze(1)

        # Apply multi-scale convolutions
        x1 = self.relu(self.conv1(x))  # (batch, 1, 50, 640) -> (batch, 256, 38, 1)
        x2 = self.relu(self.conv2(x))  # (batch, 1, 50, 640) -> (batch, 256, 26, 1)
        x3 = self.relu(self.conv3(x))  # (batch, 1, 50, 640) -> (batch, 256, 1, 1)

        # Remove the last dimension: (batch, 128, X, 1) -> (batch, 128, X)
        x1 = x1.squeeze(3)
        x2 = x2.squeeze(3)
        x3 = x3.squeeze(3)

        # Apply adaptive average pooling: 将所有特征长度调整为1
        x1 = self.pool1(x1)  # (batch, 128, X) -> (batch, 256, 1)
        x2 = self.pool2(x2)  # (batch, 128, X) -> (batch, 256, 1)
        x3 = self.pool3(x3)  # (batch, 128, X) -> (batch, 256, 1)

        # Concatenate along the channel dimension: (batch, 128, 1) x 3 -> (batch, 384, 1)
        x = torch.cat([x1, x2, x3], dim=1)

        # Flatten: (batch, 384, 1) -> (batch, 768)
        x = x.view(x.size(0), -1)

        return x


class GRUModel(nn.Module):
    def __init__(self, input_dim=640, hidden_dim=512, output_dim=512, num_layers=2, bidirectional=False):
        super(GRUModel, self).__init__()
        # 定义两层GRU
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers, batch_first=True, bidirectional=bidirectional)
        # 定义全连接层
        self.fc = nn.Linear(hidden_dim * (2 if bidirectional else 1), output_dim)

    def forward(self, x):
        # x 的 shape: (batch_size, sequence_length, input_dim)
        # GRU 返回的 output: (batch_size, sequence_length, hidden_dim * num_directions)
        # h_n: (num_layers * num_directions, batch_size, hidden_dim)
        out, h_n = self.gru(x)

        # 选择最后一个时间步的隐藏状态作为输出，也可以选择其他方式组合
        out = out[:, -1, :]  # (batch_size, hidden_dim * num_directions)

        # 全连接层
        out = self.fc(out)  # (batch_size, output_dim)

        return out


class RNNModel(nn.Module):
    def __init__(self, input_dim=640, hidden_dim=512, output_dim=512, num_layers=2, bidirectional=False):
        super(RNNModel, self).__init__()
        # 定义两层RNN
        self.rnn = nn.RNN(input_dim, hidden_dim, num_layers, batch_first=True, bidirectional=bidirectional)
        # 定义全连接层
        self.fc = nn.Linear(hidden_dim * (2 if bidirectional else 1), output_dim)

    def forward(self, x):
        # x 的 shape: (batch_size, sequence_length, input_dim)
        # RNN 返回的 output: (batch_size, sequence_length, hidden_dim * num_directions)
        # h_n: (num_layers * num_directions, batch_size, hidden_dim)
        out, h_n = self.rnn(x)

        # 选择最后一个时间步的隐藏状态作为输出，也可以选择其他方式组合
        out = out[:, -1, :]  # (batch_size, hidden_dim * num_directions)

        # 全连接层
        out = self.fc(out)  # (batch_size, output_dim)

        return out


class SMILESFCNet(nn.Module):
    def __init__(self):
        super(SMILESFCNet, self).__init__()
        self.fc1 = nn.Linear(768, 512)
        self.fc2 = nn.Linear(512, 512)
        # self.fc2 = nn.Linear(512, 256)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x


class GATModel(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_heads):
        super(GATModel, self).__init__()
        self.layer1 = dglnn.GATConv(in_dim, hidden_dim, num_heads, feat_drop=0.3, attn_drop=0.3, negative_slope=0.2,
                                    activation=F.elu, allow_zero_in_degree=True)
        self.layer2 = dglnn.GATConv(hidden_dim * num_heads, out_dim, 1, feat_drop=0.1, attn_drop=0.1,
                                    negative_slope=0.2, activation=None, allow_zero_in_degree=True)

    def forward(self, graph, inputs):
        # 输入图形和特征
        h = self.layer1(graph, inputs)
        h = h.flatten(1)  # 展平多头输出

        # 通过第二层GAT
        h = self.layer2(graph, h)  # [9783, 1, 768]  24320=num_node*128, 1=num*heads

        graph.ndata['feat'] = h

        graph_output = dgl.mean_nodes(graph, 'feat')

        return graph_output.squeeze(1)


class CombinedModel(nn.Module):  # RNAFM(RNN)+MOL_3D(GCN)+Des
    def __init__(self):
        super(CombinedModel, self).__init__()
        # self.rna_net = RNAConvNet()
        self.gru = GRUModel()
        self.rnn = RNNModel()
        self.smiles_net = SMILESFCNet()
        self.in_feats_seq = 17  # 输入维度
        self.h_feats_seq = 128
        self.o_feats = 512
        self.conv1_seq = GraphConv(self.in_feats_seq, self.h_feats_seq, norm='none', allow_zero_in_degree=True)
        self.conv2_seq = GraphConv(self.h_feats_seq, self.o_feats, norm='none', allow_zero_in_degree=True)

        self.fc1 = nn.Linear(self.o_feats + 512 + 574 + 512, 768)

        self.fc2 = nn.Linear(768, 256)
        self.fc3 = nn.Linear(256, 64)
        self.fc4 = nn.Linear(64, 1)
        # self.drop = nn.Dropout(p=0.2)

    def forward(self, rna_input, smiles_input, g, graph_features, descriptors):
        # rna_output = self.rna_net(rna_input)  # (batch, 768)
        rna_output = self.rnn(rna_input)
        smiles_output = self.smiles_net(smiles_input)  # (batch, 768)

        h_g = self.conv1_seq(g, graph_features, edge_weight=g.edata['weight'])
        h_g = F.relu(h_g)
        h_g = self.conv2_seq(g, h_g, edge_weight=g.edata['weight'])
        g.ndata['h'] = h_g
        hg_g = dgl.mean_nodes(g, 'h')

        # graph_output = self.gat_net(g, graph_features)  # (batch, 768)

        # print("rna_output shape:", rna_output.shape)
        # print("smiles_output shape:", smiles_output.shape)
        # print("graph_output shape:", graph_output.shape)
        descriptors = descriptors.float()
        if descriptors.dim() == 1:
            descriptors = descriptors.unsqueeze(0)

        combined_output = torch.cat([rna_output, hg_g, smiles_output, descriptors], dim=1)  # (batch, 768*3)
        output = self.fc1(combined_output)
        output = F.elu(output)
        output = F.elu(self.fc2(output))
        output = F.elu(self.fc3(output))
        output = self.fc4(output)

        return output


class GRUAttentionModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_heads, output_size):
        super(GRUAttentionModel, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers = 2
        self.num_directions = 2  # 双向 GRU

        # GRU 层
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True, bidirectional=True, num_layers=self.num_layers)

        # 多头注意力层
        self.attention = nn.MultiheadAttention(embed_dim=2 * hidden_size, num_heads=num_heads, batch_first=True)

        # 全连接层，用于将注意力后的输出映射到最终的输出空间
        self.fc = nn.Linear(2 * hidden_size, output_size)

    def forward(self, x, lengths):
        batch_size = x.size(0)
        lengths = lengths.cpu().to(torch.int64)

        # 初始化 GRU 的隐藏状态，形状为 (num_layers * num_directions, batch_size, hidden_size)
        h0 = torch.zeros(self.num_layers * self.num_directions, batch_size, self.hidden_size, device=x.device)

        # 使用 pack_padded_sequence 处理填充后的序列
        # packed_input = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)

        # GRU 前向传播
        output, _ = self.gru(x, h0)  # (batch_size, seq_length, 2 * hidden_size)

        # 解包，恢复为填充后的序列格式
        # gru_out, _ = pad_packed_sequence(packed_output, batch_first=True)
        # output = output.transpose(0, 1)

        # 多头注意力机制，使用 GRU 的输出作为 query, key, value
        attention_out, attn_weights = self.attention(output, output, output)  # attention_out: 形状为 (batch_size,
        # seq_length, 2 * hidden_size)  attn_weights: 形状为 (batch_size, seq_length, seq_length)
        # 在内部会对多个头的注意力权重求平均
        # 多头注意力机制将输入的 embed_dim 分成多个小的子空间来并行计算。
        # print(attn_weights.size())

        # 对注意力后的输出进行全连接操作，映射到最终输出空间
        # 这里使用 attention 的平均值作为输入
        out = self.fc(attention_out.mean(dim=1))  # (batch_size, 2 * hidden_size) --> 输出形状: (batch_size, output_size)

        return out, attn_weights


# Causal Conv1D - 一维因果卷积  确保输出的时间步只依赖于当前和之前的时间步，而不会看到未来的数据。
class CausalConv1D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1, **kwargs):
        super(CausalConv1D, self).__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=self.padding, dilation=dilation, **kwargs)

    def forward(self, x):
        x = self.conv(x)
        return x[:, :, :-self.padding]


# BlockDiagonal - 分块对角线矩阵，用于并行计算
"""
输入张量 x 被沿特征维度分成若干块，每块的大小是 in_features // num_blocks。
每个块通过独立的线性层进行线性变换，线性层的输入和输出特征数分别是 block_in_features 和 block_out_features。
变换后的各个块再沿特征维度拼接回去，形成输出。
"""

config = get_config(r"RNA_bert_config.json")


class Bert_GRU_SM(nn.Module):
    def __init__(self):
        super(Bert_GRU_SM, self).__init__()
        self.rna_bert = BertModel(config)
        self.gru_att = GRUAttentionModel(16, 128, 4, 256)

        self.fc1 = nn.Linear(256 * 2 + 574, 512)  # 结合三个网络的输出
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, 1)
        # self.fc4 = nn.Linear(64, 1)
        # self.drop = nn.Dropout(p=0.2)

    def forward(self, rna_input, attention_masks, mol, mol_length, descriptors):
        rna_input = rna_input.long()  # 确保 rna_input 是 LongTensor
        _, pooled_output = self.rna_bert(rna_input, attention_mask=attention_masks)  # [batch_size, hidden_size]
        # smiles_output = self.smiles_net(smiles_input)  # (batch, 768)

        mol_output, attn_weights = self.gru_att(mol, mol_length)  # (batch, 768)
        descriptors = descriptors.float()
        if descriptors.dim() == 1:
            descriptors = descriptors.unsqueeze(0)

        combined_output = torch.cat([pooled_output, mol_output, descriptors], dim=1)  # (batch, 768*3)
        output = self.fc1(combined_output)
        output = F.relu(output)
        output = F.relu(self.fc2(output))
        output = self.fc3(output)
        # output = self.fc4(output)

        return output, attn_weights


# class Bert_xLSTM_SM(nn.Module):
#     def __init__(self, device):
#         super(Bert_xLSTM_SM, self).__init__()
#         self.rna_bert = BertModel(config)
#         self.xlstm = xLSTM(input_size=16, hidden_size=128, output_size=256, num_heads=4, layers=['s', 'm'], device=device,
#                            batch_first=True,
#                            proj_factor_slstm=4 / 3, proj_factor_mlstm=2)
#
#         self.fc1 = nn.Linear(256 + 256 + 574, 512)  # 结合三个网络的输出
#         self.fc2 = nn.Linear(512, 256)
#         self.fc3 = nn.Linear(256, 64)
#         self.fc4 = nn.Linear(64, 1)
#         # self.drop = nn.Dropout(p=0.2)
#
#     def forward(self, rna_input, attention_masks, smiles_input, mol, mol_length, descriptors):
#         rna_input = rna_input.long()  # 确保 rna_input 是 LongTensor
#         _, pooled_output = self.rna_bert(rna_input, attention_mask=attention_masks)  # [batch_size, hidden_size]
#         # smiles_output = self.smiles_net(smiles_input)  # (batch, 768)
#
#         mol_output, _ = self.xlstm(mol, mol_length)  # (batch, 768)
#         descriptors = descriptors.float()
#         if descriptors.dim() == 1:
#             descriptors = descriptors.unsqueeze(0)
#
#         combined_output = torch.cat([pooled_output, mol_output, descriptors], dim=1)  # (batch, 768*3)
#         output = self.fc1(combined_output)
#         output = F.relu(output)
#         output = F.relu(self.fc2(output))
#         output = F.relu(self.fc3(output))
#         output = self.fc4(output)
#
#         return output, combined_output


class Bert_GRU_DFS(nn.Module):
    def __init__(self):
        super(Bert_GRU_DFS, self).__init__()
        self.rna_bert = BertModel(config)
        self.gru_att = GRUAttentionModel(16, 128, 4, 256)

        # 加入特征选择层，对descriptors特征进行加权选择
        self.descriptor_selector = nn.Parameter(torch.ones(574))  # 574为descriptors的长度

        self.fc1 = nn.Linear(256 * 2 + 574, 512)  # 结合三个网络的输出
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, 1)
        # self.fc4 = nn.Linear(64, 1)
        # self.drop = nn.Dropout(p=0.2)

    def forward(self, rna_input, attention_masks, mol, mol_length, descriptors):
        rna_input = rna_input.long()  # 确保 rna_input 是 LongTensor
        _, pooled_output = self.rna_bert(rna_input, attention_mask=attention_masks)  # [batch_size, hidden_size]

        mol_output, attn_weights = self.gru_att(mol, mol_length)  # (batch, 768)
        descriptors = descriptors.float()
        if descriptors.dim() == 1:
            descriptors = descriptors.unsqueeze(0)

        # 对 descriptors 特征进行加权选择
        selected_descriptors = descriptors * self.descriptor_selector

        combined_output = torch.cat([pooled_output, mol_output, selected_descriptors], dim=1)  # (batch, 768*3)
        output = self.fc1(combined_output)
        output = F.relu(output)
        output = F.relu(self.fc2(output))
        output = self.fc3(output)

        return output, attn_weights

    # 保存所选特征的方法
    def get_selected_features(self):
        # 返回选择的非零权重特征
        selected_features = (self.descriptor_selector.detach().cpu().numpy() != 0).astype(int)
        return selected_features


class GATGlobalGraphRepresentation(nn.Module):
    def __init__(self, in_feats, hidden_feats, out_feats, num_heads=2, dropout=0.2):
        super(GATGlobalGraphRepresentation, self).__init__()

        # GATConv 层，不传递 dropout 参数
        self.gat1 = GATConv(in_feats, hidden_feats, num_heads=num_heads, allow_zero_in_degree=True)
        self.gat2 = GATConv(hidden_feats * num_heads, out_feats, num_heads=1, allow_zero_in_degree=True)

        # 注意力池化权重参数
        self.att_weight = nn.Parameter(torch.Tensor(out_feats, 1))
        nn.init.xavier_uniform_(self.att_weight.data, gain=1.414)

        # Dropout 层
        self.dropout = nn.Dropout(dropout)

    def forward(self, g, features):
        """
        g: 输入的图
        features: 输入的节点特征
        """
        # 第一层 GAT 运算，手动在前向传播中添加 dropout
        h = self.gat1(g, features)
        h = h.flatten(1)  # 将多头注意力的输出连接起来
        h = F.elu(h)
        h = self.dropout(h)  # 这里使用 dropout

        # 第二层 GAT 运算
        h = self.gat2(g, h)
        h = h.mean(1)  # num_heads=1 时，直接取平均

        # 全局注意力池化
        with g.local_scope():
            g.ndata['h'] = h  # 将节点特征存入图数据中
            g.ndata['a'] = torch.matmul(h, self.att_weight)  # 计算注意力权重
            attention_weights = dgl.softmax_nodes(g, 'a')  # 计算归一化注意力权重
            g.ndata['h'] = g.ndata['h'] * attention_weights  # 对节点特征加权
            hg = dgl.sum_nodes(g, 'h')  # 求和池化得到全局图表示

        return hg, attention_weights  # 返回图的全局表示


class Bert_GRU_DFS_GAT(nn.Module):  # RNA_seq(Bert)+MOL_seq(GRU)+des(DFS)+dB(GAT)
    def __init__(self):
        super(Bert_GRU_DFS_GAT, self).__init__()
        # BERT 模型
        self.rna_bert = BertModel(config)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "")

        # GRU 带 Attention 的模型
        self.gru_att = GRUAttentionModel(16, 128, 4, 256)

        # GAT 模型（假设你已经定义好了GATWithEdgeWeights类）
        self.gat_model = GATGlobalGraphRepresentation(in_feats=128, hidden_feats=128, out_feats=256, num_heads=2)

        # 加入特征选择层，对 descriptors 特征进行加权选择
        self.descriptor_selector = nn.Parameter(torch.ones(574))  # 574为 descriptors 的长度

        # 全连接层
        self.fc1 = nn.Linear(256 * 2 + 574 + 256, 512)  # 结合三个网络的输出，32 是 GAT 输出的维度
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, 1)

    def forward(self, rna_input, attention_masks, mol, mol_length, descriptors, g):
        # BERT 模型处理 RNA 输入
        rna_input = rna_input.long()  # 确保 rna_input 是 LongTensor
        _, pooled_output = self.rna_bert(rna_input, attention_mask=attention_masks)  # [batch_size, hidden_size]

        # GRU 带 Attention 的模型处理 mol 输入
        mol_output, gru_weights = self.gru_att(mol, mol_length)  # (batch, 256)

        # GAT 模型处理图输入
        gat_output, graph_weights = self.gat_model(g, g.ndata['attr'].to(self.device))

        # 对 descriptors 特征进行加权选择
        descriptors = descriptors.float()
        if descriptors.dim() == 1:
            descriptors = descriptors.unsqueeze(0)
        selected_descriptors = descriptors * self.descriptor_selector

        # 合并所有输出
        combined_output = torch.cat([pooled_output, mol_output, selected_descriptors, gat_output],
                                    dim=1)  # (batch, 768*3 + GAT_output)

        # 全连接层进行分类
        output = self.fc1(combined_output)
        output = F.relu(output)
        output = F.relu(self.fc2(output))
        output = self.fc3(output)

        return output, gru_weights, graph_weights

    # 保存所选特征的方法
    def get_selected_features(self):
        # 返回选择的非零权重特征
        selected_features = (self.descriptor_selector.detach().cpu().numpy() != 0).astype(int)
        return selected_features


class WithoutDFS(nn.Module):
    def __init__(self):
        super(WithoutDFS, self).__init__()
        # BERT 模型
        self.rna_bert = BertModel(config)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "")

        # GRU 带 Attention 的模型
        self.gru_att = GRUAttentionModel(16, 128, 4, 256)

        # GAT 模型（假设你已经定义好了GATWithEdgeWeights类）
        self.gat_model = GATGlobalGraphRepresentation(in_feats=128, hidden_feats=128, out_feats=256, num_heads=2)

        # 加入随机特征选择层，对 descriptors 特征进行随机选择
        self.descriptor_size = 574  # 574为 descriptors 的长度

        # 全连接层
        self.fc1 = nn.Linear(256 * 2 + self.descriptor_size + 256, 512)  # 结合三个网络的输出
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, 1)

    def forward(self, rna_input, attention_masks, mol, mol_length, descriptors, g):
        # BERT 模型处理 RNA 输入
        rna_input = rna_input.long()  # 确保 rna_input 是 LongTensor
        _, pooled_output = self.rna_bert(rna_input, attention_mask=attention_masks)  # [batch_size, hidden_size]

        # GRU 带 Attention 的模型处理 mol 输入
        mol_output, gru_weights = self.gru_att(mol, mol_length)  # (batch, 256)

        # GAT 模型处理图输入
        gat_output, graph_weights = self.gat_model(g, g.ndata['attr'].to(self.device))

        # 对 descriptors 特征进行随机选择
        descriptors = descriptors.float()
        if descriptors.dim() == 1:
            descriptors = descriptors.unsqueeze(0)

        # 生成随机的选择掩码
        random_mask = torch.randint(0, 2, (descriptors.size(0), self.descriptor_size), dtype=torch.float32).to(
            self.device)

        # 应用随机选择掩码
        selected_descriptors = descriptors * random_mask

        # 合并所有输出
        combined_output = torch.cat([pooled_output, mol_output, selected_descriptors, gat_output],
                                    dim=1)  # (batch, 768*3 + GAT_output)

        # 全连接层进行分类
        output = self.fc1(combined_output)
        output = F.relu(output)
        output = F.relu(self.fc2(output))
        output = self.fc3(output)

        return output, gru_weights, graph_weights


class Bert_GRU_DFS01_GAT(nn.Module):
    def __init__(self):
        super(Bert_GRU_DFS01_GAT, self).__init__()
        # BERT 模型
        self.rna_bert = BertModel(config)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "")

        # GRU 带 Attention 的模型
        self.gru_att = GRUAttentionModel(16, 128, 4, 256)

        # GAT 模型（假设你已经定义好了GATWithEdgeWeights类）
        self.gat_model = GATGlobalGraphRepresentation(in_feats=128, hidden_feats=128, out_feats=256, num_heads=2)

        # 加入特征选择层，对 descriptors 特征进行加权选择（初始化为 0 或 1）
        self.descriptor_selector = nn.Parameter(torch.randn(574))  # 初始化为可学习的连续值

        # 全连接层
        self.fc1 = nn.Linear(256 * 2 + 574 + 256, 512)  # 结合三个网络的输出
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, 1)

    def forward(self, rna_input, attention_masks, mol, mol_length, descriptors, g):
        # BERT 模型处理 RNA 输入
        rna_input = rna_input.long()  # 确保 rna_input 是 LongTensor
        _, pooled_output, bert_attn = self.rna_bert(rna_input, attention_mask=attention_masks)  # [batch_size, hidden_size]

        # GRU 带 Attention 的模型处理 mol 输入
        mol_output, gru_weights = self.gru_att(mol, mol_length)  # (batch, 256)

        # GAT 模型处理图输入
        gat_output, graph_weights = self.gat_model(g, g.ndata['attr'].to(self.device))

        # 对 descriptors 特征进行加权选择
        descriptors = descriptors.float()
        if descriptors.dim() == 1:
            descriptors = descriptors.unsqueeze(0)

        # 使用硬采样策略进行二值化选择，但在反向传播时保留梯度
        binary_descriptor_selector = torch.sigmoid(self.descriptor_selector)  # Sigmoid 输出在 0 到 1 之间
        hard_binary_selector = torch.round(binary_descriptor_selector)  # 硬二值化，得到 0 或 1

        # 通过STE保留梯度信息，硬二值化在前向传播中有效，但在反向传播时保留原始梯度
        selected_descriptors = descriptors * (
                hard_binary_selector - binary_descriptor_selector).detach() + binary_descriptor_selector

        # 合并所有输出
        combined_output = torch.cat([pooled_output, mol_output, selected_descriptors, gat_output], dim=1)

        # 全连接层进行分类
        output = self.fc1(combined_output)
        output = F.relu(output)
        output = F.relu(self.fc2(output))
        output = self.fc3(output)

        return output, gru_weights, graph_weights, bert_attn

    # 保存所选特征的方法
    def get_selected_features(self):
        # 返回最近一次的二值化特征选择
        selected_features = (torch.round(torch.sigmoid(self.descriptor_selector)).detach().cpu().numpy() != 0).astype(
            int)
        return selected_features


class WithoutGat(nn.Module):
    def __init__(self):
        super(WithoutGat, self).__init__()
        # BERT 模型
        self.rna_bert = BertModel(config)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "")

        # GRU 带 Attention 的模型
        self.gru_att = GRUAttentionModel(16, 128, 4, 256)

        # GAT 模型（假设你已经定义好了GATWithEdgeWeights类）
        self.gat_model = GATGlobalGraphRepresentation(in_feats=128, hidden_feats=128, out_feats=256, num_heads=2)

        # 加入特征选择层，对 descriptors 特征进行加权选择（初始化为 0 或 1）
        self.descriptor_selector = nn.Parameter(torch.randn(574))  # 初始化为可学习的连续值

        # 全连接层
        self.fc1 = nn.Linear(256 * 2 + 574, 512)  # 结合三个网络的输出
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, 1)

    def forward(self, rna_input, attention_masks, mol, mol_length, descriptors, g):
        # BERT 模型处理 RNA 输入
        rna_input = rna_input.long()  # 确保 rna_input 是 LongTensor
        _, pooled_output = self.rna_bert(rna_input, attention_mask=attention_masks)  # [batch_size, hidden_size]

        # GRU 带 Attention 的模型处理 mol 输入
        mol_output, gru_weights = self.gru_att(mol, mol_length)  # (batch, 256)

        # GAT 模型处理图输入
        # gat_output, graph_weights = self.gat_model(g, g.ndata['attr'].to(self.device))

        # 对 descriptors 特征进行加权选择
        descriptors = descriptors.float()
        if descriptors.dim() == 1:
            descriptors = descriptors.unsqueeze(0)

        # 使用硬采样策略进行二值化选择，但在反向传播时保留梯度
        binary_descriptor_selector = torch.sigmoid(self.descriptor_selector)  # Sigmoid 输出在 0 到 1 之间
        hard_binary_selector = torch.round(binary_descriptor_selector)  # 硬二值化，得到 0 或 1

        # 通过STE保留梯度信息，硬二值化在前向传播中有效，但在反向传播时保留原始梯度
        selected_descriptors = descriptors * (
                hard_binary_selector - binary_descriptor_selector).detach() + binary_descriptor_selector

        # 合并所有输出
        combined_output = torch.cat([pooled_output, mol_output, selected_descriptors], dim=1)

        # 全连接层进行分类
        output = self.fc1(combined_output)
        output = F.relu(output)
        output = F.relu(self.fc2(output))
        output = self.fc3(output)

        return output, gru_weights, selected_descriptors

    # 保存所选特征的方法
    def get_selected_features(self):
        # 返回最近一次的二值化特征选择
        selected_features = (torch.round(torch.sigmoid(self.descriptor_selector)).detach().cpu().numpy() != 0).astype(
            int)
        return selected_features


class WithoutBert(nn.Module):
    def __init__(self):
        super(WithoutBert, self).__init__()
        # BERT 模型
        self.rna_bert = BertModel(config)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "")

        # GRU 带 Attention 的模型
        self.gru_att = GRUAttentionModel(16, 128, 4, 256)

        # GAT 模型（假设你已经定义好了GATWithEdgeWeights类）
        self.gat_model = GATGlobalGraphRepresentation(in_feats=128, hidden_feats=128, out_feats=256, num_heads=2)

        # 加入特征选择层，对 descriptors 特征进行加权选择（初始化为 0 或 1）
        self.descriptor_selector = nn.Parameter(torch.randn(574))  # 初始化为可学习的连续值

        # 全连接层
        self.fc1 = nn.Linear(256 * 2 + 574, 512)  # 结合三个网络的输出
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, 1)

    def forward(self, rna_input, attention_masks, mol, mol_length, descriptors, g):
        # BERT 模型处理 RNA 输入
        # rna_input = rna_input.long()  # 确保 rna_input 是 LongTensor
        # _, pooled_output = self.rna_bert(rna_input, attention_mask=attention_masks)  # [batch_size, hidden_size]

        # GRU 带 Attention 的模型处理 mol 输入
        mol_output, gru_weights = self.gru_att(mol, mol_length)  # (batch, 256)

        # GAT 模型处理图输入
        gat_output, graph_weights = self.gat_model(g, g.ndata['attr'].to(self.device))

        # 对 descriptors 特征进行加权选择
        descriptors = descriptors.float()
        if descriptors.dim() == 1:
            descriptors = descriptors.unsqueeze(0)

        # 使用硬采样策略进行二值化选择，但在反向传播时保留梯度
        binary_descriptor_selector = torch.sigmoid(self.descriptor_selector)  # Sigmoid 输出在 0 到 1 之间
        hard_binary_selector = torch.round(binary_descriptor_selector)  # 硬二值化，得到 0 或 1

        # 通过STE保留梯度信息，硬二值化在前向传播中有效，但在反向传播时保留原始梯度
        selected_descriptors = descriptors * (
                hard_binary_selector - binary_descriptor_selector).detach() + binary_descriptor_selector

        # 合并所有输出
        combined_output = torch.cat([gat_output, mol_output, selected_descriptors], dim=1)

        # 全连接层进行分类
        output = self.fc1(combined_output)
        output = F.relu(output)
        output = F.relu(self.fc2(output))
        output = self.fc3(output)

        return output, gru_weights, selected_descriptors

    # 保存所选特征的方法
    def get_selected_features(self):
        # 返回最近一次的二值化特征选择
        selected_features = (torch.round(torch.sigmoid(self.descriptor_selector)).detach().cpu().numpy() != 0).astype(
            int)
        return selected_features


class WithoutGRU(nn.Module):
    def __init__(self):
        super(WithoutGRU, self).__init__()
        # BERT 模型
        self.rna_bert = BertModel(config)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "")

        # GRU 带 Attention 的模型
        self.gru_att = GRUAttentionModel(16, 128, 4, 256)

        # GAT 模型（假设你已经定义好了GATWithEdgeWeights类）
        self.gat_model = GATGlobalGraphRepresentation(in_feats=128, hidden_feats=128, out_feats=256, num_heads=2)

        # 加入特征选择层，对 descriptors 特征进行加权选择（初始化为 0 或 1）
        self.descriptor_selector = nn.Parameter(torch.randn(574))  # 初始化为可学习的连续值

        # 全连接层
        self.fc1 = nn.Linear(256 * 1 + 574 + 256, 512)  # 结合三个网络的输出
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, 1)

    def forward(self, rna_input, attention_masks, mol, mol_length, descriptors, g):
        # BERT 模型处理 RNA 输入
        rna_input = rna_input.long()  # 确保 rna_input 是 LongTensor
        _, pooled_output = self.rna_bert(rna_input, attention_mask=attention_masks)  # [batch_size, hidden_size]

        # GRU 带 Attention 的模型处理 mol 输入
        # mol_output, gru_weights = self.gru_att(mol, mol_length)  # (batch, 256)

        # GAT 模型处理图输入
        gat_output, graph_weights = self.gat_model(g, g.ndata['attr'].to(self.device))

        # 对 descriptors 特征进行加权选择
        descriptors = descriptors.float()
        if descriptors.dim() == 1:
            descriptors = descriptors.unsqueeze(0)

        # 使用硬采样策略进行二值化选择，但在反向传播时保留梯度
        binary_descriptor_selector = torch.sigmoid(self.descriptor_selector)  # Sigmoid 输出在 0 到 1 之间
        hard_binary_selector = torch.round(binary_descriptor_selector)  # 硬二值化，得到 0 或 1

        # 通过STE保留梯度信息，硬二值化在前向传播中有效，但在反向传播时保留原始梯度
        selected_descriptors = descriptors * (
                hard_binary_selector - binary_descriptor_selector).detach() + binary_descriptor_selector

        # 合并所有输出
        combined_output = torch.cat([pooled_output,  selected_descriptors, gat_output], dim=1)

        # 全连接层进行分类
        output = self.fc1(combined_output)
        output = F.relu(output)
        output = F.relu(self.fc2(output))
        output = self.fc3(output)

        return output, output, graph_weights

    # 保存所选特征的方法
    def get_selected_features(self):
        # 返回最近一次的二值化特征选择
        selected_features = (torch.round(torch.sigmoid(self.descriptor_selector)).detach().cpu().numpy() != 0).astype(
            int)
        return selected_features