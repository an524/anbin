import math
import torch.nn as nn
import torch.nn.functional as F
from functions import GradientReversal
from prior import PriorBranch
import torch


def differential_entropy(x, Fs=500, window_sec=0.5):
    """
    计算差分熵特征
    参数:x: torch.Tensor, shape = (B, C, T)；Fs: 采样率, Hz；window_sec: 窗口长度, 秒
    返回:de_feat: torch.Tensor, shape = (B, C, num_windows)
    """
    B, C, T = x.shape
    window_len = int(Fs * window_sec)
    step = window_len
    num_windows = T // window_len
    # 1. 截取有效长度
    x = x[:, :, :num_windows * window_len]  # 截掉多余部分
    # 2. reshape 成窗口维度
    x_windows = x.view(B, C, num_windows, window_len)  # [B, C, num_windows, window_len]
    # 3. 计算方差
    var = torch.var(x_windows, dim=3, unbiased=False)  # [B, C, num_windows]
    # 4. 计算差分熵
    de_feat = 0.5 * torch.log(2 * math.pi * math.e * (var + 1e-32))  # 防止 log(0)
    return de_feat


def check_input_validity(x, name="input"):
    if x is None:
        raise ValueError(f"{name} is None.")
    if not torch.is_tensor(x):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(x)}.")
    if x.numel() == 0:
        raise ValueError(f"{name} is empty (numel == 0).")
    if torch.isnan(x).any():
        raise ValueError(f"{name} contains NaN values.")
    if torch.isinf(x).any():
        raise ValueError(f"{name} contains Inf values.")
    return True


def normalize_A(A):
    """归一化邻接矩阵"""
    A = F.relu(A)
    d = torch.sum(A, 1)
    d = 1 / torch.sqrt(d + 1e-10)
    D = torch.diag_embed(d)
    L = torch.matmul(torch.matmul(D, A), D)
    return L


def generate_cheby_adj(A, K):
    """生成多阶切比雪夫多项式对应的邻接矩阵"""
    support = []
    for i in range(K):
        if i == 0:
            support.append(torch.eye(A.shape[1], device=A.device))  # 单位矩阵，表示自连
        elif i == 1:
            support.append(A)
        else:
            temp = torch.matmul(support[-1], A)  # 直接-间接邻居
            support.append(temp)
    return support


class ChannelIndependentCausalConv1d(nn.Module):
    """
    针对每个电极通道独立执行的因果卷积（扩张可选）。
    实现方式：使用 groups=N 实现通道独立卷积。
    输入 shape: (B, N, T)
    输出 shape: (B, N, T)
    """

    def __init__(self, num_channels, kernel_size=3, dilation=1):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        padding = dilation * (kernel_size - 1)
        # groups=num_channels 保证每个通道独立卷积
        self.conv = nn.Conv1d(
            in_channels=num_channels,
            out_channels=num_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=padding,
            groups=num_channels,
            bias=True
        )

    def forward(self, x):
        # x: (B, N, T)
        out = self.conv(x)
        trim = self.dilation * (self.kernel_size - 1)
        if trim > 0:
            out = out[:, :, :-trim]  # 去掉未来信息
        return out


class ResidualTemporalBlock(nn.Module):
    """
    单层残差时间卷积块：
      DilatedCausalConv -> ReLU -> 1x1 conv (channel mixing 可选) -> Dropout -> Residual
    但此处我们不跨通道混合，因此1x1 conv被省略。
    """

    def __init__(self, num_channels, kernel_size=3, dilation=1, dropout=0.3):
        super().__init__()
        self.causal_conv = ChannelIndependentCausalConv1d(num_channels, kernel_size, dilation)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = self.causal_conv(x)
        out = self.relu(out)
        out = self.dropout(out)
        return out + x  # 残差连接


class ChannelIndependentTGC(nn.Module):
    """
    适用于单频段 EEG 序列的时间特征提取模块（不混合通道间信息）。
    输入: (B, N, T)
    输出: (B, N, T)
    """

    def __init__(self, num_channels, num_layers=3, kernel_size=3, dropout=0.3):
        super().__init__()
        layers = []
        for p in range(num_layers):
            dilation = 2 ** p  # 扩张倍数递增
            layers.append(ResidualTemporalBlock(num_channels, kernel_size, dilation, dropout))
        self.layers = nn.ModuleList(layers)

        # dilations = list(range(1, num_layers + 1))
        # layers = []
        # for d in dilations:
        #     layers.append(ResidualTemporalBlock(num_channels, kernel_size, d, dropout))
        # self.layers = nn.ModuleList(layers)

    def forward(self, x):
        # x: (B, N, T)
        for layer in self.layers:
            x = layer(x)
        return x


class GraphConvolution(nn.Module):
    def __init__(self, num_in, num_out, bias=False, use_node_weight=False):

        super(GraphConvolution, self).__init__()

        self.num_in = num_in
        self.num_out = num_out
        self.weight = nn.Parameter(torch.FloatTensor(num_in, num_out))  # 可学习权重矩阵
        nn.init.kaiming_normal_(self.weight, )  # 通过 Kaiming 初始化 初始化权重，保证训练稳定性
        self.bias = None
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(num_out))
            nn.init.zeros_(self.bias)

            # 是否使用节点级加权：联合PLV与PCC为邻接矩阵，以此进行GNN计算
        self.use_node_weight = use_node_weight
        if self.use_node_weight:
            assert self.num_in is not None
            self.alpha = nn.Parameter(torch.ones(self.num_in))
            self.beta = nn.Parameter(torch.ones(self.num_in))
            nn.init.kaiming_normal_(self.alpha.view(-1, 1))
            nn.init.kaiming_normal_(self.beta.view(-1, 1))

    def forward(self, x, adj, adj_type='spatial', adj_pcc=None):
        """
        adj_type: 'spatial' 或 'functional'：如果是 functional，需要提供 plv 和 pcc
        """
        B, C, F = x.shape
        if self.use_node_weight and adj_type == 'functional':
            # alpha/beta -> [1, C, 1]，广播到 batch
            alpha = torch.sigmoid(self.alpha).view(1, C, 1)
            beta = torch.sigmoid(self.beta).view(1, C, 1)

            weight_matrix = alpha * adj + beta * adj_pcc  # [B, C, C]

            # 自环单独加权
            diag_weights = (alpha + beta).squeeze(0)  # [C]个1
            weight_matrix[:, torch.arange(C), torch.arange(C)] = diag_weights
            # 聚合特征
            x_agg = torch.bmm(weight_matrix, x)  # [B, C, F]
            # 线性映射
            out = torch.matmul(x_agg, self.weight)  # [B, C, F]
        else:
            # 普通图卷积（空间拓扑卷积）
            out = torch.matmul(adj.to(x.device), x)
            out = torch.matmul(out, self.weight)

        if self.bias is not None:
            return out + self.bias
        else:
            return out


class Chebynet(nn.Module):
    def __init__(self, xdim, K, num_out, dropout, use_node_weight=False):
        super(Chebynet, self).__init__()
        self.K = K
        self.gc1 = nn.ModuleList()
        self.dp = nn.Dropout(dropout)

        self.use_node_weight = use_node_weight
        for i in range(K):
            self.gc1.append(GraphConvolution(xdim[1], num_out, self.use_node_weight))

    def forward(self, x, adj, adj_type='spatial'):
        """adj_type: 'spatial' or 'functional'
        """

        if adj_type == 'spatial':
            # 原始拓扑图卷积
            adj_list = generate_cheby_adj(adj, self.K)
            for i in range(len(self.gc1)):
                if i == 0:
                    result = self.gc1[i](x, adj_list[i], adj_type='spatial')
                else:
                    result += self.gc1[i](x, adj_list[i], adj_type='spatial')

        if adj_type == 'functional':
            # === 从拼接矩阵恢复 PLV 与 PCC ===
            upper = torch.triu(adj, diagonal=1)  # 上三角 (PLV)
            lower = torch.tril(adj, diagonal=-1)  # 下三角 (PCC)

            # 对称化 + 保留对角线
            diag = torch.diagonal(adj, dim1=1, dim2=2)  # [B, C]
            PLV = upper + upper.transpose(1, 2) + torch.diag_embed(diag)  # [B, C, C]
            PCC = lower + lower.transpose(1, 2) + torch.diag_embed(diag)  # [B, C, C]

            # === 各自生成多阶切比雪夫矩阵 ===
            plv_list = generate_cheby_adj(PLV, self.K)
            pcc_list = generate_cheby_adj(PCC, self.K)

            # === 每一阶拼接+节点级加权 ===
            for i in range(len(self.gc1)):
                if i == 0:
                    result = self.gc1[i](x, plv_list[i], adj_type='functional', adj_pcc=pcc_list[i])
                else:
                    result += self.gc1[i](x, plv_list[i], adj_type='functional', adj_pcc=pcc_list[i])

        return F.relu(result).to(x.device)


class Attention(nn.Module):
    """
    节点或特征的注意力加权，用来在一组向量中动态选取重要特征或节点
    最终的输出是将节点融合为一个融合节点，每一维特征都用同一组节点权重来做加权平均（即，针对每个节点特征的内部都是采用生成的节点权重进行加权融合）
    """

    def __init__(self, in_size, hidden_size=16):
        super(Attention, self).__init__()
        # 将输入特征映射为一个 注意力得分
        # in_size 输入特征的维度(特征向量的维度)
        self.project = nn.Sequential(
            nn.Linear(in_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1, bias=False)
        )

    def forward(self, z):
        w = self.project(z)
        beta = torch.softmax(w, dim=1)
        return (beta * z).sum(1), beta


class Attentionadj(nn.Module):
    """
    主要用于 多频段邻接矩阵 (PLV) 的加权融合(观察哪个频段的邻接矩阵更重要)
    输入 z：形状 (batch, num_bands, channels, channels)
    输出z': (batch, channels, channels)：加权融合后的邻接矩阵
    """

    def __init__(self, in_size, hidden_size=62):
        super(Attentionadj, self).__init__()

        self.project = nn.Sequential(
            nn.Linear(in_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1, bias=False)
        )

    def forward(self, z):
        w = self.project(z)
        beta = torch.softmax(w, dim=1)
        return (beta * z).sum(1), beta


class SFGCN(nn.Module):
    def __init__(self, xdim, kadj, num_out, att_hidden, att_plv_hidden, dropout, avgpool):
        super(SFGCN, self).__init__()

        # self.temporal_extractor = ChannelIndependentTGC(num_channels=xdim[0], num_layers=1, kernel_size=3, dropout=0.3)

        self.SGCN1 = Chebynet(xdim, kadj, num_out, dropout, use_node_weight=False)  # 空间图卷积
        self.SGCN2 = Chebynet(xdim, kadj, num_out, dropout, use_node_weight=True)  # 功能图卷积

        self.CGCN = Chebynet(xdim, kadj, num_out, dropout, use_node_weight=True)  # 辅助融合卷积，空间拓扑与结构功能共享网络参数

        self.BN1 = nn.BatchNorm1d(xdim[1])
        self.attention = Attention(num_out, att_hidden)
        self.attentionadj = Attentionadj(xdim[0], att_plv_hidden)  # 多频段邻接矩阵加权融合,明明这里就是降参的，为什么作者这里输入与输出一样大？
        self.bn = nn.BatchNorm1d(xdim[0])
        self.mp = nn.AvgPool2d(avgpool)
        self.A = nn.Parameter(torch.FloatTensor(xdim[0], xdim[0]))  # 一个 可训练的邻接矩阵，让网络学习最适合的电极空间拓扑关系
        self.A = nn.init.kaiming_normal_(self.A, )

    def forward(self, x, fadj):
        # print("x shape", x.shape)
        # batch normalization：nn.BatchNorm1d(num_features) 期望 特征维度在第 1 维
        # transpose(1, 2)交换第一维与第二维，即：将DE特征交换至第一维，即：(batch, channels, DE) → (batch, DE, channels)
        # print("x shape", x.shape)
        x = self.BN1(x.transpose(1, 2)).transpose(1, 2)
        # x = self.temporal_extractor(x)
        # print("x shape", x[0])
        # fadj = fadj.permute(0, 3, 1, 2)  # (batch, channels, channels, bands) → (batch, bands, channels, channels)
        # print("fadj shape", fadj.shape)
        fadj, att = self.attentionadj(fadj)  # 对多频段邻接矩阵进行加权融合
        # print("fadj shape", fadj.shape)
        # === 从拼接矩阵恢复 PLV 与 PCC ===
        upper = torch.triu(fadj, diagonal=1)  # 上三角 (PLV)
        lower = torch.tril(fadj, diagonal=-1)  # 下三角 (PCC)

        # 对称化 + 保留对角线
        diag = torch.diagonal(fadj, dim1=1, dim2=2)  # [B, C]
        PLV = upper + upper.transpose(1, 2) + torch.diag_embed(diag)  # [B, C, C]
        PCC = lower + lower.transpose(1, 2) + torch.diag_embed(diag)  # [B, C, C]

        # 归一化邻接矩阵
        PLV = normalize_A(PLV)  # 功能图邻接矩阵1
        PCC = normalize_A(PCC)  # 功能图邻接矩阵2

        # 拼接PLV+PCC成融合矩阵
        PLV_up = torch.triu(PLV, diagonal=1)
        PLV_diag = torch.diagonal(PLV, dim1=-2, dim2=-1)
        PCC_dw = torch.tril(PCC, diagonal=-1)
        fadj = torch.diag_embed(PLV_diag) + PLV_up + PCC_dw  # 融合多频段邻接矩阵

        # 归一化空间结构的邻接矩阵
        sadj = normalize_A(self.A + torch.eye(self.A.shape[0], device=self.A.device))  # 结构图邻接矩阵（可训练图 + 自环）

        '''
        通过多分支图卷积可以同时捕捉不同类型的图信息：空间结构信息（电极间拓扑关系）+ 功能连接信息（不同频段 PLV）融合
        '''
        emb1 = self.SGCN1(x, sadj, adj_type='spatial')  # 捕捉节点间的空间拓扑信息

        com1 = self.CGCN(x, sadj, adj_type='spatial')  # 辅助融合节点间的空间拓扑信息
        com2 = self.CGCN(x, fadj, adj_type='functional')  # 辅助捕捉节点间功能连接（PLV，PCC）信息

        emb2 = self.SGCN2(x, fadj, adj_type='functional')  # 捕捉节点间功能连接（PLV,PCC）信息辅助捕捉节点间功能连接（PLV）信息

        Xcom = (com1 + com2) / 2  # 融合节点间的空间拓扑信息和节点间的功能连接（PLV）信息
        emb = torch.stack([emb1, emb2, Xcom], dim=1)  # 将三个分支的特征融合为一个特征矩阵（空间+结构+空间结构融合）
        output, att = self.attention(emb)  # Attention 对三个分支 加权求和
        # output = self.temporal_extractor(output)
        output_att = output
        output = F.relu(self.bn(output))
        # print("output shape1", output.shape)
        output = self.mp(output)

        # print("output shape2", output.shape)
        # output = output.reshape(output.shape[0], -1)
        return output, att, emb1, com1, com2, emb2, emb, Xcom, output_att


class BFGCN(nn.Module):
    def __init__(self, xdim, kadj, num_out, att_hidden, att_plv_hidden, classifier_hidden, avgpool, dropout,
                 use_fa=True, nclass=2):
        super(BFGCN, self).__init__()

        # 主特征提取器，使用 SFGCN（Spatial-Frequency GCN）
        self.feature = SFGCN(xdim, kadj, num_out, att_hidden, att_plv_hidden, dropout, avgpool)

        # 先验分支
        self.prior_branch = PriorBranch(
            in_channels=5,
            out_channels_main=30,
            n_basis=8,
            prior_dim=16
        )

        # 分类器
        self.class_classifier = nn.Sequential(
            nn.Linear(136, classifier_hidden),
            nn.BatchNorm1d(classifier_hidden),
            nn.Dropout(dropout),
            nn.ReLU(True),
        )
        self.output = nn.Linear(classifier_hidden, nclass)
        # 域分类器
        self.domain_classifier = nn.Sequential()
        self.domain_classifier.add_module('d_fc1', nn.Linear(136, 32))
        self.domain_classifier.add_module('d_bn1', nn.BatchNorm1d(32))
        self.domain_classifier.add_module('d_relu1', nn.ReLU(True))
        self.domain_classifier.add_module('d_fc2', nn.Linear(32, 2))

    def forward(self, input_data, adj, asym, subject_ids=None):
        check_input_validity(input_data, "EEG input1")
        input_de_data = differential_entropy(input_data, Fs=500, window_sec=0.5)
        check_input_validity(input_de_data, "EEG input2")
        # print("Input data shape: ", input_de_data[0])
        feature, att, emb1, com1, com2, emb2, emb, Xcom, output_att = self.feature(input_de_data,
                                                                                   adj)
        feature_prior1, loss_orth = self.prior_branch(asym, feature)
        feature_prior = self.class_classifier(feature_prior1)
        class_output = self.output(feature_prior)

        if subject_ids is not None:
            return class_output, feature_prior1, loss_orth, (att, com1, com2, emb, Xcom, output_att), (
                emb1, emb2)
        else:
            return class_output, feature_prior1, loss_orth, (emb1, emb2)

    def compute_domain_loss(self, progress, feature, domain_labels):
        # 对 feature 做梯度反转
        feature_grl = GradientReversal(max_alpha=0.4)(feature, progress)
        domain_output = self.domain_classifier(feature_grl)
        # 计算交叉熵损失
        da_loss = F.cross_entropy(domain_output, domain_labels)
        return domain_output, da_loss

    def compute_total_loss(self, total_weight, progress, emb1, emb2, lambda_fusion, orth_loss, logits, labels,
                           class_weights, da_feature, lambda_domain,
                           domain_labels):
        class_loss = F.cross_entropy(logits, labels, weight=class_weights, reduction='none')  # 分类的平均损失
        cls_loss = torch.mean(class_loss * total_weight)
        domain_output, da_loss = self.compute_domain_loss(progress, da_feature, domain_labels)  # 域分类损失
        loss_fusion = self.fusion_graph_loss(emb1, emb2)
        total_loss = cls_loss + lambda_domain * da_loss + loss_fusion * lambda_fusion + orth_loss * lambda_fusion  # 总损失
        return total_loss, cls_loss, da_loss, loss_fusion, domain_output

    def soft_cross_entropy(self, pred, soft_targets, reduction='mean'):
        """
        pred: [batch_size, num_classes]，模型输出的logits
        soft_targets: [batch_size, num_classes]，软标签 (label smoothing 之后的结果)
        reduction: 'none' | 'mean' | 'sum'
        """
        log_probs = F.log_softmax(pred, dim=1)  # [B, C]
        loss = -(soft_targets * log_probs).sum(dim=1)  # [B]

        if reduction == 'mean':
            return loss.mean()
        elif reduction == 'sum':
            return loss.sum()
        elif reduction == 'none':
            return loss
        else:
            raise ValueError(f"Invalid reduction mode: {reduction}")

    def fusion_graph_loss(self, emb_c, emb_d, eps=1e-15):
        """
        emb_c, emb_d: 图卷积嵌入 (batch, num_nodes, feat_dim)
        严格对照论文实现 L2 正则化 + 均方差
        """
        # 对每个节点的特征向量进行 L2 正则化
        # dim=-1 表示最后一个维度是特征维
        S_c = emb_c / (torch.norm(emb_c, p=2, dim=-1, keepdim=True) + eps)
        S_d = emb_d / (torch.norm(emb_d, p=2, dim=-1, keepdim=True) + eps)

        # 均方差计算嵌入差异
        loss = F.mse_loss(S_c, S_d)
        return loss

    def cal_orthogonal_loss(matrix):
        """
        计算基函数正交性损失
        """
        gram_matrix = torch.matmul(matrix.transpose(-2, -1), matrix)
        one_diag = torch.diagonal(gram_matrix, dim1=-2, dim2=-1)
        two_diag = torch.diag_embed(one_diag)
        off_diagonal = gram_matrix - two_diag
        loss = torch.norm(off_diagonal, dim=(-2, -1))
        return loss.mean()


if __name__ == "__main__":
    # -----------------------------
    # 参数设置
    # -----------------------------
    batch_size = 2  # 测试 batch
    channels = 60  # EEG 通道数
    time_len = 2500  # 时间序列长度
    band_num = 5  # EEG 频段数
    num_subjects = 2  # batch 中受试者数量
    num_out = 16  # SF-GCN 输出维度
    att_hidden = 16
    att_plv_hidden = 16
    classifier_hidden = 32
    avgpool = 2
    dropout = 0.3
    nclass = 2
    xdim = (channels, num_out, time_len)
    kadj = 2

    # -----------------------------
    # 随机生成输入数据
    # -----------------------------
    torch.manual_seed(42)

    # EEG 原始数据: [B, C, T]
    input_data = torch.randn(batch_size, channels, time_len).cuda()

    # 受试者 ID: batch_size 个
    subject_ids = torch.randint(0, num_subjects, (batch_size,)).cuda()

    # FAA 矩阵: [B, band_num, C, C]，模拟不对称矩阵
    FAA_tensor = torch.randn(batch_size, band_num, 52, 52).cuda()

    adj_tensor = torch.randn(batch_size, band_num, 60, 60).cuda()

    # -----------------------------
    # 初始化模型
    # -----------------------------
    model = BFGCN(
        xdim=(channels, 10),
        kadj=kadj,
        num_out=num_out,
        att_hidden=att_hidden,
        att_plv_hidden=att_plv_hidden,
        classifier_hidden=classifier_hidden,
        avgpool=avgpool,
        dropout=dropout,
        use_fa=True,
        nclass=nclass,
    ).cuda()


    # -----------------------------
    # 打印模型参数量
    # -----------------------------
    def count_all_params(model):
        total_params = 0
        trainable_params = 0
        for name, param in model.named_parameters():
            n = param.numel()
            total_params += n
            if param.requires_grad:
                trainable_params += n
            print(f"{name}: {n} params, trainable={param.requires_grad}")
        print(f"Total: {total_params}, Trainable: {trainable_params}")


    count_all_params(model)

    # -----------------------------
    # 前向传播
    # -----------------------------
    with torch.no_grad():
        # asym 用于 prior_attention
        asym = FAA_tensor
        outputs = model(input_data, adj_tensor, asym, subject_ids)

    # -----------------------------
    # 输出维度打印
    # -----------------------------
    if isinstance(outputs, tuple):
        class_output, feature_prior, _, branch_feats, _ = outputs
        print("class_output shape:", class_output.shape)
        print("feature_prior shape:", feature_prior.shape)
        print("branch_feats len:", len(branch_feats))
        # print("subject_info:", [x.shape if isinstance(x, torch.Tensor) else x for x in subject_info])
    else:
        print("Output shape:", outputs.shape)

    print("测试完成 ✔")
