import math
import torch.nn as nn
import torch.nn.functional as F
from functions import GradientReversal
from prior import PriorBranch
import torch


def differential_entropy(x, Fs=500, window_sec=0.5):

    B, C, T = x.shape
    window_len = int(Fs * window_sec)
    step = window_len
    num_windows = T // window_len
    x = x[:, :, :num_windows * window_len]  

    x_windows = x.view(B, C, num_windows, window_len)  # [B, C, num_windows, window_len]

    var = torch.var(x_windows, dim=3, unbiased=False)  # [B, C, num_windows]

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
    A = F.relu(A)
    d = torch.sum(A, 1)
    d = 1 / torch.sqrt(d + 1e-10)
    D = torch.diag_embed(d)
    L = torch.matmul(torch.matmul(D, A), D)
    return L


def generate_cheby_adj(A, K):
    support = []
    for i in range(K):
        if i == 0:
            support.append(torch.eye(A.shape[1], device=A.device))  
        elif i == 1:
            support.append(A)
        else:
            temp = torch.matmul(support[-1], A) 
            support.append(temp)
    return support


class ChannelIndependentCausalConv1d(nn.Module):


    def __init__(self, num_channels, kernel_size=3, dilation=1):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        padding = dilation * (kernel_size - 1)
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
            out = out[:, :, :-trim]  
        return out


class ResidualTemporalBlock(nn.Module):


    def __init__(self, num_channels, kernel_size=3, dilation=1, dropout=0.3):
        super().__init__()
        self.causal_conv = ChannelIndependentCausalConv1d(num_channels, kernel_size, dilation)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = self.causal_conv(x)
        out = self.relu(out)
        out = self.dropout(out)
        return out + x  


class ChannelIndependentTGC(nn.Module):

    def __init__(self, num_channels, num_layers=3, kernel_size=3, dropout=0.3):
        super().__init__()
        layers = []
        for p in range(num_layers):
            dilation = 2 ** p  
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
        self.weight = nn.Parameter(torch.FloatTensor(num_in, num_out))  
        nn.init.kaiming_normal_(self.weight, )  #
        self.bias = None
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(num_out))
            nn.init.zeros_(self.bias)

            
        self.use_node_weight = use_node_weight
        if self.use_node_weight:
            assert self.num_in is not None
            self.alpha = nn.Parameter(torch.ones(self.num_in))
            self.beta = nn.Parameter(torch.ones(self.num_in))
            nn.init.kaiming_normal_(self.alpha.view(-1, 1))
            nn.init.kaiming_normal_(self.beta.view(-1, 1))

    def forward(self, x, adj, adj_type='spatial', adj_pcc=None):

        B, C, F = x.shape
        if self.use_node_weight and adj_type == 'functional':
            alpha = torch.sigmoid(self.alpha).view(1, C, 1)
            beta = torch.sigmoid(self.beta).view(1, C, 1)
            weight_matrix = alpha * adj + beta * adj_pcc  # [B, C, C]

            diag_weights = (alpha + beta).squeeze(0)  # [C]个1
            weight_matrix[:, torch.arange(C), torch.arange(C)] = diag_weights

            x_agg = torch.bmm(weight_matrix, x)  # [B, C, F]
       
            out = torch.matmul(x_agg, self.weight)  # [B, C, F]
        else:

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
            adj_list = generate_cheby_adj(adj, self.K)
            for i in range(len(self.gc1)):
                if i == 0:
                    result = self.gc1[i](x, adj_list[i], adj_type='spatial')
                else:
                    result += self.gc1[i](x, adj_list[i], adj_type='spatial')

        if adj_type == 'functional':
            upper = torch.triu(adj, diagonal=1)  # 上三角 (PLV)
            lower = torch.tril(adj, diagonal=-1)  # 下三角 (PCC)

            diag = torch.diagonal(adj, dim1=1, dim2=2)  # [B, C]
            PLV = upper + upper.transpose(1, 2) + torch.diag_embed(diag)  # [B, C, C]
            PCC = lower + lower.transpose(1, 2) + torch.diag_embed(diag)  # [B, C, C]

            # === 各自生成多阶切比雪夫矩阵 ===
            plv_list = generate_cheby_adj(PLV, self.K)
            pcc_list = generate_cheby_adj(PCC, self.K)

            for i in range(len(self.gc1)):
                if i == 0:
                    result = self.gc1[i](x, plv_list[i], adj_type='functional', adj_pcc=pcc_list[i])
                else:
                    result += self.gc1[i](x, plv_list[i], adj_type='functional', adj_pcc=pcc_list[i])

        return F.relu(result).to(x.device)


class Attention(nn.Module):


    def __init__(self, in_size, hidden_size=16):
        super(Attention, self).__init__()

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

        self.SGCN1 = Chebynet(xdim, kadj, num_out, dropout, use_node_weight=False)  
        self.SGCN2 = Chebynet(xdim, kadj, num_out, dropout, use_node_weight=True)  

        self.CGCN = Chebynet(xdim, kadj, num_out, dropout, use_node_weight=True) 

        self.BN1 = nn.BatchNorm1d(xdim[1])
        self.attention = Attention(num_out, att_hidden)
        self.attentionadj = Attentionadj(xdim[0], att_plv_hidden)  
        self.bn = nn.BatchNorm1d(xdim[0])
        self.mp = nn.AvgPool2d(avgpool)
        self.A = nn.Parameter(torch.FloatTensor(xdim[0], xdim[0]))  
        self.A = nn.init.kaiming_normal_(self.A, )

    def forward(self, x, fadj):


        # print("x shape", x.shape)
        x = self.BN1(x.transpose(1, 2)).transpose(1, 2)
        # x = self.temporal_extractor(x)
        # print("x shape", x[0])
        # fadj = fadj.permute(0, 3, 1, 2)  # (batch, channels, channels, bands) → (batch, bands, channels, channels)
        # print("fadj shape", fadj.shape)
        fadj, att = self.attentionadj(fadj)  
        # print("fadj shape", fadj.shape)

        upper = torch.triu(fadj, diagonal=1)  # (PLV)
        lower = torch.tril(fadj, diagonal=-1)  # (PCC)


        diag = torch.diagonal(fadj, dim1=1, dim2=2)  # [B, C]
        PLV = upper + upper.transpose(1, 2) + torch.diag_embed(diag)  # [B, C, C]
        PCC = lower + lower.transpose(1, 2) + torch.diag_embed(diag)  # [B, C, C]


        PLV = normalize_A(PLV)  
        PCC = normalize_A(PCC) 

        PLV_up = torch.triu(PLV, diagonal=1)
        PLV_diag = torch.diagonal(PLV, dim1=-2, dim2=-1)
        PCC_dw = torch.tril(PCC, diagonal=-1)
        fadj = torch.diag_embed(PLV_diag) + PLV_up + PCC_dw  

        sadj = normalize_A(self.A + torch.eye(self.A.shape[0], device=self.A.device))  

        emb1 = self.SGCN1(x, sadj, adj_type='spatial')  

        com1 = self.CGCN(x, sadj, adj_type='spatial')  
        com2 = self.CGCN(x, fadj, adj_type='functional')  

        emb2 = self.SGCN2(x, fadj, adj_type='functional')  

        Xcom = (com1 + com2) / 2  
        emb = torch.stack([emb1, emb2, Xcom], dim=1)  
        output, att = self.attention(emb)  #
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

        self.feature = SFGCN(xdim, kadj, num_out, att_hidden, att_plv_hidden, dropout, avgpool)


        self.prior_branch = PriorBranch(
            in_channels=5,
            out_channels_main=30,
            n_basis=8,
            prior_dim=16
        )


        self.class_classifier = nn.Sequential(
            nn.Linear(136, classifier_hidden),
            nn.BatchNorm1d(classifier_hidden),
            nn.Dropout(dropout),
            nn.ReLU(True),
        )
        self.output = nn.Linear(classifier_hidden, nclass)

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

        feature_grl = GradientReversal(max_alpha=0.4)(feature, progress)
        domain_output = self.domain_classifier(feature_grl)

        da_loss = F.cross_entropy(domain_output, domain_labels)
        return domain_output, da_loss

    def compute_total_loss(self, total_weight, progress, emb1, emb2, lambda_fusion, orth_loss, logits, labels,
                           class_weights, da_feature, lambda_domain,
                           domain_labels):
        class_loss = F.cross_entropy(logits, labels, weight=class_weights, reduction='none')  
        cls_loss = torch.mean(class_loss * total_weight)
        domain_output, da_loss = self.compute_domain_loss(progress, da_feature, domain_labels)  
        loss_fusion = self.fusion_graph_loss(emb1, emb2)
        total_loss = cls_loss + lambda_domain * da_loss + loss_fusion * lambda_fusion + orth_loss * lambda_fusion 
        return total_loss, cls_loss, da_loss, loss_fusion, domain_output

    def soft_cross_entropy(self, pred, soft_targets, reduction='mean'):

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

        S_c = emb_c / (torch.norm(emb_c, p=2, dim=-1, keepdim=True) + eps)
        S_d = emb_d / (torch.norm(emb_d, p=2, dim=-1, keepdim=True) + eps)

        loss = F.mse_loss(S_c, S_d)
        return loss

    def cal_orthogonal_loss(matrix):

        gram_matrix = torch.matmul(matrix.transpose(-2, -1), matrix)
        one_diag = torch.diagonal(gram_matrix, dim1=-2, dim2=-1)
        two_diag = torch.diag_embed(one_diag)
        off_diagonal = gram_matrix - two_diag
        loss = torch.norm(off_diagonal, dim=(-2, -1))
        return loss.mean()




    print("测试完成 ✔")
