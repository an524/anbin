import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# 不对称卷积模块 (1×k then k×1)
class AsymmetricConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1):
        super().__init__()
        padding_w = (kernel_size // 2) * dilation
        padding_h = (kernel_size // 2) * dilation

        # depthwise 1×k
        self.conv1 = nn.Conv2d(
            in_channels, in_channels,
            kernel_size=(1, kernel_size),
            padding=(0, padding_w),
            dilation=(1, dilation),
            groups=in_channels,
            bias=False
        )

        # depthwise k×1
        self.conv2 = nn.Conv2d(
            in_channels, in_channels,
            kernel_size=(kernel_size, 1),
            padding=(padding_h, 0),
            dilation=(dilation, 1),
            groups=in_channels,
            bias=False
        )
        # pointwise 1×1 to mix channels (可选)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.pointwise(x)
        x = F.relu6(self.bn(x))  # ReLU6 激活
        return x


# 主模块：多尺度不对称卷积 + 空洞卷积 + 平均融合
class EEG_AsymCNN_Attention(nn.Module):
    def __init__(self, in_channels=5, base_channels=8, kernel_sizes=[3, 5, 7, 9, 11], dilations=[1, 2, 3, 4, 5]):
        super().__init__()
        # 多尺度大核不对称卷积分支 (MLKADC)
        self.mlkadc = nn.ModuleList([
            AsymmetricConvBlock(in_channels, base_channels, k, dilation=1)
            for k in kernel_sizes
        ])

        # 多尺度空洞不对称卷积分支 (MADDC)
        self.maddc = nn.ModuleList([
            AsymmetricConvBlock(in_channels, base_channels, k, dilation=d)
            for k, d in zip(kernel_sizes, dilations)
        ])

        # 融合后的注意力模块 (SE-like)
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(base_channels, base_channels // 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels // 2, base_channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # 多尺度卷积提取
        feats_mlkadc = [f(x) for f in self.mlkadc]
        feats_maddc = [f(x) for f in self.maddc]

        # 平均融合 (AFP)
        sum_all = sum(feats_mlkadc + feats_maddc)
        out = sum_all / (len(feats_mlkadc) + len(feats_maddc))

        # 注意力加权
        w = self.attention(out)
        out = out * w
        return out


# ---------------------------
# 1. 正交性损失
# ---------------------------
def cal_orthogonal_loss(matrix, eps=1e-8):
    """
    计算基向量正交性损失
    matrix: [n_basis, dim]
    """
    m = F.normalize(matrix, p=2, dim=1)  # L2归一化
    gram = torch.matmul(m, m.t())
    eye = torch.eye(gram.size(0), device=gram.device)
    off_diag = gram - eye
    loss = (off_diag.pow(2).sum()) / (gram.size(0) * (gram.size(0) - 1) + eps)
    return loss


# ---------------------------
# 2. 可学习非线性增强
# ---------------------------
class NonLinearAmplification(nn.Module):
    def __init__(self, alpha0=1.5, delta_alpha_init=0.0, beta_init=0.0,
                 alpha_min=0.2, alpha_max=4.0, beta_min=-0.1, beta_max=0.5):
        super().__init__()
        self.alpha0 = alpha0
        self.delta_alpha = nn.Parameter(torch.tensor(delta_alpha_init))
        self.beta = nn.Parameter(torch.tensor(beta_init))
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.beta_min = beta_min
        self.beta_max = beta_max

    def forward(self, x):
        mu = x.mean(dim=(-2, -1), keepdim=True)
        sigma = x.std(dim=(-2, -1), keepdim=True)
        x_norm = (x - mu) / sigma

        alpha = torch.clamp(self.alpha0 + self.delta_alpha, self.alpha_min, self.alpha_max)
        beta = torch.clamp(self.beta, self.beta_min, self.beta_max)

        x_enh = torch.tanh(alpha * x_norm + beta)
        # return x_enh * (sigma) + mu
        return x_enh


# ---------------------------
# 3. 残差调亮模块
# ---------------------------
class ResidualHighlight(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.dw = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.pw = nn.Conv2d(channels, channels, kernel_size=1, groups=channels, bias=True)
        nn.init.zeros_(self.dw.weight)
        nn.init.zeros_(self.pw.weight)
        nn.init.zeros_(self.pw.bias)
        self.gamma = nn.Parameter(torch.zeros(1))  # 残差强度可学习

    def forward(self, x):
        res = torch.sigmoid(self.pw(self.dw(x))) * self.gamma
        return x + res


# ---------------------------
# 5. FiLM / Adapter模块
# ---------------------------
class FiLMAdapter(nn.Module):
    def __init__(self, out_channels, n_basis=4, prior_dim=16):
        super().__init__()
        self.out_channels = out_channels
        self.n_basis = n_basis
        self.prior_dim = prior_dim
        self.base_gamma = nn.Parameter(0.01 * torch.randn(n_basis, out_channels))
        self.base_beta = nn.Parameter(0.01 * torch.randn(n_basis, out_channels))
        self.fc_weight = nn.Linear(prior_dim, n_basis)

    def forward(self, x, prior_features):
        # print('x Branch:', x[0])
        # print('Prior Branch:', prior_features.shape)
        # print('x:', x.shape)
        w = F.softmax(self.fc_weight(prior_features), dim=1)
        gamma = (w @ self.base_gamma).unsqueeze(-1)
        beta = (w @ self.base_beta).unsqueeze(-1)
        out = x * (1 + gamma) + beta
        # print('out:', out.shape)
        # 正交损失
        orth_loss = cal_orthogonal_loss(self.base_beta) + cal_orthogonal_loss(self.base_gamma)
        return out, orth_loss


# ---------------------------
# 6. 先验分支
# ---------------------------
class PriorBranch(nn.Module):
    def __init__(self, in_channels=5, out_channels_main=30, n_basis=16, prior_dim=32):
        super().__init__()
        self.nonlinear = NonLinearAmplification(alpha0=3)
        self.residual = ResidualHighlight(in_channels)
        # self.sobel = MultiScaleSobelLaplacian(in_channels)

        self.EEG_AsymCNN_Attention = EEG_AsymCNN_Attention(in_channels=in_channels, base_channels=5)

        self.band_fusion = nn.Conv2d(in_channels, 1, kernel_size=1, bias=True)

        self.prior_fc = nn.Linear(4 + 16, prior_dim)

        self.adapter = FiLMAdapter(out_channels=out_channels_main, n_basis=n_basis, prior_dim=prior_dim)

        self.mp = nn.AvgPool1d(kernel_size=2, stride=2)

    def forward(self, x, main_features):
        B = x.size(0)
        x = self.nonlinear(x)
        x = self.residual(x)

        x = self.EEG_AsymCNN_Attention(x)

        x = self.band_fusion(x)
        x_small = F.adaptive_avg_pool2d(x, (4, 4)).view(B, -1)  # 16

        x_global = F.adaptive_avg_pool2d(x, (2, 2)).view(B, -1)  # 1
        # print('x_global: ', x_global.shape)
        prior_features = torch.cat([x_global, x_small], dim=1)  # 17

        prior_features = self.prior_fc(prior_features)

        out, orth_loss = self.adapter(main_features, prior_features)

        out = self.mp(out)
        # print('out:', out.shape)
        out = out.view(B, -1)  # [B, C*H*W]
        combined = torch.cat([out, prior_features], dim=1)

        # print('out:', out.shape)
        return combined, orth_loss


# ---------------------------
# 8. 测试
# ---------------------------
if __name__ == "__main__":
    # 假设输入频段数为5，主网络特征通道数为30
    prior_branch = PriorBranch(
        in_channels=5,
        out_channels_main=30,
        n_basis=8,
        prior_dim=16
    )
    # 示例数据
    B = 24
    in_channels = 5
    H = W = 52
    out_channels_main = 30
    data_path = "/home/asus/AB/PRED_CT/train/train_data/6141_asymmetry.npy"
    data1 = np.load(data_path)  # shape: (24, 5, 52, 52)
    print("Data shape:", data1.shape)

    eeg_asymmetry = torch.from_numpy(data1).float()  # shape: (24, 5, 52, 52)

    main_features = torch.rand(B, out_channels_main, 10)  # 主网络特征
    # 前向
    out_features, orth_loss = prior_branch(eeg_asymmetry, main_features)
    print("输出特征 shape:", out_features.shape)
    print("正交损失:", orth_loss.item())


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


    count_all_params(prior_branch)
    # print("Output shape:", output.shape)  # (batch, num_classes)
