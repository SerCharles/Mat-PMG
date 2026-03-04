import torch
from torch import nn
import torch.nn.functional as F

# --- 假设 SimpleResBlock 和 Downsample 已经定义 ---
# (为完整性，此处保留它们的定义)

class SimpleResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, num_groups=32):
        super().__init__()
        if out_channels < num_groups:
            num_groups = max(1, out_channels // 2) # 保证 num_groups 合法
        
        self.norm1 = nn.GroupNorm(num_groups, in_channels, eps=1e-3)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        
        self.norm2 = nn.GroupNorm(num_groups, out_channels, eps=1e-3)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.shortcut = nn.Identity()

    # 建议的 Pre-Norm 风格
    def forward(self, x):
        h = x
        
        # 第一个块: Norm -> Act -> Conv
        h_norm = self.norm1(h)
        h_act = F.silu(h_norm)
        h = self.conv1(h_act)
        
        # 第二个块: Norm -> Act -> Conv
        h_norm = self.norm2(h)
        h_act = F.silu(h_norm)
        h = self.conv2(h_act)
        
        return h + self.shortcut(x)

class Downsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)
        
    def forward(self, x):
        return self.conv(x)



#给mr用的
class MREncoder(nn.Module):
    """
    轻量化控制编码器
    输入: B * 4 * 256 * 256 (PBR + Mask)
    输出: 4个尺度的特征图
    """
    def __init__(self, in_channels=4):
        super().__init__()
        
        # 内部基础通道数，可以调整以平衡模型大小和能力
        c_base = 64 
        
        # --- 1. Stem (输入 256x256) ---
        # B * 4 * 256 * 256 -> B * 64 * 256 * 256
        self.conv_in = nn.Conv2d(in_channels, c_base, kernel_size=3, padding=1)
        self.res_stem = SimpleResBlock(c_base, c_base)

        # --- 2. Downsample to 128x128 ---
        # B * 64 * 256 * 256 -> B * 128 * 128 * 128
        self.down_1 = Downsample(c_base)
        self.res_1 = SimpleResBlock(c_base, c_base * 2) # 64 -> 128

        # --- 3. Downsample to 64x64 ---
        # B * 128 * 128 * 128 -> B * 256 * 64 * 64
        self.down_2 = Downsample(c_base * 2)
        self.res_2 = SimpleResBlock(c_base * 2, c_base * 4) # 128 -> 256

        # --- 4. Downsample to 32x32 ---
        # B * 256 * 64 * 64 -> B * 320 * 32 * 32
        self.down_3 = Downsample(c_base * 4)
        self.res_3 = SimpleResBlock(c_base * 4, 320) # 256 -> 320
        # -> 这是第1个输出 (B * 320 * 32 * 32)

        # --- 5. Downsample to 16x16 ---
        # B * 320 * 32 * 32 -> B * 640 * 16 * 16
        self.down_4 = Downsample(320)
        self.res_4 = SimpleResBlock(320, 640) # 320 -> 640
        # -> 这是第2个输出 (B * 640 * 16 * 16)

        # --- 6. Downsample to 8x8 ---
        # B * 640 * 16 * 16 -> B * 1280 * 8 * 8
        self.down_5 = Downsample(640)
        self.res_5 = SimpleResBlock(640, 1280) # 640 -> 1280
        # -> 这是第3个输出 (B * 1280 * 8 * 8)

        # --- 7. Downsample to 4x4 ---
        # B * 1280 * 8 * 8 -> B * 1280 * 4 * 4
        self.down_6 = Downsample(1280)
        self.res_6 = SimpleResBlock(1280, 1280) # 1280 -> 1280
        # -> 这是第4个输出 (B * 1280 * 4 * 4)

        # 初始化所有权重（因为这是从零开始训练的）
        self.initialize_weights()

    def initialize_weights(self):
        print("Initializing SmallEncoder weights from scratch (Kaiming Normal)...")
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, x):
        # x 是 B * 4 * 256 * 256
        outputs = []

        # Stem (256x256)
        h = self.conv_in(x)
        h = self.res_stem(h)
        
        # 128x128
        h = self.down_1(h)
        h = self.res_1(h)
        
        # 64x64
        h = self.down_2(h)
        h = self.res_2(h)
        
        # 32x32
        h = self.down_3(h)
        h = self.res_3(h)
        outputs.append(h)
        
        # 16x16
        h = self.down_4(h)
        h = self.res_4(h)
        outputs.append(h)
        
        # 8x8
        h = self.down_5(h)
        h = self.res_5(h)
        outputs.append(h)
        
        # 4x4
        h = self.down_6(h)
        h = self.res_6(h)
        outputs.append(h)
        
        # 返回一个包含 4 个特征图的列表
        # [B*320*32*32, B*640*16*16, B*1280*8*8, B*1280*4*4]
        return outputs


#给dino feature用的
class FeatureEncoder(nn.Module):
    """
    轻量化特征适配器
    输入: B * 768 * 32 * 32 (你提取的特征图)
    输出: 4个尺度的特征图，以匹配U-Net的注入点
    """
    def __init__(self, in_channels=768):
        super().__init__()
        
        # --- 1. 32x32 尺度 ---
        # B * 768 * 32 * 32 -> B * 320 * 32 * 32
        self.block_1 = SimpleResBlock(in_channels, 320)
        # -> 这是第1个输出 (B * 320 * 32 * 32)

        # --- 2. 16x16 尺度 ---
        # B * 320 * 32 * 32 -> B * 640 * 16 * 16
        self.down_2 = Downsample(320)
        self.block_2 = SimpleResBlock(320, 640)
        # -> 这是第2个输出 (B * 640 * 16 * 16)

        # --- 3. 8x8 尺度 ---
        # B * 640 * 16 * 16 -> B * 1280 * 8 * 8
        self.down_3 = Downsample(640)
        self.block_3 = SimpleResBlock(640, 1280)
        # -> 这是第3个输出 (B * 1280 * 8 * 8)

        # --- 4. 4x4 尺度 ---
        # B * 1280 * 8 * 8 -> B * 1280 * 4 * 4
        self.down_4 = Downsample(1280)
        self.block_4 = SimpleResBlock(1280, 1280)
        # -> 这是第4个输出 (B * 1280 * 4 * 4)

        # 初始化所有权重（因为这是从零开始训练的）
        self.initialize_weights()

    def initialize_weights(self):
        print("Initializing FeaturePyramidAdapter weights from scratch (Kaiming Normal)...")
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, x):
        # x 是 B * 768 * 1024
        outputs = []

        x = x.view(x.shape[0], x.shape[1], 32, 32)  # B * 768 * 32 * 32

        # 32x32
        h = self.block_1(x)
        outputs.append(h)
        
        # 16x16
        h = self.down_2(h)
        h = self.block_2(h)
        outputs.append(h)
        
        # 8x8
        h = self.down_3(h)
        h = self.block_3(h)
        outputs.append(h)
        
        # 4x4
        h = self.down_4(h)
        h = self.block_4(h)
        outputs.append(h)
        

        # 返回一个包含 4 个特征图的列表
        # [B*320*32*32, B*640*16*16, B*1280*8*8, B*1280*4*4]
        
        return outputs



class UnetWrapper(nn.Module):
    def __init__(self, dim):
        super().__init__()
        
        
        # 2. 创建 "零卷积" 注入层
        #    这些层是必须的，用于安全地（从0开始）注入特征
        self.to_out = nn.Conv2d(dim, dim, kernel_size=1)

        # 3. 将零卷积初始化为 0
        nn.init.constant_(self.to_out.weight, 0)
        nn.init.constant_(self.to_out.bias, 0)
            
        self.to_out.requires_grad_(True)
        
        #self.norm = nn.LayerNorm(dim, elementwise_affine=True)
        
        

    def forward(self, feature_map):     
        #output = self.norm(feature_map.permute(0, 2, 3, 1))  # B * H * W * C  
        #output = output.permute(0, 3, 1, 2)  # B * C * H * W
        output = feature_map
        output = self.to_out(output) 
        output = output.flatten(2, 3)
        output = output.permute(0, 2, 1)  # B * (H*W) * C

        return output