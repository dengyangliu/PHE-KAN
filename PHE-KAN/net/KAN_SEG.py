import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from net.efficient_kan import KANLinear

#PHE-KAN for SEG salt
class DW_bn_relu(nn.Module):
    def __init__(self, in_fea, kernel_size=3, stride=1, padding=1):
        super(DW_bn_relu, self).__init__()
        self.conv = nn.Sequential(nn.Conv2d(in_channels=in_fea, out_channels=in_fea, kernel_size=kernel_size, stride=stride, padding=padding),
                                  nn.BatchNorm2d(in_fea), nn.ReLU())
    def forward(self, x, H, W):
        B, N, C = x.shape
        x = x.transpose(1, 2).view(B, C, H, W)
        x = self.conv(x)
        x = x.flatten(2).transpose(1, 2)

        return x

class KANLayer(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        drop=0.0,
        shift_size=5,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.dim = in_features

        grid_size = 5
        spline_order = 3
        scale_noise = 0.1
        scale_base = 1.0
        scale_spline = 1.0
        base_activation = torch.nn.SiLU
        grid_eps = 0.02
        grid_range = [-1, 1]

        self.fc1 = KANLinear(
            in_features,
            hidden_features,
            grid_size=grid_size,
            spline_order=spline_order,
            scale_noise=scale_noise,
            scale_base=scale_base,
            scale_spline=scale_spline,
            base_activation=base_activation,
            grid_eps=grid_eps,
            grid_range=grid_range,
        )
        self.fc2 = KANLinear(
            hidden_features,
            out_features,
            grid_size=grid_size,
            spline_order=spline_order,
            scale_noise=scale_noise,
            scale_base=scale_base,
            scale_spline=scale_spline,
            base_activation=base_activation,
            grid_eps=grid_eps,
            grid_range=grid_range,
        )
        self.fc3 = KANLinear(
            hidden_features,
            out_features,
            grid_size=grid_size,
            spline_order=spline_order,
            scale_noise=scale_noise,
            scale_base=scale_base,
            scale_spline=scale_spline,
            base_activation=base_activation,
            grid_eps=grid_eps,
            grid_range=grid_range,
        )

        self.dwconv_1 = DW_bn_relu(hidden_features)
        self.dwconv_2 = DW_bn_relu(hidden_features)
        self.dwconv_3 = DW_bn_relu(hidden_features)

        self.drop = nn.Dropout(drop)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x, H, W):
        # pdb.set_trace()
        B, N, C = x.shape

        x = self.fc1(x.reshape(B * N, C))
        x = x.reshape(B, N, C).contiguous()
        x = self.dwconv_1(x, H, W)
        x = self.fc2(x.reshape(B * N, C))
        x = x.reshape(B, N, C).contiguous()
        x = self.dwconv_2(x, H, W)
        x = self.fc3(x.reshape(B * N, C))
        x = x.reshape(B, N, C).contiguous()
        x = self.dwconv_3(x, H, W)

        return x


class KANBlock(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
        sr_ratio=1,
    ):
        super().__init__()

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)

        self.layer = KANLayer(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
        )

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x, H, W):
        x = x + self.drop_path(self.layer(self.norm2(x), H, W))

        return x

class OverlapPatchEmbed(nn.Module):
    """Image to Patch Embedding"""

    def __init__(self, in_fea, out_fea, kernel_size, stride, padding):
        super().__init__()
        self.proj = nn.Conv2d(in_channels=in_fea, out_channels=out_fea, kernel_size=kernel_size, stride=stride, padding=padding)
        self.norm = nn.LayerNorm(out_fea)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x):
        x = self.proj(x)
        _, _, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)

        return x, H, W

class unetConv2(nn.Module):
    def __init__(self, in_size, out_size, activ_fuc = nn.ReLU(inplace=True)):
        '''
        Conventional Network Unit
        (The red arrow shown in Fig 1 of the paper)

        :param in_size:      Number of channels of input
        :param out_size:     Number of channels of output
        :param is_batchnorm: Whether to use BN
        :param activ_fuc:    Activation function
        '''
        super(unetConv2, self).__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(in_size, out_size, 3, 1, 1),
                                    nn.BatchNorm2d(out_size),
                                    activ_fuc)
        self.conv2 = nn.Sequential(nn.Conv2d(out_size, out_size, 3, 1, 1),
                                    nn.BatchNorm2d(out_size),
                                    activ_fuc)

    def forward(self, inputs):
        outputs = self.conv1(inputs)
        outputs = self.conv2(outputs)
        return outputs

class unetDown(nn.Module):
    def __init__(self, in_size, out_size, activ_fuc = nn.ReLU(inplace=True)):
        '''
        Downsampling Unit
        (The purple arrow shown in Fig 1 of the paper)

        :param in_size:      Number of channels of input
        :param out_size:     Number of channels of output
        :param is_batchnorm: Whether to use BN
        :param activ_fuc:    Activation function
        '''
        super(unetDown, self).__init__()
        self.conv = unetConv2(in_size, out_size, activ_fuc)
        self.down = nn.MaxPool2d(2, 2, ceil_mode=True)

    def forward(self, inputs):
        outputs = self.conv(inputs)
        outputs = self.down(outputs)
        return outputs

##################################################
#               Upsampling Unit                  #
# (The yellow arrow shown in Fig 1 of the paper) #
##################################################

class unetUp(nn.Module):
    def __init__(self, in_size, out_size, activ_fuc = nn.ReLU(inplace=True)):
        '''
        Upsampling Unit
        (The yellow arrow shown in Fig 1 of the paper)

        :param in_size:      Number of channels of input
        :param out_size:     Number of channels of output
        :param is_deconv:    Whether to use deconvolution
        :param activ_fuc:    Activation function
        '''
        super(unetUp, self).__init__()
        self.conv = unetConv2(in_size, out_size, activ_fuc)
        self.up = nn.ConvTranspose2d(in_size, out_size, kernel_size=2, stride=2)

    def forward(self, inputs1, inputs2):
        outputs2 = self.up(inputs2)
        offset1 = (outputs2.size()[2] - inputs1.size()[2])
        offset2 = (outputs2.size()[3] - inputs1.size()[3])
        padding = [offset2 // 2, (offset2 + 1) // 2, offset1 // 2, (offset1 + 1) // 2]

        # Skip and concatenate
        outputs1 = F.pad(inputs1, padding)

        return self.conv(torch.cat([outputs1, outputs2], 1))

class netUp(nn.Module):
    def __init__(self, in_size, out_size):
        '''
        Upsampling Unit
        (The yellow arrow shown in Fig 1 of the paper)

        :param in_size:      Number of channels of input
        :param out_size:     Number of channels of output
        :param is_deconv:    Whether to use deconvolution
        :param activ_fuc:    Activation function
        '''
        super(netUp, self).__init__()
        self.up = nn.ConvTranspose2d(in_size, out_size, kernel_size=2, stride=2)

    def forward(self, input):
        output = self.up(input)
        return output

class AG(nn.Module):
    def __init__(self):
        super(AG, self).__init__()

        self.conv1 = nn.Conv2d(64, 64, 1, 1, 0)
        self.conv2 = nn.Conv2d(1, 1, 1, 1, 0)

        self.relu = nn.ReLU()

        self.conv3 = nn.Conv2d(64, 64, 1, 1, 0)

        self.bn = nn.BatchNorm2d(64)

        self.sig = nn.Sigmoid()

    def forward(self, compress_seis, initial):
        x1 = self.conv1(compress_seis)
        x2 = self.conv2(initial)
        x = torch.zeros((x1.shape[0], 64, 201, 301))
        for i in range(x1.shape[0]):
            t = x1[i] + x2[i]
            x[i] = t

        if torch.cuda.is_available():
            x = x.cuda(non_blocking=True)
        x = self.relu(x)
        x = self.conv3(x)
        x = self.bn(x)
        a = self.sig(x)

        return a * compress_seis

class KANModel(nn.Module):
    def __init__(self,
                 num_heads=[1, 2, 4, 8],
                mlp_ratios=[4, 4, 4, 4],
                qkv_bias=False,
                qk_scale=None,
                drop_rate=0.0,
                attn_drop_rate=0.0,
                drop_path_rate=0.0,
                norm_layer=nn.LayerNorm,
                depths=[1, 1, 1],
                sr_ratios=[8, 4, 2, 1],):
        '''

        :param n_classes: Number of channels of output (any single decoder)
        :param in_channels: Number of channels of network input
        :param is_deconv: Whether to use deconvolution
        :param is_batchnorm: Whether to use BN
        '''

        super(KANModel, self).__init__()

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        self.conv1 = unetConv2(29, 64)

        self.pre_dim_reducer1 = OverlapPatchEmbed(64, 64, kernel_size=(1, 1), stride=(2, 1), padding=(1, 0))
        self.block1 = nn.ModuleList(
            [
                KANBlock(
                    dim=64,
                    num_heads=num_heads[0],
                    mlp_ratio=1,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[0],
                    norm_layer=norm_layer,
                    sr_ratio=sr_ratios[0],
                )
            ]
        )

        self.norm = norm_layer(64)
        self.ag = AG()

        self.down1 = unetDown(64, 128)
        self.down2 = unetDown(128, 256)
        self.down3 = unetDown(256, 512)
        self.down4 = unetDown(512, 1024)

        self.up4 = unetUp(1024, 512)
        self.up3 = unetUp(512, 256)
        self.up2 = unetUp(256, 128)
        self.up1 = unetUp(128, 64)
        self.dc1_final = nn.Conv2d(64, 1, 1)

    def forward(self, x, initial):
        B = x.shape[0]

        x = self.conv1(x)

        x, H, W = self.pre_dim_reducer1(x)
        for i, blk in enumerate(self.block1):
            x = blk(x, H, W)
        x = self.norm(x)
        x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()

        x = self.ag(x, initial)

        down1 = self.down1(x)
        down2 = self.down2(down1)
        down3 = self.down3(down2)
        down4 = self.down4(down3)

        dc1_up4 = self.up4(down3, down4)
        dc1_up3 = self.up3(down2, dc1_up4)
        dc1_up2 = self.up2(down1, dc1_up3)
        dc1_up1 = self.up1(x, dc1_up2)
        dc1_up1 = F.interpolate(dc1_up1, size=[201, 301], mode='bilinear', align_corners=False)


        return self.dc1_final(dc1_up1)

# net = KANModel()
# x = torch.rand((2, 29, 400, 301))
# initial = torch.rand((2, 1, 201, 301))
# x = net(x, initial)
# print(x.shape)
