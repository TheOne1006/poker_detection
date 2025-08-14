import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
# from torch.nn.init import constant_, xavier_uniform_

from ultralytics.utils.tal import TORCH_1_10, dist2bbox, dist2rbox, make_anchors
# from ultralytics.utils.torch_utils import fuse_conv_and_bn, smart_inference_mode

from ultralytics.nn.modules.block import DFL
from ultralytics.nn.modules.conv import Conv, DWConv
# from ultralytics.nn.modules.transformer import MLP, DeformableTransformerDecoder,  DeformableTransformerDecoderLayer
# from ultralytics.nn.modules.utils import bias_init_with_prob, linear_init
from ultralytics.nn.modules.head import Detect

class PokerDetect(Detect):
    """YOLO Detect head for detection models."""

    dynamic = False  # force grid reconstruction
    export = False  # export mode
    format = None  # export format
    end2end = False  # end2end
    max_det = 300  # max_det
    shape = None
    anchors = torch.empty(0)  # init
    strides = torch.empty(0)  # init
    legacy = False  # backward compatibility for v3/v5/v8/v9 models

    def __init__(self, nc=80, ch=()):
        """Initialize the YOLO detection layer with specified number of classes and channels."""
        super().__init__(nc, ch)
        
        print("🔧 初始化PokerDetect......")
        self.nc = nc  # number of classes
        self.nc_suit = 5 # Club, Diamond, Heart, Spade, Joker
        self.nc_rank = 15 # 2, 3, 4, 5, 6, 7, 8, 9, 10, J, Q, K, A, R, B
        middle_nc = self.nc_suit + self.nc_rank
        self.middle_nc = middle_nc
        self.nl = len(ch)  # number of detection layers
        self.reg_max = 16  # DFL channels (ch[0] // 16 to scale 4/8/12/16/20 for n/s/m/l/x)
        self.no = nc + self.reg_max * 4  # number of outputs per anchor
        self.stride = torch.zeros(self.nl)  # strides computed during build
        c2, c3 = max((16, ch[0] // 4, self.reg_max * 4)), max(ch[0], min(self.middle_nc, 100))  # channels
        self.cv2 = nn.ModuleList(
            nn.Sequential(Conv(x, c2, 3), Conv(c2, c2, 3), nn.Conv2d(c2, 4 * self.reg_max, 1)) for x in ch
        )
        self.cv3 = (
            nn.ModuleList(nn.Sequential(Conv(x, c3, 3), Conv(c3, c3, 3), nn.Conv2d(c3, self.middle_nc, 1)) for x in ch)
            if self.legacy
            else nn.ModuleList(
                nn.Sequential(
                    nn.Sequential(DWConv(x, x, 3), Conv(x, c3, 1)),
                    nn.Sequential(DWConv(c3, c3, 3), Conv(c3, c3, 1)),
                    nn.Conv2d(c3, self.middle_nc, 1),
                )
                for x in ch
            )
        )
        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()

        if self.end2end:
            self.one2one_cv2 = copy.deepcopy(self.cv2)
            self.one2one_cv3 = copy.deepcopy(self.cv3)

    def forward_20_to_54(self, x):
        """
        # 将20类分类输出转换为54类分类输出
        # x[0].shape [bs, number of outputs per anchor, 4, 4]
        # x[1].shape [bs, number of outputs per anchor, 2, 2]
        # x[2].shape [bs, number of outputs per anchor, 1, 1]
        """
        
        y = []
        
        
        for i in range(self.nl):
            # box.shape [bs, self.reg_max * 4, h, w]
            # suit_cls.shape [bs, self.nc_suit, h, w] 5 种花色
            # rank_cls.shape [bs, self.nc_rank, h, w] 15 种牌面
            box, suit_cls, rank_cls = x[i].split((self.reg_max * 4, self.nc_suit, self.nc_rank), 1)
             
            # suit_cls = F.softmax(suit_cls, dim=1)
            # rank_cls = F.softmax(rank_cls, dim=1)
            # suit_cls_log = F.log_softmax(suit_cls, dim=1)
            # rank_cls_log = F.log_softmax(rank_cls, dim=1)
            
            # 完全移除log_softmax，让损失函数处理
            
            # 构建完整的54类分类输出 
            # torch.Size([bs, 4, 13, 32, 32]) 4 种花色 x 13 种牌面
            standard_cards = suit_cls[:, :4, :].unsqueeze(2) + rank_cls[:, :13, :].unsqueeze(1)
            # torch.Size([bs, 52, 32, 32]) 52 种花色和牌面组合
            standard_cards = standard_cards.view(standard_cards.size(0), -1, standard_cards.size(-2), standard_cards.size(-1))
            
            # torch.Size([bs, 2, 13, 32, 32]) 2 种 joker
            jokers = suit_cls[:, 4:5, :].unsqueeze(2) + rank_cls[:, 13:15, :].unsqueeze(1)
            jokers = jokers.view(jokers.size(0), -1, jokers.size(-2), jokers.size(-1))
            
            cls = torch.cat([standard_cards, jokers], dim=1)
            
            y.append(torch.cat((box, cls), 1))
            
        return y

    def forward(self, x):
        """Concatenates and returns predicted bounding boxes and class probabilities."""
        if self.end2end:
            return self.forward_end2end(x)

        for i in range(self.nl):
            x[i] = torch.cat((self.cv2[i](x[i]), self.cv3[i](x[i])), 1)
        
        x = self.forward_20_to_54(x)
        if self.training:  # Training path
            return x
        y = self._inference(x)
        return y if self.export else (y, x)
