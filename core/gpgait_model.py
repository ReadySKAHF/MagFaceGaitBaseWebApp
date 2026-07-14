import torch
import torch.nn as nn

NUM_POSE_POINTS = 17
NUM_ANGLE_POINTS = 12

BONE_PARENTS = [
    0,
    0,
    0,
    1,
    2,
    0,
    0,
    5,
    6,
    7,
    8,
    5,
    6,
    11,
    12,
    13,
    14,
]

ANGLE_JOINTS = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]

POSE_PART_2 = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    [11, 12, 13, 14, 15, 16],
]
POSE_PART_2_2 = [
    [1, 3, 5, 7, 9, 11, 13, 15],
    [2, 4, 6, 8, 10, 12, 14, 16],
]
POSE_PART_3_1 = [
    [0, 1, 2, 3, 4],
    [5, 6, 7, 8, 9, 10],
    [11, 12, 13, 14, 15, 16],
]
ANGLE_PART_2 = [
    [0, 1, 2, 3, 4, 5],
    [6, 7, 8, 9, 10, 11],
]


class ASGConv(nn.Module):

    NUM_SUBSET = 3

    def __init__(self, in_channels, inter_channels, out_channels, num_point):
        super().__init__()
        self.PA = nn.Parameter(torch.zeros(self.NUM_SUBSET, num_point, num_point))
        self.conv_a = nn.ModuleList([nn.Conv2d(in_channels, inter_channels, 1) for _ in range(self.NUM_SUBSET)])
        self.conv_b = nn.ModuleList([nn.Conv2d(in_channels, inter_channels, 1) for _ in range(self.NUM_SUBSET)])
        self.conv_d = nn.ModuleList([nn.Conv2d(in_channels, out_channels, 1) for _ in range(self.NUM_SUBSET)])
        self.bn = nn.BatchNorm2d(out_channels)
        self.soft = nn.Softmax(dim=-1)

    def forward(self, x):
        y = None
        for k in range(self.NUM_SUBSET):
            theta = self.conv_a[k](x).mean(dim=2)
            phi = self.conv_b[k](x).mean(dim=2)
            attn = self.soft(torch.matmul(theta.transpose(1, 2), phi))
            a_k = self.PA[k].unsqueeze(0) + attn
            xa = torch.einsum('nctv,nvw->nctw', x, a_k)
            z = self.conv_d[k](xa)
            y = z if y is None else y + z
        return self.bn(y)


class ASGBlock(nn.Module):
    def __init__(self, in_channels, inter_channels, out_channels, num_point):
        super().__init__()
        self.asg = ASGConv(in_channels, inter_channels, out_channels, num_point)
        if in_channels != out_channels:
            self.residual_s = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.residual_s = nn.Identity()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.asg(x) + self.residual_s(x))


class GaitStream(nn.Module):

    def __init__(self, in_channels, num_point, branch_names):
        super().__init__()
        self.num_point = num_point
        self.data_bn = nn.BatchNorm1d(in_channels * num_point)
        self.layer_share = nn.ModuleList([
            ASGBlock(in_channels, 16, 64, num_point),
            ASGBlock(64, 16, 64, num_point),
            ASGBlock(64, 32, 128, num_point),
        ])
        self.branch_names = list(branch_names)
        for name in self.branch_names:
            setattr(self, name, nn.ModuleList([ASGBlock(128, 64, 256, num_point)]))

    def forward(self, x):
        n, c, t, v = x.shape
        x = x.permute(0, 3, 1, 2).reshape(n, v * c, t)
        x = self.data_bn(x)
        x = x.reshape(n, v, c, t).permute(0, 2, 3, 1)
        for block in self.layer_share:
            x = block(x)
        outputs = {}
        for name in self.branch_names:
            y = x
            for block in getattr(self, name):
                y = block(y)
            outputs[name] = y
        return outputs


def _temporal_pool(feat):
    return feat.max(dim=2).values


def _part_pool(feat_nv, groups):
    parts = [feat_nv[:, :, idx].mean(dim=2) for idx in groups]
    return torch.stack(parts, dim=0)


class SeparateFCs(nn.Module):

    def __init__(self, parts_num, in_channels, out_channels):
        super().__init__()
        self.fc_bin = nn.Parameter(torch.zeros(parts_num, in_channels, out_channels))

    def forward(self, x):
        return torch.einsum('pnc,pcd->pnd', x, self.fc_bin)


class SeparateBN1d(nn.Module):

    def __init__(self, parts_num, channels):
        super().__init__()
        self.parts_num = parts_num
        self.channels = channels
        self.bn1d = nn.BatchNorm1d(parts_num * channels)

    def forward(self, x):
        p, n, c = x.shape
        flat = x.permute(1, 0, 2).reshape(n, p * c)
        flat = self.bn1d(flat)
        return flat.reshape(n, p, c).permute(1, 0, 2)


class GPGait(nn.Module):
    TOTAL_PARTS = 19

    def __init__(self):
        super().__init__()
        self.pose = GaitStream(2, NUM_POSE_POINTS, ['backbone', 'part_2', 'part_2_2', 'part_3_1'])
        self.bone = GaitStream(2, NUM_POSE_POINTS, ['backbone', 'part_2', 'part_2_2', 'part_3_1'])
        self.angle = GaitStream(1, NUM_ANGLE_POINTS, ['backbone', 'part_2'])
        self.head = nn.Module()
        self.head.fc_bin = nn.Parameter(torch.zeros(self.TOTAL_PARTS, 256, 256))
        self.BNNecks = SeparateBN1d(self.TOTAL_PARTS, 256)

    def _stream_parts(self, stream, x, part_groups):
        outputs = stream(x)
        parts = [_part_pool(_temporal_pool(outputs['backbone']), [list(range(stream.num_point))])]
        for name, groups in part_groups:
            parts.append(_part_pool(_temporal_pool(outputs[name]), groups))
        return torch.cat(parts, dim=0)

    def forward(self, pose_x, bone_x, angle_x):
        pose_parts = self._stream_parts(self.pose, pose_x, [
            ('part_2', POSE_PART_2), ('part_2_2', POSE_PART_2_2), ('part_3_1', POSE_PART_3_1),
        ])
        bone_parts = self._stream_parts(self.bone, bone_x, [
            ('part_2', POSE_PART_2), ('part_2_2', POSE_PART_2_2), ('part_3_1', POSE_PART_3_1),
        ])
        angle_parts = self._stream_parts(self.angle, angle_x, [
            ('part_2', ANGLE_PART_2),
        ])
        parts = torch.cat([pose_parts, bone_parts, angle_parts], dim=0)
        feat = torch.einsum('pnc,pcd->pnd', parts, self.head.fc_bin)
        feat = self.BNNecks(feat)
        return feat


def load_gpgait(weights_path, device='cpu') -> GPGait:
    model = GPGait()
    ckpt = torch.load(str(weights_path), map_location=device, weights_only=False)
    state_dict = ckpt['model'] if 'model' in ckpt else ckpt
    state_dict = {k: v for k, v in state_dict.items() if k != 'BNNecks.fc_bin'}
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model.to(device)
