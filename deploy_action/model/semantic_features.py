"""姿态语义特征 —— 降级模型的回归目标

为什么用语义量而不是 30 维坐标
------------------------------
实验 (esp32-analysis/diagnose_temporal.py):
    坐标噪声 / 躯干尺度      末帧单帧语义    mean+std 聚合语义
    0.0                          25.3%           52.8%
    0.3                          12.8%           36.5%

加噪 30% 躯干尺度时, 聚合后的语义量还能保住 36.5% 的动作识别率, 而末帧语义
只剩 12.8%。而 PCK@20 的口径本身就是"误差 <= 20% 躯干尺度"。

**结论: 降级姿态模型的价值不在坐标精度, 在粗粒度几何结构。**
这些语义量全部可以从 15 个关节坐标算出来, 而关节坐标只需要粗略正确。

定义 (10 维)
------------
    0  躯干倾角 atan2(kp2 - kp12)        弯腰 vs 静止
    1  躯干长度 |kp2 - kp12|             身体尺度
    2  身体宽   max(x) - min(x)          张开程度
    3  身体高   max(y) - min(y)          伸展/下蹲
    4  髋相对膝高 hip_y - min(knee_y)     站/蹲/躺
    5  左手高于肩 (0/1)                  左手类动作
    6  右手高于肩 (0/1)                  右手类动作
    7  双肩高度差 kp2_y - kp5_y          转身
    8  双手间距   |kp4 - kp8|            对称/非对称
    9  双膝间距   |kp13 - kp14|          蹲/站

第 11 维 (运动量) 在管线里由相邻窗口的关键点差分给出, 见 build_targets。
"""
import numpy as np

SEMANTIC_NAMES = [
    "torso_angle",      # 躯干倾角
    "torso_len",        # 躯干长度
    "body_width",       # 身体宽
    "body_height",      # 身体高
    "hip_over_knee",    # 髋相对膝高
    "left_hand_up",     # 左手高于肩
    "right_hand_up",    # 右手高于肩
    "shoulder_diff",    # 双肩高度差
    "hand_gap",         # 双手间距
    "knee_gap",         # 双膝间距
]
N_SEMANTIC = len(SEMANTIC_NAMES)

# 关键点索引 (BODY_25[:15], 与官方 dataset.py 一致)
KP_NECK = 2
KP_L_SHOULDER = 5
KP_R_SHOULDER = 2
KP_PELVIS = 12
KP_L_KNEE = 13
KP_R_KNEE = 14
KP_L_WRIST = 4
KP_R_WRIST = 8


def semantic_features(pose, time_axis=None):
    """(..., 15, 2) 姿态 -> (..., 10) 语义特征。可用 numpy 或 torch。

    time_axis: 姿态序列的时间轴 (None = 单帧, 不做 unwrap)。
        arctan2 的角度在 -pi/pi 处跳变, 沿时间轴必须 unwrap, 否则 std 会从
        0.03 飙到 2.04 把回归器带偏。
        **注意: 不能沿样本轴 unwrap** —— 样本之间不是时间连续。
    """
    is_np = isinstance(pose, np.ndarray)
    xp = np if is_np else __import__("torch")

    sh = pose[..., KP_R_SHOULDER, :]
    hip = pose[..., KP_PELVIS, :]
    lh = pose[..., KP_L_KNEE, :]
    rh = pose[..., KP_R_KNEE, :]

    angle = xp.arctan2(sh[..., 1] - hip[..., 1], sh[..., 0] - hip[:, 0])
    if time_axis is not None:
        if is_np:
            angle = np.unwrap(angle, axis=time_axis)
        else:
            angle = xp.unwrap(angle, dim=time_axis)

    feats = [
        angle,
        xp.linalg.norm(sh - hip, axis=-1),
        pose[..., :, 0].max(axis=-1) - pose[..., :, 0].min(axis=-1),
        pose[..., :, 1].max(axis=-1) - pose[..., :, 1].min(axis=-1),
        hip[..., 1] - xp.minimum(lh[..., 1], rh[..., 1]),
        (pose[..., KP_L_WRIST, 1] < pose[..., KP_R_SHOULDER, 1]).astype(pose.dtype),
        (pose[..., KP_R_WRIST, 1] < pose[..., KP_R_SHOULDER, 1]).astype(pose.dtype),
        pose[..., KP_R_SHOULDER, 1] - pose[..., KP_L_SHOULDER, 1],
        xp.linalg.norm(pose[..., KP_L_WRIST, :] - pose[..., KP_R_WRIST, :], axis=-1),
        xp.linalg.norm(pose[..., KP_L_KNEE, :] - pose[..., KP_R_KNEE, :], axis=-1),
    ]
    return xp.stack(feats, axis=-1)


def build_targets(poses, motion=None):
    """构造回归目标。

    poses: (N, 15, 2) 单帧姿态 (窗口末帧)
    motion: (N,) 运动量 (可选)。没有的话用相邻窗口的关键点差分近似。
    返回 (N, 11) = 10 维语义 + 1 维运动量。
    """
    sem = semantic_features(poses)
    if motion is None:
        step = np.linalg.norm(np.diff(poses, axis=0, prepend=poses[:1]), axis=2).mean(axis=1)
        motion = step
    motion = np.asarray(motion, dtype=np.float32).reshape(-1, 1)
    return np.concatenate([sem, motion], axis=1).astype(np.float32)
