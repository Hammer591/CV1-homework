#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试增量重建的连续性
验证新旧点云的空间一致性
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import sys
import os

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(__file__))

from rebuild_3d import Complete3DReconstruction

def test_incremental_reconstruction(images_dir: str, max_images: int = 30):
    """测试增量重建的连续性"""

    print("=" * 70)
    print("增量重建连续性测试")
    print("=" * 70)

    # 创建重建实例
    reconstructor = Complete3DReconstruction(images_dir)

    # 修改图像数量限制
    reconstructor.max_images = max_images

    # 记录每个阶段的点云
    stage_clouds = []
    stage_centers = []

    # 特征提取
    reconstructor.extract_features()

    # 找到最佳初始对
    idx1, idx2 = reconstructor.find_initial_pair()

    # 估计初始位姿
    if not reconstructor.estimate_initial_pose(idx1, idx2):
        print("❌ 初始位姿估计失败")
        return

    # 初始三角测量
    reconstructor.triangulate_initial_points(idx1, idx2)

    # 保存初始点云
    stage_clouds.append(np.array(reconstructor.point_cloud))
    stage_centers.append(np.mean(stage_clouds[-1], axis=0))
    print(f"\n📊 阶段0 (图像{idx1+1}-{idx2+1}): {len(stage_clouds[-1])} 点")
    print(f"   中心: {stage_centers[-1]}")

    # 增量添加图像并记录每个阶段
    stage = 1
    for new_idx in range(len(reconstructor.images)):
        if new_idx in [idx1, idx2]:
            continue

        print(f"\n{'='*60}")
        print(f"阶段 {stage}: 添加图像 {new_idx+1}")
        print(f"{'='*60}")

        # 找到最佳匹配
        best_match = None
        best_matches = 0

        for cam_idx in reconstructor.camera_poses.keys():
            matches, _, _ = reconstructor.match_features(cam_idx, new_idx)
            if len(matches) > best_matches:
                best_matches = len(matches)
                best_match = cam_idx

        if best_match is None or best_matches < 20:
            print(f"    跳过: 匹配点不足")
            continue

        # 记录添加前的点数
        points_before = len(reconstructor.point_cloud)

        # 添加新相机
        success = reconstructor.add_new_camera(best_match, new_idx)

        if success:
            # 计算新添加的点
            points_new = len(reconstructor.point_cloud) - points_before

            # 保存当前阶段的所有点
            current_cloud = np.array(reconstructor.point_cloud)
            current_center = np.mean(current_cloud, axis=0)

            # 计算与前一阶段的空间关系
            prev_center = stage_centers[-1]
            center_distance = np.linalg.norm(current_center - prev_center)

            # 计算尺度变化
            prev_cloud = stage_clouds[-1]
            prev_scale = np.std(prev_cloud, axis=0).mean()
            curr_scale = np.std(current_cloud, axis=0).mean()
            scale_ratio = curr_scale / (prev_scale + 1e-8)

            print(f"\n📊 阶段 {stage} (图像{new_idx+1}):")
            print(f"   总点数: {len(reconstructor.point_cloud)}")
            print(f"   新增: {points_new} 点")
            print(f"   中心: {current_center}")
            print(f"   中心偏移: {center_distance:.3f}")
            print(f"   尺度比例: {scale_ratio:.3f}")

            # 检查空间一致性
            if center_distance > prev_scale * 5.0:
                print(f"   ⚠️  警告: 中心偏移过大!")
            elif scale_ratio > 3.0 or scale_ratio < 0.33:
                print(f"   ⚠️  警告: 尺度变化异常!")
            else:
                print(f"   ✅ 空间一致性良好")

            stage_clouds.append(current_cloud)
            stage_centers.append(current_center)
            stage += 1

            # 每10个阶段可视化一次
            if stage % 10 == 0:
                visualize_stage(stage_clouds, stage_centers, stage)
        else:
            print(f"    ❌ 添加失败")

    # 最终可视化
    print(f"\n{'='*70}")
    print(f"测试完成! 共 {stage} 个阶段")
    print(f"{'='*70}")

    visualize_final(stage_clouds, stage_centers)

def visualize_stage(stage_clouds, stage_centers, current_stage):
    """可视化当前阶段的点云"""

    fig = plt.figure(figsize=(15, 5))

    # 3D视图
    ax1 = fig.add_subplot(131, projection='3d')

    # 使用不同颜色显示不同阶段的点
    colors = plt.cm.jet(np.linspace(0, 1, len(stage_clouds)))

    for i, (cloud, color) in enumerate(zip(stage_clouds, colors)):
        if len(cloud) > 0:
            # 只显示最近的几个阶段，避免过于密集
            if i >= max(0, len(stage_clouds) - 5):
                alpha = 0.3 + (i - max(0, len(stage_clouds) - 5)) * 0.1
                ax1.scatter(cloud[:, 0], cloud[:, 1], cloud[:, 2],
                           c=[color], s=1, alpha=alpha, label=f'阶段{i}')

    # 显示中心轨迹
    centers = np.array(stage_centers)
    ax1.plot(centers[:, 0], centers[:, 1], centers[:, 2],
             'r-', linewidth=2, markersize=5, label='中心轨迹')

    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    ax1.set_title(f'3D点云演进 (阶段{current_stage})')
    ax1.legend()

    # XY平面
    ax2 = fig.add_subplot(132)

    for i, (cloud, color) in enumerate(zip(stage_clouds, colors)):
        if len(cloud) > 0 and i >= max(0, len(stage_clouds) - 5):
            alpha = 0.3 + (i - max(0, len(stage_clouds) - 5)) * 0.1
            ax2.scatter(cloud[:, 0], cloud[:, 1],
                       c=[color], s=1, alpha=alpha, label=f'阶段{i}')

    ax2.plot(centers[:, 0], centers[:, 1],
             'r-', linewidth=2, marker='o', markersize=3, label='中心轨迹')

    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_title('XY平面')
    ax2.axis('equal')
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    # 中心偏移统计
    ax3 = fig.add_subplot(133)

    if len(centers) > 1:
        distances = []
        for i in range(1, len(centers)):
            dist = np.linalg.norm(centers[i] - centers[i-1])
            distances.append(dist)

        ax3.plot(range(1, len(distances)+1), distances, 'b-o', linewidth=2)
        ax3.set_xlabel('阶段')
        ax3.set_ylabel('中心偏移距离')
        ax3.set_title('阶段间中心偏移')
        ax3.grid(True, alpha=0.3)

    plt.tight_layout()

    # 保存图像
    output_path = f"test_stage_{current_stage}.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"   📊 已保存阶段可视化: {output_path}")

def visualize_final(stage_clouds, stage_centers):
    """最终可视化报告"""

    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    # 1. 3D点云演进
    ax1 = fig.add_subplot(2, 2, 1, projection='3d')

    colors = plt.cm.jet(np.linspace(0, 1, len(stage_clouds)))

    for i, (cloud, color) in enumerate(zip(stage_clouds, colors)):
        if len(cloud) > 0:
            # 显示所有阶段
            alpha = 0.3 + 0.5 * (i / len(stage_clouds))
            ax1.scatter(cloud[:, 0], cloud[:, 1], cloud[:, 2],
                       c=[color], s=1, alpha=alpha)

    centers = np.array(stage_centers)
    ax1.plot(centers[:, 0], centers[:, 1], centers[:, 2],
             'r-', linewidth=3, marker='o', markersize=5)

    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    ax1.set_title('完整3D点云演进')

    # 2. 中心轨迹 (XY)
    ax2 = fig.add_subplot(2, 2, 2)

    for i, (cloud, color) in enumerate(zip(stage_clouds, colors)):
        if len(cloud) > 0:
            alpha = 0.3 + 0.5 * (i / len(stage_clouds))
            ax2.scatter(cloud[:, 0], cloud[:, 1],
                       c=[color], s=1, alpha=alpha)

    ax2.plot(centers[:, 0], centers[:, 1],
             'r-', linewidth=2, marker='o', markersize=4)

    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_title('XY平面轨迹')
    ax2.axis('equal')
    ax2.grid(True, alpha=0.3)

    # 3. 中心偏移距离
    ax3 = fig.add_subplot(2, 2, 3)

    if len(centers) > 1:
        distances = []
        for i in range(1, len(centers)):
            dist = np.linalg.norm(centers[i] - centers[i-1])
            distances.append(dist)

        ax3.plot(range(1, len(distances)+1), distances, 'b-o', linewidth=2)
        ax3.axhline(y=np.mean(distances), color='r', linestyle='--',
                   label=f'平均: {np.mean(distances):.3f}')
        ax3.set_xlabel('阶段')
        ax3.set_ylabel('中心偏移距离')
        ax3.set_title('阶段间中心偏移')
        ax3.grid(True, alpha=0.3)
        ax3.legend()

    # 4. 点云尺度变化
    ax4 = fig.add_subplot(2, 2, 4)

    scales = []
    for cloud in stage_clouds:
        if len(cloud) > 0:
            scale = np.std(cloud, axis=0).mean()
            scales.append(scale)

    ax4.plot(range(len(scales)), scales, 'g-o', linewidth=2)
    ax4.set_xlabel('阶段')
    ax4.set_ylabel('点云尺度')
    ax4.set_title('点云尺度变化')
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()

    # 保存图像
    output_path = "test_final_report.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"📊 最终报告已保存: {output_path}")

    # 打印统计信息
    print(f"\n{'='*70}")
    print("统计摘要")
    print(f"{'='*70}")
    print(f"总阶段数: {len(stage_clouds)}")
    print(f"最终点数: {len(stage_clouds[-1])}")

    if len(centers) > 1:
        distances = [np.linalg.norm(centers[i] - centers[i-1])
                    for i in range(1, len(centers))]
        print(f"平均中心偏移: {np.mean(distances):.3f}")
        print(f"最大中心偏移: {np.max(distances):.3f}")
        print(f"最小中心偏移: {np.min(distances):.3f}")

    print(f"最终点云中心: {centers[-1]}")
    print(f"最终点云尺度: {scales[-1]:.3f}")

def main():
    """主函数"""

    if len(sys.argv) > 1:
        images_dir = sys.argv[1]
    else:
        images_dir = "cat_images"

    if len(sys.argv) > 2:
        max_images = int(sys.argv[2])
    else:
        max_images = 30

    print(f"测试参数:")
    print(f"  图像文件夹: {images_dir}")
    print(f"  最大图像数: {max_images}")

    if not os.path.exists(images_dir):
        print(f"❌ 文件夹不存在: {images_dir}")
        return

    try:
        test_incremental_reconstruction(images_dir, max_images)
    except Exception as e:
        print(f"\n❌ 测试失败: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
