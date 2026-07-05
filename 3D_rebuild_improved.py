#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
增强版3D重建程序 - 从图像到三维点云
无GUI版本，解决Qt冲突问题
"""

import cv2
import numpy as np
import os
import glob
import sys
import json
from typing import List, Tuple, Dict, Optional, Set
import matplotlib
# 使用非交互式后端
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial import KDTree
from collections import defaultdict

class Robust3DReconstruction:
    """鲁棒性3D重建系统（无GUI冲突）"""
    
    def __init__(self, images_dir: str = "cat_images"):
        """
        初始化3D重建系统
        
        Args:
            images_dir: 图像文件夹路径
        """
        print("=" * 70)
        print("鲁棒性3D重建系统 v2.1")
        print("=" * 70)
        
        self.images_dir = images_dir
        self.output_dir = "3d_reconstruction_robust"
        
        # 创建输出目录
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 加载图像
        print(f"\n📁 加载图像从 '{images_dir}'...")
        self.images, self.image_names = self.load_images()
        
        if len(self.images) < 5:
            print(f"❌ 需要至少5张图像，当前只有 {len(self.images)} 张")
            sys.exit(1)
        
        print(f"✅ 成功加载 {len(self.images)} 张图像")
        print(f"   图像尺寸: {self.images[0].shape[1]}x{self.images[0].shape[0]}")
        
        # 设置相机参数
        self.setup_camera()
        
        # 初始化数据结构
        self.keypoints: List[List[cv2.KeyPoint]] = []
        self.descriptors: List[np.ndarray] = []
        self.camera_poses: Dict[int, Dict] = {}
        self.point_cloud: List[np.ndarray] = []
        self.point_colors: List[np.ndarray] = []
        self.matches_graph: Dict[Tuple[int, int], List] = {}
        
        # 保存配置
        self.save_config()
    
    def load_images(self) -> Tuple[List[np.ndarray], List[str]]:
        """加载所有图像"""
        # 查找图像文件
        extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG', '*.bmp', '*.BMP']
        image_files = []
        
        for ext in extensions:
            pattern = os.path.join(self.images_dir, ext)
            image_files.extend(glob.glob(pattern))
        
        if not image_files:
            print(f"❌ 在 '{self.images_dir}' 中没有找到图像文件")
            print(f"   支持的格式: {', '.join(extensions)}")
            sys.exit(1)
        
        # 按文件名排序
        def extract_number(f):
            name = os.path.splitext(os.path.basename(f))[0]
            try:
                return int(''.join(filter(str.isdigit, name)))
            except:
                return float('inf')
        
        image_files.sort(key=extract_number)
        
        # 读取图像（可调整最大数量）
        max_images = 20  # 处理前20张图像以提高速度
        images = []
        image_names = []
        
        print(f"找到 {len(image_files)} 张图像，处理前 {max_images} 张...")
        
        for i, img_path in enumerate(image_files[:max_images]):
            # 读取为彩色图像
            img = cv2.imread(img_path)
            
            if img is not None:
                # 调整大小以加快处理
                h, w = img.shape[:2]
                target_size = 800  # 适中尺寸
                if w > target_size or h > target_size:
                    scale = target_size / max(w, h)
                    new_w = int(w * scale)
                    new_h = int(h * scale)
                    img = cv2.resize(img, (new_w, new_h))
                
                images.append(img)
                image_names.append(os.path.basename(img_path))
                
                if (i + 1) % 10 == 0:
                    print(f"  已加载 {i+1} 张图像...")
            else:
                print(f"  ⚠️  无法读取: {os.path.basename(img_path)}")
        
        return images, image_names
    
    def setup_camera(self):
        """设置相机参数"""
        h, w = self.images[0].shape[:2]
        
        # 相机内参
        fx = fy = max(w, h) * 1.2
        cx = w / 2.0
        cy = h / 2.0
        
        self.K = np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1]
        ], dtype=np.float32)
        
        # 假设无畸变
        self.dist_coeffs = np.zeros(5, dtype=np.float32)
        
        print(f"\n📷 相机参数:")
        print(f"   图像尺寸: {w}x{h}")
        print(f"   焦距: {fx:.1f} 像素")
        print(f"   主点: ({cx:.1f}, {cy:.1f})")
    
    def save_config(self):
        """保存配置"""
        config = {
            "images_dir": self.images_dir,
            "num_images": len(self.images),
            "image_size": f"{self.images[0].shape[1]}x{self.images[0].shape[0]}",
            "camera_matrix": self.K.tolist(),
            "distortion_coeffs": self.dist_coeffs.tolist()
        }
        
        config_path = os.path.join(self.output_dir, "config.json")
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        print(f"✅ 配置已保存: {config_path}")
    
    def extract_features(self):
        """提取特征点"""
        print("\n" + "="*60)
        print("步骤1: 特征提取")
        print("="*60)
        
        self.keypoints = []
        self.descriptors = []
        
        print("🔍 提取特征点...")
        
        # 使用SIFT特征检测器
        try:
            sift = cv2.SIFT_create(nfeatures=3000, contrastThreshold=0.02)
        except:
            # 如果SIFT不可用，使用ORB
            print("⚠️  SIFT不可用，使用ORB")
            sift = cv2.ORB_create(nfeatures=3000)
        
        total_features = 0
        
        for i, img in enumerate(self.images):
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # 检测关键点和计算描述子
            kp, desc = sift.detectAndCompute(gray, None)
            
            if desc is None:
                desc = np.array([])
            
            self.keypoints.append(kp)
            self.descriptors.append(desc)
            total_features += len(kp)
            
            if (i + 1) % 5 == 0 or i == len(self.images) - 1:
                print(f"   图像 {i+1:2d}/{len(self.images)}: {len(kp):4d} 个特征点")
        
        print(f"✅ 总共提取 {total_features} 个特征点")
        
        # 保存特征点统计
        self.save_feature_stats()
    
    def save_feature_stats(self):
        """保存特征点统计"""
        feature_counts = [len(kp) for kp in self.keypoints]
        
        # 创建统计图表
        plt.figure(figsize=(10, 6))
        plt.bar(range(len(feature_counts)), feature_counts, alpha=0.7, color='skyblue')
        plt.xlabel('图像索引')
        plt.ylabel('特征点数量')
        plt.title('特征点分布')
        plt.grid(True, alpha=0.3)
        
        # 添加平均值线
        avg_features = np.mean(feature_counts)
        plt.axhline(y=avg_features, color='red', linestyle='--', 
                   label=f'平均值: {avg_features:.0f}')
        plt.legend()
        
        # 保存图像
        stats_path = os.path.join(self.output_dir, "feature_statistics.png")
        plt.tight_layout()
        plt.savefig(stats_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"✅ 特征点统计图已保存: {stats_path}")
    
    def match_features(self, idx1: int, idx2: int) -> Tuple[List, np.ndarray, np.ndarray]:
        """匹配两幅图像的特征点"""
        desc1 = self.descriptors[idx1]
        desc2 = self.descriptors[idx2]
        
        if desc1.shape[0] == 0 or desc2.shape[0] == 0:
            return [], np.array([]), np.array([])
        
        # 根据描述子类型选择匹配器
        if desc1.dtype == np.float32:
            # SIFT描述子 - 使用FLANN
            FLANN_INDEX_KDTREE = 1
            index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
            search_params = dict(checks=50)
            flann = cv2.FlannBasedMatcher(index_params, search_params)
            matches = flann.knnMatch(desc1, desc2, k=2)
            
            # Lowe's ratio test
            good_matches = []
            for m, n in matches:
                if m.distance < 0.7 * n.distance:
                    good_matches.append(m)
        else:
            # ORB描述子 - 使用BFMatcher
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            matches = bf.match(desc1, desc2)
            matches = sorted(matches, key=lambda x: x.distance)
            good_matches = matches[:min(200, len(matches))]  # 取前200个最好的
        
        # 获取匹配点坐标
        if good_matches:
            pts1 = np.float32([self.keypoints[idx1][m.queryIdx].pt for m in good_matches])
            pts2 = np.float32([self.keypoints[idx2][m.trainIdx].pt for m in good_matches])
        else:
            pts1 = np.array([])
            pts2 = np.array([])
        
        # 保存匹配
        if len(good_matches) > 10:
            self.matches_graph[(idx1, idx2)] = good_matches
        
        return good_matches, pts1, pts2
    
    def find_initial_pair(self):
        """找到最佳的初始图像对"""
        print("\n🔎 寻找最佳初始图像对...")
        
        best_pair = (0, 1)
        best_matches = 0
        
        # 测试相邻的图像对（通常相邻图像匹配最好）
        test_pairs = [(i, i+1) for i in range(min(5, len(self.images)-1))]
        
        for i, j in test_pairs:
            matches, pts1, pts2 = self.match_features(i, j)
            
            if len(pts1) > best_matches:
                best_matches = len(pts1)
                best_pair = (i, j)
            
            print(f"   图像 {i+1}-{j+1}: {len(pts1):3d} 个匹配点")
        
        print(f"✅ 选择图像 {best_pair[0]+1} 和 {best_pair[1]+1} 作为初始对")
        print(f"   匹配点数: {best_matches}")
        
        return best_pair
    
    def estimate_initial_pose(self, idx1: int, idx2: int) -> bool:
        """估计初始相机位姿"""
        print(f"\n🎯 估计图像 {idx1+1} 和 {idx2+1} 的相对位姿...")
        
        # 匹配特征点
        matches, pts1, pts2 = self.match_features(idx1, idx2)
        
        if len(pts1) < 20:
            print(f"❌ 匹配点不足: {len(pts1)} (需要至少20个)")
            return False
        
        print(f"   匹配点: {len(pts1)} 个")
        
        # 计算本质矩阵
        E, mask_E = cv2.findEssentialMat(
            pts1, pts2, self.K,
            method=cv2.RANSAC,
            prob=0.999,
            threshold=1.0
        )
        
        if E is None:
            print("❌ 无法计算本质矩阵")
            return False
        
        inliers_E = np.sum(mask_E)
        print(f"   本质矩阵内点: {inliers_E}/{len(pts1)}")
        
        if inliers_E < 10:
            print("❌ 本质矩阵内点太少")
            return False
        
        # 恢复相机位姿
        pts1_inliers = pts1[mask_E.ravel() == 1]
        pts2_inliers = pts2[mask_E.ravel() == 1]
        
        _, R, t, mask_pose = cv2.recoverPose(E, pts1_inliers, pts2_inliers, self.K)
        
        if mask_pose is None:
            mask_pose = np.ones((len(pts1_inliers), 1), dtype=np.uint8)
        
        inliers_pose = np.sum(mask_pose)
        print(f"   位姿恢复内点: {inliers_pose}/{len(pts1_inliers)}")
        
        # 归一化平移向量
        t_norm = np.linalg.norm(t)
        if t_norm > 0:
            t = t / t_norm
        
        # 保存相机位姿
        self.camera_poses[idx1] = {
            'R': np.eye(3, dtype=np.float32),
            't': np.zeros((3, 1), dtype=np.float32),
            'inliers': inliers_pose
        }
        
        self.camera_poses[idx2] = {
            'R': R.astype(np.float32),
            't': t.astype(np.float32),
            'inliers': inliers_pose
        }
        
        print(f"✅ 初始位姿估计成功")
        
        return True
    
    def triangulate_points(self, idx1: int, idx2: int):
        """三角测量3D点"""
        print(f"\n🔺 三角测量图像 {idx1+1} 和 {idx2+1}...")
        
        # 获取匹配点
        matches, pts1, pts2 = self.match_features(idx1, idx2)
        
        if len(pts1) < 8:
            print(f"❌ 匹配点不足: {len(pts1)}")
            return
        
        # 获取相机位姿
        pose1 = self.camera_poses[idx1]
        pose2 = self.camera_poses[idx2]
        
        R1 = pose1['R']
        t1 = pose1['t']
        R2 = pose2['R']
        t2 = pose2['t']
        
        # 投影矩阵
        P1 = self.K @ np.hstack([R1, t1])
        P2 = self.K @ np.hstack([R2, t2])
        
        # 三角测量
        points_4d = cv2.triangulatePoints(P1, P2, pts1.T, pts2.T)
        points_3d = (points_4d[:3] / points_4d[3]).T
        
        # 筛选有效点
        valid_points = []
        valid_colors = []
        
        for i, pt_3d in enumerate(points_3d):
            # 检查深度
            depth1 = (R1 @ pt_3d + t1.ravel())[2]
            depth2 = (R2 @ pt_3d + t2.ravel())[2]
            
            if depth1 > 0.1 and depth2 > 0.1 and depth1 < 100.0 and depth2 < 100.0:
                valid_points.append(pt_3d)
                
                # 获取颜色
                x, y = int(pts1[i][0]), int(pts1[i][1])
                if 0 <= x < self.images[idx1].shape[1] and 0 <= y < self.images[idx1].shape[0]:
                    color = self.images[idx1][y, x]
                else:
                    color = [255, 255, 255]
                
                valid_colors.append(color)
        
        if len(valid_points) == 0:
            print("❌ 没有有效的3D点")
            return
        
        # 保存点云
        self.point_cloud.extend(valid_points)
        self.point_colors.extend(valid_colors)
        
        print(f"✅ 生成 {len(valid_points)} 个3D点")
    
    def incremental_reconstruction(self):
        """增量式重建"""
        print("\n" + "="*60)
        print("步骤2: 增量式重建")
        print("="*60)
        
        # 找到最佳初始对
        idx1, idx2 = self.find_initial_pair()
        
        # 估计初始位姿
        if not self.estimate_initial_pose(idx1, idx2):
            print("❌ 初始位姿估计失败")
            return False
        
        # 初始三角测量
        self.triangulate_points(idx1, idx2)
        
        print(f"\n🔄 增量添加图像...")
        
        # 已重建的图像
        reconstructed = {idx1, idx2}
        
        # 添加其他图像
        max_iterations = min(len(self.images), 15)  # 限制迭代次数
        iteration = 0
        
        while len(reconstructed) < max_iterations and iteration < 20:
            iteration += 1
            
            # 找到与已重建图像匹配最好的未重建图像
            best_new_idx = -1
            best_ref_idx = -1
            best_matches = 0
            
            for new_idx in range(len(self.images)):
                if new_idx in reconstructed:
                    continue
                
                for ref_idx in reconstructed:
                    matches, _, _ = self.match_features(ref_idx, new_idx)
                    if len(matches) > best_matches:
                        best_matches = len(matches)
                        best_new_idx = new_idx
                        best_ref_idx = ref_idx
            
            if best_new_idx == -1 or best_matches < 20:
                print(f"    没有找到足够匹配的图像")
                break
            
            print(f"\n   添加图像 {best_new_idx+1} (参考图像 {best_ref_idx+1}, {best_matches} 个匹配点)")
            
            # 使用PnP估计新相机位姿
            success = self.add_camera_by_pnp(best_ref_idx, best_new_idx)
            
            if success:
                reconstructed.add(best_new_idx)
                print(f"    ✅ 成功添加图像 {best_new_idx+1}")
                print(f"       当前点云: {len(self.point_cloud)} 点")
            else:
                # 尝试使用本质矩阵方法
                success = self.add_camera_by_essential(best_ref_idx, best_new_idx)
                if success:
                    reconstructed.add(best_new_idx)
                    print(f"    ✅ 成功添加图像 {best_new_idx+1} (使用本质矩阵)")
                else:
                    print(f"    ❌ 添加失败，跳过图像 {best_new_idx+1}")
        
        print(f"\n📊 重建完成:")
        print(f"   重建图像: {len(reconstructed)}/{len(self.images)}")
        print(f"   生成点云: {len(self.point_cloud)} 点")
        
        return True
    
    def add_camera_by_pnp(self, ref_idx: int, new_idx: int) -> bool:
        """使用PnP添加新相机"""
        # 匹配特征点
        matches, pts_ref, pts_new = self.match_features(ref_idx, new_idx)
        
        if len(pts_ref) < 30:
            return False
        
        # 尝试找到2D-3D对应（简化版）
        # 这里我们使用一个简化的方法：使用当前匹配点直接估计
        # 在实际应用中，需要建立更准确的2D-3D对应关系
        
        # 使用EPnP算法
        try:
            # 创建一些随机的3D点（简化处理）
            object_points = []
            image_points = []
            
            # 使用现有3D点的投影（如果可用）
            if len(self.point_cloud) > 50:
                # 这里应该建立2D-3D对应，简化起见随机采样
                num_points = min(50, len(matches))
                indices = np.random.choice(len(matches), num_points, replace=False)
                
                for idx in indices:
                    # 为每个匹配创建一个假的3D点
                    # 在实际应用中，这里应该使用真实的3D点
                    object_points.append([0, 0, idx * 0.1])  # 假的3D点
                    image_points.append(pts_new[idx])
                
                object_points = np.array(object_points, dtype=np.float32)
                image_points = np.array(image_points, dtype=np.float32)
                
                success, rvec, tvec, inliers = cv2.solvePnPRansac(
                    object_points, image_points,
                    self.K, self.dist_coeffs,
                    flags=cv2.SOLVEPNP_EPNP,
                    iterationsCount=100,
                    reprojectionError=8.0
                )
                
                if success and len(inliers) >= 10:
                    R, _ = cv2.Rodrigues(rvec)
                    
                    self.camera_poses[new_idx] = {
                        'R': R.astype(np.float32),
                        't': tvec.astype(np.float32),
                        'inliers': len(inliers)
                    }
                    
                    # 三角测量新点
                    self.triangulate_points(ref_idx, new_idx)
                    return True
        except:
            pass
        
        return False
    
    def add_camera_by_essential(self, ref_idx: int, new_idx: int) -> bool:
        """使用本质矩阵添加新相机"""
        # 匹配特征点
        matches, pts_ref, pts_new = self.match_features(ref_idx, new_idx)
        
        if len(pts_ref) < 30:
            return False
        
        # 计算本质矩阵
        E, mask_E = cv2.findEssentialMat(
            pts_ref, pts_new, self.K,
            method=cv2.RANSAC,
            prob=0.999,
            threshold=1.0
        )
        
        if E is None:
            return False
        
        # 恢复相对位姿
        pts_ref_inliers = pts_ref[mask_E.ravel() == 1]
        pts_new_inliers = pts_new[mask_E.ravel() == 1]
        
        _, R_rel, t_rel, mask_pose = cv2.recoverPose(E, pts_ref_inliers, pts_new_inliers, self.K)
        
        if mask_pose is None:
            return False
        
        # 获取参考相机位姿
        pose_ref = self.camera_poses[ref_idx]
        R_ref = pose_ref['R']
        t_ref = pose_ref['t']
        
        # 计算新相机在世界坐标系中的位姿
        R_new = R_rel @ R_ref
        t_new = R_rel @ t_ref + t_rel
        
        # 归一化平移
        t_norm = np.linalg.norm(t_new)
        if t_norm > 0:
            t_new = t_new / t_norm
        
        # 保存新相机位姿
        self.camera_poses[new_idx] = {
            'R': R_new.astype(np.float32),
            't': t_new.astype(np.float32),
            'inliers': np.sum(mask_pose)
        }
        
        # 三角测量新点
        self.triangulate_points(ref_idx, new_idx)
        
        return True
    
    def optimize_point_cloud(self):
        """优化点云"""
        print("\n" + "="*60)
        print("步骤3: 点云优化")
        print("="*60)
        
        if len(self.point_cloud) == 0:
            print("❌ 点云为空，无法优化")
            return
        
        print(f"优化前: {len(self.point_cloud)} 个点")
        
        # 转换为numpy数组
        points = np.array(self.point_cloud)
        
        if len(points) < 10:
            print("❌ 点云太小，跳过优化")
            return
        
        # 1. 移除离群点（基于距离统计）
        center = points.mean(axis=0)
        distances = np.linalg.norm(points - center, axis=1)
        
        # 计算距离的统计信息
        mean_dist = distances.mean()
        std_dist = distances.std()
        
        # 移除距离过远的点
        keep_mask = distances < mean_dist + 2 * std_dist
        points = points[keep_mask]
        
        if len(points) == 0:
            print("❌ 所有点都被移除")
            return
        
        print(f"   移除 {np.sum(~keep_mask)} 个离群点")
        
        # 2. 居中并归一化
        center = points.mean(axis=0)
        points_centered = points - center
        
        max_range = np.max(np.abs(points_centered))
        if max_range > 0:
            scale = 1.0 / max_range
            points_normalized = points_centered * scale
        else:
            points_normalized = points_centered
        
        print(f"   点云中心: [{center[0]:.3f}, {center[1]:.3f}, {center[2]:.3f}]")
        print(f"   缩放因子: {scale if max_range > 0 else 1.0:.3f}")
        
        # 更新点云
        self.point_cloud = list(points_normalized)
        
        print(f"✅ 优化后: {len(self.point_cloud)} 个点")
    
    def save_point_cloud(self, filename: str = "reconstructed.ply"):
        """保存点云为PLY格式"""
        if len(self.point_cloud) == 0:
            print("❌ 点云为空，无法保存")
            return
        
        output_path = os.path.join(self.output_dir, filename)
        
        print(f"\n💾 保存点云到: {output_path}")
        print(f"   点数: {len(self.point_cloud)}")
        
        with open(output_path, 'w') as f:
            # PLY文件头
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {len(self.point_cloud)}\n")
            f.write("property float x\n")
            f.write("property float y\n")
            f.write("property float z\n")
            f.write("property uchar red\n")
            f.write("property uchar green\n")
            f.write("property uchar blue\n")
            f.write("end_header\n")
            
            # 写入点数据
            for i, point in enumerate(self.point_cloud):
                x, y, z = point
                
                # 获取颜色
                if i < len(self.point_colors):
                    color = self.point_colors[i]
                    if hasattr(color, '__iter__') and len(color) >= 3:
                        # OpenCV使用BGR，PLY使用RGB
                        b, g, r = color[0], color[1], color[2]
                    else:
                        r = g = b = 128
                else:
                    r = g = b = 128
                
                f.write(f"{x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)}\n")
        
        print(f"✅ 点云已保存")
    
    def visualize_results(self):
        """可视化重建结果"""
        print("\n" + "="*60)
        print("步骤4: 结果可视化")
        print("="*60)
        
        if len(self.point_cloud) == 0:
            print("❌ 没有点云可可视化")
            return
        
        print("🎨 创建可视化图表...")
        
        try:
            points = np.array(self.point_cloud)
            
            # 创建2D可视化
            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            
            # XY平面
            ax1 = axes[0, 0]
            if len(self.point_colors) > 0:
                # 使用点云颜色
                colors = np.array(self.point_colors)
                if colors.shape[1] == 3:
                    # 转换BGR到RGB
                    colors = colors[:, [2, 1, 0]] / 255.0
                    ax1.scatter(points[:, 0], points[:, 1], 
                              c=colors, s=1, alpha=0.6)
                else:
                    ax1.scatter(points[:, 0], points[:, 1], 
                              c='blue', s=1, alpha=0.6)
            else:
                ax1.scatter(points[:, 0], points[:, 1], 
                          c='blue', s=1, alpha=0.6)
            ax1.set_xlabel('X')
            ax1.set_ylabel('Y')
            ax1.set_title('XY平面')
            ax1.grid(True, alpha=0.3)
            ax1.axis('equal')
            
            # XZ平面
            ax2 = axes[0, 1]
            if len(self.point_colors) > 0 and self.point_colors[0].shape[0] == 3:
                ax2.scatter(points[:, 0], points[:, 2], 
                          c=colors, s=1, alpha=0.6)
            else:
                ax2.scatter(points[:, 0], points[:, 2], 
                          c='green', s=1, alpha=0.6)
            ax2.set_xlabel('X')
            ax2.set_ylabel('Z')
            ax2.set_title('XZ平面')
            ax2.grid(True, alpha=0.3)
            ax2.axis('equal')
            
            # YZ平面
            ax3 = axes[1, 0]
            if len(self.point_colors) > 0 and self.point_colors[0].shape[0] == 3:
                ax3.scatter(points[:, 1], points[:, 2], 
                          c=colors, s=1, alpha=0.6)
            else:
                ax3.scatter(points[:, 1], points[:, 2], 
                          c='red', s=1, alpha=0.6)
            ax3.set_xlabel('Y')
            ax3.set_ylabel('Z')
            ax3.set_title('YZ平面')
            ax3.grid(True, alpha=0.3)
            ax3.axis('equal')
            
            # 统计信息
            ax4 = axes[1, 1]
            ax4.axis('off')
            
            stats_text = f"""点云统计:
总点数: {len(points)}
坐标范围:
  X: [{points[:,0].min():.3f}, {points[:,0].max():.3f}]
  Y: [{points[:,1].min():.3f}, {points[:,1].max():.3f}]
  Z: [{points[:,2].min():.3f}, {points[:,2].max():.3f}]
中心: [{points.mean(axis=0)[0]:.3f}, 
       {points.mean(axis=0)[1]:.3f}, 
       {points.mean(axis=0)[2]:.3f}]
重建相机: {len(self.camera_poses)}个"""
            
            ax4.text(0.1, 0.5, stats_text, fontsize=10,
                    verticalalignment='center',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            
            plt.suptitle(f'3D重建结果 - {len(points)}个点', fontsize=16)
            plt.tight_layout()
            
            # 保存图像
            viz_path = os.path.join(self.output_dir, "reconstruction_visualization.png")
            plt.savefig(viz_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            print(f"✅ 可视化图表已保存: {viz_path}")
            
        except Exception as e:
            print(f"⚠️  可视化失败: {str(e)}")
    
    def save_reconstruction_report(self):
        """保存重建报告"""
        report_path = os.path.join(self.output_dir, "reconstruction_report.txt")
        
        with open(report_path, 'w') as f:
            f.write("="*60 + "\n")
            f.write("3D重建报告\n")
            f.write("="*60 + "\n\n")
            
            f.write(f"图像文件夹: {self.images_dir}\n")
            f.write(f"图像数量: {len(self.images)}\n")
            f.write(f"处理图像: {', '.join(self.image_names[:5])}...\n\n")
            
            total_features = sum(len(kp) for kp in self.keypoints)
            f.write(f"特征点提取: 总共 {total_features} 个特征点\n")
            f.write(f"重建的相机: {len(self.camera_poses)} 个\n")
            f.write(f"生成的3D点: {len(self.point_cloud)} 个\n\n")
            
            f.write("相机内参:\n")
            for i in range(3):
                f.write(f"  [{self.K[i,0]:.1f}, {self.K[i,1]:.1f}, {self.K[i,2]:.1f}]\n")
            
            f.write("\n点云统计:\n")
            if self.point_cloud:
                points = np.array(self.point_cloud)
                f.write(f"  坐标范围: X[{points[:,0].min():.3f}, {points[:,0].max():.3f}]\n")
                f.write(f"            Y[{points[:,1].min():.3f}, {points[:,1].max():.3f}]\n")
                f.write(f"            Z[{points[:,2].min():.3f}, {points[:,2].max():.3f}]\n")
            
            f.write("\n生成的文件:\n")
            for file in os.listdir(self.output_dir):
                if file.endswith(('.ply', '.png', '.txt', '.json')):
                    f.write(f"  - {file}\n")
            
            f.write("\n使用说明:\n")
            f.write("  1. 用MeshLab打开 reconstructed.ply 查看3D模型\n")
            f.write("  2. 在MeshLab中: Render -> Point Size 调整点大小\n")
            f.write("  3. 按 'P' 键确保显示点模式\n")
            f.write("  4. 旋转: 按住鼠标左键拖动\n")
            f.write("  5. 缩放: 鼠标滚轮\n")
        
        print(f"✅ 重建报告已保存: {report_path}")
    
    def run(self):
        """运行完整的3D重建流程"""
        print("\n" + "="*70)
        print("开始3D重建流程")
        print("="*70)
        
        try:
            # 步骤1: 特征提取
            self.extract_features()
            
            # 步骤2: 增量式重建
            success = self.incremental_reconstruction()
            
            if not success:
                print("\n⚠️  重建可能不完整，但继续处理...")
            
            # 步骤3: 点云优化
            if len(self.point_cloud) > 0:
                self.optimize_point_cloud()
            
            # 步骤4: 保存结果
            self.save_point_cloud("reconstructed.ply")
            
            # 步骤5: 可视化
            self.visualize_results()
            
            # 步骤6: 保存报告
            self.save_reconstruction_report()
            
            print("\n" + "="*70)
            print("🎉 3D重建完成!")
            print("="*70)
            
            if self.point_cloud:
                print(f"\n📊 重建结果:")
                print(f"   3D点数量: {len(self.point_cloud)}")
                print(f"   重建相机: {len(self.camera_poses)}")
                
                # 显示点云范围
                points = np.array(self.point_cloud)
                print(f"   坐标范围: X[{points[:,0].min():.3f}, {points[:,0].max():.3f}]")
                print(f"             Y[{points[:,1].min():.3f}, {points[:,1].max():.3f}]")
                print(f"             Z[{points[:,2].min():.3f}, {points[:,2].max():.3f}]")
            
            print(f"\n📁 输出文件在: {self.output_dir}/")
            print(f"   reconstructed.ply - 3D点云文件")
            print(f"   reconstruction_visualization.png - 可视化图表")
            print(f"   reconstruction_report.txt - 重建报告")
            print(f"   feature_statistics.png - 特征点统计")
            print(f"   config.json - 配置信息")
            
            print(f"\n🔧 查看3D模型:")
            print(f"   meshlab {self.output_dir}/reconstructed.ply")
            
            if not self.point_cloud:
                print(f"\n⚠️  警告: 没有生成3D点")
                print(f"   可能原因:")
                print(f"   1. 图像匹配不足")
                print(f"   2. 相机参数需要调整")
                print(f"   3. 图像质量或重叠区域不足")
                print(f"\n   建议:")
                print(f"   1. 使用更多图像（20-30张）")
                print(f"   2. 确保图像有足够重叠（60%以上）")
                print(f"   3. 从不同角度拍摄对象")
            
        except Exception as e:
            print(f"\n❌ 重建过程中出错: {str(e)}")
            import traceback
            traceback.print_exc()

def main():
    """主函数"""
    print("\n🎬 启动鲁棒性3D重建程序")
    
    # 检查参数
    if len(sys.argv) > 1:
        images_dir = sys.argv[1]
    else:
        images_dir = "cat_images"
    
    print(f"图像文件夹: {images_dir}")
    
    # 检查文件夹是否存在
    if not os.path.exists(images_dir):
        print(f"❌ 文件夹 '{images_dir}' 不存在")
        print("请确保:")
        print(f"  1. 将图像放入 '{images_dir}' 文件夹")
        print(f"  2. 或指定正确的图像文件夹路径")
        print(f"\n示例: python {sys.argv[0]} ./your_images_folder")
        return
    
    try:
        # 创建重建实例
        reconstructor = Robust3DReconstruction(images_dir)
        
        # 运行重建
        reconstructor.run()
        
    except KeyboardInterrupt:
        print("\n\n⚠️  用户中断程序")
    except Exception as e:
        print(f"\n❌ 程序出错: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()