#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
完整3D重建程序 - 从图像到三维点云
适用于cat_images等标准数据集
"""

import cv2
import numpy as np
import os
import glob
import sys
import json
from typing import List, Tuple, Dict, Optional
import matplotlib
# 使用非交互式后端避免Qt冲突
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

class Complete3DReconstruction:
    """完整的3D重建系统"""
    
    def __init__(self, images_dir: str = "cat_images"):
        """
        初始化3D重建系统
        
        Args:
            images_dir: 图像文件夹路径
        """
        print("=" * 70)
        print("完整3D重建系统 v1.0")
        print("=" * 70)
        
        self.images_dir = images_dir
        self.output_dir = "3d_reconstruction_complete"
        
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

        # 全局尺度管理
        self.median_depth = 1.0  # 中位数深度，用于尺度归一化

        # 保存配置
        self.save_config()
    
    def load_images(self) -> Tuple[List[np.ndarray], List[str]]:
        """加载所有图像"""
        # 查找图像文件
        extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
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
        
        # 读取图像（限制数量以提高速度）
        max_images = 60  # 处理前20张图像
        images = []
        image_names = []
        
        print(f"找到 {len(image_files)} 张图像，处理前 {max_images} 张...")
        
        for i, img_path in enumerate(image_files[:max_images]):
            # 读取为彩色图像
            img = cv2.imread(img_path)
            
            if img is not None:
                # 调整大小以加快处理
                h, w = img.shape[:2]
                if w > 800:
                    scale = 800.0 / w
                    new_w = 800
                    new_h = int(h * scale)
                    img = cv2.resize(img, (new_w, new_h))
                
                images.append(img)
                image_names.append(os.path.basename(img_path))
                
                print(f"  [{i+1:2d}] {os.path.basename(img_path)} -> {img.shape[1]}x{img.shape[0]}")
            else:
                print(f"  ⚠️  无法读取: {os.path.basename(img_path)}")
        
        return images, image_names
    
    def setup_camera(self):
        """设置相机参数"""
        h, w = self.images[0].shape[:2]
        
        # 相机内参（假设）
        fx = fy = w * 1.2  # 焦距
        cx = w / 2.0       # 主点x
        cy = h / 2.0       # 主点y
        
        self.K = np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1]
        ], dtype=np.float32)
        
        # 畸变系数（假设无畸变）
        self.dist_coeffs = np.zeros(5, dtype=np.float32)
        
        print(f"\n📷 相机参数:")
        print(f"   图像尺寸: {w}x{h}")
        print(f"   焦距: {fx:.1f} 像素")
        print(f"   主点: ({cx:.1f}, {cy:.1f})")
        print(f"   内参矩阵 K:\n{self.K}")
    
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
        
        # 使用SIFT特征检测器
        print("🔍 使用SIFT提取特征点...")
        try:
            sift = cv2.SIFT_create(nfeatures=15000, contrastThreshold=0.03, edgeThreshold=8)  # 大幅增加特征点，降低对比度阈值
        except:
            # 如果SIFT不可用，使用ORB
            print("⚠️  SIFT不可用，使用ORB")
            sift = cv2.ORB_create(nfeatures=15000)
        
        total_features = 0
        
        for i, img in enumerate(self.images):
            # 转换为灰度图
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # 检测关键点和计算描述子
            kp, desc = sift.detectAndCompute(gray, None)
            
            if desc is None:
                desc = np.array([])
            
            self.keypoints.append(kp)
            self.descriptors.append(desc)
            total_features += len(kp)
            
            # 每5张图像输出一次进度
            if (i + 1) % 5 == 0 or i == len(self.images) - 1:
                print(f"   图像 {i+1:2d}/{len(self.images)}: {len(kp):4d} 个特征点")
        
        print(f"✅ 总共提取 {total_features} 个特征点")
        
        # 可视化特征点
        self.visualize_features()
    
    def visualize_features(self):
        """可视化特征点"""
        if len(self.images) == 0 or len(self.keypoints) == 0:
            return
        
        print("🎨 创建特征点可视化...")
        
        # 可视化前3张图像的特征点
        for i in range(min(3, len(self.images))):
            img_with_kp = self.images[i].copy()
            
            # 只绘制前100个特征点
            kp_to_draw = self.keypoints[i][:100]
            img_with_kp = cv2.drawKeypoints(
                img_with_kp, kp_to_draw, None,
                flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
                color=(0, 255, 0)  # 绿色
            )
            
            # 保存图像
            output_path = os.path.join(self.output_dir, f"features_image_{i+1}.jpg")
            cv2.imwrite(output_path, img_with_kp)
            print(f"   特征点图 {i+1}: {output_path}")
    
    def match_features(self, idx1: int, idx2: int) -> Tuple[List, np.ndarray, np.ndarray]:
        """匹配两幅图像的特征点"""
        desc1 = self.descriptors[idx1]
        desc2 = self.descriptors[idx2]
        
        if desc1.shape[0] == 0 or desc2.shape[0] == 0:
            return [], np.array([]), np.array([])
        
        # 使用FLANN匹配器（对SIFT效果更好）
        if desc1.dtype == np.float32:
            # SIFT描述子
            FLANN_INDEX_KDTREE = 1
            index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
            search_params = dict(checks=50)
            flann = cv2.FlannBasedMatcher(index_params, search_params)
            matches = flann.knnMatch(desc1, desc2, k=2)
            
            # Lowe's ratio test - 放宽阈值以获得更多匹配点
            good_matches = []
            for m, n in matches:
                if m.distance < 0.8 * n.distance:  # 从0.75进一步放宽到0.8
                    good_matches.append(m)
        else:
            # ORB描述子
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            matches = bf.match(desc1, desc2)
            matches = sorted(matches, key=lambda x: x.distance)
            good_matches = matches[:300]  # 增加到300个
        
        # 获取匹配点坐标
        pts1 = np.float32([self.keypoints[idx1][m.queryIdx].pt for m in good_matches])
        pts2 = np.float32([self.keypoints[idx2][m.trainIdx].pt for m in good_matches])
        
        return good_matches, pts1, pts2
    
    def find_initial_pair(self) -> Tuple[int, int]:
        """找到最佳的初始图像对"""
        print("\n🔎 寻找最佳初始图像对...")
        
        best_pair = (0, 1)
        best_matches = 0
        
        # 测试前几对图像
        test_range = min(5, len(self.images))
        
        for i in range(test_range - 1):
            for j in range(i + 1, min(i + 3, len(self.images))):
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
        
        # 可视化匹配
        self.visualize_matches(idx1, idx2, matches)
        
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
        
        # 处理mask_pose（OpenCV有时返回255而不是1）
        if mask_pose is None:
            mask_pose = np.ones((len(pts1_inliers), 1), dtype=np.uint8)
        elif np.any(mask_pose > 1):
            mask_pose = (mask_pose > 0).astype(np.uint8)
        
        inliers_pose = np.sum(mask_pose)
        print(f"   位姿恢复内点: {inliers_pose}/{len(pts1_inliers)}")

        # 保存原始平移向量，不进行归一化
        # OpenCV的recoverPose返回的平移向量已经包含了相对尺度信息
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
        print(f"   旋转矩阵 R:\n{R}")
        print(f"   平移向量 t: {t.flatten()}")
        
        return True
    
    def visualize_matches(self, idx1: int, idx2: int, matches: List):
        """可视化匹配点"""
        if len(matches) < 10:
            return
        
        print("🎨 创建匹配可视化...")
        
        # 只绘制前50个匹配
        matches_to_draw = matches[:50]
        
        img_matches = cv2.drawMatches(
            self.images[idx1], self.keypoints[idx1],
            self.images[idx2], self.keypoints[idx2],
            matches_to_draw, None,
            flags=cv2.DRAW_MATCHES_FLAGS_NOT_DRAW_SINGLE_POINTS,
            matchColor=(0, 255, 0),  # 绿色
            singlePointColor=(255, 0, 0)  # 蓝色
        )
        
        # 保存图像
        output_path = os.path.join(self.output_dir, f"matches_{idx1+1}_{idx2+1}.jpg")
        cv2.imwrite(output_path, img_matches)
        print(f"   匹配图: {output_path}")
    
    def triangulate_initial_points(self, idx1: int, idx2: int):
        """三角测量初始3D点"""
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
        
        # 筛选有效点（在两个相机前方）
        valid_points = []
        valid_colors = []
        
        for i, pt_3d in enumerate(points_3d):
            # 计算在相机坐标系中的深度
            depth1 = R1 @ pt_3d + t1.ravel()
            depth2 = R2 @ pt_3d + t2.ravel()

            # 检查深度是否为正（更宽松的阈值）
            if depth1[2] > 0.0001 and depth2[2] > 0.0001:  # 从0.001进一步降低到0.0001
                # 检查视差角（确保两条视线有足够的夹角）
                ray1 = pt_3d if idx1 == 0 else (R1.T @ (pt_3d - t1.flatten()))
                ray2 = pt_3d if idx2 == 0 else (R2.T @ (pt_3d - t2.flatten()))

                # 归一化射线
                ray1_norm = ray1 / (np.linalg.norm(ray1) + 1e-8)
                ray2_norm = ray2 / (np.linalg.norm(ray2) + 1e-8)

                # 计算夹角
                cos_angle = np.dot(ray1_norm, ray2_norm)
                angle = np.arccos(np.clip(cos_angle, -1, 1))

                # 只保留夹角大于0.3度的点（从0.5度降低到0.3度）
                if angle > np.deg2rad(0.3):
                    valid_points.append(pt_3d)

                    # 获取颜色（从第一个图像）
                    x, y = int(pts1[i][0]), int(pts1[i][1])
                    if 0 <= x < self.images[idx1].shape[1] and 0 <= y < self.images[idx1].shape[0]:
                        color = self.images[idx1][y, x]
                    else:
                        color = [255, 255, 255]  # 白色

                    valid_colors.append(color)
        
        if len(valid_points) == 0:
            print("❌ 没有有效的3D点")
            return
        
        # 保存点云
        self.point_cloud.extend(valid_points)
        self.point_colors.extend(valid_colors)
        
        print(f"✅ 生成 {len(valid_points)} 个3D点")
        print(f"   深度范围: [{np.array(valid_points)[:,2].min():.2f}, "
              f"{np.array(valid_points)[:,2].max():.2f}]")
    
    def incremental_reconstruction(self):
        """增量式重建"""
        print("\n" + "="*60)
        print("步骤3: 增量式重建")
        print("="*60)
        
        # 找到最佳初始对
        idx1, idx2 = self.find_initial_pair()
        
        # 估计初始位姿
        if not self.estimate_initial_pose(idx1, idx2):
            print("❌ 初始位姿估计失败")
            return False
        
        # 初始三角测量
        self.triangulate_initial_points(idx1, idx2)
        
        print(f"\n🔄 增量添加图像...")
        
        # 尝试添加其他图像
        for new_idx in range(len(self.images)):
            if new_idx in [idx1, idx2]:
                continue
            
            print(f"\n   尝试添加图像 {new_idx+1}...")
            
            # 找到与已重建图像匹配最好的图像
            best_match = None
            best_matches = 0
            
            for cam_idx in self.camera_poses.keys():
                matches, _, _ = self.match_features(cam_idx, new_idx)
                if len(matches) > best_matches:
                    best_matches = len(matches)
                    best_match = cam_idx
            
            if best_match is None or best_matches < 20:
                print(f"    匹配点不足: {best_matches}，跳过")
                continue
            
            print(f"    与图像 {best_match+1} 匹配 ({best_matches} 个匹配点)")
            
            # 估计新位姿
            success = self.add_new_camera(best_match, new_idx)
            
            if success:
                print(f"    ✅ 成功添加图像 {new_idx+1}")
                print(f"      当前点云: {len(self.point_cloud)} 点")
            else:
                print(f"    ❌ 添加失败")
        
        return True
    
    def add_new_camera(self, ref_idx: int, new_idx: int) -> bool:
        """添加新相机 - 优先使用PnP方法"""
        # 匹配特征点
        matches, pts_ref, pts_new = self.match_features(ref_idx, new_idx)

        if len(pts_ref) < 20:
            return False

        # 尝试使用PnP方法（如果已有足够的3D点）
        if len(self.point_cloud) > 100:
            pnp_success = self.add_camera_pnp(ref_idx, new_idx, matches, pts_ref, pts_new)
            if pnp_success:
                return True

        # 回退到本质矩阵方法
        return self.add_camera_essential(ref_idx, new_idx, pts_ref, pts_new)

    def add_camera_pnp(self, ref_idx: int, new_idx: int, matches: List,
                       pts_ref: np.ndarray, pts_new: np.ndarray) -> bool:
        """使用PnP方法添加新相机（更准确）"""
        # 寻找2D-3D对应关系
        pts_3d = []
        pts_2d = []

        # 遍历所有匹配点，寻找对应的3D点
        for i, (pt_ref, pt_new) in enumerate(zip(pts_ref, pts_new)):
            # 在参考图像中寻找附近的3D投影点
            best_3d_idx = -1
            best_dist = 10.0  # 像素阈值

            # 获取参考相机位姿
            pose_ref = self.camera_poses[ref_idx]
            R_ref = pose_ref['R']
            t_ref = pose_ref['t']
            P_ref = self.K @ np.hstack([R_ref, t_ref])

            # 在现有点云中搜索匹配的3D点
            for j, pt_3d in enumerate(self.point_cloud):
                # 将3D点投影到参考图像
                pt_3d_h = np.append(pt_3d, 1.0)
                pt_2d_proj = P_ref @ pt_3d_h
                pt_2d_proj = pt_2d_proj[:2] / (pt_2d_proj[2] + 1e-8)

                # 计算距离
                dist = np.linalg.norm(pt_ref - pt_2d_proj)

                if dist < best_dist:
                    best_dist = dist
                    best_3d_idx = j

            # 如果找到匹配的3D点
            if best_3d_idx >= 0:
                pts_3d.append(self.point_cloud[best_3d_idx])
                pts_2d.append(pt_new)

        if len(pts_3d) < 10:
            print(f"      ⚠️  PnP: 2D-3D对应点不足 ({len(pts_3d)})")
            return False

        pts_3d = np.array(pts_3d, dtype=np.float32)
        pts_2d = np.array(pts_2d, dtype=np.float32)

        # 使用PnP求解相机位姿
        success, rvec, t_vec, inliers = cv2.solvePnPRansac(
            pts_3d, pts_2d, self.K, self.dist_coeffs,
            iterationsCount=1000,
            reprojectionError=3.0,
            confidence=0.99
        )

        if not success or len(inliers) < 8:
            print(f"      ⚠️  PnP失败或内点不足")
            return False

        # 将旋转向量转换为旋转矩阵
        R_new, _ = cv2.Rodrigues(rvec)

        # 保存新相机位姿
        self.camera_poses[new_idx] = {
            'R': R_new.astype(np.float32),
            't': t_vec.astype(np.float32),
            'inliers': len(inliers)
        }

        print(f"      ✅ PnP成功: {len(inliers)} 个内点")

        # 三角测量新点
        self.triangulate_new_points(ref_idx, new_idx, pts_ref, pts_new, mask=None)

        return True

    def add_camera_essential(self, ref_idx: int, new_idx: int,
                            pts_ref: np.ndarray, pts_new: np.ndarray) -> bool:
        """使用本质矩阵方法添加新相机（回退方案）"""
        # 获取参考相机位姿
        pose_ref = self.camera_poses[ref_idx]
        R_ref = pose_ref['R']
        t_ref = pose_ref['t']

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

        # 计算新相机在世界坐标系中的位姿
        R_new = R_rel @ R_ref

        # 【极简修复】直接使用固定基线，避免尺度漂移
        # 所有相机使用相同的基线长度0.1
        baseline_scale = 0.1
        t_rel_scaled = t_rel * baseline_scale

        t_new = R_rel @ t_ref + t_rel_scaled

        # 保存新相机位姿
        self.camera_poses[new_idx] = {
            'R': R_new.astype(np.float32),
            't': t_new.astype(np.float32),
            'inliers': np.sum(mask_pose)
        }

        print(f"      ⚠️  使用本质矩阵方法")

        # 三角测量新点
        # 注意：pts_ref_inliers和pts_new_inliers已经是过滤后的点，不需要再传mask
        self.triangulate_new_points(ref_idx, new_idx, pts_ref_inliers, pts_new_inliers, mask=None)

        return True

    def estimate_baseline(self, ref_idx: int, new_idx: int, pts_ref: np.ndarray) -> float:
        """估计相机的基线长度（尺度）- 极简修复版本"""
        # 使用固定的小基线，确保尺度一致性

        # 【极简修复】直接返回固定小基线
        # 这个值需要足够小以避免尺度膨胀，但也要足够大以产生视差
        return 0.1
    
    def triangulate_new_points(self, idx1: int, idx2: int,
                              pts1: np.ndarray, pts2: np.ndarray,
                              mask: np.ndarray = None):
        """三角测量新点"""
        if len(pts1) < 8:
            return

        # 获取相机位姿
        pose1 = self.camera_poses[idx1]
        pose2 = self.camera_poses[idx2]

        R1 = pose1['R']
        t1 = pose1['t']
        R2 = pose2['R']
        t2 = pose2['t']

        # 如果提供了mask且长度匹配，只使用内点
        # 但要注意：如果pts1/pts2已经是过滤后的，就不要再过滤了
        if mask is not None and len(mask) != len(pts1):
            # mask长度不匹配，说明pts已经是过滤后的，直接使用
            pass
        elif mask is not None and len(mask) == len(pts1):
            # mask长度匹配，需要过滤
            pts1 = pts1[mask.ravel() == 1]
            pts2 = pts2[mask.ravel() == 1]

        if len(pts1) < 8:
            print(f"      ⚠️  过滤后点数不足: {len(pts1)}")
            return
        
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
            # 计算在相机坐标系中的深度
            depth1 = R1 @ pt_3d + t1.ravel()
            depth2 = R2 @ pt_3d + t2.ravel()

            # 检查深度是否为正（更宽松的阈值）
            if depth1[2] > 0.0001 and depth2[2] > 0.0001:  # 从0.001降低到0.0001
                # 检查视差角（确保两条视线有足够的夹角）
                try:
                    ray1 = pt_3d if idx1 == 0 else (R1.T @ (pt_3d - t1.flatten()))
                    ray2 = pt_3d if idx2 == 0 else (R2.T @ (pt_3d - t2.flatten()))

                    # 归一化射线
                    ray1_norm = ray1 / (np.linalg.norm(ray1) + 1e-8)
                    ray2_norm = ray2 / (np.linalg.norm(ray2) + 1e-8)

                    # 计算夹角
                    cos_angle = np.dot(ray1_norm, ray2_norm)
                    angle = np.arccos(np.clip(cos_angle, -1, 1))

                    # 只保留夹角大于0.3度的点（从0.5度降低到0.3度）
                    if angle > np.deg2rad(0.3):
                        valid_points.append(pt_3d)

                        # 获取颜色
                        x, y = int(pts1[i][0]), int(pts1[i][1])
                        if 0 <= x < self.images[idx1].shape[1] and 0 <= y < self.images[idx1].shape[0]:
                            color = self.images[idx1][y, x]
                        else:
                            color = [255, 255, 255]

                        valid_colors.append(color)
                except:
                    # 如果角度计算失败，仍然保留点
                    valid_points.append(pt_3d)

                    x, y = int(pts1[i][0]), int(pts1[i][1])
                    if 0 <= x < self.images[idx1].shape[1] and 0 <= y < self.images[idx1].shape[0]:
                        color = self.images[idx1][y, x]
                    else:
                        color = [255, 255, 255]

                    valid_colors.append(color)
        
        if valid_points:
            old_count = len(self.point_cloud)
            self.point_cloud.extend(valid_points)
            self.point_colors.extend(valid_colors)
            new_count = len(self.point_cloud)
            print(f"      ✅ 新增 {new_count - old_count} 个3D点")
        else:
            print(f"      ⚠️  没有生成新的3D点")
    
    def optimize_point_cloud(self):
        """优化点云"""
        print("\n" + "="*60)
        print("步骤4: 点云优化")
        print("="*60)
        
        if len(self.point_cloud) == 0:
            print("❌ 点云为空，无法优化")
            return
        
        print(f"优化前: {len(self.point_cloud)} 个点")
        
        # 转换为numpy数组
        points = np.array(self.point_cloud)
        colors = np.array(self.point_colors)
        
        # 1. 移除离群点和重复点（优化版本）
        from scipy.spatial import KDTree

        if len(points) > 1000:
            tree = KDTree(points)

            # 移除离群点
            distances = []
            for i, point in enumerate(points):
                d, _ = tree.query(point, k=6)
                distances.append(np.mean(d[1:]))

            distances = np.array(distances)
            mean_dist = np.mean(distances)
            std_dist = np.std(distances)

            # 【修复】使用更严格的阈值（2.5倍标准差）来改善分布均匀性
            inlier_mask = distances < (mean_dist + 2.5 * std_dist)

            # 移除重复点
            tree_inliers = KDTree(points[inlier_mask])
            pairs = tree_inliers.query_pairs(0.01)

            to_keep = set(np.where(inlier_mask)[0])
            for i, j in pairs:
                real_i = np.where(inlier_mask)[0][i]
                real_j = np.where(inlier_mask)[0][j]
                if real_i in to_keep and real_j in to_keep:
                    to_keep.remove(real_j)

            indices = sorted(to_keep)
            points = points[indices]
            colors = colors[indices] if len(colors) > 0 else colors

            print(f"   移除 {len(self.point_cloud) - len(points)} 个离群/重复点")

        # 1.5 移除背景离群点（基于颜色和深度）
        if len(colors) > 0 and len(points) > 100:
            points_before = len(points)

            # 转换颜色为numpy数组
            colors_array = np.array(colors)

            # 计算深度（Z坐标）
            depths = points[:, 2]

            # 计算颜色的亮度（深蓝色点通常亮度低）
            if colors_array.dtype == np.uint8:
                # OpenCV格式BGR
                brightness = colors_array[:, 0].astype(float) * 0.114 + \
                           colors_array[:, 1].astype(float) * 0.587 + \
                           colors_array[:, 2].astype(float) * 0.299
            else:
                brightness = np.mean(colors_array, axis=1)

            # 【关键过滤】移除深色背景点
            # 条件1: 亮度低（深色）
            # 条件2: 蓝色通道高（深蓝色）
            # 条件3: 深度异常（太远或太近）
            color_mask = (brightness > 50)  # 移除暗点
            if colors_array.dtype == np.uint8:
                # BGR格式，蓝色通道是索引2
                blue_mask = (colors_array[:, 2] < 200)  # 移除过蓝的点
                color_mask = color_mask & blue_mask

            # 深度过滤：移除过远或过近的点
            depth_median = np.median(depths)
            depth_std = np.std(depths)
            depth_mask = (depths < depth_median + 2 * depth_std) & \
                         (depths > depth_median - 2 * depth_std)

            # 组合过滤条件
            combined_mask = color_mask & depth_mask

            # 应用过滤
            points = points[combined_mask]
            colors = colors[combined_mask]

            removed_bg = points_before - len(points)
            if removed_bg > 0:
                print(f"   移除 {removed_bg} 个背景/深色离群点")

        # 2. 居中并缩放
        center = points.mean(axis=0)
        points_centered = points - center
        
        max_range = np.max(np.abs(points_centered))
        if max_range > 0:
            scale = 5.0 / max_range  # 缩放到±5单位范围内
            points_scaled = points_centered * scale
        else:
            points_scaled = points_centered
        
        print(f"   点云中心: [{center[0]:.3f}, {center[1]:.3f}, {center[2]:.3f}]")
        print(f"   缩放因子: {scale if max_range > 0 else 1.0:.3f}")
        
        # 更新点云
        self.point_cloud = list(points_scaled)
        self.point_colors = list(colors)
        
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
                    if len(color) == 3:
                        b, g, r = color  # OpenCV使用BGR，PLY使用RGB
                    else:
                        r = g = b = 128
                else:
                    r = g = b = 128
                
                f.write(f"{x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)}\n")
        
        print(f"✅ 点云已保存")
        
        # 创建快速查看版本（如果点数太多）
        if len(self.point_cloud) > 5000:
            quick_path = os.path.join(self.output_dir, "quick_view.ply")
            
            # 随机采样5000个点
            indices = np.random.choice(len(self.point_cloud), 
                                      min(5000, len(self.point_cloud)), 
                                      replace=False)
            
            with open(quick_path, 'w') as f:
                f.write("ply\n")
                f.write("format ascii 1.0\n")
                f.write(f"element vertex {len(indices)}\n")
                f.write("property float x\n")
                f.write("property float y\n")
                f.write("property float z\n")
                f.write("property uchar red\n")
                f.write("property uchar green\n")
                f.write("property uchar blue\n")
                f.write("end_header\n")
                
                for idx in indices:
                    x, y, z = self.point_cloud[idx]
                    if idx < len(self.point_colors):
                        color = self.point_colors[idx]
                        if len(color) == 3:
                            b, g, r = color
                        else:
                            r = g = b = 128
                    else:
                        r = g = b = 128
                    
                    f.write(f"{x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)}\n")
            
            print(f"✅ 快速查看版本已保存: {quick_path} (5000点)")
    
    def visualize_results(self):
        """可视化重建结果"""
        print("\n" + "="*60)
        print("步骤5: 结果可视化")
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
                colors = np.array(self.point_colors) / 255.0
                scatter1 = ax1.scatter(points[:, 0], points[:, 1], 
                                      c=colors, s=1, alpha=0.6)
            else:
                scatter1 = ax1.scatter(points[:, 0], points[:, 1], 
                                      c='blue', s=1, alpha=0.6)
            ax1.set_xlabel('X')
            ax1.set_ylabel('Y')
            ax1.set_title('XY平面')
            ax1.grid(True, alpha=0.3)
            ax1.axis('equal')
            
            # XZ平面
            ax2 = axes[0, 1]
            if len(self.point_colors) > 0:
                scatter2 = ax2.scatter(points[:, 0], points[:, 2], 
                                      c=colors, s=1, alpha=0.6)
            else:
                scatter2 = ax2.scatter(points[:, 0], points[:, 2], 
                                      c='green', s=1, alpha=0.6)
            ax2.set_xlabel('X')
            ax2.set_ylabel('Z')
            ax2.set_title('XZ平面')
            ax2.grid(True, alpha=0.3)
            ax2.axis('equal')
            
            # YZ平面
            ax3 = axes[1, 0]
            if len(self.point_colors) > 0:
                scatter3 = ax3.scatter(points[:, 1], points[:, 2], 
                                      c=colors, s=1, alpha=0.6)
            else:
                scatter3 = ax3.scatter(points[:, 1], points[:, 2], 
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
            
            f.write(f"特征点提取: 总共 {sum(len(kp) for kp in self.keypoints)} 个特征点\n")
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
                if file.endswith(('.ply', '.jpg', '.png', '.txt', '.json')):
                    f.write(f"  - {file}\n")
            
            f.write("\n使用说明:\n")
            f.write("  1. 用MeshLab打开 reconstructed.ply 查看3D模型\n")
            f.write("  2. 在MeshLab中: Render -> Point Size 调整点大小\n")
            f.write("  3. 按 'P' 键确保显示点模式\n")
        
        print(f"✅ 重建报告已保存: {report_path}")

    def evaluate_reconstruction_quality(self):
        """评估重建质量 - 计算常见性能指标"""
        print("\n" + "="*60)
        print("重建质量评估")
        print("="*60)

        if len(self.point_cloud) == 0:
            print("❌ 点云为空，无法评估")
            return

        points = np.array(self.point_cloud)
        metrics = {}

        # 1. 点云密度指标
        print("\n📊 点云密度指标:")
        bbox_volume = np.ptp(points, axis=0).prod() + 1e-8
        point_density = len(points) / bbox_volume
        metrics['point_density'] = point_density
        print(f"   点云密度: {point_density:.2f} 点/单位³")

        # 2. 点云分布指标
        print("\n📐 点云分布指标:")
        center = points.mean(axis=0)
        std = points.std(axis=0)
        metrics['center'] = center
        metrics['std'] = std

        print(f"   中心位置: [{center[0]:.3f}, {center[1]:.3f}, {center[2]:.3f}]")
        print(f"   标准差: [{std[0]:.3f}, {std[1]:.3f}, {std[2]:.3f}]")

        # 计算分布均匀性 (使用变异系数)
        cv = std / (np.abs(center) + 1e-8)
        avg_cv = np.mean(cv)
        metrics['coefficient_of_variation'] = avg_cv
        print(f"   变异系数: {avg_cv:.3f} (越小越均匀)")

        # 3. 点云范围指标
        print("\n📏 点云范围指标:")
        ranges = np.ptp(points, axis=0)
        metrics['ranges'] = ranges
        print(f"   X范围: {ranges[0]:.3f}")
        print(f"   Y范围: {ranges[1]:.3f}")
        print(f"   Z范围: {ranges[2]:.3f}")
        print(f"   对角线长度: {np.linalg.norm(ranges):.3f}")

        # 4. 重投影误差估计
        print("\n🎯 重投影误差估计:")
        reprojection_errors = self.compute_reprojection_errors_sample()
        if reprojection_errors:
            mean_error = np.mean(reprojection_errors)
            median_error = np.median(reprojection_errors)
            max_error = np.max(reprojection_errors)
            metrics['mean_reprojection_error'] = mean_error
            metrics['median_reprojection_error'] = median_error
            metrics['max_reprojection_error'] = max_error

            print(f"   平均误差: {mean_error:.3f} 像素")
            print(f"   中位数误差: {median_error:.3f} 像素")
            print(f"   最大误差: {max_error:.3f} 像素")

            # 评估质量等级
            if mean_error < 1.0:
                quality = "优秀 ⭐⭐⭐⭐⭐"
            elif mean_error < 2.0:
                quality = "良好 ⭐⭐⭐⭐"
            elif mean_error < 5.0:
                quality = "中等 ⭐⭐⭐"
            else:
                quality = "较差 ⭐⭐"
            print(f"   质量等级: {quality}")

        # 5. 相机轨迹指标
        print("\n📷 相机轨迹指标:")
        if len(self.camera_poses) > 1:
            trajectory_length = self.compute_camera_trajectory_length()
            metrics['trajectory_length'] = trajectory_length
            print(f"   轨迹总长度: {trajectory_length:.3f}")

            avg_baseline = trajectory_length / (len(self.camera_poses) - 1)
            metrics['avg_baseline'] = avg_baseline
            print(f"   平均基线长度: {avg_baseline:.3f}")

        # 6. 特征匹配统计
        print("\n🔗 特征匹配统计:")
        total_features = sum(len(kp) for kp in self.keypoints)
        avg_features = total_features / len(self.keypoints)
        metrics['total_features'] = total_features
        metrics['avg_features_per_image'] = avg_features
        print(f"   总特征点数: {total_features}")
        print(f"   平均每图特征点: {avg_features:.0f}")

        # 计算平均内点率
        inlier_ratios = []
        for cam_idx, pose in self.camera_poses.items():
            if 'inliers' in pose:
                inlier_ratios.append(pose['inliers'])

        if inlier_ratios:
            avg_inliers = np.mean(inlier_ratios)
            metrics['avg_inliers'] = avg_inliers
            print(f"   平均内点数: {avg_inliers:.0f}")

        # 7. 综合评分
        print("\n⭐ 综合评分:")
        score = self.compute_quality_score(metrics)
        metrics['overall_score'] = score
        print(f"   总分: {score:.1f}/100")

        # 保存评估结果
        self.save_evaluation_metrics(metrics)

        return metrics

    def compute_reprojection_errors_sample(self, sample_size=100):
        """计算样本点的重投影误差"""
        if len(self.point_cloud) == 0 or len(self.camera_poses) == 0:
            return []

        errors = []

        # 随机采样一些3D点
        sample_indices = np.random.choice(
            min(len(self.point_cloud), sample_size),
            size=min(len(self.point_cloud), sample_size),
            replace=False
        )

        for idx in sample_indices:
            pt_3d = self.point_cloud[idx]

            # 对每个相机计算重投影误差
            for cam_idx, pose in self.camera_poses.items():
                try:
                    # 投影矩阵
                    P = self.K @ np.hstack([pose['R'], pose['t']])

                    # 将3D点投影到2D
                    pt_3d_h = np.append(pt_3d, 1.0)
                    pt_2d_proj = P @ pt_3d_h
                    pt_2d_proj = pt_2d_proj[:2] / (pt_2d_proj[2] + 1e-8)

                    # 检查投影点是否在图像范围内
                    h, w = self.images[cam_idx].shape[:2]
                    x, y = pt_2d_proj

                    if 0 <= x < w and 0 <= y < h:
                        # 找到最近的特征点作为观测值
                        if len(self.keypoints[cam_idx]) > 0:
                            kp_coords = np.array([kp.pt for kp in self.keypoints[cam_idx]])
                            distances = np.linalg.norm(kp_coords - pt_2d_proj, axis=1)
                            min_dist = np.min(distances)

                            # 只使用合理的匹配
                            if min_dist < 50:  # 50像素阈值
                                errors.append(min_dist)

                except Exception as e:
                    continue

        return errors

    def compute_camera_trajectory_length(self):
        """计算相机轨迹总长度"""
        if len(self.camera_poses) < 2:
            return 0.0

        # 按添加顺序排序相机
        cam_indices = sorted(self.camera_poses.keys())
        total_length = 0.0

        for i in range(len(cam_indices) - 1):
            idx1, idx2 = cam_indices[i], cam_indices[i + 1]

            t1 = self.camera_poses[idx1]['t'].flatten()
            t2 = self.camera_poses[idx2]['t'].flatten()

            distance = np.linalg.norm(t2 - t1)
            total_length += distance

        return total_length

    def compute_quality_score(self, metrics):
        """计算综合质量评分 (0-100)"""
        score = 0.0

        # 1. 重投影误差 (40分)
        if 'mean_reprojection_error' in metrics:
            error = metrics['mean_reprojection_error']
            if error < 1.0:
                score += 40
            elif error < 2.0:
                score += 35
            elif error < 5.0:
                score += 25
            elif error < 10.0:
                score += 15
            else:
                score += 5

        # 2. 点云密度 (20分)
        if 'point_density' in metrics:
            density = metrics['point_density']
            if density > 100:
                score += 20
            elif density > 50:
                score += 15
            elif density > 10:
                score += 10
            elif density > 1:
                score += 5

        # 3. 点云数量 (20分)
        num_points = len(self.point_cloud)
        if num_points > 10000:
            score += 20
        elif num_points > 5000:
            score += 15
        elif num_points > 1000:
            score += 10
        elif num_points > 500:
            score += 5

        # 4. 相机数量 (10分)
        num_cameras = len(self.camera_poses)
        if num_cameras > 30:
            score += 10
        elif num_cameras > 20:
            score += 8
        elif num_cameras > 10:
            score += 5
        elif num_cameras > 5:
            score += 3

        # 5. 分布均匀性 (10分)
        if 'coefficient_of_variation' in metrics:
            cv = metrics['coefficient_of_variation']
            if cv < 0.5:
                score += 10
            elif cv < 1.0:
                score += 7
            elif cv < 2.0:
                score += 4

        return min(score, 100.0)

    def save_evaluation_metrics(self, metrics):
        """保存评估指标到文件"""
        import json

        # 转换numpy类型为Python类型
        def convert_to_serializable(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.integer, np.floating)):
                return float(obj)
            return obj

        metrics_serializable = {
            k: convert_to_serializable(v) for k, v in metrics.items()
        }

        metrics_path = os.path.join(self.output_dir, "evaluation_metrics.json")
        with open(metrics_path, 'w') as f:
            json.dump(metrics_serializable, f, indent=2)

        print(f"\n✅ 评估指标已保存: {metrics_path}")

    def run(self):
        """运行完整的3D重建流程"""
        print("\n" + "="*70)
        print("开始完整3D重建流程")
        print("="*70)
        
        try:
            # 步骤1: 特征提取
            self.extract_features()
            
            # 步骤2: 增量式重建
            success = self.incremental_reconstruction()
            
            if not success:
                print("\n⚠️  重建可能不完整")
            
            # 步骤3: 点云优化
            self.optimize_point_cloud()
            
            # 步骤4: 保存结果
            self.save_point_cloud("reconstructed.ply")
            
            # 步骤5: 可视化
            self.visualize_results()
            
            # 步骤6: 保存报告
            self.save_reconstruction_report()

            # 步骤7: 评估重建质量
            self.evaluate_reconstruction_quality()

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
            print(f"   quick_view.ply - 快速查看版本")
            print(f"   reconstruction_visualization.png - 可视化图表")
            print(f"   reconstruction_report.txt - 重建报告")
            print(f"   features_image_*.jpg - 特征点图")
            print(f"   matches_*.jpg - 匹配点图")
            print(f"   config.json - 配置信息")
            
            print(f"\n🔧 查看3D模型:")
            print(f"   meshlab {self.output_dir}/reconstructed.ply")
            
            print(f"\n💡 MeshLab使用技巧:")
            print(f"   1. 菜单: Render -> Point Size -> 设置为 5.0")
            print(f"   2. 按 'P' 键确保显示点模式")
            print(f"   3. 旋转: 按住鼠标左键拖动")
            print(f"   4. 缩放: 鼠标滚轮")
            
            if not self.point_cloud:
                print(f"\n⚠️  警告: 没有生成3D点")
                print(f"   可能原因:")
                print(f"   1. 图像匹配不足")
                print(f"   2. 相机参数需要调整")
                print(f"   3. 图像质量或重叠区域不足")
            
        except Exception as e:
            print(f"\n❌ 重建过程中出错: {str(e)}")
            import traceback
            traceback.print_exc()

def main():
    """主函数"""
    print("\n🎬 启动完整3D重建程序")
    
    # 检查参数
    if len(sys.argv) > 1:
        images_dir = sys.argv[1]
    else:
        images_dir = "Cat_RGB"
    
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
        reconstructor = Complete3DReconstruction(images_dir)
        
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