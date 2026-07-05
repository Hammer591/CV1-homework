#!/usr/bin/env python3
# 快速测试：生成一个明显的球体点云

import numpy as np

# 创建一个明显的球体
n = 10000
points = []
for i in range(n):
    theta = np.random.uniform(0, 2*np.pi)
    phi = np.random.uniform(0, np.pi)
    x = 2 * np.sin(phi) * np.cos(theta)
    y = 2 * np.sin(phi) * np.sin(theta)
    z = 2 * np.cos(phi)
    points.append([x, y, z])

# 保存
with open("test_sphere.ply", "w") as f:
    f.write(f"ply\nformat ascii 1.0\nelement vertex {n}\n")
    f.write("property float x\nproperty float y\nproperty float z\n")
    f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
    f.write("end_header\n")
    for x, y, z in points:
        f.write(f"{x:.3f} {y:.3f} {z:.3f} 255 0 0\n")

print("✅ 测试球体已保存为 test_sphere.ply")
print("用MeshLab打开: meshlab test_sphere.ply")