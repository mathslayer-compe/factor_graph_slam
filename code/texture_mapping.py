import numpy as np
import cv2
import matplotlib.pyplot as plt
import argparse
import logging
import os
from occupancy_mapping import world_to_grid, build_full_map
from scan_matching import scan_matching

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def load_kinect_data(dataset_idx):
    """
    Load RGB images and timestamps
    Parameters:
        dataset_idx: int, the index of the dataset being plotted
    Returns:
        time stamps for disparity and rgb
    """
    kinect_data = np.load(f"../data/Kinect{dataset_idx}.npz")
    disp_stamps = kinect_data["disparity_time_stamps"]
    rgb_stamps = kinect_data["rgb_time_stamps"]
    return {
        'disp_stamps': disp_stamps,
        'rgb_stamps': rgb_stamps
    }

def load_rgb_image(dataset_idx, idx):
    """
    Load RGB image by index
    Parameters:
        dataset_idx: int, the index of the dataset being plotted
        idx: int, index of RGB image that is being loaded
    Returns:
        img: numpy array of shape (H, W, 3), dtype uint8, containing the RGB image in RGB channel order  
    """
    filename = f"../data/dataRGBD/RGB{dataset_idx}/rgb{dataset_idx}_{idx+1}.png"
    img = cv2.imread(filename)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img

def load_disparity_image(dataset_idx, idx):
    """
    Load disparity image by index
    Parameters:
        dataset_idx: int, the index of the dataset being plotted
        idx: int, index of disparity image that is being loaded
    Returns:
        disp: numpy array of shape (H, W), dtype uint16, containing raw disparity values (not normalized)
    """
    filename = f"../data/dataRGBD/Disparity{dataset_idx}/disparity{dataset_idx}_{idx+1}.png"
    disp = cv2.imread(filename, cv2.IMREAD_UNCHANGED)
    return disp

def disparity_to_depth_and_rgb(disparity, rgb_image):
    """
    Convert disparity to depth and match with RGB
    Parameters: 
        disparity: numpy array of shape (H, W), dtype uint16, containing raw disparity values (not normalized)
        rgb_image: numpy array of shape (H, W, 3), dtype uint8, containing the RGB image in RGB channel order  
    Returns:
        numpy array of shape (N, 6), where each row contains [x, y, z, r, g, b]
        (x, y, z): 3D point in the depth camera frame (meters)
        (r, g, b): corresponding RGB color values (0-255)
        N is the number of valid projected pixels.
    """
    h, w = disparity.shape
    points = []
    
    for i in range(h):
        for j in range(w):
            d = disparity[i, j]
            
            if d == 0:
                continue
            
            dd = -0.00304 * d + 3.31
            depth = 1.03 / dd

            if depth <= 0 or depth > 10:
                continue
            
            rgbi = int((526.37 * i + 19276 - 7877.07 * dd) / 585.051)
            rgbj = int((526.37 * j + 16662) / 585.051)
            
            if not (0 <= rgbi < rgb_image.shape[0] and 0 <= rgbj < rgb_image.shape[1]):
                continue

            r, g, b = rgb_image[rgbi, rgbj]
            fx = 585.05
            fy = 585.05
            cx = 242.94
            cy = 315.84
            x = (j - cx) * depth / fx
            y = (i - cy) * depth / fy
            z = depth
            points.append([x, y, z, r, g, b])
    
    return np.array(points)

def transform_rgbd_to_world(points, robot_pose):
    """
    Transform RGB-D points from camera frame to world frame
    Parameters:
        points : ndarray of shape (N, 6)
        RGB-D point cloud in the camera coordinate frame.
        Each row is [x, y, z, r, g, b], where:
        - (x, y, z) are 3D coordinates in meters,
        - (r, g, b) are color values.
        robot_pose : array-like of length 3
            Robot pose in the world frame as (x, y, theta) where theta is the yaw angle in radians.
    Returns:
        ndarray of shape (N, 6)
        Transformed point cloud in the world frame with preserved RGB values: [x_w, y_w, z_w, r, g, b].
    """
    if len(points) == 0:
        return points
    
    camera_offset = np.array([0.18, 0.005, 0.36])
    pitch = -0.314
    yaw_cam = 0.021
    R_pitch = np.array([
        [np.cos(pitch), 0, np.sin(pitch)],
        [0, 1, 0],
        [-np.sin(pitch), 0, np.cos(pitch)]
    ])
    R_yaw = np.array([
        [np.cos(yaw_cam), -np.sin(yaw_cam), 0],
        [np.sin(yaw_cam),  np.cos(yaw_cam), 0],
        [0, 0, 1]
    ])
    R_cam_to_robot = R_yaw @ R_pitch
    xyz = points[:, :3]
    rgb = points[:, 3:]
    xyz_robot = (R_cam_to_robot @ xyz.T).T + camera_offset
    x_r, y_r, theta_r = robot_pose
    R_robot_to_world = np.array([
        [np.cos(theta_r), -np.sin(theta_r), 0],
        [np.sin(theta_r),  np.cos(theta_r), 0],
        [0, 0, 1]
    ])
    xyz_world = (R_robot_to_world @ xyz_robot.T).T + np.array([x_r, y_r, 0])
    return np.column_stack([xyz_world, rgb])

def build_texture_map(dataset_idx, MAP, trajectory):
    """
    Build RGB texture map of the floor
    Parameters:
        dataset_idx: int, the index of the dataset being plotted
        MAP: dict, occupancy map
        trajectory: ndarray of shape (T, 3)
        ICP-refined robot trajectory in the world frame.
        Each row is (x, y, theta), aligned with encoder timestamps.
    Returns:
        texture_map: ndarray of shape (H, W, 3), dtype uint8
        RGB texture image aligned with the occupancy grid.
        Pixels with no floor observations remain (0, 0, 0).
    """
    texture_map = np.zeros((MAP['size'][0], MAP['size'][1], 3), dtype=np.float32)
    counts = np.zeros((MAP['size'][0], MAP['size'][1]), dtype=np.int32)
    kinect = load_kinect_data(dataset_idx)
    encoder_times = np.load(f"../data/Encoders{dataset_idx}.npz")['time_stamps']
    logging.info(f'Processing {len(kinect['rgb_stamps'])} RGB-D images')
    
    for k in range(0, len(kinect['rgb_stamps'])):
        if k % 100 == 0:
            logging.info(f'Image {k}/{len(kinect['rgb_stamps'])}')
        
        t_kinect = kinect['rgb_stamps'][k]
        pose_idx = np.argmin(np.abs(encoder_times - t_kinect))
        
        if pose_idx >= len(trajectory):
            continue
        
        robot_pose = trajectory[pose_idx]
        rgb = load_rgb_image(dataset_idx, k)
        disp = load_disparity_image(dataset_idx, k)
        points_cam = disparity_to_depth_and_rgb(disp, rgb)
        
        if len(points_cam) == 0:
            continue
        
        points_world = transform_rgbd_to_world(points_cam, robot_pose)

        if len(points_world) == 0:
            continue

        z_floor = np.percentile(points_world[:, 2], 10)
        floor_mask = np.abs(points_world[:, 2] - z_floor) < 0.1 
        floor_points = points_world[floor_mask]
        
        for point in floor_points:
            x, y, z, r, g, b = point
            grid_x, grid_y = world_to_grid(MAP, x, y)
            
            if 0 <= grid_x < MAP['size'][0] and 0 <= grid_y < MAP['size'][1]:
                texture_map[grid_x, grid_y] += [r, g, b]
                counts[grid_x, grid_y] += 1

    mask = counts > 0
    texture_map[mask] = texture_map[mask] / counts[mask, None]
    return texture_map.astype(np.uint8)

def main():
    """
    Main function for texture mapping (built alongside the occupancy maps)
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('data_point', type=int, help='Dataset number')
    args = parser.parse_args()
    dataset_idx = args.data_point
    MAP = build_full_map(dataset_idx)
    refined_traj, _ = scan_matching(dataset_idx)
    texture_map = build_texture_map(dataset_idx, MAP, refined_traj)
    extent = [MAP['min'][0], MAP['max'][0], MAP['min'][1], MAP['max'][1]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))
    ax1.imshow(MAP['map'].T, cmap='gray_r', origin='lower', extent=extent)  
    ax1.set_xlabel('X Position (m)')
    ax1.set_ylabel('Y Position (m)')
    ax1.set_title('Occupancy Map')
    ax1.set_aspect('equal')
    
    ax2.imshow(texture_map.transpose(1, 0, 2), origin='lower', extent=extent)  
    ax2.set_xlabel('X Position (m)')
    ax2.set_ylabel('Y Position (m)')
    ax2.set_title('Floor Texture Map')
    ax2.set_aspect('equal')
    plt.tight_layout()
    os.makedirs('results', exist_ok=True)
    plt.savefig(f'results/texture_map_{dataset_idx}.png', dpi=150)
    plt.show()

if __name__ == "__main__":
    main()
