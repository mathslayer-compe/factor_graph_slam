import numpy as np
import matplotlib.pyplot as plt
import logging
import argparse
import os
from odometry import motion_model
from lidar_scans import load_lidar_data, scan_to_points
from icp_2d import icp

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def get_relative_pose(pose_t, pose_t1):
    """
    Calculate how robot moved from pose_t to pose_t1 in LOCAL frame
    Parameters:
        pose_t: (x, y, theta) at time t
        pose_t1: (x, y, theta) at time t+1
    Returns:
        (dx, dy, dtheta) in local frame at time t
    """
    x_t, y_t, theta_t = pose_t
    x_t1, y_t1, theta_t1 = pose_t1
    dx_world = x_t1 - x_t
    dy_world = y_t1 - y_t
    dtheta = np.arctan2(np.sin(theta_t1 - theta_t), np.cos(theta_t1 - theta_t))
    cos_t = np.cos(theta_t)
    sin_t = np.sin(theta_t)  
    dx_local = cos_t * dx_world + sin_t * dy_world
    dy_local = -sin_t * dx_world + cos_t * dy_world
    return dx_local, dy_local, dtheta


def compose_pose(pose_t, delta):
    """
    Apply relative motion to get new absolute pose
    Parameters:
        pose_t: (x, y, theta) current absolute pose
        delta: (dx, dy, dtheta) motion in local frame
    Returns:
        (x_new, y_new, theta_new) new absolute pose
    """
    x_t, y_t, theta_t = pose_t
    dx, dy, dtheta = delta
    cos_t = np.cos(theta_t)
    sin_t = np.sin(theta_t)
    dx_world = cos_t * dx - sin_t * dy
    dy_world = sin_t * dx + cos_t * dy
    x_new = x_t + dx_world
    y_new = y_t + dy_world
    theta_new = np.arctan2(np.sin(theta_t + dtheta),
                      np.cos(theta_t + dtheta))
    return x_new, y_new, theta_new


def scan_matching(dataset_index):
    """
    Refine odometry trajectory using ICP scan matching
    Parameters:
        dataset_index: int, the index of the dataset_index to process
    Returns:
        refined_trajectory: list of (x, y, theta) - ICP refined
        odom_trajectory: list of (x, y, theta) - odometry only
    """
    logging.info(f'Scan Matching for Dataset {dataset_index}')
    logging.info('Loading odometry')
    x_odom, y_odom, theta_odom = motion_model(dataset_index)
    odom_trajectory = list(zip(x_odom, y_odom, theta_odom))
    logging.info(f'Loaded {len(odom_trajectory)} odometry poses')
    logging.info('Loading LiDAR data')
    lidar_data = load_lidar_data(dataset_index)
    num_scans = len(lidar_data['time_stamps'])
    logging.info(f'Loaded {num_scans} LiDAR scans')
    logging.info('Matching Timestamps')
    encoder_times = np.load(f"../data/Encoders{dataset_index}.npz")['time_stamps']
    scan_to_odom_idx = []

    for lidar_time in lidar_data['time_stamps']:
        odom_idx = np.argmin(np.abs(encoder_times - lidar_time))
        scan_to_odom_idx.append(odom_idx)

    refined_trajectory = [odom_trajectory[scan_to_odom_idx[0]]]
    logging.info(f'Starting pose: {refined_trajectory[0]}')
    logging.info('Running ICP scan matching')
    logging.info(f"Processing {num_scans - 1} scan pairs")
    
    for t in range(0, num_scans-1):
        if t % 500 == 0:
            logging.info(f'Scan {t}/{num_scans - 1}')

        points_t = scan_to_points(lidar_data, t)
        points_t1 = scan_to_points(lidar_data, t+1)
        odom_idx_t = scan_to_odom_idx[t]
        odom_idx_t1 = scan_to_odom_idx[t+1]
        
        if odom_idx_t1 <= odom_idx_t or odom_idx_t1 >= len(odom_trajectory):
            refined_trajectory.append(refined_trajectory[-1])
            continue
        
        pose_t_odom = odom_trajectory[odom_idx_t]
        pose_t1_odom = odom_trajectory[odom_idx_t1]
        dx_odom, dy_odom, dtheta_odom = get_relative_pose(pose_t_odom, pose_t1_odom)
        init_pose = np.eye(3)
        init_pose[0, 0] = np.cos(dtheta_odom)
        init_pose[0, 1] = -np.sin(dtheta_odom)
        init_pose[1, 0] = np.sin(dtheta_odom)
        init_pose[1, 1] = np.cos(dtheta_odom)
        init_pose[0, 2] = dx_odom
        init_pose[1, 2] = dy_odom
        pose_refined = icp(points_t1, points_t, max_iterations=20, init_pose=init_pose)       
        dx_refined = pose_refined[0, 2]
        dy_refined = pose_refined[1, 2]
        dtheta_refined = np.arctan2(pose_refined[1, 0], pose_refined[0, 0])
        pose_prev = refined_trajectory[-1]
        pose_new = compose_pose(pose_prev, (dx_refined, dy_refined, dtheta_refined))
        refined_trajectory.append(pose_new)
    
    logging.info('Scan matching complete')
    logging.info(f'Refined trajectory: {len(refined_trajectory)} poses')
    return refined_trajectory, odom_trajectory


def main():
    """
    Main function to run LiDAR scan matching using ICP to estimate relative pose
    """    
    parser = argparse.ArgumentParser(description='Run scan matching')
    parser.add_argument('dataset_index', type=int, help='Dataset number (20 or 21)')
    args = parser.parse_args()
    refined_traj, odom_traj = scan_matching(args.dataset_index)
    x_refined, y_refined, theta_refined = zip(*refined_traj)
    x_odom, y_odom, theta_odom = zip(*odom_traj)
    plt.figure(figsize=(14, 12))
    plt.plot(x_odom, y_odom, 'b-', alpha=0.6, linewidth=1.5, label='Odometry only')
    plt.plot(x_refined, y_refined, 'r-', linewidth=2.5, label='ICP refined')
    plt.plot(x_odom[0], y_odom[0], 'go', markersize=12, label='Start', zorder=5)
    plt.xlabel('X Position (m)', fontsize=12)
    plt.ylabel('Y Position (m)', fontsize=12)
    plt.title(f'Trajectory Comparison - Dataset {args.dataset_index}', fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    plt.tight_layout()
    os.makedirs('results', exist_ok=True)
    filename = f'results/scan_matching_result_{args.dataset_index}.png'
    plt.savefig(filename, dpi=150)
    logging.info(f'Plot saved to {filename}')
    plt.show()

if __name__ == "__main__":
    main()