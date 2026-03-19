import numpy as np
import matplotlib.pyplot as plt
import argparse
import logging
import os
from pr2_utils import tic, toc
from occupancy_mapping import create_map, update_map_with_scan, get_occupancy_map,world_to_grid
from texture_mapping import load_kinect_data, load_rgb_image, load_disparity_image, disparity_to_depth_and_rgb, transform_rgbd_to_world
from lidar_scans import load_lidar_data, scan_to_points
from factor_graph import build_pose_graph, optimize_pose_graph, extract_trajectory, add_proximity_loop_closures, add_fixed_interval_loop_closures

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def visualize_trajectory_evolution(icp_traj, checkpoints, gtsam_traj, dataset_idx):
    """
    Visualize trajectory at different time checkpoints
    Parameters:
        icp_traj: list of (x, y, theta) tuples from ICP
        gtsam_traj: list of (x, y, theta) tuples from GTSAM
        dataset_idx: int, dataset index (20 or 21)
        checkpoints: list of pose indices to create maps at
    """
    logging.info('Creating Trajectory Evolution Visualization')
    n_poses = len(icp_traj)
    fig, axes = plt.subplots(2, 2, figsize=(18, 16))
    axes = axes.flatten()
    
    for idx, checkpoint in enumerate(checkpoints):
        x_icp = [p[0] for p in icp_traj[:checkpoint]]
        y_icp = [p[1] for p in icp_traj[:checkpoint]]
        x_gtsam = [p[0] for p in gtsam_traj[:checkpoint]]
        y_gtsam = [p[1] for p in gtsam_traj[:checkpoint]]
        drift = np.sqrt((x_icp[-1] - x_gtsam[-1])**2 + (y_icp[-1] - y_gtsam[-1])**2)
        ax = axes[idx]
        ax.plot(x_icp, y_icp, 'b-', linewidth=2, alpha=0.7, label='ICP Only')
        ax.plot(x_gtsam, y_gtsam, 'r-', linewidth=2.5, label='GTSAM Optimized')
        ax.plot(x_icp[0], y_icp[0], 'go', markersize=12, label='Start', zorder=5)
        ax.plot(x_icp[-1], y_icp[-1], 'bs', markersize=10, label=f'ICP Current', zorder=5)
        ax.plot(x_gtsam[-1], y_gtsam[-1], 'rs', markersize=10, label=f'GTSAM Current', zorder=5)
        percentage = int(100 * checkpoint / n_poses)
        ax.set_title(f't = {checkpoint} poses ({percentage}%)\n'
                    f'Drift: {drift:.2f}m', fontsize=13, fontweight='bold')
        ax.set_xlabel('X Position (m)', fontsize=11)
        ax.set_ylabel('Y Position (m)', fontsize=11)
        ax.legend(fontsize=9, loc='best')
        ax.grid(True, alpha=0.3)
        ax.axis('equal')
    
    plt.suptitle(f'Trajectory Evolution Over Time - Dataset {dataset_idx}', fontsize=16, fontweight='bold')
    plt.tight_layout()
    os.makedirs('results', exist_ok=True)
    plt.savefig(f'results/trajectory_evolution_{dataset_idx}.png', dpi=150, bbox_inches='tight')
    plt.show()
    logging.info(f'Saved trajectory_evolution_{dataset_idx}.png')

def build_optimized_occupancy_map(dataset_idx, optimized_traj):
    """
    Build occupancy map using GTSAM-optimized trajectory
    Parameters:
        dataset_idx: dataset index (20 or 21)
        optimized_traj: list of (x, y, theta) tuples from GTSAM
    Returns:
        MAP: occupancy grid dictionary
    """
    logging.info(f'Building Optimized Occupancy Map for Dataset {dataset_idx}')
    ts = tic()
    lidar_data = load_lidar_data(dataset_idx)
    MAP = create_map()
    
    for t in range(len(optimized_traj)):
        if t % 500 == 0:
            print(f'Processing scan {t}/{len(optimized_traj)}')
        
        if t >= len(lidar_data['ranges']):
            break
        
        scan_points = scan_to_points(lidar_data, t)
        update_map_with_scan(MAP, scan_points, optimized_traj[t])
    
    MAP['map'] = get_occupancy_map(MAP)
    toc(ts, "Optimized occupancy mapping")
    return MAP


def build_optimized_texture_map(dataset_idx, MAP, optimized_traj):
    """
    Build texture map using GTSAM-optimized trajectory
    Parameters:
        dataset_idx: dataset index (20 or 21)
        MAP: occupancy map dictionary
        optimized_traj: list of (x, y, theta) tuples from GTSAM
    Returns:
        texture_map: (H, W, 3) RGB image
    """
    logging.info(f'Building Optimized Texture Map for Dataset {dataset_idx}')
    ts = tic()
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
        
        if pose_idx >= len(optimized_traj):
            continue
        
        robot_pose = optimized_traj[pose_idx]
        rgb = load_rgb_image(dataset_idx, k)
        disp = load_disparity_image(dataset_idx, k)
        points_cam = disparity_to_depth_and_rgb(disp, rgb)
        
        if len(points_cam) == 0:
            continue
        
        points_world = transform_rgbd_to_world(points_cam, robot_pose)
        
        if len(points_world) == 0:
            continue
        
        z_floor = np.percentile(points_world[:, 2], 10)
        floor_mask = np.abs(points_world[:, 2] - z_floor) < 0.2
        floor_points = points_world[floor_mask]
        
        for point in floor_points:
            x, y, z, r, g, b = point
            grid_x, grid_y = world_to_grid(MAP, x, y)
            
            if 0 <= grid_x < MAP['size'][0] and 0 <= grid_y < MAP['size'][1]:
                texture_map[grid_x, grid_y] += [r, g, b]
                counts[grid_x, grid_y] += 1
    
    mask = counts > 0
    texture_map[mask] = texture_map[mask] / counts[mask, None]
    toc(ts, "Optimized texture mapping")
    return texture_map.astype(np.uint8)


def visualize_comparison(MAP_icp, MAP_opt, texture_icp, texture_opt, dataset_idx):
    """
    Compare ICP-only vs GTSAM-optimized maps
    Parameters:
        MAP_icp: dict, map constructed using only ICP
        MAP_opt: dict, map constructed using optimized GTSAM
        texture_icp: (H, W, 3) RGB image constructed using only ICP
        texture_opt: (H, W, 3) RGB image constructed using optimized GTSAM
        dataset_idx: int, dataset index (20 or 21) 
    """
    extent = [MAP_opt['min'][0], MAP_opt['max'][0], MAP_opt['min'][1], MAP_opt['max'][1]]
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    axes[0, 0].imshow(MAP_icp['map'].T, cmap='gray_r', origin='lower', extent=extent)
    axes[0, 0].set_title('Occupancy Map - ICP Only', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('X (m)', fontsize=11)
    axes[0, 0].set_ylabel('Y (m)', fontsize=11)
    axes[0, 0].set_aspect('equal')
    axes[0, 1].imshow(MAP_opt['map'].T, cmap='gray_r', origin='lower', extent=extent)
    axes[0, 1].set_title('Occupancy Map - GTSAM Optimized', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('X (m)', fontsize=11)
    axes[0, 1].set_ylabel('Y (m)', fontsize=11)
    axes[0, 1].set_aspect('equal')
    axes[1, 0].imshow(texture_icp.transpose(1, 0, 2), origin='lower', extent=extent)
    axes[1, 0].set_title('Texture Map - ICP Only', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('X (m)', fontsize=11)
    axes[1, 0].set_ylabel('Y (m)', fontsize=11)
    axes[1, 0].set_aspect('equal')

    axes[1, 1].imshow(texture_opt.transpose(1, 0, 2), origin='lower', extent=extent)
    axes[1, 1].set_title('Texture Map - GTSAM Optimized', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('X (m)', fontsize=11)
    axes[1, 1].set_ylabel('Y (m)', fontsize=11)
    axes[1, 1].set_aspect('equal')
    
    plt.suptitle(f'Map Quality Comparison - Dataset {dataset_idx}', fontsize=16, fontweight='bold')
    plt.tight_layout()
    os.makedirs('results', exist_ok=True)
    plt.savefig(f'results/map_comparison_{dataset_idx}.png', dpi=150, bbox_inches='tight')
    plt.show()
    logging.info(f'Saved map_comparison_{dataset_idx}.png')

def build_maps_over_time(trajectory, lidar_data, kinect, encoder_times, dataset_idx, checkpoints, is_optimized=False):
    """
    Build occupancy and texture maps at different time checkpoints
    Parameters:
        trajectory: list of (x, y, theta) tuples
        lidar_data: LiDAR data dictionary
        kinect: Kinect data dictionary
        encoder_times: encoder timestamps for matching
        dataset_idx: dataset index (20 or 21)
        checkpoints: list of pose indices to create maps at
        is_optimized: bool, whether this is GTSAM-optimized trajectory 
    Returns:
        occupancy_maps: list of MAP dictionaries at each checkpoint
        texture_maps: list of RGB arrays at each checkpoint
    """
    label = 'GTSAM' if is_optimized else 'ICP'
    logging.info(f'Building {label} Maps Over Time')
    occupancy_maps = []
    texture_maps = []
    
    for checkpoint in checkpoints:
        logging.info(f'Checkpoint: t={checkpoint} poses ({100*checkpoint//len(trajectory)}%)')
        MAP = create_map()
        texture_map = np.zeros((MAP['size'][0], MAP['size'][1], 3), dtype=np.float32)
        counts = np.zeros((MAP['size'][0], MAP['size'][1]), dtype=np.int32)
        logging.info(f'Building occupancy map')

        for t in range(min(checkpoint, len(trajectory))):
            if t >= len(lidar_data['ranges']):
                break
            
            scan_points = scan_to_points(lidar_data, t)
            update_map_with_scan(MAP, scan_points, trajectory[t])
        
        MAP['map'] = get_occupancy_map(MAP)
        occupancy_maps.append(MAP)
        logging.info(f'Building texture map')

        for k in range(0, len(kinect['rgb_stamps']), 2):
            t_kinect = kinect['rgb_stamps'][k]
            pose_idx = np.argmin(np.abs(encoder_times - t_kinect))
            
            if pose_idx >= checkpoint:
                break
                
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
            floor_mask = np.abs(points_world[:, 2] - z_floor) < 0.2
            floor_points = points_world[floor_mask]
            
            for point in floor_points:
                x, y, z, r, g, b = point
                grid_x, grid_y = world_to_grid(MAP, x, y)
                
                if 0 <= grid_x < MAP['size'][0] and 0 <= grid_y < MAP['size'][1]:
                    texture_map[grid_x, grid_y] += [r, g, b]
                    counts[grid_x, grid_y] += 1
        
        mask = counts > 0
        texture_map[mask] = texture_map[mask] / counts[mask, None]
        texture_maps.append(texture_map.astype(np.uint8)) 
        logging.info(f'Checkpoint t={checkpoint} complete')
    
    return occupancy_maps, texture_maps


def visualize_occupancy_over_time(occupancy_maps, checkpoints, dataset_idx, is_optimized=False):
    """
    Visualize occupancy map evolution over time
    Parameters:
        occupancy_maps: list of MAP dictionaries at each checkpoint
        checkpoints: list of pose indices to create maps at
        dataset_idx: dataset index (20 or 21)
        is_optimized: bool, whether this is GTSAM-optimized trajectory
    """
    label = "GTSAM Optimized" if is_optimized else "ICP Only"
    logging.info(f'Creating Occupancy Map Evolution ({label})')
    fig, axes = plt.subplots(2, 2, figsize=(18, 16))
    axes = axes.flatten()
    
    for idx, (MAP, checkpoint) in enumerate(zip(occupancy_maps, checkpoints)):
        extent = [MAP['min'][0], MAP['max'][0], MAP['min'][1], MAP['max'][1]]
        ax = axes[idx]
        ax.imshow(MAP['map'].T, cmap='gray_r', origin='lower', extent=extent)
        percentage = int(100 * checkpoint / checkpoints[-1])
        ax.set_title(f't = {checkpoint} poses ({percentage}%)', fontsize=13, fontweight='bold')
        ax.set_xlabel('X (m)', fontsize=11)
        ax.set_ylabel('Y (m)', fontsize=11)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.2)
    
    suffix = 'optimized' if is_optimized else 'icp'
    plt.suptitle(f'Occupancy Map Evolution - {label} - Dataset {dataset_idx}', fontsize=16, fontweight='bold')
    plt.tight_layout()
    os.makedirs('results', exist_ok=True)
    plt.savefig(f'results/occupancy_evolution_{suffix}_{dataset_idx}.png', dpi=150, bbox_inches='tight')
    plt.show()
    print(f'Saved occupancy_evolution_{suffix}_{dataset_idx}.png')


def visualize_texture_over_time(texture_maps, occupancy_maps, checkpoints, dataset_idx, is_optimized=False):
    """
    Visualize texture map evolution over time
    Parameters:
        texture_maps: list of RGB arrays at each checkpoint
        occupancy_maps: list of MAP dictionaries at each checkpoint
        checkpoints: list of pose indices to create maps at
        dataset_idx: dataset index (20 or 21)
        is_optimized: bool, whether this is GTSAM-optimized trajectory
    """
    label = 'GTSAM Optimized' if is_optimized else 'ICP Only'
    logging.info(f'Creating Texture Map Evolution ({label})')  
    fig, axes = plt.subplots(2, 2, figsize=(18, 16))
    axes = axes.flatten()
    
    for idx, (texture, MAP, checkpoint) in enumerate(zip(texture_maps, occupancy_maps, checkpoints)):
        extent = [MAP['min'][0], MAP['max'][0], MAP['min'][1], MAP['max'][1]]
        ax = axes[idx]
        ax.imshow(texture.transpose(1, 0, 2), origin='lower', extent=extent)
        percentage = int(100 * checkpoint / checkpoints[-1])
        ax.set_title(f't = {checkpoint} poses ({percentage}%)', fontsize=13, fontweight='bold')
        ax.set_xlabel('X (m)', fontsize=11)
        ax.set_ylabel('Y (m)', fontsize=11)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.2)
    
    suffix = 'optimized' if is_optimized else 'icp'
    plt.suptitle(f'Texture Map Evolution - {label} - Dataset {dataset_idx}', 
                fontsize=16, fontweight='bold')
    plt.tight_layout()
    os.makedirs('results', exist_ok=True)
    plt.savefig(f'results/texture_evolution_{suffix}_{dataset_idx}.png', dpi=150, bbox_inches='tight')
    plt.show()
    logging.info(f'Saved texture_evolution_{suffix}_{dataset_idx}.png')


def visualize_map_comparison_over_time(occupancy_icp, occupancy_gtsam, texture_icp, texture_gtsam, checkpoints, dataset_idx):
    """
    Side-by-side comparison of ICP vs GTSAM maps at each checkpoint
    Parameters:
        occupancy_icp: list of ICP MAP dictionaries at each checkpoint
        occupancy_gtsam: list of GTSAM MAP dictionaries at each checkpoint
        texture_icp: list of ICP RGB arrays at each checkpoint
        texture_gtsam: list of GTSAM RGB arrays at each checkpoint
        checkpoints: list of pose indices to create maps at
        dataset_idx: dataset index (20 or 21)
    """
    logging.info(f'Creating Side-by-Side Comparison Over Time')
    fig, axes = plt.subplots(4, 2, figsize=(16, 24))
    
    for idx, checkpoint in enumerate(checkpoints):
        MAP_icp = occupancy_icp[idx]
        MAP_gtsam = occupancy_gtsam[idx]
        extent = [MAP_gtsam['min'][0], MAP_gtsam['max'][0], MAP_gtsam['min'][1], MAP_gtsam['max'][1]]
        
        # ICP
        axes[idx, 0].imshow(MAP_icp['map'].T, cmap='gray_r', origin='lower', extent=extent)
        axes[idx, 0].set_title(f't={checkpoint} - ICP Only', fontsize=12, fontweight='bold')
        axes[idx, 0].set_xlabel('X (m)')
        axes[idx, 0].set_ylabel('Y (m)')
        axes[idx, 0].set_aspect('equal')
        
        # GTSAM
        axes[idx, 1].imshow(MAP_gtsam['map'].T, cmap='gray_r', origin='lower', extent=extent)
        axes[idx, 1].set_title(f't={checkpoint} - GTSAM Optimized', fontsize=12, fontweight='bold')
        axes[idx, 1].set_xlabel('X (m)')
        axes[idx, 1].set_ylabel('Y (m)')
        axes[idx, 1].set_aspect('equal')
    
    plt.suptitle(f'Occupancy Map Comparison Over Time - Dataset {dataset_idx}', fontsize=16, fontweight='bold')
    plt.tight_layout()
    os.makedirs('results', exist_ok=True)
    plt.savefig(f'results/occupancy_comparison_over_time_{dataset_idx}.png', dpi=150, bbox_inches='tight')
    plt.show()
    logging.info(f'Saved occupancy_comparison_over_time_{dataset_idx}.png')
    fig, axes = plt.subplots(4, 2, figsize=(16, 24))
    
    for idx, checkpoint in enumerate(checkpoints):
        MAP = occupancy_gtsam[idx]
        extent = [MAP['min'][0], MAP['max'][0], MAP['min'][1], MAP['max'][1]]
        
        # ICP
        axes[idx, 0].imshow(texture_icp[idx].transpose(1, 0, 2), origin='lower', extent=extent)
        axes[idx, 0].set_title(f't={checkpoint} - ICP Only', fontsize=12, fontweight='bold')
        axes[idx, 0].set_xlabel('X (m)')
        axes[idx, 0].set_ylabel('Y (m)')
        axes[idx, 0].set_aspect('equal')
        
        # GTSAM
        axes[idx, 1].imshow(texture_gtsam[idx].transpose(1, 0, 2), origin='lower', extent=extent)
        axes[idx, 1].set_title(f't={checkpoint} - GTSAM Optimized', fontsize=12, fontweight='bold')
        axes[idx, 1].set_xlabel('X (m)')
        axes[idx, 1].set_ylabel('Y (m)')
        axes[idx, 1].set_aspect('equal')
    
    plt.suptitle(f'Texture Map Comparison Over Time - Dataset {dataset_idx}', fontsize=16, fontweight='bold')
    plt.tight_layout()
    os.makedirs('results', exist_ok=True)
    plt.savefig(f'results/texture_comparison_over_time_{dataset_idx}.png', dpi=150, bbox_inches='tight')
    plt.show()
    logging.info(f'Saved texture_comparison_over_time_{dataset_idx}.png')

def main():
    parser = argparse.ArgumentParser(description='Complete SLAM Results Visualization')
    parser.add_argument('data_point', type=int, help='Dataset number (20 or 21)')
    parser.add_argument('--method', choices=['fixed', 'proximity'], help='Loop closure method')
    args = parser.parse_args()
    dataset_idx = args.data_point
    logging.info('Building pose graph and running optimization')
    graph, initial_estimate, refined_traj = build_pose_graph(dataset_idx)
    lidar_data = load_lidar_data(dataset_idx)
    
    if args.method == 'proximity':
        add_proximity_loop_closures(graph, refined_traj, lidar_data)
    elif args.method == 'fixed':
        add_fixed_interval_loop_closures(graph, refined_traj, lidar_data)        
    
    result = optimize_pose_graph(graph, initial_estimate)
    optimized_traj = extract_trajectory(result, len(refined_traj))
    # logging.info(f'Trajectories obtained')
    # logging.info(f'ICP: {len(refined_traj)} poses')
    # logging.info(f'GTSAM: {len(optimized_traj)} poses')
    # logging.info('Creating trajectory evolution visualization')
    n_poses = len(refined_traj)
    checkpoints = [int(n_poses * 0.25), int(n_poses * 0.50), int(n_poses * 0.75), n_poses]
    # visualize_trajectory_evolution(refined_traj, checkpoints, optimized_traj, dataset_idx)
    logging.info(f'Building and visualizing maps over time')
    logging.info(f'Checkpoints: {checkpoints}')
    kinect = load_kinect_data(dataset_idx)
    encoder_times = np.load(f"../data/Encoders{dataset_idx}.npz")['time_stamps']
    logging.info('ICP Maps Over Time')
    occupancy_icp, texture_icp = build_maps_over_time(refined_traj, lidar_data, kinect, encoder_times, dataset_idx, checkpoints)
    logging.info('GTSAM Maps Over Time')
    occupancy_gtsam, texture_gtsam = build_maps_over_time(optimized_traj, lidar_data, kinect, encoder_times, dataset_idx, checkpoints, is_optimized=True)
    # visualize_occupancy_over_time(occupancy_icp, checkpoints, dataset_idx)
    # visualize_texture_over_time(texture_icp, occupancy_icp, checkpoints, dataset_idx)
    # visualize_occupancy_over_time(occupancy_gtsam, checkpoints, dataset_idx, is_optimized=True)
    # visualize_texture_over_time(texture_gtsam, occupancy_gtsam, checkpoints, dataset_idx, is_optimized=True)
    visualize_map_comparison_over_time(occupancy_icp, occupancy_gtsam, texture_icp, texture_gtsam, checkpoints, dataset_idx)

    #Uncomment for final map comparison (commented out for the sake of time)
    # logging.info('Building final maps')
    # logging.info('Final ICP Maps')
    # MAP_icp_final = build_optimized_occupancy_map(dataset_idx, refined_traj)
    # texture_icp_final = build_optimized_texture_map(dataset_idx, MAP_icp_final, refined_traj)
    # logging.info('Final GTSAM Maps')
    # MAP_gtsam_final = build_optimized_occupancy_map(dataset_idx, optimized_traj)
    # texture_gtsam_final = build_optimized_texture_map(dataset_idx, MAP_gtsam_final, optimized_traj)
    # visualize_comparison(MAP_icp_final, MAP_gtsam_final, texture_icp_final, texture_gtsam_final, dataset_idx)

if __name__ == "__main__":
    main()
