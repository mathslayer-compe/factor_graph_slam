import numpy as np
import matplotlib.pyplot as plt
import logging
import os
import argparse
from pr2_utils import bresenham2D, tic, toc, plot_map
from scan_matching import scan_matching
from lidar_scans import load_lidar_data, scan_to_points

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def create_map(xmin=-15, xmax=25, ymin=-10, ymax=25, resolution=0.05):
    """
    Create MAP dictionary (same format as pr2_utils)
    Parameters:
        xmin: int, minimum x coordinate
        xmax: int, maximum x coordinate
        ymin: int, minimum y coordinate
        ymax: int, maximum y coordinate
        resolution: float, resolution of map
    Returns:
        MAP: dict, occupancy map 
    """
    MAP = {}
    MAP['res'] = np.array([resolution, resolution])
    MAP['min'] = np.array([xmin, ymin])
    MAP['max'] = np.array([xmax, ymax])
    MAP['size'] = np.ceil((MAP['max'] - MAP['min']) / MAP['res']).astype(int)
    isEven = MAP['size'] % 2 == 0
    MAP['size'][isEven] = MAP['size'][isEven] + 1
    MAP['log_odds'] = np.zeros(MAP['size'])
    MAP['log_odds_min'] = -5
    MAP['log_odds_max'] = 5
    MAP['log_odds_occ'] = np.log(4)
    MAP['log_odds_free'] = -np.log(4)
    return MAP

def world_to_grid(MAP, x, y):
    """
    Convert world coordinates to grid indices
    Parameters:
        MAP: dict, occupancy map
        x: float, x coordinate
        y: float, y coordinate
    Returns:
        (grid_x, grid_y): grid indices
    """
    grid_x = int((x - MAP['min'][0]) / MAP['res'][0])
    grid_y = int((y - MAP['min'][1]) / MAP['res'][1])
    return grid_x, grid_y


def transform_scan_to_world(scan_points, robot_pose):
    """
    Transform scan from robot frame to world frame
    Parameters:
        scan_points: (N, 2) array in robot frame
        robot_pose: (x, y, theta) in world frame
    Returns:
        world_points: (N, 2) scan points expressed in world frmae
    """
    x_r, y_r, theta_r = robot_pose
    cos_t = np.cos(theta_r)
    sin_t = np.sin(theta_r)
    R = np.array([[cos_t, -sin_t],
                  [sin_t,  cos_t]])
    world_points = (R @ scan_points.T).T + np.array([x_r, y_r])
    return world_points


def update_map_with_scan(MAP, scan_points, robot_pose):
    """
    Update occupancy grid with one LiDAR scan
    Parameters:
        MAP: dict, occupancy map
        scan_points: (N, 2) array in robot frame
        robot_pose: (x, y, theta) in world frame
    """
    dists = np.linalg.norm(scan_points, axis=1)
    valid = (dists > 0.1) & (dists < 30.0)
    scan_points = scan_points[valid]
    robot_x, robot_y = world_to_grid(MAP, robot_pose[0], robot_pose[1])
    world_points = transform_scan_to_world(scan_points, robot_pose)
    
    for point in world_points:
        hit_x, hit_y = world_to_grid(MAP, point[0], point[1])
        
        if not (0 <= hit_x < MAP['size'][0] and 0 <= hit_y < MAP['size'][1]):
            continue
        
        ray = bresenham2D(robot_x, robot_y, hit_x, hit_y)
        ray_x = ray[0, :].astype(int)
        ray_y = ray[1, :].astype(int)
        
        for i in range(1, len(ray_x) - 1):
            x, y = ray_x[i], ray_y[i]
            if 0 <= x < MAP['size'][0] and 0 <= y < MAP['size'][1]:
                MAP['log_odds'][x, y] += MAP['log_odds_free']
                MAP['log_odds'][x, y] = np.clip(MAP['log_odds'][x, y], MAP['log_odds_min'], MAP['log_odds_max'])
        
        if len(ray_x) > 0:
            x, y = ray_x[-1], ray_y[-1]
            if 0 <= x < MAP['size'][0] and 0 <= y < MAP['size'][1]:
                MAP['log_odds'][x, y] += MAP['log_odds_occ']
                MAP['log_odds'][x, y] = np.clip(MAP['log_odds'][x, y], MAP['log_odds_min'], MAP['log_odds_max'])


def get_occupancy_map(MAP):
    """
    Convert log-odds to probability
    Parameters:
        MAP: dict, occupancy map
    Returns:
        numpy array of occupancy probabilities in [0, 1] corresponding to each grid cell
    """
    return np.exp(MAP['log_odds']) / (1.0 + np.exp(MAP['log_odds']))


def test_first_scan(dataset_idx):
    """
    Test with first scan only
    Parameters:
        dataset_idx: int, the index of the dataset being plotted
    Returns:
        MAP: dict, updated occupancy MAP
    """
    logging.info('Testing with first LiDAR scan')
    refined_traj, _ = scan_matching(dataset_idx)
    lidar_data = load_lidar_data(dataset_idx)
    MAP = create_map()
    scan_0 = scan_to_points(lidar_data, 0)
    update_map_with_scan(MAP, scan_0, refined_traj[0])
    MAP['map'] = get_occupancy_map(MAP)
    os.makedirs('results', exist_ok=True)
    plt.figure(figsize=(10, 10))
    plot_map(MAP['map'], cmap='gray')
    plt.title(f'First Scan for Dataset {dataset_idx}')
    plt.colorbar(label='Occupancy Probability')
    plt.savefig(f'results/first_scan_test_dataset_{dataset_idx}.png')
    plt.show()
    logging.info('First scan test complete')
    return MAP

def build_full_map(dataset_idx):
    """
    Build complete occupancy grid map
    Parameters:
        dataset_idx: int, the index of the dataset being plotted
    Returns:
        MAP: dict, updated occupancy MAP
    """
    logging.info(f'Building full occupancy map for dataset {dataset_idx}')
    ts = tic()
    refined_traj, _ = scan_matching(dataset_idx)
    lidar_data = load_lidar_data(dataset_idx)
    MAP = create_map()
 
    for t in range(len(refined_traj)):
        if t % 100 == 0:
            logging.info(f'Processing scan {t}/{len(refined_traj)}')

        if t >= len(lidar_data['ranges']):
            break
        
        scan_points = scan_to_points(lidar_data, t)
        update_map_with_scan(MAP, scan_points, refined_traj[t])
    
    MAP['map'] = get_occupancy_map(MAP)
    plt.figure(figsize=(12, 10))
    extent = [MAP['min'][0], MAP['max'][0], MAP['min'][1], MAP['max'][1]]  
    plt.imshow(MAP['map'].T, cmap='gray_r', origin='lower', extent=extent)  
    plt.xlabel('X Position (m)')  
    plt.ylabel('Y Position (m)')
    plt.title(f'Complete Occupancy Grid Map - Dataset {dataset_idx}')
    plt.colorbar(label='Occupancy Probability')
    plt.axis('equal') 
    plt.tight_layout()
    os.makedirs('results', exist_ok=True)
    plt.savefig(f'results/occupancy_map_{dataset_idx}.png', dpi=150)
    plt.show() 
    toc(ts, "Map building")
    return MAP


def main():
    """
    Main function for occupancy mapping (generates occupancy maps only)
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset_idx', type=int, help='Dataset number')
    parser.add_argument('--test-first', action='store_true', help='Test with first scan only')
    args = parser.parse_args()
    
    if args.test_first:
        test_first_scan(args.dataset_idx)
    else:
        build_full_map(args.dataset_idx)

if __name__ == "__main__":
    main()
