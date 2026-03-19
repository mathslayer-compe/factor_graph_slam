import numpy as np

LIDAR_TO_BODY = {
    'x': 0.29833, 
    'y': 0.0,     
    'yaw': 0.0    
}

def load_lidar_data(dataset):
    """
    Load data from Hokuyo for a dataset
    Parameters:
        dataset: int, number of dataset (20 or 21)
    Returns:
        dictionary consisting of all the hokuyo keys and values
    """
    lidar = np.load(f"../data/Hokuyo{dataset}.npz")
    ranges = lidar['ranges']
    ranges = ranges.T
    angles = np.linspace(float(lidar['angle_min']), float(lidar['angle_max']), 1081)
    
    return {
        'ranges': ranges,
        'angles': angles,
        'range_min': float(lidar['range_min']),
        'range_max': float(lidar['range_max']),
        'time_stamps': lidar['time_stamps']
    }

def scan_to_points(lidar_data, scan_idx):
    """
    Convert a single LiDAR scan to 2D Cartesian points in the robot body frame
    Parameters:
        lidar_data: dictionary, output of load_lidar_data containing ranges,
                    angles, range limits, and timestamps
        scan_idx: int, index of the scan to convert
    Returns:
        numpy array of shape (N, 2) containing valid (x, y) points
        expressed in the robot body frame
    """
    scan_ranges = lidar_data['ranges'][scan_idx]
    angles = lidar_data['angles']
    valid = (scan_ranges >= lidar_data['range_min']) & (scan_ranges <= lidar_data['range_max']) & np.isfinite(scan_ranges)
    x_s = scan_ranges[valid] * np.cos(angles[valid])
    y_s = scan_ranges[valid] * np.sin(angles[valid])
    yaw = LIDAR_TO_BODY['yaw']
    R = np.array([[np.cos(yaw), -np.sin(yaw)],
                  [np.sin(yaw),  np.cos(yaw)]])
    t = np.array([LIDAR_TO_BODY['x'], LIDAR_TO_BODY['y']])
    points_body = (R @ np.column_stack([x_s, y_s]).T).T + t
    return points_body
