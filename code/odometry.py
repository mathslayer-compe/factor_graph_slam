import numpy as np
import matplotlib.pyplot as plt
import argparse
import os
import logging 

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def motion_model(dataset_index):
    """
    Compute odometry using a motion model based on encoder and IMU data.
    This function implements a simple differential drive kinematic model.
    Parameters:
    - dataset_index: int, the index of the dataset to process
    Returns:
    - x, y, theta: lists of positions and orientations over time
    """
    x = [0]
    y = [0]
    theta = [0]
    logging.info(f"Processing dataset {dataset_index} from IMU for odometry estimation.")
    imu = np.load(f"../data/Imu{dataset_index}.npz")
    logging.info(f"Processing dataset {dataset_index} from Encoders for odometry estimation.")
    encoders = np.load(f"../data/Encoders{dataset_index}.npz")
    yaw_rate_imu = imu['angular_velocity'][2]
    yaw_rate = np.interp(encoders['time_stamps'], imu['time_stamps'], yaw_rate_imu)
    logging.info(f"Running odometry estimation for dataset {dataset_index}.")

    for i in range(1, len(encoders['time_stamps'])):
        dt = encoders['time_stamps'][i] - encoders['time_stamps'][i-1]
        fr = encoders['counts'][0][i]
        fl = encoders['counts'][1][i]
        rr = encoders['counts'][2][i]
        rl = encoders['counts'][3][i]
        left_dist = (fl + rl) / 2 * 0.0022
        right_dist = (fr + rr) / 2 * 0.0022
        linear_dist = (left_dist + right_dist) / 2 
        omega = yaw_rate[i-1]
        omega_dt = omega * dt
        sinc_term = omega_dt / 2
        
        if abs(sinc_term) < 1e-6:
            sinc = 1.0
        else:
            sinc = np.sin(sinc_term) / sinc_term
        
        x.append(x[i-1] + linear_dist * sinc * np.cos(theta[i-1] + sinc_term))
        y.append(y[i-1] + linear_dist * sinc * np.sin(theta[i-1] + sinc_term))
        theta.append(theta[i-1] + omega_dt)
    
    return x, y, theta

def plot_trajectory(x, y, dataset_index):
    """Plot the trajectory of the robot based on x and y positions.
    Parameters:
    - x: list of x positions
    - y: list of y positions
    - dataset_index: int, the index of the dataset being plotted
    """
    logging.info(f"Plotting trajectory for dataset {dataset_index}.")
    plt.figure(figsize=(10, 10))
    plt.plot(x, y, label='Trajectory')
    plt.xlabel('X Position (m)')
    plt.ylabel('Y Position (m)')
    plt.title(f'Robot Trajectory for Dataset {dataset_index}')
    plt.legend()
    plt.grid()
    plt.axis('equal')
    os.makedirs('results', exist_ok=True)
    plt.savefig(f'results/trajectory_{dataset_index}.png')

def plot_trajectory_with_time(ret_val, timestamps, val_name, dataset_index):
    """Plot a specific value (x, y, or theta) over time.
    Parameters:
    - ret_val: list of values (x, y, or theta) to plot
    - timestamps: list of time stamps corresponding to the values
    - val_name: string, name of the value being plotted ('x', 'y', or 'theta')
    - dataset_index: int, the index of the dataset being plotted
    """
    logging.info(f"Plotting {val_name} over time for data point {dataset_index}.")
    plt.figure()
    plt.plot(timestamps, ret_val)
    plt.xlabel("Time (s)")

    if val_name == "theta":
        plt.ylabel("Orientation (rad)")
    else:
        plt.ylabel(f"{val_name} Position (m)")

    plt.title(f"{val_name} over time for Dataset {dataset_index}")
    os.makedirs('results', exist_ok=True)
    plt.savefig(f'results/{val_name}_over_time_{dataset_index}.png')

def main():
    """
    Main function to run the odometry estimation and plotting.
    It parses command-line arguments to determine which dataset to process, computes the odometry, and generates the relevant plots.
    """
    parser = argparse.ArgumentParser(description='Run odometry estimation.')
    parser.add_argument('dataset_index', type=int, help='Data point number to process')
    args = parser.parse_args()
    x, y, theta = motion_model(args.dataset_index)
    plot_trajectory(x, y, args.dataset_index)
    encoders = np.load(f"../data/Encoders{args.dataset_index}.npz")
    plot_trajectory_with_time(x, encoders['time_stamps'], 'x', args.dataset_index)
    plot_trajectory_with_time(y, encoders['time_stamps'], 'y', args.dataset_index)
    plot_trajectory_with_time(theta, encoders['time_stamps'], 'theta', args.dataset_index)

if __name__ == "__main__":    
    main()
    