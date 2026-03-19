import numpy as np
import gtsam
import matplotlib.pyplot as plt
import logging
import argparse
import os
from scan_matching import scan_matching
from icp_2d import icp, find_correspondences
from lidar_scans import load_lidar_data, scan_to_points

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def build_pose_graph(dataset_idx):
    """
    Build basic factor graph
    Parameters:
        dataset_idx: int, the index of the dataset being plotted
    Returns:
        graph: gtsam.NonlinearFactorGraph
            Pose graph containing:
            - 1 PriorFactorPose2 on x0
            - (T - 1) BetweenFactorPose2 sequential odometry constraints
        initial_estimate : gtsam.Values, Initial pose estimates for all nodes x0 ... x(T-1), initialized directly from the refined trajectory.
        refined_traj: ndarray of shape (T, 3), ICP-refined trajectory used both to construct factors and to initialize the graph. Each row is (x, y, theta)
    """
    logging.info(f'Building Factor Graph for Dataset {dataset_idx}')
    refined_traj, _ = scan_matching(dataset_idx)
    graph = gtsam.NonlinearFactorGraph()
    initial_estimate = gtsam.Values()
    prior_noise = gtsam.noiseModel.Diagonal.Sigmas(np.array([0.01, 0.01, 0.01]))
    odom_noise = gtsam.noiseModel.Diagonal.Sigmas(np.array([0.1, 0.1, 0.05]))
    logging.info(f'Adding {len(refined_traj)} poses as nodes')
    x0, y0, theta0 = refined_traj[0]
    first_pose = gtsam.Pose2(x0, y0, theta0)
    graph.add(gtsam.PriorFactorPose2(gtsam.symbol('x', 0), first_pose, prior_noise))
    initial_estimate.insert(gtsam.symbol('x', 0), first_pose)

    for t in range(len(refined_traj) - 1):
        x_t, y_t, theta_t = refined_traj[t]
        x_t1, y_t1, theta_t1 = refined_traj[t + 1]
        dx_world = x_t1 - x_t
        dy_world = y_t1 - y_t
        dtheta = np.arctan2(np.sin(theta_t1 - theta_t), np.cos(theta_t1 - theta_t))  #change back?
        cos_t = np.cos(theta_t)
        sin_t = np.sin(theta_t)
        dx_local = cos_t * dx_world + sin_t * dy_world
        dy_local = -sin_t * dx_world + cos_t * dy_world
        relative_pose = gtsam.Pose2(dx_local, dy_local, dtheta)
        graph.add(gtsam.BetweenFactorPose2(gtsam.symbol('x', t), gtsam.symbol('x', t + 1), relative_pose, odom_noise))
        pose_t1 = gtsam.Pose2(x_t1, y_t1, theta_t1)
        initial_estimate.insert(gtsam.symbol('x', t + 1), pose_t1)
    
    logging.info('Factor graph constructed')
    logging.info(f'Nodes: {initial_estimate.size()}')
    logging.info(f'Sequential factors: {graph.size()}')
    return graph, initial_estimate, refined_traj


def compute_icp_fitness_score(source_pc, target_pc, pose_matrix):
    """
    Compute ICP fitness score (mean square error of correspondences)
    Parameters:
        source_pc: (N, 2) source points
        target_pc: (M, 2) target points
        pose_matrix: (3, 3) transformation matrix
    Returns:
        fitness_score: MSE of correspondences (lower is better)
    """
    R = pose_matrix[:2, :2]
    p = pose_matrix[:2, 2]
    correspondences = find_correspondences(source_pc, target_pc, R, p)
    
    if len(correspondences) == 0:
        return float('inf')

    matched_target = np.array([target_pc[i] for i, j in correspondences])
    matched_source = np.array([source_pc[j] for i, j in correspondences])
    transformed_matched = (R @ matched_source.T).T + p
    errors = np.linalg.norm(matched_target - transformed_matched, axis=1)
    mse = np.mean(errors ** 2)
    return mse

def add_fixed_interval_loop_closures(graph, refined_traj, lidar_data, interval=10, fitness_threshold=0.1):
    """
    Fixed-interval loop closure: Add loop closure every 'interval' poses
    Parameters:
        graph:  gtsam.NonlinearFactorGraph
            Pose graph containing:
            - 1 PriorFactorPose2 on x0
            - (T - 1) BetweenFactorPose2 sequential odometry constraints
        refined_traj: ndarray of shape (T, 3), ICP-refined trajectory used both to construct factors and to initialize the graph. Each row is (x, y, theta)
        lidar_data: dict consisting of all the hokuyo keys and values
        interval: int, number of fixed intervals after which a loop constraint needs to be introduced (default value of 10)
        fitness_threshold: float, threshold that ICP fitness score needs to be below
    Returns:
        num_loop_closures: int, number of fixed-interval loop closures
    """
    logging.info(f'Fixed-Interval Loop Closures')
    logging.info(f'Interval: {interval} poses, Fitness threshold: {fitness_threshold}')
    loop_noise = gtsam.noiseModel.Diagonal.Sigmas(np.array([0.2, 0.2, 0.1])) #is this correct?
    num_loop_closures = 0
    
    for t in range(0, len(refined_traj) - interval, interval):
        t_future = t + interval
        
        if t_future >= len(refined_traj):
            break

        if t >= len(lidar_data['ranges']) or t_future >= len(lidar_data['ranges']):
            continue
        
        scan_t = scan_to_points(lidar_data, t)
        scan_future = scan_to_points(lidar_data, t_future)
        
        if len(scan_t) < 10 or len(scan_future) < 10:
            continue
        
        x_t, y_t, theta_t = refined_traj[t]
        x_f, y_f, theta_f = refined_traj[t_future]
        dx_world = x_f - x_t
        dy_world = y_f - y_t
        dtheta = np.arctan2(np.sin(theta_f - theta_t), np.cos(theta_f - theta_t))
        cos_t = np.cos(theta_t)
        sin_t = np.sin(theta_t)
        dx_local = cos_t * dx_world + sin_t * dy_world
        dy_local = -sin_t * dx_world + cos_t * dy_world
        init_pose = np.eye(3)
        init_pose[0, 0] = np.cos(dtheta)
        init_pose[0, 1] = -np.sin(dtheta)
        init_pose[1, 0] = np.sin(dtheta)
        init_pose[1, 1] = np.cos(dtheta)
        init_pose[0, 2] = dx_local
        init_pose[1, 2] = dy_local
        pose_matrix = icp(scan_future, scan_t, max_iterations=20, init_pose=init_pose)
        fitness = compute_icp_fitness_score(scan_future, scan_t, pose_matrix)
        
        if fitness < fitness_threshold:
            dx_refined = pose_matrix[0, 2]
            dy_refined = pose_matrix[1, 2]
            dtheta_refined = np.arctan2(pose_matrix[1, 0], pose_matrix[0, 0])
            relative_pose = gtsam.Pose2(dx_refined, dy_refined, dtheta_refined)
            graph.add(gtsam.BetweenFactorPose2(gtsam.symbol('x', t), gtsam.symbol('x', t_future), relative_pose, loop_noise))
            num_loop_closures += 1
            
            if num_loop_closures % 10 == 0:
                logging.info(f'Added loop closure {num_loop_closures}: Time t: {t}, Time t+{interval}: {t_future} (fitness: {fitness:.4f})')
    
    logging.info(f'Added {num_loop_closures} fixed-interval loop closures')
    return num_loop_closures

def add_proximity_loop_closures(graph, refined_traj, lidar_data, distance_threshold=2.0, fitness_threshold=0.1, min_separation=50):
    """
    Proximity-based loop closure: Find poses that are close in space but far in time
    Parameters:
        graph:  gtsam.NonlinearFactorGraph
            Pose graph containing:
            - 1 PriorFactorPose2 on x0
            - (T - 1) BetweenFactorPose2 sequential odometry constraints
        refined_traj: ndarray of shape (T, 3), ICP-refined trajectory used both to construct factors and to initialize the graph. Each row is (x, y, theta)
        lidar_data: dict consisting of all the hokuyo keys and values
        distance_threshold: float, distance threshold when examining poses (poses with a distance/proximity greater than this threshold don't get examined)
        fitness_threshold: float, threshold that ICP fitness score needs to be below
        min_separation: float, Minimum pose index separation to avoid near-temporal matches
    Returns:
        num_loop_closures: int, number of proximity loop closures
    """
    logging.info('Proximity-Based Loop Closures')
    logging.info(f'Distance threshold: {distance_threshold}m, Fitness threshold: {fitness_threshold}')
    logging.info(f'Minimum pose index separation: {min_separation} poses')
    loop_noise = gtsam.noiseModel.Diagonal.Sigmas(np.array([0.15, 0.15, 0.08]))
    num_loop_closures = 0
    
    for t in range(0, len(refined_traj), 5):
        x_t, y_t, theta_t = refined_traj[t]
        
        for t_other in range(t + min_separation, len(refined_traj), 5):
            if t_other >= len(refined_traj):
                break
            
            x_o, y_o, theta_o = refined_traj[t_other]
            dist = np.sqrt((x_o - x_t)**2 + (y_o - y_t)**2)
            
            if dist < distance_threshold:
                if t >= len(lidar_data['ranges']) or t_other >= len(lidar_data['ranges']):
                    continue
                
                scan_t = scan_to_points(lidar_data, t)
                scan_other = scan_to_points(lidar_data, t_other)
                
                if len(scan_t) < 10 or len(scan_other) < 10:
                    continue
                
                dx_world = x_o - x_t
                dy_world = y_o - y_t
                dtheta = theta_o - theta_t
                cos_t = np.cos(theta_t)
                sin_t = np.sin(theta_t)
                dx_local = cos_t * dx_world + sin_t * dy_world
                dy_local = -sin_t * dx_world + cos_t * dy_world
                init_pose = np.eye(3)
                init_pose[0, 0] = np.cos(dtheta)
                init_pose[0, 1] = -np.sin(dtheta)
                init_pose[1, 0] = np.sin(dtheta)
                init_pose[1, 1] = np.cos(dtheta)
                init_pose[0, 2] = dx_local
                init_pose[1, 2] = dy_local
                pose_matrix = icp(scan_other, scan_t, max_iterations=20, init_pose=init_pose)
                fitness = compute_icp_fitness_score(scan_other, scan_t, pose_matrix)
                
                if fitness < fitness_threshold:
                    dx_refined = pose_matrix[0, 2]
                    dy_refined = pose_matrix[1, 2]
                    dtheta_refined = np.arctan2(pose_matrix[1, 0], pose_matrix[0, 0])
                    relative_pose = gtsam.Pose2(dx_refined, dy_refined, dtheta_refined)
                    graph.add(gtsam.BetweenFactorPose2(gtsam.symbol('x', t), gtsam.symbol('x', t_other), relative_pose, loop_noise))  
                    num_loop_closures += 1
                    
                    if num_loop_closures % 500 == 0:
                        logging.info(f'Added loop closure {num_loop_closures}: Time t: {t}, Time t_other: {t_other} (dist: {dist:.2f}m, fitness: {fitness:.4f})')
    
    logging.info(f'Added {num_loop_closures} proximity-based loop closures')
    return num_loop_closures

def optimize_pose_graph(graph, initial_estimate):
    """
    Optimize the pose graph using GTSAM
    Parameters:
        graph:  gtsam.NonlinearFactorGraph
            Pose graph containing:
            - 1 PriorFactorPose2 on x0
            - (T - 1) BetweenFactorPose2 sequential odometry constraints
        initial_estimate : gtsam.Values, estimate of all pose variables (e.g., x0 ... xT) used as the starting point for optimization.
    Returns:
        result: gtsam.Values, Optimized pose estimates after convergence of the Levenberg-Marquardt solver.
    """
    logging.info('Optimizing Pose Graph')
    params = gtsam.LevenbergMarquardtParams()
    params.setVerbosity("ERROR")
    params.setMaxIterations(100)
    params.setRelativeErrorTol(1e-5)
    optimizer = gtsam.LevenbergMarquardtOptimizer(graph, initial_estimate, params)
    result = optimizer.optimize()
    logging.info('Optimization complete')
    logging.info(f'Initial error: {graph.error(initial_estimate):.4f}')
    logging.info(f'Final error: {graph.error(result):.4f}')
    logging.info(f'Error reduction: {(1 - graph.error(result)/graph.error(initial_estimate))*100:.2f}%')
    return result


def extract_trajectory(result, num_poses):
    """
    Extract trajectory from GTSAM result
    Parameters: 
        result: gtsam.Values, Optimized pose estimates after convergence of the Levenberg-Marquardt solver.
        num_poses: int, number of poses being considered
    Returns:
        trajectory: list, optimized trajectory of robot returned by pose graph optimization. each row is (x,y,theta) in world frame
    """
    trajectory = []

    for t in range(num_poses):
        pose = result.atPose2(gtsam.symbol('x', t))
        trajectory.append((pose.x(), pose.y(), pose.theta()))

    return trajectory


def visualize_results(refined_traj, optimized_traj, dataset_idx, method_name):
    """
    Visualize trajectories
    Parameters: 
        refined_traj: ndarray of shape (T, 3), ICP-refined trajectory used both to construct factors and to initialize the graph. Each row is (x, y, theta) in world frame
        optimized_traj: list, optimized trajectory of robot returned by pose graph optimization. each row is (x,y,theta) in world frame
        dataset_idx: int, the index of the dataset being plotted
        method_name: str, specifies fixed-interval (fixed) or proximity loop closure (possible values are "fixed" or "proximity")
    """
    x_refined, y_refined, _ = zip(*refined_traj)
    x_opt, y_opt, _ = zip(*optimized_traj)
    plt.figure(figsize=(14, 12))
    plt.plot(x_refined, y_refined, 'b-', linewidth=2, label='ICP Only (Before)', alpha=0.7)
    plt.plot(x_opt, y_opt, 'r-', linewidth=2.5, label=f'GTSAM Optimized ({method_name})')
    plt.plot(x_refined[0], y_refined[0], 'go', markersize=12, label='Start', zorder=5)
    plt.xlabel('X Position (m)', fontsize=12)
    plt.ylabel('Y Position (m)', fontsize=12)
    plt.title(f'Pose Graph Optimization - Dataset {dataset_idx} - {method_name}', fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    plt.tight_layout()
    os.makedirs('results', exist_ok=True)
    plt.savefig(f'results/pose_graph_opt_{method_name}_{dataset_idx}.png', dpi=150)
    plt.show()


def main(): 
    """
    Main function for pose graph optimization
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('data_point', type=int, help='Dataset number')
    parser.add_argument('--method', choices=['fixed', 'proximity'], help='Loop closure method')
    args = parser.parse_args()
    graph, initial_estimate, refined_traj = build_pose_graph(args.data_point)
    lidar_data = load_lidar_data(args.data_point)
    if args.method == 'fixed':
        add_fixed_interval_loop_closures(graph, refined_traj, lidar_data)
    
    if args.method == 'proximity':
        add_proximity_loop_closures(graph, refined_traj, lidar_data)
    
    logging.info('Final graph statistics:')
    logging.info(f'Total factors: {graph.size()}')
    result = optimize_pose_graph(graph, initial_estimate)
    optimized_traj = extract_trajectory(result, len(refined_traj))
    visualize_results(refined_traj, optimized_traj, args.data_point, args.method)

if __name__ == "__main__":
    main()
