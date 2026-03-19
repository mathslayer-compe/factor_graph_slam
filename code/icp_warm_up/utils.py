import os
import scipy.io as sio
import numpy as np
import open3d as o3d
import logging
from scipy.spatial import KDTree

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def read_canonical_model(model_name):
  '''
  Read canonical model from .mat file
  model_name: str, 'drill' or 'liq_container'
  return: numpy array, (N, 3)
  '''
  model_fname = os.path.join('./data', model_name, 'model.mat')
  model = sio.loadmat(model_fname)

  cano_pc = model['Mdata'].T / 1000.0 # convert to meter

  return cano_pc


def load_pc(model_name, id):
  '''
  Load point cloud from .npy file
  model_name: str, 'drill' or 'liq_container'
  id: int, point cloud id
  return: numpy array, (N, 3)
  '''
  pc_fname = os.path.join('./data', model_name, '%d.npy' % id)
  pc = np.load(pc_fname)

  return pc

def find_correspondences(source_pc, target_pc, R, p):
  """Find correspondences between source and target point clouds given the current transformation
  Parameters:
    source_pc: numpy array, (N, 3)
    target_pc: numpy array, (N, 3)
    R: numpy array, (3, 3), rotation matrix
    p: numpy array, (3,), translation vector
  Returns:
    correspondences: list of tuples, [(i, j), ...] where i is index in target_pc and j is index in source_pc
  """
  transformed_source = (R @ source_pc.T).T + p
  tree = KDTree(transformed_source)
  distances, indices = tree.query(target_pc)
  correspondences = [(i, indices[i]) for i in range(len(target_pc))]
  return correspondences

def kabsch(source_pc, target_pc, correspondences):
  """Compute the optimal rotation and translation using the Kabsch algorithm given correspondences
  Parameters:
    source_pc: numpy array, (N, 3)
    target_pc: numpy array, (N, 3)
    correspondences: list of tuples, [(i, j), ...] where i is index in target_pc and j is index in source_pc
  Returns:
    R: numpy array, (3, 3), optimal rotation matrix
    p: numpy array, (3,), optimal translation vector
  """
  matched_target = np.array([target_pc[i] for i, j in correspondences])
  matched_source = np.array([source_pc[j] for i, j in correspondences])
  source_centroid = np.mean(matched_source, axis=0)
  target_centroid = np.mean(matched_target, axis=0)
  source_centered = matched_source - source_centroid
  target_centered = matched_target - target_centroid
  Q = target_centered.T @ source_centered 
  U, S, Vt = np.linalg.svd(Q)
  diag = np.eye(3)
  diag[2, 2] = np.linalg.det(U @ Vt)
  R = U @ diag @ Vt
  p = target_centroid - R @ source_centroid
  return R, p

def icp(source_pc, target_pc, max_iterations=20, init_pose=None):
  """Perform ICP algorithm to find the best transformation from source_pc to target_pc
  Parameters:
    source_pc: numpy array, (N, 3)
    target_pc: numpy array, (N, 3)
    max_iterations: int, maximum number of ICP iterations
    init_pose: numpy array, (4, 4), initial pose for ICP (optional)
  Returns:
    pose: numpy array, (4, 4), estimated transformation from source_pc to target_pc
  """
  if init_pose is None:
    pose = np.eye(4)
  else:
    pose = init_pose.copy()

  for iteration in range(max_iterations):
    R = pose[:3, :3]
    p = pose[:3, 3]
    correspondences = find_correspondences(source_pc, target_pc, R, p)
    R_new, p_new = kabsch(source_pc, target_pc, correspondences)
    pose[:3, :3] = R_new
    pose[:3, 3] = p_new
    logging.info(f"Iteration {iteration + 1}: R = \n{R_new}, p = {p_new}")
    
  return pose

def icp_with_multiple_initializations(source_pc, target_pc, num_angles=12, max_iterations=20):
  """
  Perform ICP with multiple initial points over a linspace of num_angles from 0 to 2*pi
  Parameters:
    source_pc: numpy array, (N, 3)
    target_pc: numpy array, (N, 3)
    max_iterations: int, maximum number of ICP iterations
    num_angles: int, number of angles from 0 to 2*pi that serve as initial pose angles
  Returns:
    best_pose: numpy array, (4, 4), best estimated transformation from source_pc to target_pc after running icp across num_angles angles
  """
  best_pose = None
  best_error = float('inf')
  best_angle = 0
  angles = np.linspace(0, 2*np.pi, num_angles, endpoint=False)
    
  for i, angle in enumerate(angles):
    logging.info(f"Attempt {i+1}/{num_angles}: Yaw angle (degrees) = {np.degrees(angle):.1f}")
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    init_R = np.array([[cos_a, -sin_a, 0],
            [sin_a,  cos_a, 0],
            [0,      0,     1]])
    init_pose = np.eye(4)
    init_pose[:3, :3] = init_R
    pose = icp(source_pc, target_pc, max_iterations=max_iterations, init_pose=init_pose)
    transformed_source = (pose[:3, :3] @ source_pc.T).T + pose[:3, 3]
    errors = []

    for z_point in transformed_source:
        dists = np.linalg.norm(target_pc - z_point, axis=1)
        errors.append(np.min(dists))
    
    mean_error = np.mean(errors)
    logging.info(f"Final mean error: {mean_error:.6f}")
    
    if mean_error < best_error:
      best_error = mean_error
      best_pose = pose.copy()
      best_angle = angle
    
  logging.info(f"BEST RESULT:")
  logging.info(f"  Best initial angle: {np.degrees(best_angle):.1f}°")
  logging.info(f"  Best error: {best_error:.6f}")
  return best_pose

def visualize_icp_result(source_pc, target_pc, pose):
  '''
  Visualize the result of ICP
  source_pc: numpy array, (N, 3)
  target_pc: numpy array, (N, 3)
  pose: SE(4) numpy array, (4, 4)
  '''
  source_pcd = o3d.geometry.PointCloud()
  source_pcd.points = o3d.utility.Vector3dVector(source_pc.reshape(-1, 3))
  source_pcd.paint_uniform_color([0, 0, 1])

  target_pcd = o3d.geometry.PointCloud()
  target_pcd.points = o3d.utility.Vector3dVector(target_pc.reshape(-1, 3))
  target_pcd.paint_uniform_color([1, 0, 0])

  source_pcd.transform(pose)

  o3d.visualization.draw_geometries([source_pcd, target_pcd])
