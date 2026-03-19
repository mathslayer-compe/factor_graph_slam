import numpy as np
from scipy.spatial import KDTree

def find_correspondences(source_pc, target_pc, R, p, dist_thresh=1.0):
  """
  Find correspondences between source and target point clouds given the current transformation
  Parameters:
    source_pc: numpy array, (N, 2)
    target_pc: numpy array, (N, 2)
    R: numpy array, (2, 2), rotation matrix
    p: numpy array, (2,), translation vector
  Returns:
    correspondences: list of tuples, [(i, j), ...] where i is index in target_pc and j is index in source_pc
  """
  transformed_source = (R @ source_pc.T).T + p
  tree = KDTree(transformed_source)
  distances, indices = tree.query(target_pc)
  adaptive_thresh = min(np.percentile(distances, 90), dist_thresh)
  correspondences = [(i, indices[i]) for i in range(len(target_pc)) if distances[i] < adaptive_thresh]
  return correspondences

def kabsch(source_pc, target_pc, correspondences):
    """
    Compute the optimal rotation and translation using the Kabsch algorithm given correspondences
    Parameters:
        source_pc: numpy array, (N, 2)
        target_pc: numpy array, (N, 2)
        correspondences: list of tuples, [(i, j), ...] where i is index in target_pc and j is index in source_pc
    Returns:
        R: numpy array, (2, 2), optimal rotation matrix
        p: numpy array, (2,), optimal translation vector
  """   
    matched_target = np.array([target_pc[i] for i, j in correspondences])
    matched_source = np.array([source_pc[j] for i, j in correspondences])
    target_centroid = np.mean(matched_target, axis=0)
    source_centroid = np.mean(matched_source, axis=0)
    target_centered = matched_target - target_centroid
    source_centered = matched_source - source_centroid
    Q = target_centered.T @ source_centered 
    U, S, Vt = np.linalg.svd(Q)
    diag = np.eye(2)
    diag[1, 1] = np.linalg.det(U @ Vt)
    R = U @ diag @ Vt
    p = target_centroid - R @ source_centroid
    return R, p


def icp(source_pc, target_pc, max_iterations=20, init_pose=None):
    """
    Perform ICP algorithm to find the best transformation from source_pc to target_pc
    Parameters:
        source_pc: numpy array, (N, 2)
        target_pc: numpy array, (N, 2)
        max_iterations: int, maximum number of ICP iterations
        init_pose: numpy array, (3, 3), initial pose for ICP (optional)
    Returns:
        pose: numpy array, (3, 3), estimated transformation from source_pc to target_pc
  """
    if init_pose is None:
        pose = np.eye(3)
    else:
        pose = init_pose.copy()

    for iteration in range(max_iterations):
        R = pose[:2, :2]
        p = pose[:2, 2]
        correspondences = find_correspondences(source_pc, target_pc, R, p)

        if len(correspondences) < 3:
            break

        R_new, p_new = kabsch(source_pc, target_pc, correspondences)
        pose[:2, :2] = R_new
        pose[:2, 2] = p_new

    return pose
