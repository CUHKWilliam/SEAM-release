def stage_3_subgoal_constraint1():
    """constraints: <"sub-goal constraints", "the body of the cup", "the axis of the spout of the cup", "the body of the cup rotates around the axis of the spout of the cup by 80 degrees clockwise">"""
    pc1 = get_point_cloud("the body of the cup", -1)
    pc1_prev = get_point_cloud("the body of the cup", -2)
    pc2_prev = get_point_cloud("the spout of the cup", -2)
    
    # Calculate axis of the spout of the cup
    covariance_matrix = np.cov(pc2_prev.T)
    eigenvalues, eigenvectors = np.linalg.eig(covariance_matrix)
    spout_axis = eigenvectors[:, np.argmax(eigenvalues)]
    if spout_axis[np.argmax(np.abs(spout_axis))] < 0:
        spout_axis = -spout_axis
    spout_axis = spout_axis / np.linalg.norm(spout_axis)
    
    # Calculate rotation matrix for -80 degrees around normal
    angle_rad = np.radians(-80)
    K = np.array([[0, -spout_axis[2], spout_axis[1]],
                 [spout_axis[2], 0, -spout_axis[0]],
                 [-spout_axis[1], spout_axis[0], 0]])
    I = np.eye(3)
    R = I + np.sin(angle_rad)*K + (1-np.cos(angle_rad))*np.dot(K,K)
    
    # Apply rotation to previous points
    rotated_pc = np.dot(pc1_prev - np.mean(pc2_prev, axis=0), R.T) + np.mean(pc2_prev, axis=0)
    
    # Calculate alignment cost
    cost = np.linalg.norm(pc1 - rotated_pc, axis=1).sum()
    return cost

def stage_3_subgoal_constraint2():
    """constraints: <"sub-goal constraints", "the spout of the cup", "the center of the bowl", "the spout of the cup is directly above the center of the bowl by around 10 centimeters">"""
    pc1 = get_point_cloud("the spout of the cup", -1)
    pc2 = get_point_cloud("the body of the bowl", -1)
    
    cup_spout_center = np.mean(pc1, axis=0)
    bowl_center = np.mean(pc2, axis=0)
    
    horizontal_distance = np.linalg.norm(cup_spout_center[:2] - bowl_center[:2])
    vertical_distance = cup_spout_center[2] - bowl_center[2] - 0.2
    
    cost = abs(vertical_distance) + horizontal_distance
    return cost
