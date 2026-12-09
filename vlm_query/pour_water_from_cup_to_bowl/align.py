def stage_2_subgoal_constraint1():
    """constraints: <"sub-goal constraints", "the spout of the cup", "the center of the bowl", "the spout of the cup is directly above the center of the bowl by around 10 centimeters">"""
    pc1 = get_point_cloud("the spout of the cup", -1)
    pc2 = get_point_cloud("the body of the bowl", -1)
    
    # Compute centers
    cup_spout_center = np.mean(pc1, axis=0)
    bowl_center = np.mean(pc2, axis=0)
    
    # Calculate horizontal distance
    horizontal_distance = np.linalg.norm(cup_spout_center[:2] - bowl_center[:2])
    
    # Calculate vertical distance (should be ~10cm)
    vertical_distance = cup_spout_center[2] - bowl_center[2] - 0.2
    
    cost = abs(vertical_distance) + horizontal_distance
    return cost
