"""
Script pour optimiser les trajectoires en résolvant P9
Utilise une version simplifiée de SCA pour optimiser les waypoints
"""

import numpy as np
import scipy.optimize as opt
from scipy.optimize import minimize
from scipy.interpolate import interp1d
import scipy.io as sio
import os

def load_p9_parameters():
    """Charge les paramètres P9 depuis les fichiers .mat"""
    params = {}
    
    # Charger les paramètres d'énergie
    if os.path.exists('energy_parameters.mat'):
        energy_params = sio.loadmat('energy_parameters.mat', struct_as_record=False, squeeze_me=True)
        def safe_float(value, default):
            if isinstance(value, np.ndarray):
                return float(value.item() if value.size == 1 else value.flatten()[0])
            return float(value) if value is not None else default
        
        params['P_0'] = safe_float(energy_params.get('P_0'), 79.86)
        params['P_i'] = safe_float(energy_params.get('P_i'), 88.63)
        params['U_tip'] = safe_float(energy_params.get('U_tip'), 120.0)
        params['v_0'] = safe_float(energy_params.get('v_0'), 4.03)
        params['d0'] = safe_float(energy_params.get('d0'), 0.6)
        params['s'] = safe_float(energy_params.get('s'), 0.05)
        params['rou'] = safe_float(energy_params.get('rou'), 1.225)
        params['A'] = safe_float(energy_params.get('A'), 0.503)
        params['V_max'] = safe_float(energy_params.get('V_max'), 30.0)
        params['d0rousA'] = params['d0'] * params['rou'] * params['s'] * params['A']
    else:
        params['P_0'] = 79.86
        params['P_i'] = 88.63
        params['U_tip'] = 120.0
        params['v_0'] = 4.03
        params['d0'] = 0.6
        params['s'] = 0.05
        params['rou'] = 1.225
        params['A'] = 0.503
        params['V_max'] = 30.0
        params['d0rousA'] = params['d0'] * params['rou'] * params['s'] * params['A']
    
    # Charger les paramètres de communication
    if os.path.exists('comm_parameters.mat'):
        comm_params = sio.loadmat('comm_parameters.mat', struct_as_record=False, squeeze_me=True)
        def safe_float(value, default):
            if isinstance(value, np.ndarray):
                return float(value.item() if value.size == 1 else value.flatten()[0])
            return float(value) if value is not None else default
        
        params['B'] = safe_float(comm_params.get('B'), 2e6)
        params['D'] = safe_float(comm_params.get('D'), 500e6)
        params['H'] = safe_float(comm_params.get('H'), 100.0)
        params['P_t'] = safe_float(comm_params.get('P_t'), 0.1)
        params['rou_0'] = safe_float(comm_params.get('rou_0'), 1e-6)
        params['sigma_2'] = safe_float(comm_params.get('sigma_2'), 1e-14)
        connect_radius_raw = comm_params.get('Connect_radius', 50.0)
        if isinstance(connect_radius_raw, np.ndarray):
            params['Connect_radius'] = float(connect_radius_raw.item() if connect_radius_raw.size == 1 else connect_radius_raw.flatten()[0])
        else:
            params['Connect_radius'] = float(connect_radius_raw)
        params['gamma'] = (params['P_t'] * params['rou_0']) / params['sigma_2']
    else:
        params['B'] = 2e6
        params['D'] = 500e6
        params['H'] = 100.0
        params['P_t'] = 0.1
        params['rou_0'] = 1e-6
        params['sigma_2'] = 1e-14
        params['Connect_radius'] = 50.0
        params['gamma'] = (params['P_t'] * params['rou_0']) / params['sigma_2']
    
    return params

def calculate_z_m(T_m, delta_m, p9_params):
    """Calcule Z_m pour le modèle P9"""
    v_0 = p9_params['v_0']
    v_0_4 = v_0**4
    v_0_2 = v_0**2
    
    term1 = T_m**4
    term2 = delta_m**4 / (4 * v_0_4)
    term3 = delta_m**2 / (2 * v_0_2)
    
    inner_sqrt = np.sqrt(term1 + term2)
    Z_m = np.sqrt(max(0, inner_sqrt - term3))
    return Z_m

def calculate_y_m(delta_m, T_m):
    """Calcule Y_m = delta_m^3 / T_m^2"""
    if T_m > 1e-6:
        return (delta_m**3) / (T_m**2)
    return 0

def calculate_p9_energy_segment(delta_m, T_m, p9_params):
    """Calcule l'énergie pour un segment selon P9"""
    P_0 = p9_params['P_0']
    P_i = p9_params['P_i']
    U_tip = p9_params['U_tip']
    d0rousA = p9_params['d0rousA']
    
    if T_m > 1e-6:
        term1 = P_0 * (T_m + (3 / (U_tip**2)) * (delta_m**2) / T_m)
    else:
        term1 = P_0 * T_m
    
    Z_m = calculate_z_m(T_m, delta_m, p9_params)
    term2 = P_i * Z_m
    
    Y_m = calculate_y_m(delta_m, T_m)
    term3 = 0.5 * d0rousA * Y_m
    
    return term1 + term2 + term3

def calculate_communication_rate(position, sensor_position, p9_params):
    """Calcule le taux de communication"""
    dist_sq = np.linalg.norm(position - sensor_position)**2
    snr = p9_params['gamma'] / (p9_params['H']**2 + dist_sq)
    rate = p9_params['B'] * np.log2(1 + snr)
    return rate

def p9_objective_function(waypoints_flat, start_point, end_point, sensor_locations, connect_radius, p9_params, lambda_val):
    """
    Fonction objectif P9 à minimiser
    waypoints_flat: array 1D de [q1_x, q1_y, q2_x, q2_y, ..., T1, T2, ...]
    """
    num_waypoints = len(waypoints_flat) // 3  # x, y, T pour chaque waypoint
    waypoints = waypoints_flat[:2*num_waypoints].reshape(num_waypoints, 2)
    T_values = waypoints_flat[2*num_waypoints:]
    
    # Reconstruire la trajectoire complète (start -> waypoints -> end)
    full_trajectory = np.vstack([start_point.reshape(1, -1), waypoints, end_point.reshape(1, -1)])
    
    # Calculer les distances et énergies
    total_time = 0
    total_energy = 0
    
    for i in range(len(full_trajectory) - 1):
        delta_m = np.linalg.norm(full_trajectory[i+1] - full_trajectory[i])
        
        if i < len(T_values):
            T_m = max(T_values[i], delta_m / p9_params['V_max'], 0.1)
        else:
            T_m = max(delta_m / p9_params['V_max'], 0.1)
        
        total_time += T_m
        E_m = calculate_p9_energy_segment(delta_m, T_m, p9_params)
        total_energy += E_m
    
    # Pénalité pour les contraintes de communication
    # Avec un rayon plus grand, on peut être plus loin des capteurs
    penalty = 0
    if len(sensor_locations) > 0:
        for waypoint in waypoints:
            sensor_dists = [np.linalg.norm(waypoint - sensor) for sensor in sensor_locations]
            if sensor_dists:
                min_dist_to_sensor = min(sensor_dists)
                if min_dist_to_sensor > connect_radius * 1.05:  # 5% de marge (plus strict)
                    penalty += 1000 * (min_dist_to_sensor - connect_radius * 1.05)**2
    
    # Objectif P9
    objective = lambda_val * total_time + (1 - lambda_val) * total_energy + penalty
    
    return objective

def optimize_trajectory_p9(start_point, end_point, sensor_locations, connect_radius, p9_params, lambda_val=0.5, num_waypoints=10):
    """
    Optimise une trajectoire en résolvant P9
    Retourne la trajectoire optimisée
    """
    # Initialisation : trajectoire linéaire avec waypoints intermédiaires
    initial_waypoints = []
    for i in range(1, num_waypoints + 1):
        alpha = i / (num_waypoints + 1)
        waypoint = start_point + alpha * (end_point - start_point)
        initial_waypoints.append(waypoint)
    
    initial_waypoints = np.array(initial_waypoints)
    
    # Initialiser les temps
    initial_T = []
    for i in range(num_waypoints):
        if i == 0:
            delta = np.linalg.norm(initial_waypoints[i] - start_point)
        else:
            delta = np.linalg.norm(initial_waypoints[i] - initial_waypoints[i-1])
        initial_T.append(max(delta / p9_params['V_max'], 0.1))
    
    # Variables d'optimisation : [q1_x, q1_y, ..., qN_x, qN_y, T1, ..., TN]
    x0 = np.hstack([initial_waypoints.flatten(), initial_T])
    
    # Contraintes : waypoints dans les zones de communication
    # Avec un rayon plus grand, les bounds peuvent être plus larges
    bounds = []
    for i in range(num_waypoints):
        # x, y peuvent varier dans une zone autour des capteurs
        # Utiliser le rayon complet pour permettre des trajectoires plus directes
        if len(sensor_locations) > 0:
            center = np.mean(sensor_locations, axis=0)
            sensor_dists = [np.linalg.norm(sensor - center) for sensor in sensor_locations]
            max_sensor_dist = max(sensor_dists) if sensor_dists else connect_radius
        else:
            # Pas de capteurs : utiliser le milieu entre start et end
            center = (start_point + end_point) / 2
            max_sensor_dist = np.linalg.norm(start_point - end_point) / 2
        bound_radius = max_sensor_dist + connect_radius * 1.5  # Permettre d'utiliser le rayon complet
        bounds.append((center[0] - bound_radius, center[0] + bound_radius))
        bounds.append((center[1] - bound_radius, center[1] + bound_radius))
    
    # Temps positifs
    for i in range(num_waypoints):
        bounds.append((0.1, 10.0))
    
    # Optimisation
    print(f"    Optimisation P9 en cours... ({num_waypoints} waypoints)")
    
    try:
        result = minimize(
            p9_objective_function,
            x0,
            args=(start_point, end_point, sensor_locations, connect_radius, p9_params, lambda_val),
            method='L-BFGS-B',
            bounds=bounds,
            options={'maxiter': 100, 'disp': False}
        )
        
        # Extraire la trajectoire optimisée
        optimized_waypoints = result.x[:2*num_waypoints].reshape(num_waypoints, 2)
        optimized_trajectory = np.vstack([
            start_point.reshape(1, -1),
            optimized_waypoints,
            end_point.reshape(1, -1)
        ])
        
        # Appliquer un léger lissage pour des courbes plus naturelles
        if len(optimized_trajectory) > 3:
            optimized_trajectory = smooth_trajectory_with_arcs(optimized_trajectory, smoothing_factor=0.15)
            # Réassurer les points de départ et d'arrivée
            optimized_trajectory[0] = start_point
            optimized_trajectory[-1] = end_point
        
        print(f"    ✓ Optimisation terminée (objectif: {result.fun:.2f})")
        return optimized_trajectory
        
    except Exception as e:
        print(f"    ⚠ Erreur d'optimisation: {e}, utilisation de la trajectoire initiale")
        return np.vstack([start_point.reshape(1, -1), initial_waypoints, end_point.reshape(1, -1)])

def optimize_closed_loop_trajectory_p9(start_end_point, sensor_locations, connect_radius, p9_params, lambda_val=0.5):
    """
    Optimise une trajectoire en boucle fermée en résolvant P9
    """
    num_sensors = len(sensor_locations)
    
    # Trouver l'ordre de visite optimal (plus proche voisin)
    unvisited = list(range(num_sensors))
    current_pos = start_end_point.copy()
    visit_order = []
    
    for _ in range(num_sensors):
        if not unvisited:
            break
        min_dist = float('inf')
        next_sensor_idx = unvisited[0]
        for idx in unvisited:
            dist = np.linalg.norm(current_pos - sensor_locations[idx])
            if dist < min_dist:
                min_dist = dist
                next_sensor_idx = idx
        visit_order.append(next_sensor_idx)
        unvisited.remove(next_sensor_idx)
        current_pos = sensor_locations[next_sensor_idx].copy()
    
    # Optimiser chaque segment de la trajectoire
    optimized_segments = []
    current_position = start_end_point.copy()
    
    # Optimiser le chemin vers chaque capteur
    for idx, sensor_idx in enumerate(visit_order):
        target_sensor = sensor_locations[sensor_idx]
        
        # Point d'entrée dans la zone - utiliser le rayon complet pour permettre des trajectoires plus courtes
        # Avec un rayon plus grand, on peut passer plus loin du capteur tout en restant dans la zone
        dir_to_sensor = target_sensor - current_position
        dist_to_sensor = np.linalg.norm(dir_to_sensor)
        
        # Si on est déjà dans la zone, entrer directement
        if dist_to_sensor <= connect_radius:
            entry_point = current_position.copy()
        elif dist_to_sensor > 1e-6:
            # Entrer à la limite de la zone (utiliser le rayon complet)
            entry_point = target_sensor - connect_radius * (dir_to_sensor / dist_to_sensor)
        else:
            entry_point = target_sensor + np.array([connect_radius, 0])
        
        # Point de sortie - optimiser pour la trajectoire la plus courte
        if idx < len(visit_order) - 1:
            next_sensor = sensor_locations[visit_order[idx + 1]]
            dir_from_sensor = next_sensor - target_sensor
        else:
            dir_from_sensor = start_end_point - target_sensor
        
        dist_from_sensor = np.linalg.norm(dir_from_sensor)
        # Si le prochain point est dans la zone, sortir directement vers lui
        if dist_from_sensor <= connect_radius:
            if idx < len(visit_order) - 1:
                exit_point = next_sensor.copy()
            else:
                exit_point = start_end_point.copy()
        elif dist_from_sensor > 1e-6:
            # Sortir à la limite de la zone vers la direction du prochain point
            exit_point = target_sensor + connect_radius * (dir_from_sensor / dist_from_sensor)
        else:
            exit_point = target_sensor + np.array([-connect_radius, 0])
        
        # Segment initial : current_position -> entry_point (si nécessaire)
        if idx == 0 and np.linalg.norm(current_position - entry_point) > 1e-6:
            # Optimiser ce segment initial avec P9 pour avoir des courbes lisses
            dist_init = np.linalg.norm(current_position - entry_point)
            num_waypoints_init = max(3, min(10, int(dist_init / 5)))
            try:
                initial_segment = optimize_trajectory_p9(
                    current_position, entry_point, [], connect_radius, 
                    p9_params, lambda_val, num_waypoints_init
                )
                if len(initial_segment) > 1:
                    optimized_segments.append(initial_segment[:-1])  # Exclure le dernier point
                elif len(initial_segment) == 1:
                    optimized_segments.append(initial_segment)
            except:
                # Fallback : segment linéaire lisse
                num_points = max(5, int(dist_init / 2))
                initial_segment = np.linspace(current_position, entry_point, num_points).reshape(-1, 2)
                optimized_segments.append(initial_segment[:-1])
        
        # Optimiser le segment entry -> exit en passant par la zone
        segment_start = entry_point
        segment_end = exit_point
        dist_segment = np.linalg.norm(segment_start - segment_end)
        
        # Optimiser ce segment avec P9 pour des courbes lisses
        if dist_segment > 1e-6:
            num_waypoints_segment = max(5, min(15, int(dist_segment / 3)))
            try:
                optimized_segment = optimize_trajectory_p9(
                    segment_start, segment_end, [target_sensor], connect_radius, 
                    p9_params, lambda_val, num_waypoints_segment
                )
                if len(optimized_segment) == 0:
                    # Fallback : segment linéaire lisse
                    num_points = max(5, int(dist_segment / 2))
                    optimized_segment = np.linspace(segment_start, segment_end, num_points).reshape(-1, 2)
            except:
                # Fallback : segment linéaire lisse
                num_points = max(5, int(dist_segment / 2))
                optimized_segment = np.linspace(segment_start, segment_end, num_points).reshape(-1, 2)
        else:
            # Segment très court : juste un point
            optimized_segment = np.array([segment_start]).reshape(-1, 2)
        
        # Ajouter le segment au chemin (sans le dernier point pour éviter duplication)
        if len(optimized_segment) > 0:
            if len(optimized_segments) > 0 and len(optimized_segment) > 1:
                optimized_segments.append(optimized_segment[1:])
            else:
                optimized_segments.append(optimized_segment)
        
        current_position = exit_point.copy()
    
    # Segment final : retour au point de départ
    if len(optimized_segments) > 0:
        last_point = optimized_segments[-1][-1]
        dist_final = np.linalg.norm(last_point - start_end_point)
        if dist_final > 1e-6:
            # Optimiser le segment final avec P9 pour des courbes lisses
            num_waypoints_final = max(3, min(10, int(dist_final / 5)))
            try:
                final_segment = optimize_trajectory_p9(
                    last_point, start_end_point, [], connect_radius, 
                    p9_params, lambda_val, num_waypoints_final
                )
                if len(final_segment) == 0:
                    # Fallback : segment linéaire lisse
                    num_points = max(5, int(dist_final / 2))
                    final_segment = np.linspace(last_point, start_end_point, num_points).reshape(-1, 2)
            except:
                # Fallback : segment linéaire lisse
                num_points = max(5, int(dist_final / 2))
                final_segment = np.linspace(last_point, start_end_point, num_points).reshape(-1, 2)
            
            if len(final_segment) > 1:
                optimized_segments.append(final_segment[1:])  # Exclure le premier point (déjà inclus)
            elif len(final_segment) == 1:
                optimized_segments.append(final_segment)
    
    # Combiner tous les segments
    if optimized_segments:
        full_trajectory = np.vstack(optimized_segments)
        # S'assurer que le premier point est start_end_point et le dernier aussi (boucle fermée)
        full_trajectory[0] = start_end_point
        full_trajectory[-1] = start_end_point
        
        # Appliquer un lissage avec des arcs pour des virages plus naturels
        if len(full_trajectory) > 2:
            full_trajectory = smooth_trajectory_with_arcs(full_trajectory, smoothing_factor=0.25)
            # Réassurer les points de départ et d'arrivée après lissage
            full_trajectory[0] = start_end_point
            full_trajectory[-1] = start_end_point
    else:
        full_trajectory = np.array([start_end_point, start_end_point])
    
    return full_trajectory

def create_smooth_bezier_curve(p0, p1, p2, num_points=20):
    """
    Crée une courbe de Bézier quadratique lisse entre trois points
    p0: point de départ
    p1: point de contrôle (milieu)
    p2: point d'arrivée
    """
    t = np.linspace(0, 1, num_points)
    curve = np.zeros((num_points, 2))
    for i, ti in enumerate(t):
        curve[i] = (1 - ti)**2 * p0 + 2 * (1 - ti) * ti * p1 + ti**2 * p2
    return curve

def smooth_trajectory_with_arcs(trajectory, smoothing_factor=0.3):
    """
    Lisse une trajectoire en ajoutant des arcs de courbe aux virages
    smoothing_factor: contrôle le rayon de courbure (0.1 = très lisse, 0.5 = moins lisse)
    """
    if len(trajectory) < 3:
        return trajectory
    
    smoothed = [trajectory[0].copy()]
    
    for i in range(1, len(trajectory) - 1):
        p_prev = trajectory[i - 1]
        p_curr = trajectory[i]
        p_next = trajectory[i + 1]
        
        # Calculer les directions
        dir_in = p_curr - p_prev
        dir_out = p_next - p_curr
        
        dist_in = np.linalg.norm(dir_in)
        dist_out = np.linalg.norm(dir_out)
        
        if dist_in > 1e-6 and dist_out > 1e-6:
            dir_in_norm = dir_in / dist_in
            dir_out_norm = dir_out / dist_out
            
            # Angle entre les directions
            cos_angle = np.dot(dir_in_norm, dir_out_norm)
            cos_angle = np.clip(cos_angle, -1, 1)
            angle = np.arccos(cos_angle)
            
            # Si l'angle est significatif (> 10 degrés), créer un arc
            if angle > np.pi / 18:  # ~10 degrés
                # Point de contrôle pour la courbe de Bézier
                # Positionné à une distance proportionnelle du point de virage
                min_dist = min(dist_in, dist_out)
                control_offset = smoothing_factor * min_dist * 0.5
                
                # Direction perpendiculaire pour créer l'arc
                perp_dir = np.array([-dir_in_norm[1], dir_in_norm[0]])
                
                # Ajuster selon le sens du virage
                cross_product = dir_in_norm[0] * dir_out_norm[1] - dir_in_norm[1] * dir_out_norm[0]
                if cross_product < 0:
                    perp_dir = -perp_dir
                
                # Point de contrôle
                control_point = p_curr + control_offset * perp_dir
                
                # Créer l'arc avec Bézier
                num_arc_points = max(5, int(angle * 10 / np.pi))
                arc = create_smooth_bezier_curve(p_prev, control_point, p_next, num_arc_points)
                smoothed.extend(arc[1:-1])  # Exclure les points déjà inclus
            else:
                # Pas de virage significatif, garder le point
                smoothed.append(p_curr.copy())
        else:
            smoothed.append(p_curr.copy())
    
    smoothed.append(trajectory[-1].copy())
    return np.array(smoothed)

def optimize_multi_sensor_trajectory_p9(start_point, end_point, sensor_locations, connect_radius, p9_params, lambda_val=0.5):
    """
    Optimise une trajectoire de start_point à end_point en passant par plusieurs capteurs
    Utilise P9 pour optimiser chaque segment avec des courbes lisses
    """
    num_sensors = len(sensor_locations)
    
    # Trouver l'ordre de visite optimal (plus proche voisin)
    unvisited = list(range(num_sensors))
    current_pos = start_point.copy()
    visit_order = []
    
    for _ in range(num_sensors):
        if not unvisited:
            break
        min_dist = float('inf')
        next_sensor_idx = unvisited[0]
        for idx in unvisited:
            dist = np.linalg.norm(current_pos - sensor_locations[idx])
            if dist < min_dist:
                min_dist = dist
                next_sensor_idx = idx
        visit_order.append(next_sensor_idx)
        unvisited.remove(next_sensor_idx)
        current_pos = sensor_locations[next_sensor_idx].copy()
    
    # Optimiser chaque segment de la trajectoire
    optimized_segments = []
    current_position = start_point.copy()
    
    # Optimiser le chemin vers chaque capteur
    for idx, sensor_idx in enumerate(visit_order):
        target_sensor = sensor_locations[sensor_idx]
        
        # Point d'entrée dans la zone - utiliser le rayon complet pour permettre des trajectoires plus courtes
        dir_to_sensor = target_sensor - current_position
        dist_to_sensor = np.linalg.norm(dir_to_sensor)
        
        # Si on est déjà dans la zone, entrer directement
        if dist_to_sensor <= connect_radius:
            entry_point = current_position.copy()
        elif dist_to_sensor > 1e-6:
            # Entrer à la limite de la zone (utiliser le rayon complet)
            entry_point = target_sensor - connect_radius * (dir_to_sensor / dist_to_sensor)
        else:
            entry_point = target_sensor + np.array([connect_radius, 0])
        
        # Point de sortie - optimiser pour la trajectoire la plus courte
        if idx < len(visit_order) - 1:
            next_sensor = sensor_locations[visit_order[idx + 1]]
            dir_from_sensor = next_sensor - target_sensor
        else:
            # Dernier capteur : sortir vers end_point
            dir_from_sensor = end_point - target_sensor
        
        dist_from_sensor = np.linalg.norm(dir_from_sensor)
        # Si le prochain point est dans la zone, sortir directement vers lui
        if dist_from_sensor <= connect_radius:
            if idx < len(visit_order) - 1:
                exit_point = next_sensor.copy()
            else:
                exit_point = end_point.copy()
        elif dist_from_sensor > 1e-6:
            # Sortir à la limite de la zone vers la direction du prochain point
            exit_point = target_sensor + connect_radius * (dir_from_sensor / dist_from_sensor)
        else:
            exit_point = target_sensor + np.array([-connect_radius, 0])
        
        # Segment initial : current_position -> entry_point (si nécessaire)
        if idx == 0 and np.linalg.norm(current_position - entry_point) > 1e-6:
            # Optimiser ce segment initial avec P9 pour avoir des courbes lisses
            dist_init = np.linalg.norm(current_position - entry_point)
            num_waypoints_init = max(3, min(10, int(dist_init / 5)))
            try:
                initial_segment = optimize_trajectory_p9(
                    current_position, entry_point, [], connect_radius, 
                    p9_params, lambda_val, num_waypoints_init
                )
                if len(initial_segment) > 1:
                    optimized_segments.append(initial_segment[:-1])  # Exclure le dernier point
                elif len(initial_segment) == 1:
                    optimized_segments.append(initial_segment)
            except:
                # Fallback : segment linéaire lisse
                num_points = max(5, int(dist_init / 2))
                initial_segment = np.linspace(current_position, entry_point, num_points).reshape(-1, 2)
                optimized_segments.append(initial_segment[:-1])
        
        # Optimiser le segment entry -> exit en passant par la zone
        segment_start = entry_point
        segment_end = exit_point
        dist_segment = np.linalg.norm(segment_start - segment_end)
        
        # Optimiser ce segment avec P9 pour des courbes lisses
        if dist_segment > 1e-6:
            num_waypoints_segment = max(5, min(15, int(dist_segment / 3)))
            try:
                optimized_segment = optimize_trajectory_p9(
                    segment_start, segment_end, [target_sensor], connect_radius, 
                    p9_params, lambda_val, num_waypoints_segment
                )
                if len(optimized_segment) == 0:
                    # Fallback : segment linéaire lisse
                    num_points = max(5, int(dist_segment / 2))
                    optimized_segment = np.linspace(segment_start, segment_end, num_points).reshape(-1, 2)
            except:
                # Fallback : segment linéaire lisse
                num_points = max(5, int(dist_segment / 2))
                optimized_segment = np.linspace(segment_start, segment_end, num_points).reshape(-1, 2)
        else:
            # Segment très court : juste un point
            optimized_segment = np.array([segment_start]).reshape(-1, 2)
        
        # Ajouter le segment au chemin (sans le dernier point pour éviter duplication)
        if len(optimized_segment) > 0:
            if len(optimized_segments) > 0 and len(optimized_segment) > 1:
                optimized_segments.append(optimized_segment[1:])
            else:
                optimized_segments.append(optimized_segment)
        
        current_position = exit_point.copy()
    
    # Segment final : du dernier capteur vers end_point
    if len(optimized_segments) > 0:
        last_point = optimized_segments[-1][-1]
        dist_final = np.linalg.norm(last_point - end_point)
        if dist_final > 1e-6:
            # Optimiser le segment final avec P9 pour des courbes lisses
            num_waypoints_final = max(3, min(10, int(dist_final / 5)))
            try:
                final_segment = optimize_trajectory_p9(
                    last_point, end_point, [], connect_radius, 
                    p9_params, lambda_val, num_waypoints_final
                )
                if len(final_segment) == 0:
                    # Fallback : segment linéaire lisse
                    num_points = max(5, int(dist_final / 2))
                    final_segment = np.linspace(last_point, end_point, num_points).reshape(-1, 2)
            except:
                # Fallback : segment linéaire lisse
                num_points = max(5, int(dist_final / 2))
                final_segment = np.linspace(last_point, end_point, num_points).reshape(-1, 2)
            
            if len(final_segment) > 1:
                optimized_segments.append(final_segment[1:])  # Exclure le premier point (déjà inclus)
            elif len(final_segment) == 1:
                optimized_segments.append(final_segment)
    
    # Combiner tous les segments
    if optimized_segments:
        full_trajectory = np.vstack(optimized_segments)
        # S'assurer que le premier point est start_point et le dernier est end_point
        full_trajectory[0] = start_point
        full_trajectory[-1] = end_point
        
        # Appliquer un lissage avec des arcs pour des virages plus naturels
        if len(full_trajectory) > 2:
            full_trajectory = smooth_trajectory_with_arcs(full_trajectory, smoothing_factor=0.25)
            # Réassurer les points de départ et d'arrivée après lissage
            full_trajectory[0] = start_point
            full_trajectory[-1] = end_point
    else:
        full_trajectory = np.array([start_point, end_point])
    
    return full_trajectory

if __name__ == "__main__":
    # Test
    p9_params = load_p9_parameters()
    print("Paramètres P9 chargés")
    print(f"P_0 = {p9_params['P_0']:.2f} W, P_i = {p9_params['P_i']:.2f} W")

