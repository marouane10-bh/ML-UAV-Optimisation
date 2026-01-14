"""
Script pour analyser les 4 scénarios de boucle fermée selon le VRAI modèle P9
Utilise le modèle d'énergie rotatif-wing complet et le modèle de communication variable
"""

import numpy as np
import json
import sys
import scipy.io as sio
import os
from generate_closed_loop_scenarios import (
    load_base_parameters, 
    generate_sensor_positions,
    generate_closed_loop_trajectory
)

# Configuration pour l'affichage Unicode
try:
    if sys.platform == 'win32':
        import codecs
        if hasattr(sys.stdout, 'buffer'):
            sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
except:
    pass

def load_p9_parameters():
    """Charge les paramètres P9 depuis les fichiers .mat"""
    params = {}
    
    # Charger les paramètres d'énergie
    if os.path.exists('energy_parameters.mat'):
        energy_params = sio.loadmat('energy_parameters.mat', struct_as_record=False, squeeze_me=True)
        # Extraire les valeurs (peuvent être des arrays numpy)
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
        # Calculer d0rousA
        params['d0rousA'] = params['d0'] * params['rou'] * params['s'] * params['A']
    else:
        # Valeurs par défaut du paper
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
        
        params['B'] = safe_float(comm_params.get('B'), 2e6)  # 2 MHz
        params['D'] = safe_float(comm_params.get('D'), 500e6)  # 500 Mbits
        params['H'] = safe_float(comm_params.get('H'), 100.0)  # 100 m
        params['P_t'] = safe_float(comm_params.get('P_t'), 0.1)  # 0.1 W
        params['rou_0'] = safe_float(comm_params.get('rou_0'), 1e-6)
        params['sigma_2'] = safe_float(comm_params.get('sigma_2'), 1e-14)
        connect_radius_raw = comm_params.get('Connect_radius', 50.0)
        if isinstance(connect_radius_raw, np.ndarray):
            params['Connect_radius'] = float(connect_radius_raw.item() if connect_radius_raw.size == 1 else connect_radius_raw.flatten()[0])
        else:
            params['Connect_radius'] = float(connect_radius_raw)
        # Calculer gamma
        params['gamma'] = (params['P_t'] * params['rou_0']) / params['sigma_2']
    else:
        # Valeurs par défaut du paper
        params['B'] = 2e6  # 2 MHz
        params['D'] = 500e6  # 500 Mbits
        params['H'] = 100.0  # 100 m
        params['P_t'] = 0.1  # 0.1 W
        params['rou_0'] = 1e-6
        params['sigma_2'] = 1e-14
        params['Connect_radius'] = 50.0
        params['gamma'] = (params['P_t'] * params['rou_0']) / params['sigma_2']
    
    return params

def calculate_communication_rate(position, sensor_position, p9_params):
    """
    Calcule le taux de communication selon le modèle P9
    R(q) = B * log2(1 + gamma/(H^2 + ||q - w||^2))
    """
    dist_sq = np.linalg.norm(position - sensor_position)**2
    snr = p9_params['gamma'] / (p9_params['H']**2 + dist_sq)
    rate = p9_params['B'] * np.log2(1 + snr)
    return rate

def calculate_optimal_time(delta_m, p9_params):
    """
    Calcule le temps optimal T_m pour un segment de distance delta_m
    en minimisant l'énergie selon le modèle P9
    """
    V_max = p9_params['V_max']
    delta_max = 1.0  # m (waypoint spacing)
    
    # T_m doit satisfaire: delta_m <= T_m * V_max et delta_m <= delta_max
    T_min = delta_m / V_max
    T_max = 10.0  # limite supérieure raisonnable (s)
    
    # Optimiser T pour minimiser l'énergie approximative
    # On utilise une approximation pour trouver un bon T
    # Pour simplifier, on prend T = delta_m / V_opt où V_opt ~ 15-20 m/s
    V_opt = 18.0  # m/s (vitesse optimale approximative)
    T_opt = max(T_min, delta_m / V_opt, delta_m / V_max)
    
    return min(T_opt, T_max)

def calculate_z_m(T_m, delta_m, p9_params):
    """
    Calcule la variable auxiliaire Z_m pour le modèle d'énergie P9
    Z_m = sqrt(sqrt(T_m^4 + delta_m^4/(4*v_0^4)) - delta_m^2/(2*v_0^2))
    """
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
    """
    Calcule Y_m = delta_m^3 / T_m^2 (minimum selon contrainte)
    """
    if T_m > 1e-6:
        Y_m = (delta_m**3) / (T_m**2)
    else:
        Y_m = 0
    return Y_m

def calculate_p9_energy(delta_m, T_m, p9_params):
    """
    Calcule l'énergie selon le modèle P9 complet:
    E_m = P_0*(T_m + (3/U_tip^2)*delta_m^2/T_m) + P_i*Z_m + 0.5*d0rousA*Y_m
    """
    P_0 = p9_params['P_0']
    P_i = p9_params['P_i']
    U_tip = p9_params['U_tip']
    d0rousA = p9_params['d0rousA']
    
    # Terme 1: P_0 * (T_m + (3/U_tip^2) * delta_m^2 / T_m)
    if T_m > 1e-6:
        term1 = P_0 * (T_m + (3 / (U_tip**2)) * (delta_m**2) / T_m)
    else:
        term1 = P_0 * T_m
    
    # Terme 2: P_i * Z_m
    Z_m = calculate_z_m(T_m, delta_m, p9_params)
    term2 = P_i * Z_m
    
    # Terme 3: 0.5 * d0rousA * Y_m
    Y_m = calculate_y_m(delta_m, T_m)
    term3 = 0.5 * d0rousA * Y_m
    
    E_m = term1 + term2 + term3
    
    return E_m

def calculate_trajectory_metrics_p9(trajectory, center_point, sensor_locations, connect_radius, p9_params):
    """
    Calcule les métriques selon le VRAI modèle P9
    """
    # Distance totale
    total_distance = 0
    segments = []
    for i in range(len(trajectory) - 1):
        delta = np.linalg.norm(trajectory[i+1] - trajectory[i])
        total_distance += delta
        segments.append(delta)
    
    # Ajouter la distance du dernier point au premier (boucle fermée)
    if len(trajectory) > 1:
        delta_loop = np.linalg.norm(trajectory[-1] - trajectory[0])
        total_distance += delta_loop
        segments.append(delta_loop)
    
    # Calculer les temps optimaux et énergies pour chaque segment selon P9
    total_time = 0
    total_energy = 0
    total_data_collected = 0
    
    for i, delta_m in enumerate(segments):
        # Temps optimal pour ce segment
        T_m = calculate_optimal_time(delta_m, p9_params)
        total_time += T_m
        
        # Énergie selon le modèle P9
        E_m = calculate_p9_energy(delta_m, T_m, p9_params)
        total_energy += E_m
        
        # Vérifier la collecte de données si dans une zone de communication
        if i < len(trajectory) - 1:
            point = trajectory[i]
            # Trouver le capteur le plus proche
            min_dist = float('inf')
            closest_sensor = None
            for sensor_loc in sensor_locations:
                dist = np.linalg.norm(point - sensor_loc)
                if dist <= connect_radius and dist < min_dist:
                    min_dist = dist
                    closest_sensor = sensor_loc
            
            if closest_sensor is not None:
                # Taux de communication à ce point
                rate = calculate_communication_rate(point, closest_sensor, p9_params)
                # Données collectées = taux * temps
                data_collected = rate * T_m
                total_data_collected += data_collected
    
    # AoI = temps total (pour un capteur simple)
    aoi_contribution = total_time
    
    # Vérifier que suffisamment de données sont collectées
    data_requirement = p9_params['D'] / len(sensor_locations)  # Données par capteur
    data_collection_success = total_data_collected >= data_requirement * 0.8  # 80% du minimum
    
    # Distance minimale moyenne aux capteurs
    min_distances = []
    for sensor_loc in sensor_locations:
        min_dist = min([np.linalg.norm(point - sensor_loc) for point in trajectory])
        min_distances.append(min_dist)
    avg_min_distance = np.mean(min_distances)
    
    # Ratio de temps dans les zones
    in_zone_ratio = 0
    for point in trajectory:
        in_any_zone = False
        for sensor_loc in sensor_locations:
            if np.linalg.norm(point - sensor_loc) <= connect_radius:
                in_any_zone = True
                break
        if in_any_zone:
            in_zone_ratio += 1
    in_zone_ratio = in_zone_ratio / len(trajectory) if len(trajectory) > 0 else 0
    
    return {
        'total_distance': total_distance,
        'total_time': total_time,
        'avg_min_distance': avg_min_distance,
        'energy_consumption': total_energy,
        'aoi_contribution': aoi_contribution,
        'in_zone_ratio': in_zone_ratio,
        'num_waypoints': len(trajectory),
        'data_collected': total_data_collected,
        'data_collection_success': data_collection_success
    }

def analyze_closed_loop_scenarios_p9():
    """Analyse tous les scénarios de boucle fermée selon le modèle P9"""
    print("=" * 60)
    print("Analyse des scénarios de boucle fermée (MODÈLE P9 COMPLET)")
    print("=" * 60)
    
    # Charger les paramètres P9
    p9_params = load_p9_parameters()
    print(f"\nParamètres P9 chargés:")
    print(f"  P_0 = {p9_params['P_0']:.2f} W, P_i = {p9_params['P_i']:.2f} W")
    print(f"  V_max = {p9_params['V_max']:.1f} m/s, H = {p9_params['H']:.1f} m")
    print(f"  D = {p9_params['D']/1e6:.0f} Mbits, B = {p9_params['B']/1e6:.1f} MHz\n")
    
    # Charger les paramètres de base
    base_params = load_base_parameters()
    base_radius = base_params['Connect_radius'] * 0.2  # Rayon réduit pour visualisation
    center_point = (base_params['tem_ini_point'] + base_params['tem_fin_point']) / 2
    area_size = np.linalg.norm(base_params['tem_fin_point'] - base_params['tem_ini_point'])
    sensor_radius = min(area_size * 0.25, base_radius * 4.0)
    
    # Rayons pour les deux scénarios
    scenario1_radius = base_radius
    scenario2_radius = base_radius * 2.5
    
    # Structures à analyser
    structures = ['random', 'hexagon']
    
    # Paramètre lambda pour P9 (balancé)
    lambda_val = 0.5
    
    results = []
    
    for structure in structures:
        print(f"\n{'='*60}")
        print(f"Analyse de la structure: {structure}")
        print(f"{'='*60}")
        
        # Fixer le seed pour random
        if structure == 'random':
            np.random.seed(42)
        
        # Générer les positions des capteurs (identiques pour les deux scénarios)
        sensor_locations = generate_sensor_positions(
            6, structure, center=center_point, radius=sensor_radius
        )
        
        # Positionner le point de départ/arrivée
        max_sensor_dist = max([np.linalg.norm(sensor - center_point) for sensor in sensor_locations])
        base_station_distance = max(max_sensor_dist * 2.0, area_size * 0.4)
        direction = base_params['tem_fin_point'] - base_params['tem_ini_point']
        if np.linalg.norm(direction) < 1e-6:
            direction = np.array([0, 1])
        direction = direction / np.linalg.norm(direction)
        start_end_point = center_point + direction * base_station_distance
        
        # Analyser les deux scénarios
        for scenario_num, radius in enumerate([scenario1_radius, scenario2_radius], 1):
            scenario_name = f"Scenario {scenario_num}"
            radius_label = "Normal Radius" if scenario_num == 1 else "Increased Radius"
            
            print(f"\n  {scenario_name} ({radius_label}), Communication radius = {radius:.2f} m")
            
            # Générer la trajectoire
            trajectory = generate_closed_loop_trajectory(
                start_end_point, sensor_locations, radius
            )
            
            # Calculer les métriques selon P9
            metrics = calculate_trajectory_metrics_p9(
                trajectory, center_point, sensor_locations, radius, p9_params
            )
            
            # Calculer la fonction objectif de P9
            objective_value = lambda_val * metrics['aoi_contribution'] + (1 - lambda_val) * metrics['energy_consumption']
            
            result = {
                'structure': structure.capitalize(),
                'scenario': scenario_name,
                'radius_label': radius_label,
                'communication_radius': float(radius),
                'lambda': float(lambda_val),
                'total_distance': float(metrics['total_distance']),
                'total_time': float(metrics['total_time']),
                'energy_consumption': float(metrics['energy_consumption']),
                'aoi_contribution': float(metrics['aoi_contribution']),
                'objective_p9': float(objective_value),
                'avg_min_distance': float(metrics['avg_min_distance']),
                'in_zone_ratio': float(metrics['in_zone_ratio']),
                'data_collected': float(metrics['data_collected']),
                'data_collection_success': bool(metrics['data_collection_success'])
            }
            
            results.append(result)
            
            print(f"    Distance = {metrics['total_distance']:.2f} m")
            print(f"    Temps = {metrics['total_time']:.2f} s")
            print(f"    Énergie = {metrics['energy_consumption']:.2f} J (modèle P9)")
            print(f"    AoI = {metrics['aoi_contribution']:.2f} s")
            print(f"    Objectif P9 = {objective_value:.2f}")
            print(f"    Données collectées = {metrics['data_collected']/1e6:.2f} Mbits")
    
    return results

def generate_comparison_table(results):
    """Génère un tableau de comparaison"""
    print("\n" + "=" * 80)
    print("TABLEAU DE COMPARAISON (MODÈLE P9 COMPLET)")
    print("=" * 80)
    
    # En-têtes du tableau
    print("\n{:<12} {:<20} {:<12} {:<12} {:<15} {:<12} {:<12}".format(
        "Structure", "Scenario", "Distance (m)", "Time (s)", "Energy P9 (J)", "AoI (s)", "Objective P9"
    ))
    print("-" * 110)
    
    for row in results:
        print("{:<12} {:<20} {:<12.2f} {:<12.2f} {:<15.2f} {:<12.2f} {:<12.2f}".format(
            row['structure'],
            row['radius_label'],
            row['total_distance'],
            row['total_time'],
            row['energy_consumption'],
            row['aoi_contribution'],
            row['objective_p9']
        ))
    
    return results

def save_results_to_file(results):
    """Sauvegarde les résultats dans un fichier JSON"""
    with open('closed_loop_results_p9.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ Données sauvegardées dans: closed_loop_results_p9.json")

if __name__ == "__main__":
    try:
        # Analyser tous les scénarios avec le modèle P9
        results = analyze_closed_loop_scenarios_p9()
        
        # Générer le tableau de comparaison
        generate_comparison_table(results)
        
        # Sauvegarder les résultats
        save_results_to_file(results)
        
        print("\n" + "=" * 60)
        print("✓ Analyse terminée avec succès (MODÈLE P9 COMPLET)!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ Erreur: {e}")
        import traceback
        traceback.print_exc()

