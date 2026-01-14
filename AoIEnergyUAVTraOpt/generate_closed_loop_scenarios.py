"""
Script pour générer des trajectoires en boucle fermée (point départ = point arrivée)
pour les configurations Random et Hexagon avec deux scénarios de rayon de communication
"""

import numpy as np
import matplotlib.pyplot as plt
import scipy.io as sio
import os
import sys

# Configuration pour l'affichage Unicode
try:
    if sys.platform == 'win32':
        import codecs
        if hasattr(sys.stdout, 'buffer'):
            sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
except:
    pass

def load_base_parameters():
    """Charge les paramètres de base depuis les fichiers .mat"""
    params = {}
    
    # Charger testdata_cvx.mat
    if os.path.exists('testdata_cvx.mat'):
        testdata = sio.loadmat('testdata_cvx.mat', struct_as_record=False, squeeze_me=True)
        ini_point = testdata.get('tem_ini_point', np.array([0, 0]))
        fin_point = testdata.get('tem_fin_point', np.array([100, 100]))
        
        if isinstance(ini_point, np.ndarray):
            ini_point = ini_point.flatten()[:2]
        if isinstance(fin_point, np.ndarray):
            fin_point = fin_point.flatten()[:2]
        
        params['tem_ini_point'] = ini_point
        params['tem_fin_point'] = fin_point
        params['user_location'] = testdata.get('user_location', np.array([50, 50]))
    else:
        params['tem_ini_point'] = np.array([0, 0])
        params['tem_fin_point'] = np.array([100, 100])
        params['user_location'] = np.array([50, 50])
    
    # Charger comm_parameters.mat pour Connect_radius
    if os.path.exists('comm_parameters.mat'):
        comm_params = sio.loadmat('comm_parameters.mat', struct_as_record=False, squeeze_me=True)
        original_radius = float(comm_params.get('Connect_radius', 30))
        # Réduire le rayon à 20% pour les figures (comme dans figure2)
        params['Connect_radius'] = original_radius * 0.2
    else:
        params['Connect_radius'] = 6.0
    
    return params

def generate_sensor_positions(num_sensors, structure_type, center, radius):
    """Génère les positions des capteurs selon la structure"""
    sensors = np.zeros((num_sensors, 2))
    
    if structure_type == 'random':
        np.random.seed(42)  # Pour reproductibilité
        angles = np.random.uniform(0, 2*np.pi, num_sensors)
        distances = np.random.uniform(0, radius, num_sensors)
        for i in range(num_sensors):
            sensors[i] = center + distances[i] * np.array([np.cos(angles[i]), np.sin(angles[i])])
    
    elif structure_type == 'hexagon':
        angles = np.linspace(0, 2*np.pi, num_sensors, endpoint=False)
        for i in range(num_sensors):
            sensors[i] = center + radius * np.array([np.cos(angles[i]), np.sin(angles[i])])
    
    return sensors

def generate_closed_loop_trajectory(center_point, sensor_locations, connect_radius):
    """
    Génère une trajectoire optimisée en boucle fermée (point départ = point arrivée)
    qui visite tous les capteurs en passant dans leur zone de communication
    """
    num_sensors = len(sensor_locations)
    num_points_per_segment = 20
    
    # Pour une boucle fermée, on commence et finissons au même point
    ini_point = center_point.copy()
    fin_point = center_point.copy()
    
    # Trouver l'ordre de visite optimal (plus proche voisin depuis le centre)
    unvisited = list(range(num_sensors))
    current_pos = ini_point.copy()
    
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
    
    # Générer la trajectoire complète en boucle fermée
    trajectory_points = []
    current_position = ini_point.copy()
    trajectory_points.append(ini_point.copy())
    
    # Visiter tous les capteurs
    for idx, sensor_idx in enumerate(visit_order):
        target_sensor = sensor_locations[sensor_idx]
        
        # Point d'entrée dans la zone
        dir_to_sensor = target_sensor - current_position
        dist_to_sensor = np.linalg.norm(dir_to_sensor)
        
        if dist_to_sensor > 1e-6:
            entry_point = target_sensor - (connect_radius * 0.9) * (dir_to_sensor / dist_to_sensor)
        else:
            entry_point = target_sensor + np.array([connect_radius * 0.9, 0])
        
        # Segment 1 : Position actuelle -> Point d'entrée
        t_seg1 = np.linspace(0, 1, num_points_per_segment // 3)
        for alpha in t_seg1[1:]:
            point = current_position + alpha * (entry_point - current_position)
            trajectory_points.append(point)
        
        # Point de sortie (direction vers le prochain capteur ou vers le centre)
        if idx < len(visit_order) - 1:
            next_sensor = sensor_locations[visit_order[idx + 1]]
            dir_from_sensor = next_sensor - target_sensor
        else:
            # Dernier capteur, direction vers le point de départ (centre)
            dir_from_sensor = fin_point - target_sensor
        
        dist_from_sensor = np.linalg.norm(dir_from_sensor)
        if dist_from_sensor > 1e-6:
            exit_point = target_sensor + (connect_radius * 0.9) * (dir_from_sensor / dist_from_sensor)
        else:
            exit_point = target_sensor + np.array([-connect_radius * 0.9, 0])
        
        # Segment 2 : Point d'entrée -> Point de sortie (dans la zone, courbe optimisée)
        t_seg2 = np.linspace(0, 1, num_points_per_segment // 2)
        for alpha in t_seg2[1:]:
            point = (1-alpha)**2 * entry_point + 2*(1-alpha)*alpha * target_sensor + alpha**2 * exit_point
            dist = np.linalg.norm(point - target_sensor)
            if dist > connect_radius * 0.9:
                direction = (point - target_sensor) / dist
                point = target_sensor + direction * connect_radius * 0.9
            trajectory_points.append(point)
        
        if np.linalg.norm(exit_point - trajectory_points[-1]) > 1e-6:
            trajectory_points.append(exit_point)
        
        current_position = exit_point.copy()
    
    # Segment final : Dernier point de sortie -> Point de départ (boucle fermée)
    if len(trajectory_points) > 0:
        last_exit = trajectory_points[-1]
        t_seg_final = np.linspace(0, 1, num_points_per_segment // 2)
        for alpha in t_seg_final[1:]:
            point = last_exit + alpha * (fin_point - last_exit)
            trajectory_points.append(point)
        if np.linalg.norm(fin_point - trajectory_points[-1]) > 1e-6:
            trajectory_points.append(fin_point.copy())
    
    return np.array(trajectory_points)

def add_arrows_to_trajectory(ax, trajectory, arrow_spacing=5):
    """Ajoute des flèches directionnelles le long de la trajectoire"""
    if len(trajectory) < 2:
        return
    
    for i in range(0, len(trajectory) - 1, arrow_spacing):
        if i + 1 < len(trajectory):
            dx = trajectory[i+1, 0] - trajectory[i, 0]
            dy = trajectory[i+1, 1] - trajectory[i, 1]
            direction = np.array([dx, dy])
            norm = np.linalg.norm(direction)
            if norm > 1e-6:
                direction = direction / norm
                ax.arrow(trajectory[i, 0], trajectory[i, 1],
                        direction[0] * 2, direction[1] * 2,
                        head_width=1.5, head_length=1.5, fc='red', ec='red', alpha=0.6)

def generate_closed_loop_figure_with_fixed_sensors(structure_type, sensor_locations, connect_radius, scenario_name):
    """Génère une figure pour une configuration en boucle fermée avec des positions de capteurs fixes"""
    params = load_base_parameters()
    
    # Ajuster le placement des capteurs autour du centre
    center_point = (params['tem_ini_point'] + params['tem_fin_point']) / 2
    area_size = np.linalg.norm(params['tem_fin_point'] - params['tem_ini_point'])
    
    # Positionner le point de départ/arrivée loin des capteurs (comme une base station éloignée)
    # Calculer la distance maximale des capteurs au centre
    max_sensor_dist = max([np.linalg.norm(sensor - center_point) for sensor in sensor_locations])
    
    # Positionner le point de départ/arrivée à une distance significative du centre
    # Par exemple, à 1.5-2 fois la distance maximale des capteurs depuis le centre
    base_station_distance = max(max_sensor_dist * 2.0, area_size * 0.4)
    
    # Direction : utiliser la direction du point initial vers le point final (ou direction fixe)
    direction = params['tem_fin_point'] - params['tem_ini_point']
    if np.linalg.norm(direction) < 1e-6:
        # Si les points sont identiques, utiliser une direction fixe (par exemple vers le haut)
        direction = np.array([0, 1])
    direction = direction / np.linalg.norm(direction)
    
    # Point de départ/arrivée = centre + direction * distance (loin des capteurs)
    start_end_point = center_point + direction * base_station_distance
    
    # OPTIMISER la trajectoire en résolvant P9
    try:
        from optimize_trajectory_p9 import optimize_closed_loop_trajectory_p9, load_p9_parameters
        p9_params = load_p9_parameters()
        lambda_val = 0.5
        print(f"    Optimisation P9 de la trajectoire...")
        trajectory = optimize_closed_loop_trajectory_p9(
            start_end_point, sensor_locations, connect_radius, p9_params, lambda_val
        )
        print(f"    ✓ Trajectoire optimisée par P9 générée")
    except Exception as e:
        print(f"    ⚠ Erreur lors de l'optimisation P9: {e}")
        print(f"    Utilisation de la trajectoire heuristique")
        # Générer la trajectoire heuristique en fallback
        trajectory = generate_closed_loop_trajectory(
            start_end_point, sensor_locations, connect_radius
        )
    
    # Créer la figure
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Dessiner les zones de communication
    for sensor_loc in sensor_locations:
        circle = plt.Circle(sensor_loc, connect_radius, 
                           color='gray', fill=False, linestyle='--', linewidth=1.5, alpha=0.7)
        ax.add_patch(circle)
    
    # Dessiner les capteurs
    for i, sensor_loc in enumerate(sensor_locations):
        ax.plot(sensor_loc[0], sensor_loc[1], 'ko', markersize=10, label='Sensor' if i == 0 else '')
        ax.text(sensor_loc[0] + 2, sensor_loc[1] + 2, f'S{i+1}', fontsize=9, fontweight='bold')
    
    # Dessiner le point de départ/arrivée (loin des capteurs)
    ax.plot(start_end_point[0], start_end_point[1], 's', color='black', markersize=12, 
           markerfacecolor='black', markeredgecolor='black', label='Start/End Point (BS)')
    
    # Dessiner la trajectoire
    ax.plot(trajectory[:, 0], trajectory[:, 1], 'r-', linewidth=2, label='Optimized Trajectory', zorder=5)
    
    # Ajouter les flèches
    add_arrows_to_trajectory(ax, trajectory, arrow_spacing=5)
    
    # Ajuster les limites des axes
    all_points = np.vstack([trajectory, sensor_locations, start_end_point.reshape(1, -1)])
    margin = connect_radius * 2
    x_min, x_max = all_points[:, 0].min() - margin, all_points[:, 0].max() + margin
    y_min, y_max = all_points[:, 1].min() - margin, all_points[:, 1].max() + margin
    
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_xlabel('X (m)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Y (m)', fontsize=12, fontweight='bold')
    
    # Titre
    radius_label = f'Communication Radius: {connect_radius:.1f}m'
    title = f'Closed-Loop Trajectory - {structure_type.capitalize()} Configuration\n{scenario_name} - {radius_label}'
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    # Légende
    ax.legend(loc='upper right', fontsize=10)
    
    plt.tight_layout()
    
    # Sauvegarder
    output_filename = f'images/figure_closed_loop_{structure_type}_{scenario_name.lower().replace(" ", "_")}.png'
    os.makedirs('images', exist_ok=True)
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    print(f"✓ Figure sauvegardée: {output_filename}")
    
    plt.close()

def generate_closed_loop_figure(structure_type, connect_radius, scenario_name, num_sensors=6):
    """Génère une figure pour une configuration en boucle fermée"""
    params = load_base_parameters()
    
    # Ajuster le placement des capteurs autour du centre
    center_point = (params['tem_ini_point'] + params['tem_fin_point']) / 2
    area_size = np.linalg.norm(params['tem_fin_point'] - params['tem_ini_point'])
    sensor_radius = min(area_size * 0.25, connect_radius * 4.0)
    
    # Générer les positions des capteurs
    sensor_locations = generate_sensor_positions(
        num_sensors, structure_type, center=center_point, radius=sensor_radius
    )
    
    # Positionner le point de départ/arrivée loin des capteurs (comme une base station éloignée)
    # Calculer la distance maximale des capteurs au centre
    max_sensor_dist = max([np.linalg.norm(sensor - center_point) for sensor in sensor_locations])
    
    # Positionner le point de départ/arrivée à une distance significative du centre
    # Par exemple, à 1.5-2 fois la distance maximale des capteurs depuis le centre
    base_station_distance = max(max_sensor_dist * 2.0, area_size * 0.4)
    
    # Direction : utiliser la direction du point initial vers le point final (ou direction fixe)
    direction = params['tem_fin_point'] - params['tem_ini_point']
    if np.linalg.norm(direction) < 1e-6:
        # Si les points sont identiques, utiliser une direction fixe (par exemple vers le haut)
        direction = np.array([0, 1])
    direction = direction / np.linalg.norm(direction)
    
    # Point de départ/arrivée = centre + direction * distance (loin des capteurs)
    start_end_point = center_point + direction * base_station_distance
    
    # Générer la trajectoire (point de départ/arrivée = start_end_point)
    trajectory = generate_closed_loop_trajectory(
        start_end_point, sensor_locations, connect_radius
    )
    
    # Créer la figure
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Dessiner les zones de communication
    for sensor_loc in sensor_locations:
        circle = plt.Circle(sensor_loc, connect_radius, 
                           color='gray', fill=False, linestyle='--', linewidth=1.5, alpha=0.7)
        ax.add_patch(circle)
    
    # Dessiner les capteurs
    for i, sensor_loc in enumerate(sensor_locations):
        ax.plot(sensor_loc[0], sensor_loc[1], 'ko', markersize=10, label='Sensor' if i == 0 else '')
        ax.text(sensor_loc[0] + 2, sensor_loc[1] + 2, f'S{i+1}', fontsize=9, fontweight='bold')
    
    # Dessiner le point de départ/arrivée (loin des capteurs)
    ax.plot(start_end_point[0], start_end_point[1], 's', color='black', markersize=12, 
           markerfacecolor='black', markeredgecolor='black', label='Start/End Point (BS)')
    
    # Dessiner la trajectoire
    ax.plot(trajectory[:, 0], trajectory[:, 1], 'r-', linewidth=2, label='Optimized Trajectory', zorder=5)
    
    # Ajouter les flèches
    add_arrows_to_trajectory(ax, trajectory, arrow_spacing=5)
    
    # Ajuster les limites des axes
    all_points = np.vstack([trajectory, sensor_locations, start_end_point.reshape(1, -1)])
    margin = connect_radius * 2
    x_min, x_max = all_points[:, 0].min() - margin, all_points[:, 0].max() + margin
    y_min, y_max = all_points[:, 1].min() - margin, all_points[:, 1].max() + margin
    
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_xlabel('X (m)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Y (m)', fontsize=12, fontweight='bold')
    
    # Titre
    radius_label = f'Communication Radius: {connect_radius:.1f}m'
    title = f'Closed-Loop Trajectory - {structure_type.capitalize()} Configuration\n{scenario_name} - {radius_label}'
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    # Légende
    ax.legend(loc='upper right', fontsize=10)
    
    plt.tight_layout()
    
    # Sauvegarder
    output_filename = f'images/figure_closed_loop_{structure_type}_{scenario_name.lower().replace(" ", "_")}.png'
    os.makedirs('images', exist_ok=True)
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    print(f"✓ Figure sauvegardée: {output_filename}")
    
    plt.close()

def main():
    """Génère toutes les figures pour les scénarios en boucle fermée"""
    print("=" * 60)
    print("Génération des trajectoires en boucle fermée")
    print("=" * 60)
    
    params = load_base_parameters()
    base_radius = params['Connect_radius']
    
    # Structures à générer
    structures = ['random', 'hexagon']
    
    # Scénario 1 : Rayon normal (même que les figures précédentes)
    scenario1_radius = base_radius
    print(f"\nScénario 1: Rayon normal = {scenario1_radius:.2f} m")
    
    # Scénario 2 : Rayon augmenté pour chevauchement
    # Pour le rayon augmenté, on prend environ 2.5 fois le rayon de base
    # pour créer un chevauchement significatif
    scenario2_radius = base_radius * 2.5
    
    print(f"Scénario 2: Rayon augmenté = {scenario2_radius:.2f} m")
    print(f"  (augmentation de {(scenario2_radius/base_radius - 1)*100:.0f}%)\n")
    
    # Générer les figures
    # IMPORTANT: Les positions des capteurs doivent être identiques entre les deux scénarios
    # On génère donc les positions une seule fois par structure et on les réutilise
    for structure in structures:
        print(f"Génération pour {structure.upper()}...")
        
        # Fixer le seed pour random afin d'avoir les mêmes positions
        if structure == 'random':
            np.random.seed(42)  # Seed fixe pour reproductibilité
        
        # Générer les positions des capteurs (une seule fois)
        params = load_base_parameters()
        center_point = (params['tem_ini_point'] + params['tem_fin_point']) / 2
        area_size = np.linalg.norm(params['tem_fin_point'] - params['tem_ini_point'])
        sensor_radius = min(area_size * 0.25, base_radius * 4.0)
        
        # Générer les positions (identiques pour les deux scénarios)
        sensor_locations = generate_sensor_positions(
            6, structure, center=center_point, radius=sensor_radius
        )
        
        # Scénario 1 : Rayon normal (avec les positions fixes)
        generate_closed_loop_figure_with_fixed_sensors(
            structure, sensor_locations, scenario1_radius, "Scenario 1 - Normal Radius"
        )
        
        # Scénario 2 : Rayon augmenté (avec les MÊMES positions)
        generate_closed_loop_figure_with_fixed_sensors(
            structure, sensor_locations, scenario2_radius, "Scenario 2 - Increased Radius"
        )
    
    print("\n" + "=" * 60)
    print("✓ Génération terminée avec succès!")
    print("=" * 60)
    print(f"\nFigures générées:")
    print(f"  - figure_closed_loop_random_scenario_1_-_normal_radius.png")
    print(f"  - figure_closed_loop_random_scenario_2_-_increased_radius.png")
    print(f"  - figure_closed_loop_hexagon_scenario_1_-_normal_radius.png")
    print(f"  - figure_closed_loop_hexagon_scenario_2_-_increased_radius.png")

if __name__ == "__main__":
    main()

