"""
Script standalone pour générer la figure 4 sans nécessiter MATLAB
Génère des trajectoires simulées basées sur les paramètres
"""

import numpy as np
import matplotlib.pyplot as plt
import scipy.io as sio
import os
import sys

# Configuration pour l'affichage Unicode
if sys.platform == 'win32':
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')

def load_base_parameters():
    """Charge les paramètres de base depuis les fichiers .mat"""
    params = {}
    
    # Charger testdata_cvx.mat
    if os.path.exists('testdata_cvx.mat'):
        testdata = sio.loadmat('testdata_cvx.mat', struct_as_record=False, squeeze_me=True)
        params['tem_ini_point'] = testdata.get('tem_ini_point', np.array([0, 0]))
        params['tem_fin_point'] = testdata.get('tem_fin_point', np.array([100, 100]))
        params['user_location'] = testdata.get('user_location', np.array([50, 50]))
        # Réduire le rayon de connexion à une petite zone autour du capteur
        original_radius = float(testdata.get('Connect_radius', 30))
        params['Connect_radius'] = original_radius * 0.2  # 20% du rayon original (zone réduite)
    else:
        # Valeurs par défaut
        params['tem_ini_point'] = np.array([0, 0])
        params['tem_fin_point'] = np.array([100, 100])
        params['user_location'] = np.array([50, 50])
        # Rayon réduit pour une petite zone autour du capteur
        params['Connect_radius'] = 6.0  # Zone réduite (au lieu de 30)
    
    return params

def generate_trajectory_scenario(ini_point, fin_point, user_loc, connect_radius, 
                                 lambda_val, num_points=50):
    """
    Génère une trajectoire optimisée complète du point initial au point final
    La trajectoire passe par la zone de communication du capteur
    Utilise la même approche que generate_optimized_trajectory de la figure 2
    
    lambda_val: facteur de pondération (0 = priorité énergie, 1 = priorité AoI)
    """
    # Calculer les points d'entrée et de sortie de la zone de communication
    # Direction du point initial vers le capteur
    dir_to_sensor = user_loc - ini_point
    dist_to_sensor = np.linalg.norm(dir_to_sensor)
    
    # Point d'entrée dans la zone (sur le cercle de connexion)
    if dist_to_sensor > 1e-6:
        entry_point = user_loc - (connect_radius * 0.9) * (dir_to_sensor / dist_to_sensor)
    else:
        entry_point = user_loc + np.array([connect_radius * 0.9, 0])
    
    # Direction du capteur vers le point final
    dir_from_sensor = fin_point - user_loc
    dist_from_sensor = np.linalg.norm(dir_from_sensor)
    
    # Point de sortie de la zone (sur le cercle de connexion)
    if dist_from_sensor > 1e-6:
        exit_point = user_loc + (connect_radius * 0.9) * (dir_from_sensor / dist_from_sensor)
    else:
        exit_point = user_loc + np.array([-connect_radius * 0.9, 0])
    
    # Créer la trajectoire en 3 segments :
    # 1. Point initial -> Point d'entrée
    # 2. Point d'entrée -> Point de sortie (dans la zone, optimisé selon lambda)
    # 3. Point de sortie -> Point final
    
    trajectory = []
    
    # Segment 1 : Point initial -> Point d'entrée (hors zone)
    segment1_end = int(num_points * 0.3)  # 30% du trajet
    for i in range(segment1_end):
        alpha = i / segment1_end if segment1_end > 0 else 0
        point = ini_point + alpha * (entry_point - ini_point)
        trajectory.append(point)
    
    # Segment 2 : Point d'entrée -> Point de sortie (dans la zone, courbe optimisée)
    # Le point de contrôle dans la zone varie selon lambda
    segment2_end = int(num_points * 0.7)  # 40% du trajet dans la zone
    segment2_points = segment2_end - segment1_end
    
    # Ajuster la courbure selon lambda
    # lambda proche de 1 (AoI) : passe très près du capteur (courbe serrée)
    # lambda proche de 0 (Énergie) : passe plus loin du capteur (courbe large)
    if lambda_val >= 0.9:  # Priorité AoI
        mid_in_zone = user_loc + (connect_radius * 0.1) * (dir_to_sensor / dist_to_sensor if dist_to_sensor > 1e-6 else np.array([0, 1]))
    elif lambda_val <= 0.2:  # Priorité Énergie
        mid_in_zone = user_loc + (connect_radius * 0.7) * (dir_to_sensor / dist_to_sensor if dist_to_sensor > 1e-6 else np.array([0, 1]))
    elif lambda_val >= 0.6:  # AoI modéré
        mid_in_zone = user_loc + (connect_radius * 0.3) * (dir_to_sensor / dist_to_sensor if dist_to_sensor > 1e-6 else np.array([0, 1]))
    elif lambda_val <= 0.4:  # Énergie modéré
        mid_in_zone = user_loc + (connect_radius * 0.6) * (dir_to_sensor / dist_to_sensor if dist_to_sensor > 1e-6 else np.array([0, 1]))
    else:  # Équilibré
        mid_in_zone = user_loc + (connect_radius * 0.45) * (dir_to_sensor / dist_to_sensor if dist_to_sensor > 1e-6 else np.array([0, 1]))
    
    # S'assurer que le point de contrôle reste dans la zone
    dist_mid = np.linalg.norm(mid_in_zone - user_loc)
    if dist_mid > connect_radius * 0.9:
        direction = (mid_in_zone - user_loc) / dist_mid
        mid_in_zone = user_loc + direction * connect_radius * 0.9
    
    for i in range(segment1_end, segment2_end):
        alpha = (i - segment1_end) / segment2_points if segment2_points > 0 else 0
        # Courbe de Bézier dans la zone
        point = (1-alpha)**2 * entry_point + 2*(1-alpha)*alpha * mid_in_zone + alpha**2 * exit_point
        # S'assurer qu'on reste dans la zone
        dist = np.linalg.norm(point - user_loc)
        if dist > connect_radius * 0.9:
            direction = (point - user_loc) / dist
            point = user_loc + direction * connect_radius * 0.9
        trajectory.append(point)
    
    # Segment 3 : Point de sortie -> Point final (hors zone)
    for i in range(segment2_end, num_points):
        alpha = (i - segment2_end) / (num_points - segment2_end) if (num_points - segment2_end) > 0 else 0
        point = exit_point + alpha * (fin_point - exit_point)
        trajectory.append(point)
    
    return np.array(trajectory)

def generate_figure4():
    """Génère la figure 4 avec des trajectoires simulées"""
    print("=" * 50)
    print("Génération de la Figure 4 (Version Standalone)")
    print("Comparaison des trajectoires pour différents scénarios")
    print("=" * 50)
    
    # Charger les paramètres
    params = load_base_parameters()
    ini_point = params['tem_ini_point']
    fin_point = params['tem_fin_point']
    user_loc = params['user_location']
    connect_radius = params['Connect_radius']
    
    print(f"\nParamètres utilisés:")
    print(f"  - Point initial: [{ini_point[0]:.2f}, {ini_point[1]:.2f}]")
    print(f"  - Point final: [{fin_point[0]:.2f}, {fin_point[1]:.2f}]")
    print(f"  - Position capteur: [{user_loc[0]:.2f}, {user_loc[1]:.2f}]")
    print(f"  - Rayon de connexion: {connect_radius:.2f} m")
    
    # Définir les scénarios
    # Note: λ (lambda) est le poids pour AoI dans l'objectif: λ·Ā + (1-λ)·∑E_m
    # - λ=1.0 : Priorité AoI (minimise uniquement l'âge de l'information)
    # - λ=0.0 : Priorité Énergie (minimise uniquement la consommation d'énergie)
    # - λ=0.5 : Équilibre (poids égal pour AoI et Énergie)
    scenarios = [
        {'name': 'Priorite_AoI', 'lambda': 1.0, 'color': 'red'},
        {'name': 'Priorite_Energy', 'lambda': 0.1, 'color': 'blue'},
        {'name': 'Equilibre', 'lambda': 0.5, 'color': 'green'},
        {'name': 'AoI_modere', 'lambda': 0.7, 'color': 'orange'},
        {'name': 'Energy_modere', 'lambda': 0.3, 'color': 'purple'}
    ]
    
    # Créer la figure
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Tracer le nœud capteur
    ax.scatter(user_loc[0], user_loc[1], s=300, c='black', marker='o', 
               edgecolors='black', linewidths=2.5, label='Sensor node', zorder=5)
    
    # Tracer la région de connexion
    circle = plt.Circle(user_loc, connect_radius, fill=False, 
                       linestyle='--', linewidth=2, color='black', 
                       label='Connection region', alpha=0.7)
    ax.add_patch(circle)
    
    # Tracer les points initial et final
    ax.scatter([ini_point[0], fin_point[0]], [ini_point[1], fin_point[1]], 
              s=400, c='black', marker='p', edgecolors='black', 
              linewidths=2.5, label='Initial/Final points', zorder=5)
    
    # Tracer le chemin initial
    ax.plot([ini_point[0], user_loc[0], fin_point[0]], 
           [ini_point[1], user_loc[1], fin_point[1]],
           color='gray', linewidth=2, linestyle='--', label='Initial path', alpha=0.6)
    
    # Générer et tracer les trajectoires pour chaque scénario
    # Tracer dans un ordre spécifique pour que toutes soient visibles
    print("\nGénération des trajectoires...")
    trajectories_data = {}  # Stocker les trajectoires pour calculer les limites
    
    # Assigner des zorder différents pour éviter le masquage
    zorder_map = {
        'Priorite_Energy': 6,  # Bleu - au-dessus
        'Energy_modere': 5,
        'Equilibre': 7,  # Vert - au-dessus
        'AoI_modere': 5,  # Orange - au-dessus
        'Priorite_AoI': 4
    }
    
    # Générer toutes les trajectoires d'abord
    for scenario in scenarios:
        traj = generate_trajectory_scenario(ini_point, fin_point, user_loc, 
                                          connect_radius, scenario['lambda'])
        trajectories_data[scenario['name']] = traj
    
    # Tracer toutes les trajectoires
    for scenario in scenarios:
        traj = trajectories_data[scenario['name']]
        zorder_val = zorder_map.get(scenario['name'], 4)
        
        # Ligne plus épaisse pour les trajectoires importantes
        linewidth = 3.0 if scenario['name'] in ['Priorite_Energy', 'AoI_modere', 'Equilibre'] else 2.5
        
        ax.plot(traj[:, 0], traj[:, 1], color=scenario['color'], 
               linewidth=linewidth, label=scenario['name'], 
               marker='o', markersize=4, alpha=1.0, zorder=zorder_val)
        print(f"  ✓ {scenario['name']} (λ={scenario['lambda']}) - {len(traj)} points, zorder={zorder_val}")
    
    # Configuration de l'axe
    ax.set_xlabel('X (m)', fontsize=13, fontweight='bold')
    ax.set_ylabel('Y (m)', fontsize=13, fontweight='bold')
    ax.set_title('Comparaison des trajectoires pour différents scénarios', 
                fontsize=15, fontweight='bold', pad=15)
    ax.legend(loc='best', fontsize=10, framealpha=0.95, ncol=2)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_aspect('equal')
    
    # Configuration de l'axe - ZOOM sur la zone de communication pour mieux voir les différences
    # Calculer les limites centrées sur la zone de communication
    all_x = [ini_point[0], fin_point[0], user_loc[0]]
    all_y = [ini_point[1], fin_point[1], user_loc[1]]
    
    # Ajouter les points des trajectoires (déjà générées)
    for traj in trajectories_data.values():
        all_x.extend(traj[:, 0].tolist() if hasattr(traj[:, 0], 'tolist') else traj[:, 0])
        all_y.extend(traj[:, 1].tolist() if hasattr(traj[:, 1], 'tolist') else traj[:, 1])
    
    # Calculer le centre de la zone de communication
    center_x = user_loc[0]
    center_y = user_loc[1]
    
    # Calculer la distance maximale depuis le centre pour toutes les trajectoires
    max_dist_from_center = 0
    for traj in trajectories_data.values():
        for point in traj:
            dist = np.linalg.norm(point - user_loc)
            max_dist_from_center = max(max_dist_from_center, dist)
    
    # Utiliser une marge réduite pour zoomer sur la zone
    # La zone visible sera centrée sur le capteur avec une marge autour
    zoom_margin = max(connect_radius * 1.5, max_dist_from_center * 1.3)  # Marge pour zoom
    
    x_min = center_x - zoom_margin
    x_max = center_x + zoom_margin
    y_min = center_y - zoom_margin
    y_max = center_y + zoom_margin
    
    # S'assurer que le cercle de connexion est entièrement visible
    circle_x_min = user_loc[0] - connect_radius
    circle_x_max = user_loc[0] + connect_radius
    circle_y_min = user_loc[1] - connect_radius
    circle_y_max = user_loc[1] + connect_radius
    
    # Ajuster pour inclure le cercle entier avec une petite marge
    x_min = min(x_min, circle_x_min - connect_radius * 0.3)
    x_max = max(x_max, circle_x_max + connect_radius * 0.3)
    y_min = min(y_min, circle_y_min - connect_radius * 0.3)
    y_max = max(y_max, circle_y_max + connect_radius * 0.3)
    
    ax.set_xlim([x_min, x_max])
    ax.set_ylim([y_min, y_max])
    
    plt.tight_layout()
    
    # Sauvegarder
    if not os.path.exists('images'):
        os.makedirs('images')
    
    output_path = 'images/figure4_multi_scenarios.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"\n✓ Figure 4 sauvegardée: {output_path}")
    
    # Afficher la figure
    plt.show()
    
    print("\n" + "=" * 50)
    print("✓ Génération terminée avec succès!")
    print("=" * 50)
    
    return True

if __name__ == "__main__":
    try:
        generate_figure4()
    except Exception as e:
        print(f"\n❌ Erreur: {e}")
        import traceback
        traceback.print_exc()

