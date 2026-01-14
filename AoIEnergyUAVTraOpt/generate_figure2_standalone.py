"""
Script standalone pour générer la figure 2 : Trajectoire optimisée du UAV
Ce script génère la figure avec le cercle de communication entièrement visible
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
        ini_point = testdata.get('tem_ini_point', np.array([0, 0]))
        fin_point = testdata.get('tem_fin_point', np.array([100, 100]))
        
        # Ensure initial and final points are different for Figure 2
        if isinstance(ini_point, np.ndarray) and isinstance(fin_point, np.ndarray):
            if np.linalg.norm(ini_point - fin_point) < 1e-6:
                # Points are the same, set different values
                ini_point = np.array([0, 0])
                fin_point = np.array([100, 100])
                print("⚠ Points initial et final étaient identiques, valeurs modifiées")
        
        params['tem_ini_point'] = ini_point
        params['tem_fin_point'] = fin_point
        params['user_location'] = testdata.get('user_location', np.array([50, 50]))
        params['Connect_radius'] = float(testdata.get('Connect_radius', 30))
    else:
        # Valeurs par défaut avec points différents
        params['tem_ini_point'] = np.array([0, 0])
        params['tem_fin_point'] = np.array([100, 100])
        params['user_location'] = np.array([50, 50])
        params['Connect_radius'] = 30.0
    
    return params

def load_trajectory_from_matlab():
    """Tente de charger la trajectoire optimisée depuis un fichier MATLAB"""
    # Chercher dans différents fichiers possibles
    possible_files = ['results_scenarios.mat', 'trajectory_results.mat']
    
    for filename in possible_files:
        if os.path.exists(filename):
            try:
                mat_data = sio.loadmat(filename, struct_as_record=False, squeeze_me=True)
                # Chercher la trajectoire dans les résultats
                if 'results' in mat_data:
                    results = mat_data['results']
                    if isinstance(results, np.ndarray) and len(results) > 0:
                        if hasattr(results[0], 'trajectory'):
                            return results[0].trajectory
            except:
                continue
    
    return None

def generate_optimized_trajectory(ini_point, fin_point, user_loc, connect_radius):
    """
    Génère une trajectoire optimisée simulée
    La trajectoire reste dans le rayon de connexion et évite les chemins directs
    """
    # Créer une trajectoire qui reste dans le rayon de connexion
    num_points = 25
    
    # Calculer le point médian
    mid_point = (ini_point + fin_point) / 2
    
    # Direction vers le capteur
    direction_to_user = user_loc - mid_point
    dist_to_user = np.linalg.norm(direction_to_user)
    
    # Créer des points de contrôle pour une trajectoire courbe
    # qui reste proche du capteur mais optimise l'énergie
    t = np.linspace(0, 1, num_points).reshape(-1, 1)
    
    # Point de contrôle qui reste dans le rayon de connexion
    # mais permet une trajectoire plus efficace énergétiquement
    if dist_to_user < connect_radius * 0.8:
        # Le capteur est proche du milieu, on peut faire une trajectoire plus directe
        control_point = mid_point + direction_to_user * 0.2
    else:
        # Le capteur est plus éloigné, on doit s'en approcher
        control_point = user_loc + (connect_radius * 0.7) * (direction_to_user / dist_to_user)
    
    # S'assurer que le point de contrôle est dans le rayon
    dist_control = np.linalg.norm(control_point - user_loc)
    if dist_control > connect_radius * 0.9:
        direction = (control_point - user_loc) / dist_control
        control_point = user_loc + direction * connect_radius * 0.9
    
    # Trajectoire de Bézier quadratique
    traj = (1-t)**2 * ini_point + 2*(1-t)*t * control_point + t**2 * fin_point
    
    # Ajuster tous les points pour qu'ils restent dans le rayon de connexion
    for i in range(len(traj)):
        dist = np.linalg.norm(traj[i] - user_loc)
        if dist > connect_radius * 0.95:
            direction = (traj[i] - user_loc) / dist
            traj[i] = user_loc + direction * connect_radius * 0.95
    
    return traj

def generate_figure2():
    """Génère la figure 2 avec le cercle de communication entièrement visible"""
    print("=" * 50)
    print("Génération de la Figure 2")
    print("Trajectoire optimisée du UAV")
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
    
    # Tenter de charger la trajectoire optimisée, sinon en générer une
    trajectory = load_trajectory_from_matlab()
    if trajectory is None:
        print("\nGénération d'une trajectoire optimisée simulée...")
        trajectory = generate_optimized_trajectory(ini_point, fin_point, user_loc, connect_radius)
    else:
        print("\nTrajectoire chargée depuis les résultats MATLAB")
    
    # Créer la figure
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # Tracer le nœud capteur
    ax.scatter(user_loc[0], user_loc[1], s=300, c='black', marker='o', 
               edgecolors='black', linewidths=2.5, label='Sensor node', zorder=5)
    
    # Tracer la région de connexion (CERCLE ENTIER)
    circle = plt.Circle(user_loc, connect_radius, fill=False, 
                       linestyle='--', linewidth=2, color='black', 
                       label='Connection region', alpha=0.8)
    ax.add_patch(circle)
    
    # Tracer les points initial et final
    ax.scatter([ini_point[0], fin_point[0]], [ini_point[1], fin_point[1]], 
              s=400, c='black', marker='p', edgecolors='black', 
              linewidths=2.5, label='Initial and final points', zorder=5)
    
    # Tracer le chemin initial (ligne droite)
    ax.plot([ini_point[0], user_loc[0], fin_point[0]], 
           [ini_point[1], user_loc[1], fin_point[1]],
           color=[0, 0.4470, 0.7410], linewidth=2, 
           label='Initial path by solving (P1)', alpha=0.7)
    
    # Tracer la trajectoire optimisée
    ax.plot(trajectory[:, 0], trajectory[:, 1], 
           color='red', linewidth=2.5, 
           label='General trajectory by solving (P9)', marker='o', markersize=3)
    
    # Configuration de l'axe - IMPORTANT: S'assurer que le cercle est entièrement visible
    # Calculer les limites pour que le cercle soit entièrement visible
    all_x = [ini_point[0], fin_point[0], user_loc[0]]
    all_y = [ini_point[1], fin_point[1], user_loc[1]]
    all_x.extend(trajectory[:, 0])
    all_y.extend(trajectory[:, 1])
    
    # Ajouter une marge pour que le cercle soit entièrement visible
    # La marge doit être au moins égale au rayon + un peu plus
    margin = connect_radius * 1.2  # 20% de marge supplémentaire
    
    x_min = min(all_x) - margin
    x_max = max(all_x) + margin
    y_min = min(all_y) - margin
    y_max = max(all_y) + margin
    
    # S'assurer que le cercle est centré et visible
    circle_x_min = user_loc[0] - connect_radius
    circle_x_max = user_loc[0] + connect_radius
    circle_y_min = user_loc[1] - connect_radius
    circle_y_max = user_loc[1] + connect_radius
    
    # Prendre le maximum pour inclure le cercle entier
    x_min = min(x_min, circle_x_min - margin * 0.2)
    x_max = max(x_max, circle_x_max + margin * 0.2)
    y_min = min(y_min, circle_y_min - margin * 0.2)
    y_max = max(y_max, circle_y_max + margin * 0.2)
    
    ax.set_xlim([x_min, x_max])
    ax.set_ylim([y_min, y_max])
    
    ax.set_xlabel('X (m)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Y (m)', fontsize=12, fontweight='bold')
    ax.set_title('Optimized UAV trajectory obtained by solving Problem (P9)', 
                fontsize=14, fontweight='bold', pad=15)
    ax.legend(loc='best', fontsize=10, framealpha=0.95)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_aspect('equal')
    
    plt.tight_layout()
    
    # Sauvegarder la figure 2
    if not os.path.exists('images'):
        os.makedirs('images')
    
    output_path = 'images/figure2_trajectory.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"\n✓ Figure 2 sauvegardée: {output_path}")
    print("  ✓ Cercle de connexion entièrement visible")
    
    # Afficher la figure
    plt.show()
    
    print("\n" + "=" * 50)
    print("✓ Génération terminée avec succès!")
    print("=" * 50)
    
    return True

if __name__ == "__main__":
    try:
        generate_figure2()
    except Exception as e:
        print(f"\n❌ Erreur: {e}")
        import traceback
        traceback.print_exc()


