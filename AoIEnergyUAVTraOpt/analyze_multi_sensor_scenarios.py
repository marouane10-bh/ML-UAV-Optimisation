"""
Script pour analyser et comparer les différents scénarios multi-capteurs
Calcule les métriques pour chaque configuration (random, square, circle, hexagon)
"""

import numpy as np
import matplotlib.pyplot as plt
import scipy.io as sio
import os
import sys
from generate_figure2_standalone import load_base_parameters
from generate_closed_loop_scenarios import generate_sensor_positions
from optimize_trajectory_p9 import optimize_multi_sensor_trajectory_p9, load_p9_parameters
from analyze_closed_loop_scenarios_p9 import (
    calculate_p9_energy,
    calculate_optimal_time,
    calculate_communication_rate,
    calculate_z_m,
    calculate_y_m
)

# Configuration pour l'affichage Unicode
try:
    if sys.platform == 'win32':
        import codecs
        if hasattr(sys.stdout, 'buffer'):
            sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
except:
    pass

def calculate_trajectory_metrics(trajectory, ini_point, fin_point, sensor_locations, connect_radius, p9_params=None):
    """
    Calcule les métriques pour une trajectoire donnée selon le MODÈLE P9 COMPLET
    
    Retourne:
    - total_distance: distance totale parcourue
    - total_time: temps calculé selon P9
    - min_distance_to_sensors: distance minimale moyenne aux capteurs
    - energy_consumption: énergie calculée selon le modèle P9 complet
    - aoi_contribution: contribution à l'AoI (temps total)
    """
    if p9_params is None:
        p9_params = load_p9_parameters()
    
    # Distance totale
    total_distance = 0
    segments = []
    for i in range(len(trajectory) - 1):
        delta = np.linalg.norm(trajectory[i+1] - trajectory[i])
        total_distance += delta
        segments.append(delta)
    
    # Calculer les temps optimaux et énergies pour chaque segment selon P9
    total_time = 0
    total_energy = 0

    # Temps de collecte de données (ajouté au temps total pour le Tableau 2)
    # Hypothèse: chaque capteur doit uploader une part égale des données totales D.
    # On approxime le temps de collecte à partir du taux R(q) quand le UAV est dans la zone.
    total_data_time = 0.0
    D_total = float(p9_params.get('D', 500e6))
    D_per_sensor = D_total / max(1, len(sensor_locations))
    alpha = 2.5  # exposant (utilisé aussi pour moduler l'effet distance)
    
    for i, delta_m in enumerate(segments):
        # Temps de propulsion (vol) pour ce segment
        T_prop = calculate_optimal_time(delta_m, p9_params)

        # Temps de collecte (approx.) si on est dans une zone de communication
        T_data = 0.0
        if len(sensor_locations) > 0 and i < len(trajectory):
            point = trajectory[i]
            # capteur le plus proche dans la zone
            min_dist = float('inf')
            closest_sensor = None
            for sensor_loc in sensor_locations:
                dist = np.linalg.norm(point - sensor_loc)
                if dist <= connect_radius and dist < min_dist:
                    min_dist = dist
                    closest_sensor = sensor_loc

            if closest_sensor is not None:
                rate = float(calculate_communication_rate(point, closest_sensor, p9_params))
                if rate > 0:
                    # Temps base + modulation avec la distance à l'intérieur de la zone
                    normalized_dist = min_dist / max(connect_radius, 1e-6)  # 0..1
                    time_factor = 1 + 0.3 * (normalized_dist ** alpha)  # +0..30%
                    T_data = (D_per_sensor / rate) * time_factor

                    # Garder des valeurs réalistes: limiter la collecte par segment
                    # (communication pendant le vol → on évite des temps énormes)
                    T_data = min(T_data, T_prop * 0.5)

        # Temps total = propulsion + collecte (demande utilisateur)
        T_m = T_prop + T_data
        total_time += T_m
        total_data_time += T_data

        # Énergie: énergie de vol selon P9 avec T_m (augmente si on ajoute du temps)
        E_m = calculate_p9_energy(delta_m, T_m, p9_params)
        total_energy += E_m
    
    # Distance minimale moyenne aux capteurs (pour vérifier qu'on reste dans les zones)
    min_distances = []
    for sensor_loc in sensor_locations:
        min_dist = min([np.linalg.norm(point - sensor_loc) for point in trajectory])
        min_distances.append(min_dist)
    avg_min_distance = np.mean(min_distances)
    
    # AoI = temps total
    aoi_contribution = total_time
    
    # Vérifier que la trajectoire reste dans les zones de communication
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
        'data_time': total_data_time
    }

def analyze_all_scenarios():
    """Analyse tous les scénarios multi-capteurs"""
    print("=" * 60)
    print("Analyse des scénarios multi-capteurs")
    print("=" * 60)
    
    # Charger les paramètres
    params = load_base_parameters()
    ini_point = params['tem_ini_point']
    fin_point = params['tem_fin_point']
    connect_radius = params['Connect_radius']
    
    # Charger les paramètres P9
    p9_params = load_p9_parameters()
    print(f"\nParamètres P9 chargés: P_0 = {p9_params['P_0']:.2f} W, P_i = {p9_params['P_i']:.2f} W")
    
    # Ajuster le placement des capteurs
    center = (ini_point + fin_point) / 2
    area_size = np.linalg.norm(fin_point - ini_point)
    sensor_radius = min(area_size * 0.25, connect_radius * 4.0)
    
    # Configurations à analyser
    structure_types = ['random', 'square', 'circle', 'hexagon']
    num_sensors = 6
    
    # Paramètres de P9 (weighting factors)
    lambda_values = [0.1, 0.3, 0.5, 0.7, 0.9]  # Différents compromis AoI/Énergie
    
    results = {}
    
    for structure_type in structure_types:
        print(f"\n{'='*60}")
        print(f"Analyse de la structure: {structure_type}")
        print(f"{'='*60}")
        
        # Générer les positions des capteurs
        sensor_locations = generate_sensor_positions(
            num_sensors, structure_type, center=center, radius=sensor_radius
        )
        
        # Générer une trajectoire optimisée avec P9 et lissée avec Bézier
        # (La trajectoire est indépendante de lambda, lambda affecte seulement l'objectif)
        lambda_val = 0.5  # Utiliser lambda=0.5 pour l'optimisation
        trajectory = optimize_multi_sensor_trajectory_p9(
            ini_point, fin_point, sensor_locations, connect_radius, p9_params, lambda_val
        )
        
        # Calculer les métriques de base (indépendantes de lambda) selon P9
        base_metrics = calculate_trajectory_metrics(
            trajectory, ini_point, fin_point, sensor_locations, connect_radius, p9_params
        )
        
        structure_results = {}
        
        for lambda_val in lambda_values:
            # Pour chaque lambda, calculer la fonction objectif de P9
            # Objectif P9: λ·Ā + (1-λ)·∑E
            objective_value = lambda_val * base_metrics['aoi_contribution'] + (1 - lambda_val) * base_metrics['energy_consumption']
            
            # Créer une copie des métriques avec lambda et objectif
            metrics = base_metrics.copy()
            metrics['objective_p9'] = objective_value
            metrics['lambda'] = lambda_val
            
            structure_results[lambda_val] = metrics
            
            print(f"  λ={lambda_val:.1f}: Distance={metrics['total_distance']:.2f}m, "
                  f"Temps={metrics['total_time']:.2f}s, "
                  f"Énergie={metrics['energy_consumption']:.2f}J, "
                  f"Objectif={objective_value:.2f}")
        
        results[structure_type] = {
            'sensor_locations': sensor_locations,
            'metrics': structure_results
        }
    
    return results

def find_best_configurations(results):
    """Trouve les 2 meilleures configurations qui minimisent l'objectif P9"""
    best_configs = []
    
    for structure_type, data in results.items():
        for lambda_val, metrics in data['metrics'].items():
            best_configs.append({
                'structure': structure_type,
                'lambda': lambda_val,
                'objective': metrics['objective_p9'],
                'distance': metrics['total_distance'],
                'time': metrics['total_time'],
                'energy': metrics['energy_consumption'],
                'aoi': metrics['aoi_contribution']
            })
    
    # Trier par objectif croissant (meilleur = plus petit)
    best_configs.sort(key=lambda x: x['objective'])
    
    return best_configs[:2]

def generate_comparison_table(results):
    """Génère un tableau de comparaison"""
    print("\n" + "=" * 60)
    print("TABLEAU DE COMPARAISON")
    print("=" * 60)
    
    # En-têtes du tableau
    print("\n{:<12} {:<8} {:<12} {:<10} {:<12} {:<12} {:<12}".format(
        "Structure", "λ", "Distance (m)", "Temps (s)", "Énergie (J)", "AoI (s)", "Objectif P9"
    ))
    print("-" * 90)
    
    table_data = []
    
    for structure_type in ['random', 'square', 'circle', 'hexagon']:
        for lambda_val in [0.1, 0.3, 0.5, 0.7, 0.9]:
            metrics = results[structure_type]['metrics'][lambda_val]
            print("{:<12} {:<8.1f} {:<12.2f} {:<10.2f} {:<12.2f} {:<12.2f} {:<12.2f}".format(
                structure_type.capitalize(),
                lambda_val,
                metrics['total_distance'],
                metrics['total_time'],
                metrics['energy_consumption'],
                metrics['aoi_contribution'],
                metrics['objective_p9']
            ))
            
            table_data.append({
                'structure': structure_type.capitalize(),
                'lambda': lambda_val,
                'distance': metrics['total_distance'],
                'time': metrics['total_time'],
                'energy': metrics['energy_consumption'],
                'aoi': metrics['aoi_contribution'],
                'objective': metrics['objective_p9']
            })
    
    return table_data

def save_results_to_file(results, table_data, best_configs):
    """Sauvegarde les résultats dans un fichier pour utilisation dans LaTeX"""
    output_file = 'multi_sensor_analysis_results.txt'
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("ANALYSE DES SCÉNARIOS MULTI-CAPTEURS\n")
        f.write("=" * 60 + "\n\n")
        
        # Tableau de comparaison
        f.write("TABLEAU DE COMPARAISON\n")
        f.write("-" * 60 + "\n")
        f.write("{:<12} {:<8} {:<12} {:<10} {:<12} {:<12} {:<12}\n".format(
            "Structure", "λ", "Distance (m)", "Temps (s)", "Énergie (J)", "AoI (s)", "Objectif P9"
        ))
        f.write("-" * 90 + "\n")
        
        for row in table_data:
            f.write("{:<12} {:<8.1f} {:<12.2f} {:<10.2f} {:<12.2f} {:<12.2f} {:<12.2f}\n".format(
                row['structure'], row['lambda'], row['distance'], 
                row['time'], row['energy'], row['aoi'], row['objective']
            ))
        
        f.write("\n" + "=" * 60 + "\n")
        f.write("MEILLEURES CONFIGURATIONS (Top 2)\n")
        f.write("=" * 60 + "\n\n")
        
        for i, config in enumerate(best_configs, 1):
            f.write(f"{i}. Structure: {config['structure']}, λ={config['lambda']:.1f}\n")
            f.write(f"   - Objectif P9: {config['objective']:.2f}\n")
            f.write(f"   - Distance: {config['distance']:.2f} m\n")
            f.write(f"   - Temps: {config['time']:.2f} s\n")
            f.write(f"   - Énergie: {config['energy']:.2f} J\n")
            f.write(f"   - AoI: {config['aoi']:.2f} s\n\n")
    
    print(f"\n✓ Résultats sauvegardés dans: {output_file}")
    
    # Sauvegarder aussi en format structuré pour LaTeX
    import json
    json_output = {
        'table_data': table_data,
        'best_configs': best_configs
    }
    with open('multi_sensor_results.json', 'w', encoding='utf-8') as f:
        json.dump(json_output, f, indent=2, ensure_ascii=False)
    
    print(f"✓ Données structurées sauvegardées dans: multi_sensor_results.json")

if __name__ == "__main__":
    try:
        # Analyser tous les scénarios
        results = analyze_all_scenarios()
        
        # Générer le tableau de comparaison
        table_data = generate_comparison_table(results)
        
        # Trouver les 2 meilleures configurations
        best_configs = find_best_configurations(results)
        
        print("\n" + "=" * 60)
        print("MEILLEURES CONFIGURATIONS (Top 2)")
        print("=" * 60)
        for i, config in enumerate(best_configs, 1):
            print(f"\n{i}. Structure: {config['structure']}, λ={config['lambda']:.1f}")
            print(f"   - Objectif P9: {config['objective']:.2f}")
            print(f"   - Distance: {config['distance']:.2f} m")
            print(f"   - Temps: {config['time']:.2f} s")
            print(f"   - Énergie: {config['energy']:.2f} J")
            print(f"   - AoI: {config['aoi']:.2f} s")
        
        # Sauvegarder les résultats
        save_results_to_file(results, table_data, best_configs)
        
        print("\n" + "=" * 60)
        print("✓ Analyse terminée avec succès!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ Erreur: {e}")
        import traceback
        traceback.print_exc()

