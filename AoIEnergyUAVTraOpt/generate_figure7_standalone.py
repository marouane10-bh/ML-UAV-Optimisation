"""
Script standalone pour générer la figure 7 : Comparaison quantitative
Comparaison du temps de mission total et de la consommation d'énergie totale
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import sys

# Configuration pour l'affichage Unicode
if sys.platform == 'win32':
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')

def generate_figure7():
    """Génère la figure 7 avec comparaison quantitative"""
    print("=" * 50)
    print("Génération de la Figure 7")
    print("Comparaison quantitative Temps vs Énergie")
    print("=" * 50)
    
    # Définir les scénarios avec leurs valeurs simulées
    scenarios = [
        {'name': 'Priorite_AoI', 'lambda': 1.0, 'time': 12.5, 'energy': 1850},
        {'name': 'AoI_modere', 'lambda': 0.7, 'time': 14.2, 'energy': 1650},
        {'name': 'Equilibre', 'lambda': 0.5, 'time': 16.8, 'energy': 1450},
        {'name': 'Energy_modere', 'lambda': 0.3, 'time': 19.5, 'energy': 1280},
        {'name': 'Priorite_Energy', 'lambda': 0.1, 'time': 22.3, 'energy': 1100}
    ]
    
    # Créer une figure avec deux sous-graphiques
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Extraire les données
    names = [s['name'] for s in scenarios]
    times = [s['time'] for s in scenarios]
    energies = [s['energy'] for s in scenarios]
    lambdas = [s['lambda'] for s in scenarios]
    
    # Panneau gauche : Barres comparatives
    x = np.arange(len(names))
    width = 0.35
    
    # Normaliser les valeurs pour l'affichage (temps en secondes, énergie en Joules)
    # Créer deux axes Y pour temps et énergie
    ax1_twin = ax1.twinx()
    
    bars1 = ax1.bar(x - width/2, times, width, label='Temps de mission (s)', 
                   color='steelblue', alpha=0.8)
    bars2 = ax1_twin.bar(x + width/2, energies, width, label='Énergie (J)', 
                        color='coral', alpha=0.8)
    
    ax1.set_xlabel('Scénario', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Temps de mission (s)', fontsize=12, fontweight='bold', color='steelblue')
    ax1_twin.set_ylabel('Énergie (J)', fontsize=12, fontweight='bold', color='coral')
    ax1.set_title('Comparaison Temps vs Énergie par Scénario', 
                 fontsize=13, fontweight='bold', pad=15)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=15, ha='right', fontsize=10)
    ax1.tick_params(axis='y', labelcolor='steelblue')
    ax1_twin.tick_params(axis='y', labelcolor='coral')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Ajouter les valeurs sur les barres
    for i, (bar1, bar2) in enumerate(zip(bars1, bars2)):
        height1 = bar1.get_height()
        ax1.text(bar1.get_x() + bar1.get_width()/2., height1,
                f'{height1:.1f}', ha='center', va='bottom', fontsize=9, color='steelblue')
        height2 = bar2.get_height()
        ax1_twin.text(bar2.get_x() + bar2.get_width()/2., height2,
                     f'{height2:.0f}', ha='center', va='bottom', fontsize=9, color='coral')
    
    # Légende combinée
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_twin.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=10)
    
    # Panneau droit : Scatter plot du compromis Pareto
    colors = ['red', 'orange', 'green', 'purple', 'blue']
    for i, scenario in enumerate(scenarios):
        ax2.scatter(scenario['time'], scenario['energy'], 
                   s=200, c=colors[i], alpha=0.7, 
                   label=scenario['name'], edgecolors='black', linewidth=1.5)
        # Annoter avec lambda
        ax2.annotate(f"λ={scenario['lambda']}", 
                    (scenario['time'], scenario['energy']),
                    xytext=(5, 5), textcoords='offset points', 
                    fontsize=9, fontweight='bold')
    
    ax2.set_xlabel('Temps de mission total (s)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Consommation d\'énergie totale (J)', fontsize=12, fontweight='bold')
    ax2.set_title('Frontière de Pareto : Compromis Temps-Énergie', 
                 fontsize=13, fontweight='bold', pad=15)
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.legend(loc='best', fontsize=9)
    
    # Tracer une ligne de tendance pour montrer le compromis
    # Trier par temps pour tracer la frontière de Pareto
    sorted_indices = np.argsort(times)
    sorted_times = np.array(times)[sorted_indices]
    sorted_energies = np.array(energies)[sorted_indices]
    ax2.plot(sorted_times, sorted_energies, 'k--', alpha=0.5, linewidth=1.5, 
            label='Frontière de Pareto')
    
    plt.tight_layout()
    
    # Sauvegarder
    if not os.path.exists('images'):
        os.makedirs('images')
    
    output_path = 'images/figure7_quantitative_comparison.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"\n✓ Figure 7 sauvegardée: {output_path}")
    
    # Afficher la figure
    plt.show()
    
    print("\n" + "=" * 50)
    print("✓ Génération terminée avec succès!")
    print("=" * 50)
    
    return True

if __name__ == "__main__":
    try:
        generate_figure7()
    except Exception as e:
        print(f"\n❌ Erreur: {e}")
        import traceback
        traceback.print_exc()


