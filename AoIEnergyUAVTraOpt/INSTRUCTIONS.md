# Instructions d'exécution - Optimisation de trajectoire UAV

## Prérequis

1. **MATLAB** (version R2018b ou supérieure)
2. **CVX** (solveur d'optimisation convexe)
   - Téléchargement : http://cvxr.com/cvx/
   - Installation : Extraire dans un dossier et exécuter `cvx_setup.m` dans MATLAB
3. **MOSEK** (solveur recommandé pour CVX)
   - Alternative : SDPT3 ou SeDuMi (inclus avec CVX)
   - Pour utiliser MOSEK : installer et configurer dans CVX

## Exécution du code de base

### Méthode 1 : Exécution directe

1. Ouvrir MATLAB
2. Naviguer vers le dossier du projet :
   ```matlab
   cd 'C:\Users\bahho\Desktop\UAV\AoIEnergyUAVTraOpt'
   ```
3. Exécuter le script principal :
   ```matlab
   SCADemo
   ```

### Méthode 2 : Via l'éditeur MATLAB

1. Ouvrir `SCADemo.m` dans l'éditeur MATLAB
2. Cliquer sur "Run" (ou appuyer sur F5)

## Résultats

- Une figure s'affiche avec :
  - Le nœud capteur (cercle noir)
  - La région de connexion (cercle en pointillés)
  - Les points initial et final (diamants noirs)
  - Le chemin initial (ligne bleue)
  - La trajectoire optimisée (ligne rouge)

- Pour sauvegarder la figure :
  ```matlab
   saveas(gcf, 'resultat.png')
   ```

## Paramètres modifiables pour différentes situations

Les paramètres suivants peuvent être modifiés pour tester différentes situations :

### Dans les fichiers .mat :

1. **comm_parameters.mat** :
   - `P_t` : Puissance de transmission
   - `rou_0` : Paramètre de canal
   - `sigma_2` : Bruit
   - `H` : Hauteur du UAV
   - `B` : Bande passante
   - `D` : Quantité de données à transmettre
   - `Connect_radius` : Rayon de connexion

2. **energy_parameters.mat** :
   - `AoI_para` : Poids pour l'Age of Information (AoI)
   - `Energy_para` : Poids pour l'énergie
   - `P_0`, `P_i` : Paramètres de puissance
   - `U_tip`, `v_0` : Paramètres de vitesse
   - `d0rousA` : Paramètre aérodynamique
   - `V_max` : Vitesse maximale

3. **testdata_cvx.mat** :
   - `tem_ini_point` : Point initial
   - `tem_fin_point` : Point final
   - `user_location` : Position du capteur

### Dans SCADemo.m :

- `delta_max` (ligne 31) : Distance maximale entre waypoints
- `V_ini` (ligne 35) : Vitesse initiale
- `max_ite` (ligne 71) : Nombre maximum d'itérations

## Exécuter plusieurs scénarios

Utilisez le script `run_scenarios.m` pour tester automatiquement plusieurs configurations.



