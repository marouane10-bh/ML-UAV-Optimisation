% Script pour exécuter plusieurs scénarios avec différents paramètres
% Ce script permet de tester différentes situations en modifiant
% les paramètres AoI_para et Energy_para

clear all;
close all;
clc;

%% Charger les données de base
load('testdata_cvx.mat');
load('comm_parameters.mat');
load('energy_parameters.mat');

%% Définir les différents scénarios à tester
% Chaque scénario définit un ratio différent entre AoI et Energy
scenarios = {
    struct('name', 'Priorite_AoI', 'AoI_para', 1.0, 'Energy_para', 0.1);
    struct('name', 'Priorite_Energy', 'AoI_para', 0.1, 'Energy_para', 1.0);
    struct('name', 'Equilibre', 'AoI_para', 0.5, 'Energy_para', 0.5);
    struct('name', 'AoI_modere', 'AoI_para', 0.7, 'Energy_para', 0.3);
    struct('name', 'Energy_modere', 'AoI_para', 0.3, 'Energy_para', 0.7);
};

%% Paramètres communs
gamma = (P_t*rou_0)/(sigma_2);
delta_max = 1;
M = 2*Connect_radius/delta_max;
V_ini = 18;

%% Boucle sur les scénarios
results = cell(length(scenarios), 1);

for s = 1:length(scenarios)
    fprintf('\n========================================\n');
    fprintf('Exécution du scénario: %s\n', scenarios{s}.name);
    fprintf('AoI_para = %.2f, Energy_para = %.2f\n', ...
        scenarios{s}.AoI_para, scenarios{s}.Energy_para);
    fprintf('========================================\n');
    
    % Mettre à jour les paramètres
    AoI_para = scenarios{s}.AoI_para;
    Energy_para = scenarios{s}.Energy_para;
    
    % Initialiser les waypoints
    q1_x = linspace(tem_ini_point(1),user_location(1),(M+2)/2);
    q1_y = linspace(tem_ini_point(2),user_location(2),(M+2)/2);
    q1 = [q1_x;q1_y]';
    q2_x = linspace(user_location(1),tem_fin_point(1),(M+2)/2);
    q2_y = linspace(user_location(2),tem_fin_point(2),(M+2)/2);
    q2 = [q2_x;q2_y]';
    q_last = [q1;q2];
    
    % Initialiser le temps
    T_last = zeros(M+1,1);
    for m = 1:M+1
        T_last(m) = norm(q_last(m+1,:)-q_last(m,:))/V_ini;
    end
    T_last((M+2)/2) = D/(B*log2(1+(P_t*rou_0)/(sigma_2*(H^2))));
    
    % Initialiser z
    Z_last = zeros(M+1,1);
    for m = 1:M+1
        Z_last(m) = sqrt(...
            sqrt(T_last(m)^4 + norm(q_last(m+1,:)-q_last(m,:))^4/(4*v_0^4))...
            - norm(q_last(m+1,:)-q_last(m,:))^2/(2*v_0^2));
    end
    
    % Initialiser A
    A_last = zeros(M+1,1);
    for m = 1:M+1
        A_last(m) = sqrt(T_last(m)*...
            log2(1+gamma/(H^2 + norm(q_last(m,:) - user_location)^2)));
    end
    
    %% Optimisation par CVX
    max_ite = 10;
    last_opt = 0;
    convergence = false;
    
    for ite = 1:max_ite
        % Calculer beta et current_rate
        beta = zeros(M+1,1);
        current_rate = zeros(M+1,1);
        for m = 1:(M+1)
            beta(m) = (log2(exp(1))*gamma)/...
                ((H^2 + norm(q_last(m,:)-user_location)^2)*...
                ((H^2 + norm(q_last(m,:)-user_location)^2+gamma)));
            current_rate(m) = log2(1+gamma/(H^2 + norm(q_last(m,:)-user_location)^2));
        end
        
        cvx_solver mosek
        
        cvx_begin quiet
            variable q(M+2,2)
            variable T(M+1,1) nonnegative
            variable Z(M+1,1) nonnegative
            variable A(M+1,1) nonnegative
            variable Y(M+1,1) nonnegative
            variable S(M+1,1)
            variable S2(M+1,1) nonnegative
            variable delta(M+1,1)
            
            expression energy(M+1)
            
            for m = 1:M+1
                energy(m) = P_0*(T(m) + (3/U_tip^2)*quad_over_lin(delta(m),T(m))) ...
                    + P_i * Z(m)...
                    + 0.5 * d0rousA * Y(m);
            end
            
            minimize AoI_para*sum(T) + Energy_para*sum(energy)
            
            subject to
                sum(A_last.^2 + 2*A_last.*(A-A_last)) >= D/B;
                
                for m = 1:M+1
                    pow_p(S2(m),2) <= ...
                        Z_last(m)^2 + 2*Z_last(m)*(Z(m)-Z_last(m))...
                        - norm(q_last(m+1,:)-q_last(m,:))^2/(v_0^2)...
                        + (2/v_0^2).*(q_last(m+1,:)-q_last(m,:))'*(q(m+1,:)-q(m,:));
                end
                for m = 1:M+1
                    S2(m) >= quad_over_lin(T(m),Z(m));
                end
                
                for m = 1:M+1
                    quad_over_lin(A(m),T(m)) <= current_rate(m) - beta(m)*...
                        (sum_square_abs(q(m,:)-user_location) - norm(q_last(m,:)-user_location)^2);
                end
                
                q(1,:) == tem_ini_point;
                q(M+2,:) == tem_fin_point;
                
                for m = 1:M+1
                    norm(q(m+1,:)-q(m,:)) <= delta_max;
                    norm(q(m+1,:)-q(m,:)) <= T(m)*V_max;
                    norm(q(m+1,:)-q(m,:)) <= delta(m);
                end
                
                for m = 1:M+2
                    norm(q(m,:)-user_location) <= Connect_radius+0.1;
                end
                
                for m = 1:M+1
                    {delta(m),S(m),Y(m)} == rotated_lorentz(1);
                    {S(m),Y(m),delta(m)} == rotated_lorentz(1);
                end
        cvx_end
        
        % Vérifier la convergence
        if strcmp(cvx_status, 'Solved') || strcmp(cvx_status, 'Inaccurate/Solved')
            if norm(cvx_optval-last_opt)/cvx_optval <= 0.1
                convergence = true;
                break
            else
                last_opt = cvx_optval;
            end
        else
            fprintf('Avertissement: CVX status = %s\n', cvx_status);
            break
        end
        
        % Mettre à jour les variables
        q_last = q;
        T_last = T;
        Z_last = Z;
        A_last = A;
    end
    
    % Stocker les résultats
    if exist('q', 'var') && convergence
        results{s} = struct(...
            'name', scenarios{s}.name, ...
            'AoI_para', AoI_para, ...
            'Energy_para', Energy_para, ...
            'trajectory', q, ...
            'time', T, ...
            'objective', cvx_optval, ...
            'iterations', ite, ...
            'converged', true);
        fprintf('✓ Scénario terminé avec succès (itération %d)\n', ite);
    else
        results{s} = struct(...
            'name', scenarios{s}.name, ...
            'converged', false);
        fprintf('✗ Échec de convergence pour ce scénario\n');
    end
end

%% Afficher les résultats
fprintf('\n\n========================================\n');
fprintf('RÉSUMÉ DES RÉSULTATS\n');
fprintf('========================================\n');

for s = 1:length(results)
    if results{s}.converged
        fprintf('\n%s:\n', results{s}.name);
        fprintf('  Objectif: %.4f\n', results{s}.objective);
        fprintf('  Itérations: %d\n', results{s}.iterations);
    else
        fprintf('\n%s: ÉCHEC\n', results{s}.name);
    end
end

%% Tracer toutes les trajectoires sur une même figure
figure('Position', [100, 100, 1200, 800]);
colors = lines(length(scenarios));

% Tracer le nœud capteur
scatter(user_location(1),user_location(2), 100, 'ok', 'filled', 'LineWidth', 2);
hold on;

% Tracer la région de connexion
viscircles(user_location, Connect_radius, 'Color', 'k', 'LineStyle', '--', 'LineWidth', 1.5);

% Tracer les points initial et final
scatter([tem_ini_point(1);tem_fin_point(1)], ...
    [tem_ini_point(2);tem_fin_point(2)], 150, 'pk', 'filled', 'LineWidth', 2);

% Tracer le chemin initial
plot([tem_ini_point(1);user_location(1);tem_fin_point(1)], ...
    [tem_ini_point(2);user_location(2);tem_fin_point(2)], ...
    'Color', [0.5 0.5 0.5], 'LineWidth', 1.5, 'LineStyle', '--');

% Tracer les trajectoires optimisées
legend_entries = {'Sensor node', 'Connection region', 'Initial/Final points', 'Initial path'};
for s = 1:length(results)
    if results{s}.converged
        plot(results{s}.trajectory(:,1), results{s}.trajectory(:,2), ...
            'Color', colors(s,:), 'LineWidth', 2, 'DisplayName', results{s}.name);
        legend_entries{end+1} = results{s}.name;
    end
end

% Calculer les limites pour correspondre à la figure 2
all_x = [tem_ini_point(1); tem_fin_point(1); user_location(1)];
all_y = [tem_ini_point(2); tem_fin_point(2); user_location(2)];

% Ajouter tous les points des trajectoires
for s = 1:length(results)
    if results{s}.converged
        all_x = [all_x; results{s}.trajectory(:,1)];
        all_y = [all_y; results{s}.trajectory(:,2)];
    end
end

% Calculer les limites avec la même marge que la figure 2
margin = Connect_radius * 1.2;  % 20% de marge supplémentaire
x_min = min(all_x) - margin;
x_max = max(all_x) + margin;
y_min = min(all_y) - margin;
y_max = max(all_y) + margin;

% S'assurer que le cercle de connexion est entièrement visible
circle_x_min = user_location(1) - Connect_radius;
circle_x_max = user_location(1) + Connect_radius;
circle_y_min = user_location(2) - Connect_radius;
circle_y_max = user_location(2) + Connect_radius;

% Prendre le maximum pour inclure le cercle entier
x_min = min(x_min, circle_x_min - margin * 0.2);
x_max = max(x_max, circle_x_max + margin * 0.2);
y_min = min(y_min, circle_y_min - margin * 0.2);
y_max = max(y_max, circle_y_max + margin * 0.2);

xlabel('X (m)', 'FontSize', 12);
ylabel('Y (m)', 'FontSize', 12);
title('Comparaison des trajectoires pour différents scénarios', 'FontSize', 14);
legend(legend_entries, 'Location', 'best', 'FontSize', 10);
grid on;
axis equal;
xlim([x_min, x_max]);
ylim([y_min, y_max]);

% Sauvegarder la figure
if ~exist('images', 'dir')
    mkdir('images');
end
saveas(gcf, 'images/figure4_multi_scenarios.png');
fprintf('\n✓ Figure 4 sauvegardée: images/figure4_multi_scenarios.png\n');

% Sauvegarder les résultats
save('results_scenarios.mat', 'results', 'scenarios');
fprintf('✓ Résultats sauvegardés: results_scenarios.mat\n');



