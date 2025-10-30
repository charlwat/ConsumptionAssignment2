% Clear Parameters
clear;
clc;
rng(42);

% Parameters (most of these are simply copied from the previous code)
beta = 0.96;
gamma = 1.3;
r = 0.16;
rho = 0.9;
sigma = 0.04;
num = 5; %states
m = 3;
w_ss = 2.5; %w steady state
mu = w_ss;
psi = 2;
n_ss = 40/168; % possible work hours per week
omega = w_ss / ((n_ss)^(1/psi)); % omega calculation from (xxx)

% Capital Calculation(s) / hardcoded parameters
alpha = 0.4;
delta_0 = 0.1;
phi_1=(1/beta) - (1-delta_0);
phi_2 = 0.2;

% Tauchen Call
[w, P] = Tauchen(num, mu, rho, sigma, m);

% k space calc
% creates a finite grid with the assigned state spaces (5) to ensure
% convergence of capital utilization.
k_num = 500;
k_min = 0.1;
k_max = 100;
k_grid = linspace(k_min, k_max, k_num);

% Create V_0 and V_1 zero martixes
V_0 = zeros(k_num, num);
V_1 = zeros(k_num, num);
k_next = zeros(k_num, num);
n_next = zeros(k_num, num);
uk_grid = zeros(k_num, num);
inverse = zeros(k_num, num);

init_tol = 1e-9;
max_iter = 5000;

inverse = max(inverse,0);
current_iter = 0;
norm_V = 5e-4;

prod = zeros(k_num, num, k_num);
inverse_prime = zeros(k_num, num, k_num);
wn = zeros(k_num, num, k_num); % w * n matrix aka wnformation 500 x 5 x 500

% Solving firm's bellman equation:

% V(k,w) = max_{n>0,u>0,k'>0,inv'} {f(uk,n) - inv' - wn +
% beta*expectation[V(k',w')]
% ---Firms should balance current profits to encourage future capital over
% time, i.e. a corporation investing in more efficient production methods
% or replacing depreciated assets. Labor demand itself is determined by
% maximizing 'static profit', this occurs during the maximization focusing
% solely on current period profits only.

while (norm_V > init_tol) && (current_iter < max_iter)
    
    % Update utilization policy
    uk_grid = ones(k_num, num) + 0.1 * repmat(k_grid', 1, num) / max(k_grid);
    
    % Compute labor function based on current uk_grid
    uk_matrix = (uk_grid .* repmat(k_grid', 1, num)).^ alpha;
    w_matrix = repmat(w', k_num, 1);
    n_next = ((1-alpha) * uk_matrix ./ w_matrix) .^ (1/alpha);
    
    % Build return matrices
    for k_range = 1:k_num
        uk_current = (uk_grid(k_range,:) .* repmat(k_grid', 1, num)).^ alpha;
        n_repmat = repmat(n_next(k_range,:), k_num, 1);
        prod(:,:,k_range) = uk_current .* n_repmat .^ (1-alpha);
        
        delta_u = delta_0 + phi_1 * (repmat(uk_grid(k_range,:), k_num, 1) - 1) + phi_2/2 * (repmat(uk_grid(k_range,:), k_num, 1) - 1).^2;
        
        inverse_prime(:,:,k_range) = repmat(k_grid',1,num) - (1 - delta_u) .* repmat(k_grid(k_range),k_num,num);
        inverse_prime(:,:,k_range) = max(inverse_prime(:,:,k_range), 0);
        
        wn(:,:,k_range) = repmat(w', k_num, 1) .* repmat(n_next(k_range,:), k_num, 1);
    end
    
    % Solve Bellman equation
    V_guess = zeros(k_num, k_num);
    
    for w_state = 1:num
        Expectation_v = V_0 * P(w_state,:)';
        
        for k_range = 1:k_num
            V_guess(:, k_range) = prod(:, w_state, k_range) - ...
                                  inverse_prime(:, w_state, k_range) - ...
                                  wn(:, w_state, k_range) + ...
                                  beta * Expectation_v;
        end
        
        [V_1(:, w_state), k_next(:, w_state)] = max(V_guess');
    end
    
    norm_V = max(max(abs(V_1 - V_0)));
    V_0 = V_1;
    current_iter = current_iter + 1;
    
    % Update policy functions
    delta_u_policy = delta_0 + phi_1*(uk_grid - 1) + (phi_2/2)*(uk_grid - 1).^2;
    inverse = k_grid(k_next) - (1 - delta_u_policy) .* repmat(k_grid', 1, num);
end
% b Ploting

figure(1);
hold on;
grid on;
plot(k_grid, V_1, 'LineWidth', 1.7);
xlabel('Assets a');
ylabel('Value V(a,y)');
title('VFI by Income State(y_state)');
hold off;

% c Simulation

% utility should see positive increases in labor, investment, or capital
% depending on what the firm is maximizing. However with the simulation I
% only noticed investment increasing with phi_2 doubling.

P_object = dtmc(P);

periods = 1000;
burn = 500;

simulate_w=simulate(P_object, burn);
a_0 = 1;

for t=1:burn
    w_cnt = w(simulate_w(t));
    simulate_n(t) = n_next(a_0(t), simulate_w(t));
    simulate_u(t) = uk_grid(a_0(t), simulate_w(t));
    simulate_inv(t) = inverse(a_0(t), simulate_w(t));
    simulate_c(t) = (1+r)*k_grid(a_0(t)) + w_cnt*simulate_n(t) - k_grid(k_next(a_0(t), simulate_w(t)));
    a_0(t+1) = k_next(a_0(t), simulate_w(t));
    simulate_a(t+1) = k_grid(a_0(t+1));
end

drop = 100;

figure(2);
tiledlayout(4, 1, "TileSpacing", "compact", "Padding", "compact");

nexttile;
plot(drop+1:burn, simulate_w(drop+1:burn), 'LineWidth', 1.3);
grid on;
xlabel('t');
ylabel('Income');

nexttile;
plot(drop+1:burn, simulate_a(drop+1:burn), 'LineWidth', 1.3);
grid on;
xlabel('t');
ylabel('Next Period Assets');

nexttile;
plot(drop+1:burn, simulate_n(drop+1:burn), 'LineWidth', 1.3);
grid on;
xlabel('t');
ylabel('Labor Supply');

nexttile;
plot(drop+1:burn, simulate_c(drop+1:burn), 'LineWidth', 1.3);
grid on;
xlabel('t');
ylabel('Consumption');

% d Standard Dev.

std_n = std(simulate_n(drop+1:burn));
std_u = std(simulate_u(drop+1:burn));
std_inv = std(simulate_inv(drop+1:burn));

% Baseline: std_n = 0.3544, std_u = 2.0e-15, std_inv = 1.2450e-14
%--------------------------------------------------------------------------
%(a) phi_2 doubles: std_n = 0.3544(unc), std_u = 2.0e-15(unc), std_inv =
% 1.4229e-14(increased)
% Since std_inv increased utilization becomes less flexible meaning
% production is extremely sensitive to changes in capital.
%--------------------------------------------------------------------------
%(b) r doubles: std_n = 0.3544(unc), std_u = 2.0e-15, std_inv =
% 1.2450e-14(unc)
% Problematic as this is assuming investment is smooth compared to the
% baseline, this is likely due to variable costs dominating the real
% interest rate.