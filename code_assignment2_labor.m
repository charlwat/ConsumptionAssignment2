% Clear Parameters
clear;
clc;
rng(42);

% Parameters
beta = 0.96;
gamma = 1.0;
r = 0.04;
rho = 0.9;
sigma = 0.30;
num = 5; %states
m = 3;
w_bar = 2.5; %w steady state
mu = w_bar;
phi = 2; % Frish Labor Supply
n_ss = 40/168; % target work hours per week
omega = w_bar / ((n_ss)^(1/phi)); % omega calculation, ensures labor steady state (n_ss)
%                                  is optimal when wage is equal to the
%                                  steady state.

% Tauchen Call
[w, P] = Tauchen(num, mu, rho, sigma, m);

% Asset matrix
a_min = (-min(w(1))*n_ss)/r; % natural borrowing limit
%a_min = 0;
a_max = 500;
a_num = 500;
a_grid = linspace(a_min,  a_max, a_num);
[a_grid_a_grid, a_grid_a_grid_a_grid]=ndgrid(a_grid, a_grid);

% Create V_0 and V_1 zero martixes
V_0 = zeros(a_num, num);
V_1 = zeros(a_num, num);

% Build out a` and c` (a_next and c_next respectively)

a_next = zeros(a_num, num);
n_next = zeros(a_num, num);
c_next = zeros(a_num, num, a_num);

init_tol = 1e-9;
max_iter = 5000; % To torture my gpu
phi_vector = 1+(1/phi);

c_next = max(c_next,0);

% While loop

current_iter = 0;
norm_V = 5e-4;


% Solving the Bellman equation by maximizing the utility of consumption and
% the number of steady states and discounting the expected value of the
% next period's assets and future wages.

while norm_V>init_tol && current_iter<max_iter
    n_function = (repmat(w', a_num, 1) ./ omega) .^ phi;
    % origniates from FOC for labor supply. Based on my understanding of
    % GHH, wages matter more than assets in this scenario. 
    for w_state=1:5
        w_cnt = w(w_state);
        n_cnt = n_function(:, w_state);
        n_next(:, w_state) = n_cnt;
        n_grid = n_cnt * ones(1, a_num);

        c_bld = (1+r)*a_grid_a_grid + w_cnt*n_grid - a_grid_a_grid_a_grid;
        int_log = c_bld - omega*(n_grid.^phi_vector)/phi_vector;

        u_bld = -inf(a_num, a_num);
        restrict = int_log > 0;
        u_bld(restrict) = log(int_log(restrict));

        expectation = V_0 * P(w_state,:)';
        v_grid = u_bld + beta * (ones(a_num, 1) * expectation');
        [V_1(:, w_state), a_next(:, w_state)] = max(v_grid, [], 2);
    end
    norm_V = max(max(abs(V_1 - V_0))); % Update the norm for convergence check
    V_0 = V_1; % Update V_0 for the next iteration
    current_iter = current_iter + 1; % Increment the iteration counter
end

% Might delete
%c = (1+r)*repmat(a_grid,1,num)+exp(repmat(Y', a_num, 1)) - a_grid(a_next)
c = zeros(a_num, num);
for w_state = 1:num
    a_bld = a_next(:, w_state);
    c(:, w_state) = (1+r)*a_grid' + w(w_state)*n_next(:, w_state) - a_grid(a_bld)';
end


% b Ploting

figure(1);
hold on;
grid on;
plot(a_grid, V_1, 'LineWidth', 1.7);
xlabel('Assets a');
ylabel('Value V(a,y)');
title('VFI by Income State(y_state)');
hold off;

% c Simulation

P_object = dtmc(P);

periods = 1000;
burn = 500;

simulate_w=simulate(P_object, burn);
a_0 = 1;

for t=1:burn
    w_cnt = w(simulate_w(t));
    simulate_n(t) = n_next(a_0(t), simulate_w(t));
    simulate_c(t) = (1+r)*a_grid(a_0(t)) + w_cnt*simulate_n(t) - a_grid(a_next(a_0(t), simulate_w(t)));
    a_0(t+1) = a_next(a_0(t), simulate_w(t));
    simulate_a(t+1) = a_grid(a_0(t+1));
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

n_std = std(simulate_n(drop+1:burn))
% Baseline n_std = 0.0393
%--------------------------------------------------------------------------
% (a) Borrowing constraint is equal to zero (a_min = 0) = 0.0776
% With the borrowing constraint being set equal to zero households cannot
% smooth out consumption with borrowing, instead they rely on current
% income and assets that are risk averse like bonds or interest from a
% savings account.
%--------------------------------------------------------------------------
% (b) RRA doubles (gamma = 2) = 0.0776
% Households work more in bad times to keep current consumption and less in
% good times as they are also more risk averse similar to that of part (a).
%--------------------------------------------------------------------------
% (c) Frisch Labor Supply doubled (phi = 4) = 0.1677
% Shows how responsive the labor supply is to wage changes either positive
% or negative, if the minimum wage doubles individuals that were previously
% not working may be more inclined to participate.
%--------------------------------------------------------------------------
% (d) Real wage volatility doubled (w_bar = 5) = 0.1152
% Households work more when wages are high, potentially in prepartion of
% higher inflation or economic hardships. This could occur if a previously
% under utilized industry (Backend developers in 2012 securing six figure
% contracts in response to rapid technology adoption like the iPhone and
% higher performance computers in the workspace). This then smooths out
% over time as the industry becomes oversaturated and begins to downsize
% with the rise of ChatGPT and other LLMs.