%% ========================================================================
%  Project:      RLC Circuit System Identification Using Hankel Matrices
%
%  Authors:       Zach, Jake, Riley, Kobe
%  Date:         November 13, 2026
%
%  Description:
%      Data-driven system identification of a second-order RLC circuit
%      using Hankel matrices, SVD, and state-space realization.
%
%  ========================================================================

clc;
close all;

% Signal to noise ratio
SNR = [0 1 5 10 15 20 30 50];
era_est_err = zeros(1,numel(SNR));
era_est_MSE = zeros(1,numel(SNR));

% timestep
dt = 1e-4;

%% ========================================================================
% 1. Define Original System
% ========================================================================
R1 = 10;
L1 = .1;
C1 = 10e-6;

% 4th order circuit
R2 = 10;
L2 = .1;
C2 = 10e-6;

% Expected SS parameter
Ac = [0 1; -1/(L1*C1) -R1/L1];
Bc = [0; 1/(L1*C1)];
Cc = [1 0];
Dc = 0;

Ac4 = [ -R1/L1,   -1/L1,       0,       0;
        1/C1,       0,   -1/C1,       0;
           0,    1/L2,  -R2/L2,  -1/L2;
           0,       0,    1/C2,       0 ];
Bc4 = [1/L1; 0; 0; 0];
Cc4 = [0 0 0 1];
Dc4 = 0;


sys_original = ss(Ac, Bc, Cc, Dc);

%% ========================================================================
% 2. Generate Impulse Response
% ========================================================================

sys_original_discrete = c2d(sys_original, dt);

N = 1000;
t = (0:N-1)' * dt;
[h,t] = impulse(sys_original_discrete,t);

% magnitude scaling of impulse response
h = h * dt;

[A_est, B_est, C_est, D_est, order] = estimateSS(h, N, 10);
sys_est = ss(A_est, B_est, C_est, D_est, dt);


u = ones(size(t));

y_est = lsim(sys_original_discrete, u, t);
y_era = lsim(sys_est, u, t);

figure;
plot(t, y_est,'b', 'LineWidth',1.5);
hold on;
plot(t, y_era,'r--', 'LineWidth',1.5);
xlabel('Time (s)');
ylabel('Capacitor Voltage (V)');
legend('Expected response', 'ERA estimate');
title('Reproduction of 4th Order System with Zero Noise');

fprintf('--- Zero Noise Analysis ---\n');
print_test_parameters(y_est, y_era);

for i = 1:(numel(SNR))
    h_noisy = addSNRNoise(h, SNR(i));
    [A_n, B_n, C_n, D_n, order_n] = estimateSS(h_noisy, N, 10);
    noise_est = ss(A_n, B_n, C_n, D_n, dt);
    y_noise = lsim(noise_est, u, t);
    figure;
    plot(t, y_est,'b', 'LineWidth',1.5);
    hold on;
    plot(t, y_noise,'r--', 'LineWidth',1.5);
    xlabel('Time (s)');
    ylabel('Capacitor Voltage (V)');
    legend('Expected response', 'ERA estimate');
    title(sprintf('Reproduction of 2nd Order System with SNR = %.1f', SNR(i)));
    
    fprintf('--- Analysis at SNR = %.1f ----\n', SNR(i));
    [rel_err, MSE] = print_test_parameters(y_est, y_noise);
    era_est_err(i) = rel_err;
    era_est_MSE(i) = MSE;

end
%% MSE Comparison

figure;

semilogy(SNR, era_est_MSE, 's-', 'LineWidth', 1.5);
xlabel('SNR (dB)');
ylabel('Mean Squared Error (V^2)');

title('MSE vs Input Impulse Response SNR');

legend('Ideal System vs Noisy ERA', ...
       'Location', 'best');

grid on;


%% Relative Error Comparison

figure;

semilogy(SNR, era_est_err, 's-', 'LineWidth', 1.5);

xlabel('SNR (dB)');
ylabel('Relative Error');

title('Relative Error vs Input Impulse Response SNR');

legend('Ideal System vs Noisy ERA', ...
       'Location', 'best');

grid on;



%% ========================================================================
% SYSTEM IDENTIFICATION FUNCTION
% ========================================================================

function [A_d, B_d, C_d, D_d, order] = estimateSS(h, N, low_order)

    %% Hankel Matrix Construction

    [H0, H1] = hankelfy(h, N);

    %fprintf('Hankel dimensions:       %d x %d\n', size(H0,1), size(H0,2));

    %% Full SVD

    [U1, S1, V1] = svd(H0, 'econ');

    %% Model Order Selection


    singular_values = diag(S1);
    relative_sv = singular_values / singular_values(1);
    % Calculate ratios between consecutive singular values
    gap_ratio = singular_values(1:end-1) ./ ...
                max(singular_values(2:end), eps);
    
    % Only examine the first several possible system orders
    max_search_order = min(10, length(gap_ratio));
    
    [~, order] = max(gap_ratio(1:max_search_order));
    if low_order < order
        order = low_order;
    end

    %{
    figure;
    semilogy(1:length(relative_sv), relative_sv, 'o-');
    xlabel('Singular value index');
    ylabel('Normalized singular value');
    title('Normalized singluar value distribution');
    fprintf('Estimated order:         %d\n', order);
    %}
    %% Truncated SVD

    % Jake: we could probably save time here by just using U,S,V from the
    % first SVD and then truncating from there
    % [U2, S2, V2] = svds(H0, order); 

    % Truncating by hand
    U2 = U1(:,1:order);
    S2 = S1(1:order,1:order);
    V2 = V1(:,1:order);

    %% State-Space Realization

    sqrt_S = sqrt(S2);

    % Calculate C and O parameters
    C = sqrt_S * V2';
    O = U2 * sqrt_S;

    A_d = (sqrt_S \ (U2' * H1 * V2)) / sqrt_S;

    B_d = C(:,1);
    C_d = O(1,:);
    D_d = h(1);

end


%% ========================================================================
% HANKEL MATRIX CONSTRUCTION
% ========================================================================

function [H0, H1] = hankelfy(h, N)

    n = floor((N-1)/2);

    H0 = hankel(h(2:n+1), h(n+1:2*n));
    H1 = hankel(h(3:n+2), h(n+2:2*n+1));

end

%% ========================================================================
% CREATE NOISY SIGNAL WITH SET SNR
% ========================================================================

function [x_noisy] = addSNRNoise(x, SNR)

    signal_rms = sqrt(mean(x.^2));
    noise_rms = signal_rms / 10^(SNR/20);
    
    noise = noise_rms * randn(size(x));
    x_noisy = x + noise;


end


function [relative_error, mse] = print_test_parameters(y_original, y_test)
    relative_error = norm(y_original-y_test) / norm(y_original);
    mse = mean((y_original-y_test).^2);
    
    fprintf('Relative Error: %.6e\n', relative_error);
    fprintf('MSE:             %.6e\n', mse);
end


