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
SNR = [0 0.1 1 5 10 15 20 30 50];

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


sys_original = ss(Ac4, Bc4, Cc4, Dc4);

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

%% ========================================================================
% MONTE CARLO NOISE ANALYSIS
% ========================================================================

nTrials = 50;

era_est_err = zeros(nTrials, numel(SNR));
era_est_MSE = zeros(nTrials, numel(SNR));
era_order = zeros(nTrials, numel(SNR));

% Clean reference responses
y_est = lsim(sys_original_discrete, u, t);

% Reference impulse response RMS
signal_rms = sqrt(mean(h.^2));

rng(1);

for trial = 1:nTrials

    % Generate one noise realization per trial
    noise_base = randn(size(h));

    % Normalize noise to unit RMS
    noise_base = noise_base / sqrt(mean(noise_base.^2));

    for i = 1:numel(SNR)

        % Calculate required noise amplitude
        noise_rms = signal_rms / 10^(SNR(i)/20);

        % Generate noisy impulse response
        h_noisy = h + noise_rms * noise_base;

        % Identify fixed second-order model
        [A_n, B_n, C_n, D_n, order_n] = ...
            estimateSS(h_noisy, N, 2);

        % Enforce known zero direct feedthrough
        D_n = 0;

        noise_est = ss(A_n, B_n, C_n, D_n, dt);

        % Check stability
        if any(abs(eig(A_n)) >= 1)
            era_est_err(trial,i) = NaN;
            era_est_MSE(trial,i) = NaN;
            continue;

        end

        % Validate using clean step input
        y_noise = lsim(noise_est, u, t);

        % Compare noisy ERA against ideal system
        [rel_err, mse] = test_parameters(y_est, y_noise);

        era_est_err(trial,i) = rel_err;
        era_est_MSE(trial,i) = mse;
        era_order(trial, i) = order_n;

    end
end

% Average errors across trials
era_est_err = mean(era_est_err, 1, 'omitnan');
era_est_MSE = mean(era_est_MSE, 1, 'omitnan');
era_order   = mean(era_order, 1);

figure;

%% MSE Comparison

subplot(2,1,1);

plot(SNR, era_est_MSE, 's-', 'LineWidth', 1.5);
xlabel('SNR (dB)');
ylabel('Mean Squared Error (V^2)');
title('MSE vs Input Impulse Response SNR (4th order system)');

legend('Ideal System vs Noisy ERA', 'Location', 'best');
grid on;


%% Relative Error Comparison
subplot(2,1,2);

plot(SNR, era_est_err, 's-', 'LineWidth', 1.5);
xlabel('SNR (dB)');
ylabel('Relative Error');
title('Relative Error vs Input Impulse Response SNR (4th order system)');

legend('Ideal System vs Noisy ERA', 'Location', 'best');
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


function [relative_error, mse] = test_parameters(y_original, y_test)
    relative_error = norm(y_original-y_test) / norm(y_original);
    mse = mean((y_original-y_test).^2);
end

