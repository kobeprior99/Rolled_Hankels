%% ========================================================================
%  Project:      RLC Circuit System Identification Using Hankel Matrices
%
%  Authors:      Zach Brewer, Jake Stanley, Riley Pogue, Kobe Prior
%  Date:         December 12, 2026
%
%  Description:
%      Observer/Kalman identification (OKID) + ERA for an RLC circuit with
%      time-varying parameters. Instead of an impulse response, we drive
%      the circuit with a normal input, recover the Markov parameters with
%      OKID, and pass them to the same ERA code (estimateSS / hankelfy)
%      used for the impulse-response experiments.

%  ========================================================================

clc;
close all;

% Start total execution timer
total_timer = tic;

% threshold for truncating singular values of SVD for system order
threshold = 1e-3;

% With noise, every singular value sits above 1e-3, so the threshold
% picks the wrong order. Physics says the RLC is 2nd order, so we fix it.
% Set fixed_order = [] to go back to the threshold.
fixed_order = 2;

% timestep
dt = 1e-4;

% original system 

timer = tic;

R0 = 10;
L0 = .1;
C0 = 10e-6;

% Expected SS parameter
Ac = [0 1; -1/(L0*C0) -R0/L0];
Bc = [0; 1/(L0*C0)];
Cc = [1 0];
Dc = 0;

sys_original = ss(Ac, Bc, Cc, Dc);

% --- time-varying version: one component value per sample ---
N = 20000;                 % samples (2 s)
R = R0*ones(1,N);
L = L0*ones(1,N);
C = C0*ones(1,N);
R(8001:end)  = 2*R0;       % resistor doubles at t = 0.8 s  -> more damping
C(14001:end) = 2*C0;       % capacitor doubles at t = 1.4 s -> lower frequency

% true natural frequency and damping at every sample (for comparison)
wn_true   = 1 ./ sqrt(L.*C);       % rad/s
zeta_true = R/2 .* sqrt(C./L);

fprintf('System definition:       %.6f s\n', toc(timer));

% generat6e input/output data 

timer = tic;

fsaw   = 10;     % input pulses per second (1000 samples per pulse)
snr_db = 30;     % output SNR in dB (Inf = no noise)

% --- input: sinc pulse train ---
% A real sinc with the main lobe taller/flatter and the first side lobes
% flipped positive. Each period is mapped onto tau in [-8, 8), peak = 1 V.
t   = (0:N-1)*dt;
tau = -8 + 16*mod(fsaw*t, 1);     % position within each period

s = sin(pi*tau)./(pi*tau);        % sinc
s(tau == 0) = 1;                  % fix 0/0 at the center
main = abs(tau) < 1;
s(main) = 6 * s(main).^0.15;      % taller, flatter main lobe
side = abs(tau) >= 1 & abs(tau) < 2;
s(side) = -4 * s(side);           % flip + boost first side lobes
u = s / 6;                        % peak = 1 V

% --- simulate the circuit one sample at a time ---
% States x = [v_C; i_L] (cap voltage, inductor current). These stay
% continuous when a component value suddenly changes. Same input/output
% behavior as sys_original's [v_C; dv_C/dt] states.
%   y[k]   = Cd*x[k]
%   x[k+1] = Ad*x[k] + Bd*u[k]
x = [0; 0];                % system starts at rest
y_clean = zeros(1,N);

for k=1:N
    % new component values (or first sample) -> rebuild the model
    if k == 1 || R(k) ~= R(k-1) || L(k) ~= L(k-1) || C(k) ~= C(k-1)
        Ak = [0 1/C(k); -1/L(k) -R(k)/L(k)];
        Bk = [0; 1/L(k)];
        sysd = c2d(ss(Ak, Bk, [1 0], 0), dt);   % zero-order hold
        Ad = sysd.A;  Bd = sysd.B;  Cd = sysd.C;
    end
    y_clean(k) = Cd*x;          % measure cap voltage
    x = Ad*x + Bd*u(k);         % step circuit forward
end

% adds white gaussian measurement nosie 
noise_pow = var(y_clean) / 10^(snr_db/10);
y = y_clean + sqrt(noise_pow)*randn(1,N);

fprintf('Input/output data:       %.6f s\n', toc(timer));
fprintf('Number of samples:       %d\n', N);

% system id : OKID into ERA 

timer = tic;

p  = 20;   
nH = 60;    

idx = 1:4000;
H = OKID(y(idx), u(idx), p, nH);
h = squeeze(H);              % column vector, h(1) = D (same format as before)
okid_time = toc(timer);
fprintf('\nOKID:                    %.6f s\n', okid_time);

[A_est, B_est, C_est, D_est, order] = ...
    estimateSS(h, numel(h), threshold, fixed_order);

identification_time = toc(timer);

fprintf('\nTotal identification:     %.6f s\n', ...
    identification_time);

% compare identified poles to the true ones (continuous -> discrete)
fprintf('\nTrue discrete poles:  %s\n', mat2str(exp(eig(Ac)*dt).', 6));
fprintf('ERA discrete poles:   %s\n', mat2str(eig(A_est).', 6));

% validate in time domain 

timer = tic;

% Pass in a unit step for testing
tv = (0:999)' * dt;               % 0.1 s, same window as the slides
u_step = ones(size(tv));

sys_est = ss(A_est, B_est, C_est, D_est, dt);

y_original = lsim(sys_original, u_step, tv);
y_era = lsim(sys_est, u_step, tv);

fprintf('Time-domain simulation:  %.6f s\n', toc(timer));

% plotting/error metrics 

timer = tic;

% step response: original vs OKID + ERA estimate
figure;
plot(tv, y_original, 'LineWidth', 1.5);
hold on;
plot(tv, y_era, '--', 'LineWidth', 1.5);
xlabel("Time (s)");
ylabel('Capacitor Voltage (V)');
legend('Original RLC', 'OKID + ERA estimate');
title(sprintf('Step response from OKID + ERA (SNR = %g dB)', snr_db));

relative_error = norm(y_original-y_era) / norm(y_original);
mse = mean((y_original-y_era).^2);

fprintf('Relative Error: %.6e\n', relative_error);
fprintf('MSE:             %.6e V^2\n', mse);

% input/output data, with component changes marked
figure;
subplot(2,1,1);
plot(t, u, 'LineWidth', 1.2); grid on;
ylabel('Input V_{in} (V)');
title('RLC driven by a band-limited impulse train (definitely)');
xline(t(8001), '--k'); xline(t(14001), '--k');
subplot(2,1,2);
plot(t, y, 'LineWidth', 0.8); hold on;
plot(t, y_clean, 'LineWidth', 1.2); grid on;
xlabel('Time (s)'); ylabel('Capacitor Voltage (V)');
legend('measured (noisy)', 'clean');

fprintf('Plotting/metrics:        %.6f s\n', toc(timer));

% sliding window OKID
timer = tic;

ell  = 2000;     % window length (must cover >= 1 input period = 1000)
step = 150;      % how far the window moves each update

kEnd = ell:step:N;               % last sample of each window
nWin = numel(kEnd);
wn_win   = zeros(1,nWin);
zeta_win = zeros(1,nWin);

for w=1:nWin
    idx = kEnd(w)-ell+1 : kEnd(w);
    H = OKID(y(idx), u(idx), p, nH);
    h = squeeze(H);
    A_w = estimateSS(h, numel(h), threshold, fixed_order, false);  % quiet
    [wn_win(w), zeta_win(w)] = poleInfo(A_w, dt);
end

sliding_time = toc(timer);
fprintf('\nSliding window:          %.6f s (%d windows, %.4f s each)\n', ...
    sliding_time, nWin, sliding_time/nWin);

% identified vs true natural frequency and damping
figure;
subplot(2,1,1);
plot(t, wn_true, 'Color', [0.9 0.9 0.9], 'LineWidth', 2);   % visible on a dark theme (same for zeta_true)
plot(t(kEnd), wn_win, 'o', 'LineWidth', 1.2); grid on;
ylabel('\omega_n (rad/s)');
legend('true', 'sliding-window OKID + ERA');
title(sprintf('Sliding window: window = %d samples, p = %d, SNR = %g dB', ell, p, snr_db));
xline(t(8001), '--', 'HandleVisibility', 'off');
xline(t(14001), '--', 'HandleVisibility', 'off');
subplot(2,1,2);
plot(t, zeta_true, 'Color', [0.9 0.9 0.9], 'LineWidth', 2);   
plot(t(kEnd), zeta_win, 'o', 'LineWidth', 1.2); grid on;
xlabel('Time (s)'); ylabel('\zeta');
xline(t(8001), '--'); xline(t(14001), '--');

fprintf('\n========================================\n');
fprintf('TOTAL EXECUTION TIME: %.6f s\n', toc(total_timer));
fprintf('========================================\n');


% ERA  - same as rlc_id
function [A_d, B_d, C_d, D_d, order] = estimateSS(h, N, threshold, fixed_order, verbose)
    if nargin < 4, fixed_order = []; end
    if nargin < 5, verbose = true; end
    if verbose, say = @fprintf; else, say = @(varargin) []; end

    say('\n--- SYSTEM IDENTIFICATION TIMING ---\n');

    %% Hankel Matrix Construction

    timer = tic;

    [H0, H1] = hankelfy(h, N);

    hankel_time = toc(timer);

    say('Hankel construction:     %.6f s\n', hankel_time);
    say('Hankel dimensions:       %d x %d\n', size(H0,1), size(H0,2));

    %% Full SVD

    timer = tic;

    [U1, S1, V1] = svd(H0, 'econ');

    full_svd_time = toc(timer);

    say('Full SVD:                %.6f s\n', full_svd_time); 

    %% Model Order Selection

    timer = tic;

    singular_values = diag(S1);
    if isempty(fixed_order)
        order = sum(singular_values > threshold);
    else
        order = fixed_order;
    end

    order_time = toc(timer);

    say('Model order selection:   %.6f s\n', order_time);
    say('Estimated order:         %d\n', order);
    say('Top singular values:     %s\n', mat2str(singular_values(1:min(5,end)).', 4));

    %% Truncated SVD

    timer = tic;

    % Truncating by hand (reuses U, S, V from the full SVD)
    U2 = U1(:,1:order);
    S2 = S1(1:order,1:order);
    V2 = V1(:,1:order);

    truncated_svd_time = toc(timer);

    say('Truncated SVD:           %.6f s\n', truncated_svd_time); 

    %% State-Space Realization

    timer = tic;

    sqrt_S = sqrt(S2);

    % Calculate C and O parameters
    C = sqrt_S * V2';
    O = U2 * sqrt_S;

    A_d = (sqrt_S \ (U2' * H1 * V2)) / sqrt_S;

    B_d = C(:,1);
    C_d = O(1,:);
    D_d = h(1);

    realization_time = toc(timer);

    say('State-space realization: %.6f s\n', realization_time);

    %% Identification Summary
    total = hankel_time+full_svd_time+order_time+truncated_svd_time+realization_time;
    say('\n--- IDENTIFICATION SUMMARY ---\n');
    say('Hankel construction:     %.2f %%\n', 100*hankel_time/total);
    say('Full SVD:                %.2f %%\n', 100*full_svd_time/total);
    say('Order selection:         %.2f %%\n', 100*order_time/total);
    say('Truncated SVD:           %.2f %%\n', 100*truncated_svd_time/total);
    say('Realization:             %.2f %%\n', 100*realization_time/total);
end


function [H0, H1] = hankelfy(h, N)

    n = floor((N-1)/2);

    H0 = hankel(h(2:n+1), h(n+1:2*n));
    H1 = hankel(h(3:n+2), h(n+2:2*n+1));

end


% OKID: input/output data -> system Markov parameters
%   y  : o/p data (q x L)
%   u  : i/p data (m x L)
%   p  : observer order (# of past samples used, ~4-5x system order)
%   nH : # of Markov parameters to return
%   H  : (q x m x nH+1), H(:,:,1) = D, H(:,:,k+1) = C*A^(k-1)*B -> squeeze(H) is the same h vector the ERA code expects
function H = OKID(y, u, p, nH)
    yshape = size(y);
    q = yshape(1);  % num o/p
    L = yshape(2);  % num o/p samples
    ushape = size(u);
    m = ushape(1);  % num i/p
    lu = ushape(2); % num i/p samples
    assert(L == lu, 'u and y must have the same number of samples');

    % Need at least as many equations (columns of V) as unknowns per output.
    % Unknowns per output: m (for D) + p blocks of (m+q).
    assert(L - p >= m + p*(m+q), 'not enough samples for this p (need L-p >= m+p(m+q))');

    % regression matrix V
    % Model we're fitting (one equation per time step k):
    %   y[k] = D*u[k] + Ybar_1*[u[k-1]; y[k-1]] + ... + Ybar_p*[u[k-p]; y[k-p]]
    %
    % Stacked over all k this is  y = Ybar * V, where column k of V is
    %   [ u[k];  u[k-1]; y[k-1];  u[k-2]; y[k-2];  ...;  u[k-p]; y[k-p] ]
    V = zeros(m + (m+q)*p, L);

    % top block: current input u[k] in every column
    V(1:m,:) = u;

    % remaining blocks: [u; y] pairs, block i-1 is shifted i-1 columns right
    % (i-1 steps into the past)
    for i=2:p+1
        rows = m+(i-2)*(m+q)+1 : m+(i-1)*(m+q);
        V(rows, i:L) = [u(:,1:L-i+1); y(:,1:L-i+1)];
    end

    % The first p columns have zeros where history should be -> drop them
    V = V(:,p+1:end);
    yt = y(:,p+1:end);

    % least squares for the observer Markov parameters
    % Solve y = Ybar*V  ->  Ybar = y*pinv(V)
    % Ybar = [ D, Ybar_1, Ybar_2, ..., Ybar_p ]   (size q x (m + p(m+q)))
    Ybar = yt*pinv(V);

    % split Ybar into its pieces
    % D is the first m columns (current-input block).
    % Each Ybar_i block is [ Ybar1_i , Ybar2_i ]:
    %   Ybar1_i (q x m) multiplies past INPUTS  -> C*Abar^(i-1)*(B + G*D)
    %   Ybar2_i (q x q) multiplies past OUTPUTS -> -C*Abar^(i-1)*G
    % where Abar = A + G*C is the fast-decaying observer system and G is
    % the observer gain
    D = Ybar(:,1:m); % feed through

    Ybar1 = zeros(q,m,p); % i/p blocks
    Ybar2 = zeros(q,q,p); % o/p blocks
    for i=1:p
        Ybar1(1:q,1:m,i) = Ybar(:,m+1+(m+q)*(i-1):m+(m+q)*(i-1)+m);
        Ybar2(1:q,1:q,i) = Ybar(:,m+1+(m+q)*(i-1)+m:m+(m+q)*i);
    end

    % undo the observer to get the true Markov parameters
    % Y(:,:,k) = C*A^(k-1)*B  (system impulse response at step k)
    %
    % For k <= p:  Y_k = Ybar1_k + Ybar2_k*D + sum_{i=1}^{k-1} Ybar2_i*Y_{k-i}
    % For k >  p:  the observer terms are zero, so only the feedback sum
    %              remains:  Y_k = sum_{i=1}^{p} Ybar2_i*Y_{k-i}
    Y = zeros(q,m,nH);
    for k=1:nH
        if k <= p
            Y(:,:,k) = Ybar1(:,:,k) + Ybar2(:,:,k)*D;
        end
        for i=1:min(k-1,p)
            Y(:,:,k) = Y(:,:,k) + Ybar2(:,:,i)*Y(:,:,k-i);
        end
    end

    % package for ERA
    H = zeros(q,m,nH+1);
    H(:,:,1) = D;
    for k=2:nH+1
        H(:,:,k) = Y(:,:,k-1);
    end
end


% gives us pole values to plot real vs identified
function [wn, zeta] = poleInfo(A, dt)
    lam = log(eig(A)) / dt;
    [~, i] = max(imag(lam));     % upper pole of the complex pair
    lam = lam(i);
    wn = abs(lam);
    zeta = -real(lam) / abs(lam);
end
