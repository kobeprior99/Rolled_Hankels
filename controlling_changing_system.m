%This file will contain code showing how we can control the output of a changing system with real time sys id

% ----- DEFINE TEST SYSTEM -----
R = 10;
L = .1;
C = 10e-6;

% Expected SS parameter
Ac = [0 1; -1/(L*C) -R/L];
Bc = [0; 1/(L*C)];
Cc = [1 0];
Dc = 0;

sys_original = ss(Ac, Bc, Cc, Dc);

% timestep
dt = 1e-4;

% threshold for truncating eigenvalues of SVD for system order
threshold = 1e-3;

% Discretize system 
sys_original_discrete = c2d(sys_original, dt);
[Ad, Bd, Cd, Dd] = ssdata(sys_original_discrete);

% ----- Impulse based sys ID ----- 
N_imp = 100;
t = (0:N_imp-1)' * dt;
[h,t] = impulse(sys_original_discrete,t);

% magnitude scaling of impulse response
h = h * dt;

% Estimate system using impulse response
[A_est, B_est, C_est, D_est, order] = estimateSS(h, N_imp, threshold);

sys_est = ss(A_est, B_est, C_est, D_est, dt);

% ----- Initialize Controller with impulse based ID -----
u_max = 10;
u_min = -10;
controller = initializeMPC(sys_est,u_max,u_min);

% Identification parameters
ell = 2000;
step = 150;
p = 20;
nH = 60;
fixed_order = 2;

N = 20000; % number of samples
t_c = (1:N)'*dt;
u = zeros(1, N); % Input
y = zeros(1, N); % output
x = zeros(2, N+1); % State

% Data buffers
u_data = zeros(1,N);
y_data = zeros(1,N);

% Previous values
u_prev = 0;

load waveform.mat;
y_ref = waveform(1:22:end,2)'; % Downsample
y_ref = y_ref(1:N); % Fix to N
% ----- Real Time Loop -----
for k = 1:N

    % ----- UPDATE PHYSICAL PARAMETERS -----
    if k == 2001 % R changes
        R = 20;
    elseif k == 8001 % C changes
        L = .2;
    elseif k == 14001 % C changes
        C = 20e-6;
    end

    % Rebuild physical plant when parameters change
    if k == 1 || k == 2001 || k == 8001 || k == 14001
        [Ad,Bd,Cd,Dd] = getPlant(R,L,C,dt);
    end

    % ----- MEASURE OUTPUT -----
    y(k) = Cd*x(:,k) + Dd*u_prev;

    % ----- CONTROL -----
    u(k) = runMPC(sys_est, y_ref(k), ...
        y(k), controller);

    % Store input/output measurements
    u_data(k) = u(k);
    y_data(k) = y(k);

    % ----- REAL-TIME SYSTEM IDENTIFICATION -----
    if k >= ell && mod(k-ell,step) == 0

        idx = k-ell+1:k;

        H = OKID(y_data(idx),u_data(idx),p,nH);
        h = squeeze(H);

        [A_est,B_est,C_est,D_est] = ...
            estimateSS(h,numel(h),threshold);

        % Construct updated model
        sys_candidate = ss(A_est,B_est,C_est,D_est,dt);

        % Update only if the model is numerically reasonable
        if all(isfinite(A_est(:))) && ...
                all(isfinite(B_est(:))) && ...
                all(isfinite(C_est(:))) && ...
                max(abs(eig(A_est))) < 1.02

            sys_est = sys_candidate;
        end
    end

    % ----- UPDATE PHYSICAL SYSTEM -----
    x = Ad*x + Bd*u(k);
    u_prev = u(k);

end
%% Plot
clf
figure(1)
plot(t_c(1:N,1), y_ref, t_c(1:N,1), y, LineWidth=1.5)
change_idx = [2001, 8001, 14001];
change_times = t_c(change_idx, 1);
xline(change_times, "k--", ["R doubles", "L doubles", "C doubles"], Alpha=0.4, LineWidth=1.2, HandleVisibility="off");
legend("Reference", "Output", Location="best")
xlabel("Time (s)")
ylabel("Amplitude")
title("MPC and OKID On a Changing RLC System")
grid on

figure(2)
plot(t_c(1:N,1), abs(y_ref-y), LineWidth=1.5)
change_idx = [2001, 8001, 14001];
change_times = t_c(change_idx, 1);
xline(change_times, "k--", ["R doubles", "L doubles", "C doubles"], Alpha=0.4, LineWidth=1.2, HandleVisibility="off");
xlabel("Time (s)")
ylabel("Error (V)")
title("Absolute Error")
grid on


%% MPC Functions
function u = runMPC(sys, y_ref, y, controller)
    u = mpcmoveAdaptive(controller.mpcObj, controller.xmpc, sys, controller.nominal, y, y_ref);
end

function controller  = initializeMPC(sys, u_max, u_min)
    % Silence the MPC object
    mpcverbosity('off');

    % first number is prediction horizon, second is the control horizon
    mpcObj = mpc(sys, sys.Ts, 15, 5); 
    numMV = numel(mpcObj.MV);
    
    
    % Add in max for each control output
    % nargin is number of arguments given in the function
    if nargin >= 2 && ~isempty(u_max)
        for i = 1:numMV
            mpcObj.MV(i).Max = u_max(i);
        end
    end
    % Add in min for each control output
    if nargin >= 3 && ~isempty(u_min)
        for i = 1:numMV
            mpcObj.MV(i).Min = u_min(i);
        end
    end

    % Output controller struct
    controller.mpcObj = mpcObj; % MPC object
    controller.xmpc = mpcstate(mpcObj); % prev system state
    controller.nominal = mpcObj.Model.Nominal; % Nominal state/input/output
end

%% Estimate SS function (impulse based)
function [A_d, B_d, C_d, D_d, order] = estimateSS(h, N, threshold)

% ----- Hankel Matrix Construction -----

[H0, H1] = hankelfy(h, N);

% ----- Full SVD -----

[U1, S1, V1] = svd(H0, 'econ');

% ----- Model Order Selection -----

%singular_values = diag(S1);
%order = sum(singular_values > threshold);
order = 2; % fixed for MPC

% ----- Truncated SVD -----

% Truncating by hand
U2 = U1(:,1:order);
S2 = S1(1:order,1:order);
V2 = V1(:,1:order);

% ----- State-Space Realization -----

sqrt_S = sqrt(S2);

% Calculate C and O parameters
C = sqrt_S * V2';
O = U2 * sqrt_S;

A_d = (sqrt_S \ (U2' * H1 * V2)) / sqrt_S;

B_d = C(:,1);
C_d = O(1,:);
D_d = h(1);

end


%% HANKEL MATRIX CONSTRUCTION
function [H0, H1] = hankelfy(h, N)

n = floor((N-1)/2);

H0 = hankel(h(2:n+1), h(n+1:2*n));
H1 = hankel(h(3:n+2), h(n+2:2*n+1));

end

%% Get Plant
function [Ad, Bd, Cd, Dd] = getPlant(R, L, C, dt)
    A = [0 1; -1/(L*C) -R/L];
    B = [0; 1/(L*C)];
    C = [1 0];
    D = 0;

    % Make cont time SS, then discretize, then extract Ad, Bd, Cd, Dd
    [Ad, Bd, Cd, Dd] = ssdata(c2d(ss(A,B,C,D), dt));
end

%% OKID: input/output data -> system Markov parameters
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
