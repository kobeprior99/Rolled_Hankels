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

% Impulse based sys ID
N = 100;
t = (0:N-1)' * dt;
[h,t] = impulse(sys_original_discrete,t);

% magnitude scaling of impulse response
h = h * dt;

% Estimate system using impulse response
[A_est, B_est, C_est, D_est, order] = estimateSS(h, N, threshold);

sys_est = ss(A_est, B_est, C_est, D_est, dt);

N_nim = 1000; % number of samples
t_c = (1:N_nim)'*dt;
u = zeros(1, N_nim); % Input
y_ref = zeros(1, N_nim); % reference signal
%y_ref(N_nim*0.1:end) = 1; % step at 10% of final time
y = zeros(1, N_nim); % output
x = zeros(2, N_nim+1); % State


y_ref = sinc((1:N_nim)*1e-2-(N_nim*1e-2/2));
u_max = 10;
u_min = -10;

% Initialize MPC
controller = initializeMPC(sys_est, u_max, u_min);
for k = 1:N_nim
    % ----- REAL TIME SYSTEM ID -----
    % ADD IN REAL TIME SYSTEM ID FUNCTION HERE
    y(:,k) = Cd*x(:,k) + Dd*u(:,k);

    % ----- CONTROL -----
    u(:,k) = runMPC(sys_est, y_ref(:,k), y(:,k), controller);

    % ----- SYSTEM RESPONSE -----
    x(:,k+1) = Ad*x(:,k) + Bd*u(:,k);
    
    
end

figure
plot(t_c, y_ref, t_c, y, LineWidth=1.5)
legend("Reference", "Output", Location="best")
xlabel("Time (s)")
ylabel("Amplitude")
grid on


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


function [A_d, B_d, C_d, D_d, order] = estimateSS(h, N, threshold)

%fprintf('\n--- SYSTEM IDENTIFICATION TIMING ---\n');

%% Hankel Matrix Construction

%timer = tic;

[H0, H1] = hankelfy(h, N);

%hankel_time = toc(timer);

%fprintf('Hankel construction:     %.6f s\n', hankel_time);
%fprintf('Hankel dimensions:       %d x %d\n', size(H0,1), size(H0,2));

%% Full SVD

%timer = tic;

[U1, S1, V1] = svd(H0, 'econ');

%full_svd_time = toc(timer);

%fprintf('Full SVD:                %.6f s\n', full_svd_time);

%% Model Order Selection

%timer = tic;

singular_values = diag(S1);
order = sum(singular_values > threshold);

%order_time = toc(timer);

%fprintf('Model order selection:   %.6f s\n', order_time);
%fprintf('Estimated order:         %d\n', order);

%% Truncated SVD

%timer = tic;
% Jake: we could probably save time here by just using U,S,V from the
% first SVD and then truncating from there
% [U2, S2, V2] = svds(H0, order); 

% Truncating by hand
U2 = U1(:,1:order);
S2 = S1(1:order,1:order);
V2 = V1(:,1:order);

%truncated_svd_time = toc(timer);

%fprintf('Truncated SVD:           %.6f s\n', truncated_svd_time);

%% State-Space Realization

%timer = tic;

sqrt_S = sqrt(S2);

% Calculate C and O parameters
C = sqrt_S * V2';
O = U2 * sqrt_S;

A_d = (sqrt_S \ (U2' * H1 * V2)) / sqrt_S;

B_d = C(:,1);
C_d = O(1,:);
D_d = h(1);

%realization_time = toc(timer);

%fprintf('State-space realization: %.6f s\n', realization_time);

%% Identification Summary

%fprintf('\n--- IDENTIFICATION SUMMARY ---\n');
%fprintf('Hankel construction:     %.2f %%\n', 100*hankel_time/(hankel_time+full_svd_time+order_time+truncated_svd_time+realization_time));
%fprintf('Full SVD:                %.2f %%\n', 100*full_svd_time/(hankel_time+full_svd_time+order_time+truncated_svd_time+realization_time));
%fprintf('Order selection:         %.2f %%\n', 100*order_time/(hankel_time+full_svd_time+order_time+truncated_svd_time+realization_time));
%fprintf('Truncated SVD:           %.2f %%\n', 100*truncated_svd_time/(hankel_time+full_svd_time+order_time+truncated_svd_time+realization_time));
%fprintf('Realization:             %.2f %%\n', 100*realization_time/(hankel_time+full_svd_time+order_time+truncated_svd_time+realization_time));

end


%% ========================================================================
% HANKEL MATRIX CONSTRUCTION
% ========================================================================

function [H0, H1] = hankelfy(h, N)

n = floor((N-1)/2);

H0 = hankel(h(2:n+1), h(n+1:2*n));
H1 = hankel(h(3:n+2), h(n+2:2*n+1));

end
