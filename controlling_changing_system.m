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

% Discretize system 
sys_original_discrete = c2d(sys_original, dt);


N = 1000; % number of samples
for k = 1:N
    % ----- SYSTEM ID -----
    % ADD IN SYSTEM ID FUNCTION HERE
    
    % ----- CONTROL -----
    % Initialize controller if it doesn't exist
    if not(exist("controller", "var"))
        controller = initializeMPC(sys, u_max, u_min);
    end
    % Find next control
    u = runMPC(sys, y_ref, y, controller);
    
    % ----- SYSTEM RESPONSE -----
    % ADD IN SYSTEM RESPONSE HERE
end


function u = runMPC(sys, y_ref, y, controller)
    u = mpcmoveAdaptive(controller.mpcObj, controller.xmpc, sys, controller.nominal, y, y_ref);
    controller.xmpc = mpcstate(mpcObj); % prev system state
    controller.nominal = mpcObj.Model.Nominal; % Nominal state/input/output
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