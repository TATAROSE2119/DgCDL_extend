function Omega_global_next = update_global_importance(Omega_global_prev, Omega_new_mode, D_traj_prev, D_traj_new, p)
%UPDATE_GLOBAL_IMPORTANCE Recursive fusion of per-mode importance matrices.
%   Omega_global_next = UPDATE_GLOBAL_IMPORTANCE(Omega_global_prev,
%   Omega_new_mode, D_traj_prev, D_traj_new, p) implements a recursive
%   approximation of Eq.(26) in EaLDL by combining historical importance
%   Omega_global_prev with the new mode importance Omega_new_mode.

    % Previous mode dictionary path
    D_prev_start = D_traj_prev{1};
    D_prev_end   = D_traj_prev{end};

    % New mode dictionary path (starts at previous mode endpoint)
    D_new_start  = D_traj_new{1};
    D_new_end    = D_traj_new{end};

    % Reconstruct unnormalized "mass" terms: importance × path-length^2
    Mass_prev = Omega_global_prev .* ((D_prev_end - D_prev_start).^2 + p.xi);
    Mass_new  = Omega_new_mode    .* ((D_new_end  - D_new_start ).^2 + p.xi);

    % Denominator corresponds to total path from global D0 to current D^N
    % Here we approximate global D0 by D_prev_start when chaining modes.
    Total_Denominator = (D_new_end - D_prev_start).^2 + p.xi;

    Omega_global_next = (Mass_prev + Mass_new) ./ Total_Denominator;
end

