function outputs = run_all_slssa(user_options)
% RUN_ALL_SLSSA Run numerical, TE and FCC SLSSA experiments in sequence.
%
% Individual runners are preferable while validating the reproduction.

    if nargin < 1
        user_options = struct();
    end
    outputs.number = run_slssa_number(user_options);
    outputs.TE = run_slssa_te(user_options);
    outputs.FCC = run_slssa_fcc(user_options);
end
