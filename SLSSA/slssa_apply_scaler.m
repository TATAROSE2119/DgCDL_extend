function standardized = slssa_apply_scaler(X, scaler)
% SLSSA_APPLY_SCALER Apply training z-score parameters without data leakage.

    if size(X, 1) ~= numel(scaler.mean)
        error('slssa_apply_scaler:DimensionMismatch', ...
            'The scaler and data have different numbers of variables.');
    end
    standardized = (X - scaler.mean) ./ scaler.standard_deviation;
    standardized(scaler.constant_variables, :) = 0;
end
