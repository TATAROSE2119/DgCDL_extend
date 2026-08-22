function [standardized, scaler] = slssa_fit_scaler(X)
% SLSSA_FIT_SCALER Fit per-variable z-score parameters on normal training data.

    scaler.mean = mean(X, 2);
    scaler.standard_deviation = std(X, 0, 2);
    scaler.constant_variables = ~isfinite(scaler.standard_deviation) | ...
        scaler.standard_deviation < sqrt(eps);
    scaler.standard_deviation(scaler.constant_variables) = 1;
    standardized = slssa_apply_scaler(X, scaler);
end
