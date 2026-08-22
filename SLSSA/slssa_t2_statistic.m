function scores = slssa_t2_statistic(X, model)
% SLSSA_T2_STATISTIC Calculate the projected Hotelling T-squared statistic.

% X is variables by samples.  The reference distribution is the latest
% normal operating mode, as specified in Eq. (27) of the paper.

    if size(X, 1) ~= size(model.B, 2)
        error('slssa_t2_statistic:DimensionMismatch', ...
            'X has %d variables, but the model expects %d.', ...
            size(X, 1), size(model.B, 2));
    end
    centered = X - model.reference_mean;
    projected = model.B * centered;
    covariance = model.B * model.reference_covariance * model.B.';
    covariance = (covariance + covariance.') / 2;
    scale = trace(covariance) / max(size(covariance, 1), 1);
    if ~isfinite(scale) || scale <= 0
        scale = 1;
    end
    covariance = covariance + model.options.projected_ridge * scale ...
        * eye(size(covariance));

    [factor, flag] = chol(covariance, 'lower');
    if flag == 0
        whitened = factor \ projected;
    else
        [vectors, values] = eig(covariance);
        eigenvalues = max(real(diag(values)), eps);
        whitened = diag(1 ./ sqrt(eigenvalues)) * vectors.' * projected;
    end
    scores = real(sum(whitened.^2, 1));
end
