function X_phi = Feature_Mapping(X)
%FEATURE_MAPPING Second-order polynomial feature mapping (Eq. 1).
%
%   X_phi = [x_m^2 ... x_1^2, x_m*x_{m-1} ... x_2*x_1, x_m ... x_1]

    [~, m] = size(X); %#ok<ASGLU>

    % Linear terms: x_m ... x_1
    Linear_Part = fliplr(X);

    % Squared terms: x_m^2 ... x_1^2
    Squared_Part = fliplr(X.^2);

    % Cross terms: x_i * x_j (i > j), ordered as in the pseudo-code
    Cross_Part = [];
    for i = m:-1:2
        for j = i-1:-1:1
            Cross_Part = [Cross_Part, X(:, i) .* X(:, j)]; %#ok<AGROW>
        end
    end

    X_phi = [Squared_Part, Cross_Part, Linear_Part];
end

