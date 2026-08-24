function vals = Calc_Quadratic_Form(Data, Phi)
%CALC_QUADRATIC_FORM Compute x' * Phi * x for each row of Data.

    N = size(Data, 1);
    vals = zeros(N, 1);

    for i = 1:N
        x = Data(i, :)';
        vals(i) = x' * Phi * x;
    end
end

