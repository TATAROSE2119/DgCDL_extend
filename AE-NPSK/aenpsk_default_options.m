function options = aenpsk_default_options(user_options)
% AENPSK_DEFAULT_OPTIONS AE-NPSK按论文公式独立复现的默认参数。
%
% 论文明确给出的设置：
%   EIPS邻居数k=5*log10(N)，gamma=eta=0，ADAM优化，显著性水平0.01，
%   采用10次随机初始化考察性能一致性。
%
% 论文未给出的实现细节：
%   训练轮数、学习率、批量大小、宽度初始化和早停条件。以下取值均集中
%   保存在本文件中，便于复现实验时检查和修改。

    if nargin < 1 || isempty(user_options)
        user_options = struct();
    end

    defaults = struct();
    defaults.gamma = 0;
    defaults.eta = 0;
    defaults.eips_dot_product = 'paper_absolute';
    defaults.normalization_mode = 'pooled';
    defaults.n_neighbors = [];
    defaults.neighbor_multiplier = 5;
    defaults.alpha = 0.01;
    defaults.max_epochs = 600;
    defaults.batch_size = 1000;
    defaults.learning_rate = 5e-3;
    defaults.beta1 = 0.9;
    defaults.beta2 = 0.999;
    defaults.adam_epsilon = 1e-8;
    defaults.gradient_clip = 10;
    defaults.min_width_squared = 1e-4;
    defaults.early_stop_patience = 35;
    defaults.early_stop_min_delta = 1e-7;
    defaults.seed = 42;
    defaults.n_restarts = 10;
    defaults.verbose = true;

    options = defaults;
    names = fieldnames(user_options);
    for i = 1:numel(names)
        options.(names{i}) = user_options.(names{i});
    end
end
