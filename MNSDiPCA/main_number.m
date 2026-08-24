%% MNSDIPCA on Number dataset (5 modes)
% Training data:
%   number_data/mode{i}_train.mat (i = 1..5)
%
% This script trains mode 1->2->3->4->5 with replay, and produces Model_5/Stats_5
% for evaluation.

clc; clear; close all;

% Global parameters
s = 1;              % VAR order
l = 6;              % number of latent variables
lambda1 = 1;        % sparsity regularization
rho_w = 1e6;        % ADMM penalty for w
rho_beta = 1e6;     % ADMM penalty for beta

Memory_Buffer = {};

%% === Stage K=1: Mode 1 ===
fprintf('Start Learning Mode 1...\n');
X1_train = load_cuihua_data(fullfile('number_data','mode1_train.mat'), 'train_data');
[Model_1, Stats_1] = Train_MNSDIPCA(X1_train, [], s, l, lambda1, rho_w, rho_beta);
Memory_Buffer{1} = X1_train;

%% === Stage K=2: Mode 2 (with replay Mode 1) ===
fprintf('Start Learning Mode 2 (with Replay)...\n');
X2_train = load_cuihua_data(fullfile('number_data','mode2_train.mat'), 'train_data');
X_hist = Memory_Buffer{1};
[Model_2, Stats_2] = Train_MNSDIPCA(X2_train, X_hist, s, l, lambda1, rho_w, rho_beta);
Memory_Buffer{2} = X2_train;

%% === Stage K=3: Mode 3 (with replay Mode 1+2) ===
fprintf('Start Learning Mode 3 (with Replay)...\n');
X3_train = load_cuihua_data(fullfile('number_data','mode3_train.mat'), 'train_data');
X_hist = [Memory_Buffer{1}; Memory_Buffer{2}];
[Model_3, Stats_3] = Train_MNSDIPCA(X3_train, X_hist, s, l, lambda1, rho_w, rho_beta);
Memory_Buffer{3} = X3_train;

%% === Stage K=4: Mode 4 (with replay Mode 1+2+3) ===
fprintf('Start Learning Mode 4 (with Replay)...\n');
X4_train = load_cuihua_data(fullfile('number_data','mode4_train.mat'), 'train_data');
X_hist = [Memory_Buffer{1}; Memory_Buffer{2}; Memory_Buffer{3}];
[Model_4, Stats_4] = Train_MNSDIPCA(X4_train, X_hist, s, l, lambda1, rho_w, rho_beta);
Memory_Buffer{4} = X4_train;

%% === Stage K=5: Mode 5 (with replay Mode 1+2+3+4) ===
fprintf('Start Learning Mode 5 (with Replay)...\n');
X5_train = load_cuihua_data(fullfile('number_data','mode5_train.mat'), 'train_data');
X_hist = [Memory_Buffer{1}; Memory_Buffer{2}; Memory_Buffer{3}; Memory_Buffer{4}];
[Model_5, Stats_5] = Train_MNSDIPCA(X5_train, X_hist, s, l, lambda1, rho_w, rho_beta);
Memory_Buffer{5} = X5_train;

fprintf('Number dataset training finished.\n');
