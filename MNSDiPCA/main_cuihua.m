%% MNSDIPCA on Cuihua dataset (3 modes)
% Training data (no preprocessing):
%   cuihua_data/data_selected_F1.mat
%   cuihua_data/data_selected_F2.mat
%   cuihua_data/data_selected_F3.mat
%
% This script trains mode 1->2->3 with replay, and produces Model_3/Stats_3
% for evaluation.

clc; clear; close all;

% Global parameters
s = 2;              % VAR order
l = 77;              % number of latent variables
lambda1 = 1e7;     % sparsity regularization
rho_w = 1e3;        % ADMM penalty for w
rho_beta = 1e3;     % ADMM penalty for beta

Memory_Buffer = {};

%% === Stage K=1: Mode F1 ===
fprintf('Start Learning Mode F1...\n');
X1_train = load_cuihua_data(fullfile('cuihua_data','data_selected_F1.mat'), 'data_selected');
[Model_1, Stats_1] = Train_MNSDIPCA(X1_train, [], s, l, lambda1, rho_w, rho_beta);
Memory_Buffer{1} = X1_train;

%% === Stage K=2: Mode F2 (with replay F1) ===
fprintf('Start Learning Mode F2 (with Replay)...\n');
X2_train = load_cuihua_data(fullfile('cuihua_data','data_selected_F2.mat'), 'data_selected');
[Model_2, Stats_2] = Train_MNSDIPCA(X2_train, Memory_Buffer{1}, s, l, lambda1, rho_w, rho_beta);
Memory_Buffer{2} = X2_train;

%% === Stage K=3: Mode F3 (with replay F1+F2) ===
fprintf('Start Learning Mode F3 (with Replay)...\n');
X3_train = load_cuihua_data(fullfile('cuihua_data','data_selected_F3.mat'), 'data_selected');
X_hist = [Memory_Buffer{1}; Memory_Buffer{2}];
[Model_3, Stats_3] = Train_MNSDIPCA(X3_train, X_hist, s, l, lambda1, rho_w, rho_beta);
Memory_Buffer{3} = X3_train;

fprintf('Cuihua training finished.\n');

