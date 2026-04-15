%% NR L1 上行接收机 AI 模型 - 完整实现
% 基于 5G NR PUSCH DM-RS 的上行信道估计与接收机仿真

clear; close all; clc;
rng(42);

%% ========== 参数配置 ==========
simParams.NRB = 52;                 % 资源块数 (10MHz: 52RB, 20MHz: 106RB)
simParams.SCS = 15;                 % 子载波间隔 (kHz)
simParams.NumLayers = 1;            % 层数
simParams.Modulation = '16QAM';     % 调制方式
simParams.SNRdB = -5:2:25;          % 训练 SNR 范围
simParams.NumSamples = 400;         % 训练样本数（默认加速）
simParams.MaxEpochs = 12;           % 训练轮数（第二轮优化）
simParams.TestTrials = 20;          % 每个 SNR 的测试次数（默认加速）
simParams.RandomizeChannel = true;  % 第三轮优化：随机信道场景增强泛化
simParams.ChannelProfiles = {'TDL-A','TDL-C','TDL-E'};
simParams.DelaySpreadRange = [100e-9 500e-9];
simParams.DopplerRange = [5 300];
simParams.EnableLSSmoothing = true;
simParams.LSSmoothSpan = [5 3];     % [频域平滑窗, 时域平滑窗]
simParams.ValidationPatience = 4;   % 验证集无提升容忍次数
simParams.CheckpointPath = 'checkpoints';
modelFile = 'NR_ChannelEstimation_AI_UL.mat';

% PUSCH DM-RS 配置
dmrsConfig.DMRSConfigurationType = 1;    % Type 1 (单符号) 或 Type 2 (双符号)
dmrsConfig.DMRSTypeAPosition = 2;        % 符号位置
dmrsConfig.DMRSAdditionalPosition = 1;   % 额外 DM-RS 符号数

%% ========== 步骤1: 生成训练数据 ==========
fprintf('正在生成训练数据...\n');

numSamples = simParams.NumSamples;  % 训练样本数
dataChunk = [];      % 存储数据

for i = 1:numSamples
    % 随机选择 SNR
    snr = simParams.SNRdB(randi(length(simParams.SNRdB)));
    
    % 生成一个上行时隙的数据
    [rxGrid, noiseVar, ~, ~, dmrsIndices, dmrsSymbols, trueChannel] = ...
        generateULSlot(simParams, dmrsConfig, snr);
    
    % 提取特征 (基于 DM-RS 的 LS 估计作为输入)
    lsEstimate = performLSEstimate(rxGrid, dmrsIndices, dmrsSymbols, simParams);
    
    % 数据对: [LS估计, 真实信道, SNR]
    dataChunk(i).input = lsEstimate;           % AI 输入: 初步信道估计
    dataChunk(i).target = trueChannel;         % AI 目标: 真实信道响应
    dataChunk(i).snr = snr;
    dataChunk(i).noiseVar = noiseVar;
end

fprintf('数据生成完成: %d 样本\n', numSamples);

%% ========== 步骤2: 数据预处理 ==========
fprintf('预处理数据...\n');

% 转换为神经网络输入格式 [H, W, C, N]
% 输入: 每个 RE 的复数信道估计 -> 拆分为实部和虚部
[H, W] = size(dataChunk(1).input);
X = zeros(H, W, 2, numSamples);  % [实部, 虚部]
Y = zeros(H, W, 2, numSamples);

for i = 1:numSamples
    X(:,:,1,i) = real(dataChunk(i).input);
    X(:,:,2,i) = imag(dataChunk(i).input);
    Y(:,:,1,i) = real(dataChunk(i).target);
    Y(:,:,2,i) = imag(dataChunk(i).target);
end

% 划分训练/验证集 (80/20)
idx = randperm(numSamples);
trainIdx = idx(1:round(0.8*numSamples));
valIdx = idx(round(0.8*numSamples)+1:end);

XTrain = X(:,:,:,trainIdx);
YTrain = Y(:,:,:,trainIdx);
XVal = X(:,:,:,valIdx);
YVal = Y(:,:,:,valIdx);

% 标准化（按通道 z-score），并在推理阶段复用同一统计量
normStats = computeNormStats(XTrain, YTrain);
XTrainN = applyNormalize(XTrain, normStats.XMean, normStats.XStd);
YTrainN = applyNormalize(YTrain, normStats.YMean, normStats.YStd);
XValN = applyNormalize(XVal, normStats.XMean, normStats.XStd);
YValN = applyNormalize(YVal, normStats.YMean, normStats.YStd);

%% ========== 步骤3: 构建 AI 信道估计网络 ==========
fprintf('构建神经网络...\n');

% 第二轮优化：残差细化网络 (Refiner)
% 网络学习 DeltaH，最终输出 H_refined = H_ls + DeltaH
lgraph = buildResidualRefiner([H W 2]);

%% ========== 步骤4: 训练配置 ==========
fprintf('配置训练参数...\n');

if ~exist(simParams.CheckpointPath, 'dir')
    mkdir(simParams.CheckpointPath);
end

options = trainingOptions('adam', ...
    'InitialLearnRate', 5e-4, ...
    'LearnRateSchedule', 'piecewise', ...
    'LearnRateDropFactor', 0.5, ...
    'LearnRateDropPeriod', 4, ...
    'MaxEpochs', simParams.MaxEpochs, ...
    'MiniBatchSize', 32, ...
    'L2Regularization', 1e-4, ...
    'GradientThresholdMethod', 'l2norm', ...
    'GradientThreshold', 1, ...
    'Shuffle', 'every-epoch', ...
    'ValidationData', {XValN, YValN}, ...
    'ValidationFrequency', 50, ...
    'ValidationPatience', simParams.ValidationPatience, ...
    'CheckpointPath', simParams.CheckpointPath, ...
    'Plots', 'training-progress', ...
    'Verbose', true, ...
    'ExecutionEnvironment', 'auto');  % 自动选择 GPU/CPU

%% ========== 步骤5: 训练网络 ==========
fprintf('开始训练...\n');
[net, info] = trainNetwork(XTrainN, YTrainN, lgraph, options);

%% ========== 步骤6: 保存模型 ==========
save(modelFile, 'net', 'simParams', 'dmrsConfig', 'normStats', 'info');
fprintf('模型已保存: %s\n', modelFile);

%% ========== 步骤7: 测试与对比 ==========
fprintf('测试模型性能...\n');
ulCfg = struct;
ulCfg.NRB = simParams.NRB;
ulCfg.SNRdB = simParams.SNRdB;
ulCfg.Modulation = simParams.Modulation;
ulCfg.RandomizeChannel = simParams.RandomizeChannel;
ulCfg.ChannelProfiles = simParams.ChannelProfiles;
ulCfg.DelaySpreadRange = simParams.DelaySpreadRange;
ulCfg.DopplerRange = simParams.DopplerRange;
ulCfg.EnableLSSmoothing = simParams.EnableLSSmoothing;
ulCfg.LSSmoothSpan = simParams.LSSmoothSpan;
ulCfg.ModelFile = modelFile;
ulCfg.NumTrials = simParams.TestTrials;
compareULReceiverAIvsMMSE;

%% ========== 局部函数 ==========
function stats = computeNormStats(XTrain, YTrain)
    xMean = mean(XTrain, [1 2 4]);
    xStd = std(XTrain, 0, [1 2 4]);
    yMean = mean(YTrain, [1 2 4]);
    yStd = std(YTrain, 0, [1 2 4]);

    epsStd = 1e-6;
    xStd(xStd < epsStd) = epsStd;
    yStd(yStd < epsStd) = epsStd;

    stats.XMean = xMean;
    stats.XStd = xStd;
    stats.YMean = yMean;
    stats.YStd = yStd;
end

function Xn = applyNormalize(X, meanC, stdC)
    Xn = X;
    for c = 1:size(X,3)
        Xn(:,:,c,:) = (X(:,:,c,:) - meanC(1,1,c,1)) ./ stdC(1,1,c,1);
    end
end

function lgraph = buildResidualRefiner(inputSize)
    baseLayers = [
        imageInputLayer(inputSize, 'Name', 'input', 'Normalization', 'none')
        convolution2dLayer(3, 64, 'Padding', 'same', 'Name', 'conv1')
        batchNormalizationLayer('Name', 'bn1')
        reluLayer('Name', 'relu1')
        convolution2dLayer(3, 64, 'Padding', 'same', 'Name', 'conv2')
        batchNormalizationLayer('Name', 'bn2')
        reluLayer('Name', 'relu2')
        convolution2dLayer(3, 64, 'Padding', 'same', 'Name', 'conv3')
        reluLayer('Name', 'relu3')
        convolution2dLayer(3, 2, 'Padding', 'same', 'Name', 'deltaH')
        additionLayer(2, 'Name', 'skipAdd')
        regressionLayer('Name', 'output')
    ];

    lgraph = layerGraph(baseLayers);
    lgraph = connectLayers(lgraph, 'input', 'skipAdd/in2');
end