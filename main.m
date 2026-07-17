%% NR L1 上行接收机 AI 模型 - 2T2R MIMO 版
% 基于 5G NR PUSCH DM-RS 的上行信道估计与接收机仿真
% 支持任意 (Ntx, Nrx, Nlayers) 配置，默认 2T2R + 2 layer 空间复用

clear; close all; clc;
rng(42);

%% ========== 参数配置 ==========
simParams.NRB = 52;                 % 资源块数 (10MHz: 52RB, 20MHz: 106RB)
simParams.SCS = 15;                 % 子载波间隔 (kHz)
simParams.NumLayers = 2;            % PUSCH 层数（空间复用）
simParams.NumTxAntennas = 2;        % 发射天线数
simParams.NumRxAntennas = 2;        % 接收天线数
simParams.Modulation = '16QAM';     % 调制方式
simParams.SNRdB = -5:2:25;          % 训练 SNR 范围
simParams.NumSamples = 400;         % 训练样本数
simParams.MaxEpochs = 12;           % 训练轮数
simParams.TestTrials = 20;          % 每个 SNR 的测试次数
simParams.RandomizeChannel = true;  % 随机信道场景增强泛化
% 训练用信道模型池：支持 TDL-A~E 与 CDL-A~E，按名称前缀自动切换模型。
% 每个样本随机抽取一个 profile，可自由增删（例如只留 TDL 或加入 CDL）。
simParams.ChannelProfiles = {'TDL-A','TDL-B','TDL-C','TDL-D','TDL-E', ...
                             'CDL-A','CDL-B','CDL-C','CDL-D','CDL-E'};
simParams.DefaultChannelProfile = 'TDL-C';  % RandomizeChannel=false 时使用
simParams.DelaySpreadRange = [100e-9 500e-9];
simParams.DopplerRange = [5 300];
simParams.EnableLSSmoothing = true;
simParams.LSSmoothSpan = [5 3];     % [频域平滑窗, 时域平滑窗]
simParams.ValidationPatience = 4;   % 验证集无提升容忍次数
simParams.CheckpointPath = 'checkpoints';
modelFile = 'NR_ChannelEstimation_AI_UL_MIMO.mat';

% PUSCH DM-RS 配置
dmrsConfig.DMRSConfigurationType = 1;    % Type 1 (单符号) 或 Type 2 (双符号)
dmrsConfig.DMRSTypeAPosition = 2;        % 符号位置
dmrsConfig.DMRSAdditionalPosition = 1;   % 额外 DM-RS 符号数

% 提前构造 carrier（LS 估计需要）
carrier = nrCarrierConfig;
carrier.NSizeGrid = simParams.NRB;
carrier.SubcarrierSpacing = simParams.SCS;
carrier.NSlot = 0;
carrier.NFrame = 0;

%% ========== 步骤1: 生成训练数据 ==========
fprintf('正在生成训练数据 (%dTx x %dRx, %d layers)...\n', ...
    simParams.NumTxAntennas, simParams.NumRxAntennas, simParams.NumLayers);

numSamples = simParams.NumSamples;
dataChunk = struct('input', {}, 'target', {}, 'snr', {}, 'noiseVar', {});

for i = 1:numSamples
    snr = simParams.SNRdB(randi(length(simParams.SNRdB)));

    [rxGrid, noiseVar, ~, ~, dmrsIndices, dmrsSymbols, trueChannel] = ...
        generateULSlot(simParams, dmrsConfig, snr);

    lsEstimate = performLSEstimate(rxGrid, dmrsIndices, dmrsSymbols, simParams, carrier);

    dataChunk(i).input = lsEstimate;      % [K x L x Nrx x Nl]
    dataChunk(i).target = trueChannel;    % [K x L x Nrx x Nl]
    dataChunk(i).snr = snr;
    dataChunk(i).noiseVar = noiseVar;

    if mod(i, 50) == 0
        fprintf('  已生成 %d/%d 样本\n', i, numSamples);
    end
end

fprintf('数据生成完成: %d 样本\n', numSamples);

%% ========== 步骤2: 数据预处理 ==========
fprintf('预处理数据...\n');

[H, W, Nrx, Nl] = size(dataChunk(1).input);
C = 2 * Nrx * Nl;                     % 网络输入/输出通道数

X = zeros(H, W, C, numSamples);
Y = zeros(H, W, C, numSamples);
for i = 1:numSamples
    X(:,:,:,i) = channelToFeature(dataChunk(i).input);
    Y(:,:,:,i) = channelToFeature(dataChunk(i).target);
end

% 划分训练/验证集 (80/20)
idx = randperm(numSamples);
trainIdx = idx(1:round(0.8*numSamples));
valIdx = idx(round(0.8*numSamples)+1:end);

XTrain = X(:,:,:,trainIdx);
YTrain = Y(:,:,:,trainIdx);
XVal = X(:,:,:,valIdx);
YVal = Y(:,:,:,valIdx);

% 标准化（按通道 z-score），推理阶段复用同一统计量
% 注意：X 与 Y 共享同一套统计量，保证残差 skip 连接在标准化空间下自洽
normStats = computeNormStats(XTrain, YTrain);
XTrainN = applyNormalize(XTrain, normStats.XMean, normStats.XStd);
YTrainN = applyNormalize(YTrain, normStats.YMean, normStats.YStd);
XValN = applyNormalize(XVal, normStats.XMean, normStats.XStd);
YValN = applyNormalize(YVal, normStats.YMean, normStats.YStd);

%% ========== 步骤3: 构建 AI 信道估计网络 ==========
fprintf('构建神经网络 (输入/输出通道数 = %d)...\n', C);

lgraph = buildResidualRefiner([H W C]);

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
    'ExecutionEnvironment', 'auto');

%% ========== 步骤5: 训练网络 ==========
fprintf('开始训练...\n');
[net, info] = trainNetwork(XTrainN, YTrainN, lgraph, options);

%% ========== 步骤6: 保存模型 ==========
save(modelFile, 'net', 'simParams', 'dmrsConfig', 'normStats', 'info');
fprintf('模型已保存: %s\n', modelFile);

%% ========== 步骤7a: NMSE 对比（信道估计精度） ==========
fprintf('\n== 评估信道估计 NMSE ==\n');
evalSummary = testAndCompare(net, simParams, dmrsConfig, normStats); %#ok<NASGU>

%% ========== 步骤7b: BER 对比（端到端接收性能） ==========
fprintf('\n== 评估接收机 BER ==\n');
ulCfg = struct;
ulCfg.NRB = simParams.NRB;
ulCfg.SCS = simParams.SCS;
ulCfg.NumLayers = simParams.NumLayers;
ulCfg.NumTxAntennas = simParams.NumTxAntennas;
ulCfg.NumRxAntennas = simParams.NumRxAntennas;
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
    % 使用 X 和 Y 合并样本估计统计量，使得残差网络的 skip 连接
    % (H_refined = H_ls + deltaH) 在标准化空间下语义一致。
    combined = cat(4, XTrain, YTrain);
    m = mean(combined, [1 2 4]);
    s = std(combined, 0, [1 2 4]);

    epsStd = 1e-6;
    s(s < epsStd) = epsStd;

    stats.XMean = m;
    stats.XStd = s;
    stats.YMean = m;
    stats.YStd = s;
end

function Xn = applyNormalize(X, meanC, stdC)
    Xn = X;
    for c = 1:size(X,3)
        Xn(:,:,c,:) = (X(:,:,c,:) - meanC(1,1,c,1)) ./ stdC(1,1,c,1);
    end
end

function lgraph = buildResidualRefiner(inputSize)
    % 残差细化网络：网络学习 DeltaH，最终输出 H_refined = H_ls + DeltaH
    % 输入通道数 C 由 inputSize(3) 决定 (=2 * Nrx * Nl)
    C = inputSize(3);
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
        convolution2dLayer(3, C, 'Padding', 'same', 'Name', 'deltaH')
        additionLayer(2, 'Name', 'skipAdd')
        regressionLayer('Name', 'output')
    ];

    lgraph = layerGraph(baseLayers);
    lgraph = connectLayers(lgraph, 'input', 'skipAdd/in2');
end
