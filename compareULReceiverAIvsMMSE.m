%% UL Receiver Comparison: AI vs Traditional MMSE (MIMO 版)
% Compare uplink receiver BER over SNR:
% 1) LS channel estimate  + MMSE MIMO equalization (LS baseline)
% 2) SVD-denoised channel + MMSE MIMO equalization (traditional MMSE)
% 3) AI-refined channel   + MMSE MIMO equalization (proposed)

clc; close all;
rng(2026);

%% Simulation parameters
simParams.NRB = 52;
simParams.SCS = 15;
simParams.NumLayers = 2;
simParams.NumTxAntennas = 2;
simParams.NumRxAntennas = 2;
simParams.Modulation = '16QAM';
simParams.SNRdB = -10:5:20;
simParams.NumTrials = 60;

% Keep channel setup consistent with training defaults
% profile 名称前缀自动选择 TDL / CDL 模型（详见 generateULSlot.m）
simParams.RandomizeChannel = true;
simParams.ChannelProfiles = {'TDL-A','TDL-B','TDL-C','TDL-D','TDL-E', ...
                             'CDL-A','CDL-B','CDL-C','CDL-D','CDL-E'};
simParams.DefaultChannelProfile = 'TDL-C';
simParams.DelaySpreadRange = [100e-9 500e-9];
simParams.DopplerRange = [5 300];
simParams.EnableLSSmoothing = true;
simParams.LSSmoothSpan = [5 3];

% Optional override from caller workspace via ulCfg struct
if exist('ulCfg', 'var') && isstruct(ulCfg)
    f = fieldnames(ulCfg);
    for k = 1:numel(f)
        simParams.(f{k}) = ulCfg.(f{k});
    end
end

% PUSCH DM-RS configuration
dmrsConfig.DMRSConfigurationType = 1;
dmrsConfig.DMRSTypeAPosition = 2;
dmrsConfig.DMRSAdditionalPosition = 1;

carrier = buildCarrierConfig(simParams);
pusch = buildPUSCHConfig(simParams, dmrsConfig);

%% Load AI model
modelFile = 'NR_ChannelEstimation_AI_UL_MIMO.mat';
if exist('ulCfg', 'var') && isstruct(ulCfg) && isfield(ulCfg, 'ModelFile')
    modelFile = ulCfg.ModelFile;
end

if ~exist(modelFile, 'file')
    error('Model file %s not found. Run main.m first to train and save the AI model.', modelFile);
end
S = load(modelFile);
net = S.net;
if isfield(S, 'normStats')
    normStats = S.normStats;
else
    normStats = [];
end

%% BER accumulators
berLS = zeros(size(simParams.SNRdB));
berMMSE = zeros(size(simParams.SNRdB));
berAI = zeros(size(simParams.SNRdB));

for i = 1:numel(simParams.SNRdB)
    snr = simParams.SNRdB(i);

    errLS = 0; errMMSE = 0; errAI = 0;
    totalBits = 0;

    for t = 1:simParams.NumTrials
        [rxGrid, noiseVar, txBits, dataIndices, dmrsIndices, dmrsSymbols] = ...
            generateULSlot(simParams, dmrsConfig, snr);

        % Channel estimates (all shaped [K x L x Nrx x Nlayers])
        hLS   = performLSEstimate(rxGrid, dmrsIndices, dmrsSymbols, simParams, carrier);
        hMMSE = performMMSEEstimate(hLS, noiseVar);
        hAI   = runAIChannelRefiner(net, hLS, normStats);

        % Equalization + PUSCH demod (LLR -> hard bits)
        bitsLS   = equalizeAndDecodePUSCH(rxGrid, hLS,   dataIndices, noiseVar, carrier, pusch);
        bitsMMSE = equalizeAndDecodePUSCH(rxGrid, hMMSE, dataIndices, noiseVar, carrier, pusch);
        bitsAI   = equalizeAndDecodePUSCH(rxGrid, hAI,   dataIndices, noiseVar, carrier, pusch);

        nBits = numel(txBits);
        totalBits = totalBits + nBits;
        errLS   = errLS   + sum(bitsLS(1:nBits)   ~= txBits);
        errMMSE = errMMSE + sum(bitsMMSE(1:nBits) ~= txBits);
        errAI   = errAI   + sum(bitsAI(1:nBits)   ~= txBits);
    end

    berLS(i)   = errLS   / totalBits;
    berMMSE(i) = errMMSE / totalBits;
    berAI(i)   = errAI   / totalBits;

    fprintf('SNR=%3d dB | BER LS=%.4e | BER MMSE=%.4e | BER AI=%.4e\n', ...
        snr, berLS(i), berMMSE(i), berAI(i));
end

%% Plot BER
figure;
semilogy(simParams.SNRdB, berLS,   'b-o', 'LineWidth', 2, 'DisplayName', 'LS + MMSE EQ'); hold on;
semilogy(simParams.SNRdB, berMMSE, 'g-s', 'LineWidth', 2, 'DisplayName', 'MMSE + MMSE EQ');
semilogy(simParams.SNRdB, berAI,   'r-^', 'LineWidth', 2, 'DisplayName', 'AI + MMSE EQ');
grid on;
xlabel('SNR (dB)');
ylabel('BER');
title(sprintf('Uplink Receiver BER (%dTx x %dRx, %d layers)', ...
    simParams.NumTxAntennas, simParams.NumRxAntennas, simParams.NumLayers));
legend('Location', 'southwest');

% Relative gain summaries
gainAIvsMMSE = 10*log10(berMMSE ./ max(berAI, eps));
gainAIvsLS = 10*log10(berLS ./ max(berAI, eps));
fprintf('Average BER gain (AI vs MMSE): %.2f dB\n', mean(gainAIvsMMSE));
fprintf('Average BER gain (AI vs LS): %.2f dB\n', mean(gainAIvsLS));

save('UL_ReceiverCompare_BER.mat', 'simParams', 'berLS', 'berMMSE', 'berAI', ...
    'gainAIvsMMSE', 'gainAIvsLS');

%% ===== Helpers =====
function rxBits = equalizeAndDecodePUSCH(rxGrid, hEst, dataIndices, noiseVar, carrier, pusch)
    % MIMO MMSE 等化 + PUSCH 解调
    % rxGrid:      [K x L x Nrx]
    % hEst:        [K x L x Nrx x Nlayers]
    % dataIndices: [Ndata x Nlayers]
    % 输出: rxBits, 列向量硬判决比特

    % 从资源网格中提取数据 RE 上的接收符号与信道估计
    % puschRx:    [Ndata x Nrx]
    % puschHest:  [Ndata x Nrx x Nlayers]
    [puschRx, puschHest] = nrExtractResources(dataIndices, rxGrid, hEst);

    % MIMO MMSE 等化
    [eqSymbols, csi] = nrEqualizeMMSE(puschRx, puschHest, noiseVar); %#ok<ASGLU>

    % PUSCH LLR 解调 (软判决 -> 硬判决)
    llr = nrPUSCHDecode(carrier, pusch, eqSymbols, noiseVar);
    rxBits = llr < 0;
    rxBits = rxBits(:);
end

function carrier = buildCarrierConfig(simParams)
    carrier = nrCarrierConfig;
    carrier.NSizeGrid = simParams.NRB;
    carrier.SubcarrierSpacing = simParams.SCS;
    carrier.NSlot = 0;
    carrier.NFrame = 0;
end

function pusch = buildPUSCHConfig(simParams, dmrsConfig)
    pusch = nrPUSCHConfig;
    pusch.Modulation = simParams.Modulation;
    pusch.NumLayers = simParams.NumLayers;
    pusch.PRBSet = 0:simParams.NRB-1;
    pusch.TransmissionScheme = 'nonCodebook';
    pusch.DMRS.DMRSConfigurationType = dmrsConfig.DMRSConfigurationType;
    pusch.DMRS.DMRSTypeAPosition = dmrsConfig.DMRSTypeAPosition;
    pusch.DMRS.DMRSAdditionalPosition = dmrsConfig.DMRSAdditionalPosition;
end
