%% 不同信道模型下的上行接收机 BER 对比 (MIMO 版)
% 对每一种信道模型（TDL / CDL）分别固定信道，比较三种方案：
%   1) LS  channel estimate  + MMSE MIMO equalization (baseline)
%   2) SVD-denoised channel  + MMSE MIMO equalization (traditional MMSE)
%   3) AI-refined channel    + MMSE MIMO equalization (proposed)
%
% 每种信道单独绘制 BER-SNR 曲线，并汇总各信道下 AI 相对 LS/MMSE 的平均增益。

clc; close all;
rng(2026);

%% 仿真参数
simParams.NRB = 52;
simParams.SCS = 15;
simParams.NumLayers = 2;
simParams.NumTxAntennas = 2;
simParams.NumRxAntennas = 2;
simParams.Modulation = '16QAM';
simParams.SNRdB = -10:5:20;
simParams.NumTrials = 40;
simParams.EnableLSSmoothing = true;
simParams.LSSmoothSpan = [5 3];

% 固定信道（逐个 profile 遍历），保证不同信道间可比
simParams.RandomizeChannel = false;
simParams.DefaultDelaySpread = 300e-9;
simParams.DefaultDoppler = 100;

% 要对比的信道模型列表（名称前缀自动选择 TDL / CDL 模型）
channelList = {'TDL-A','TDL-C','TDL-E','CDL-A','CDL-C','CDL-E'};

% DM-RS 配置
dmrsConfig.DMRSConfigurationType = 1;
dmrsConfig.DMRSTypeAPosition = 2;
dmrsConfig.DMRSAdditionalPosition = 1;

carrier = buildCarrierConfig(simParams);
pusch = buildPUSCHConfig(simParams, dmrsConfig);

%% 载入 AI 模型
modelFile = 'NR_ChannelEstimation_AI_UL_MIMO.mat';
if ~exist(modelFile, 'file')
    error('未找到模型文件 %s，请先运行 main.m 训练并保存 AI 模型。', modelFile);
end
S = load(modelFile);
net = S.net;
if isfield(S, 'normStats'), normStats = S.normStats; else, normStats = []; end

%% 逐信道运行 BER 对比
nCh = numel(channelList);
nSNR = numel(simParams.SNRdB);
berLS   = zeros(nCh, nSNR);
berMMSE = zeros(nCh, nSNR);
berAI   = zeros(nCh, nSNR);

for c = 1:nCh
    profile = channelList{c};
    simParams.DefaultChannelProfile = profile;
    fprintf('\n===== 信道: %s =====\n', profile);

    for i = 1:nSNR
        snr = simParams.SNRdB(i);
        errLS = 0; errMMSE = 0; errAI = 0; totalBits = 0;

        for t = 1:simParams.NumTrials
            [rxGrid, noiseVar, txBits, dataIndices, dmrsIndices, dmrsSymbols] = ...
                generateULSlot(simParams, dmrsConfig, snr);

            hLS   = performLSEstimate(rxGrid, dmrsIndices, dmrsSymbols, simParams, carrier);
            hMMSE = performMMSEEstimate(hLS, noiseVar);
            hAI   = runAIChannelRefiner(net, hLS, normStats);

            bitsLS   = equalizeAndDecodePUSCH(rxGrid, hLS,   dataIndices, noiseVar, carrier, pusch);
            bitsMMSE = equalizeAndDecodePUSCH(rxGrid, hMMSE, dataIndices, noiseVar, carrier, pusch);
            bitsAI   = equalizeAndDecodePUSCH(rxGrid, hAI,   dataIndices, noiseVar, carrier, pusch);

            nBits = numel(txBits);
            totalBits = totalBits + nBits;
            errLS   = errLS   + sum(bitsLS(1:nBits)   ~= txBits);
            errMMSE = errMMSE + sum(bitsMMSE(1:nBits) ~= txBits);
            errAI   = errAI   + sum(bitsAI(1:nBits)   ~= txBits);
        end

        berLS(c,i)   = errLS   / totalBits;
        berMMSE(c,i) = errMMSE / totalBits;
        berAI(c,i)   = errAI   / totalBits;

        fprintf('  SNR=%3d dB | LS=%.4e | MMSE=%.4e | AI=%.4e\n', ...
            snr, berLS(c,i), berMMSE(c,i), berAI(c,i));
    end
end

%% 绘图：每个信道一个子图
nCol = 3;
nRow = ceil(nCh / nCol);
figure('Name', 'BER vs SNR per channel', 'Position', [100 100 1200 700]);
for c = 1:nCh
    subplot(nRow, nCol, c);
    semilogy(simParams.SNRdB, berLS(c,:),   'b-o', 'LineWidth', 1.5); hold on;
    semilogy(simParams.SNRdB, berMMSE(c,:), 'g-s', 'LineWidth', 1.5);
    semilogy(simParams.SNRdB, berAI(c,:),   'r-^', 'LineWidth', 1.5);
    grid on;
    xlabel('SNR (dB)'); ylabel('BER');
    title(channelList{c});
    ylim([1e-5 1]);
    if c == 1
        legend({'LS','MMSE','AI'}, 'Location', 'southwest');
    end
end
sgtitle(sprintf('不同信道下 UL 接收机 BER (%dTx x %dRx, %d layers)', ...
    simParams.NumTxAntennas, simParams.NumRxAntennas, simParams.NumLayers));
saveas(gcf, 'ChannelCompare_BER.png');

%% 汇总各信道下的平均增益 (dB, 越大越好)
fprintf('\n===== 各信道平均 BER 增益汇总 =====\n');
fprintf('%-8s | %12s | %12s\n', 'Channel', 'AI vs LS', 'AI vs MMSE');
gainAIvsLS   = zeros(nCh,1);
gainAIvsMMSE = zeros(nCh,1);
for c = 1:nCh
    gLS   = 10*log10(berLS(c,:)   ./ max(berAI(c,:), eps));
    gMMSE = 10*log10(berMMSE(c,:) ./ max(berAI(c,:), eps));
    gainAIvsLS(c)   = mean(gLS);
    gainAIvsMMSE(c) = mean(gMMSE);
    fprintf('%-8s | %9.2f dB | %9.2f dB\n', ...
        channelList{c}, gainAIvsLS(c), gainAIvsMMSE(c));
end

save('ChannelCompare_BER.mat', 'simParams', 'channelList', ...
    'berLS', 'berMMSE', 'berAI', 'gainAIvsLS', 'gainAIvsMMSE');
fprintf('\n结果已保存: ChannelCompare_BER.mat / ChannelCompare_BER.png\n');

%% ===== Helpers =====
function rxBits = equalizeAndDecodePUSCH(rxGrid, hEst, dataIndices, noiseVar, carrier, pusch)
    [puschRx, puschHest] = nrExtractResources(dataIndices, rxGrid, hEst);
    [eqSymbols, csi] = nrEqualizeMMSE(puschRx, puschHest, noiseVar); %#ok<ASGLU>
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
