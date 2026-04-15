%% UL Receiver Comparison: AI vs Traditional MMSE
% Compare uplink receiver BER over SNR:
% 1) LS channel estimate + MMSE equalization (LS baseline)
% 2) MMSE-denoised channel estimate + MMSE equalization (traditional MMSE)
% 3) AI-refined channel estimate + MMSE equalization (proposed)

clc; close all;
rng(2026);

%% Simulation parameters
simParams.NRB = 52;
simParams.SCS = 15;
simParams.NumLayers = 1;
simParams.Modulation = '16QAM';
simParams.SNRdB = -10:5:20;
simParams.NumTrials = 60;

% Keep channel setup consistent with training defaults
simParams.RandomizeChannel = true;
simParams.ChannelProfiles = {'TDL-A','TDL-C','TDL-E'};
simParams.DelaySpreadRange = [100e-9 500e-9];
simParams.DopplerRange = [5 300];
simParams.EnableLSSmoothing = true;
simParams.LSSmoothSpan = [5 3];

% Optional override from caller workspace:
% ulCfg.NumTrials, ulCfg.SNRdB, ulCfg.NRB, ulCfg.Modulation, ulCfg.RandomizeChannel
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
modelFile = 'NR_ChannelEstimation_AI_UL.mat';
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

        % Channel estimates
        hLS = performLSEstimate(rxGrid, dmrsIndices, dmrsSymbols, simParams);
        hMMSE = performMMSEEstimate(hLS, noiseVar);
        hAI = runAIChannelRefiner(net, hLS, normStats);

        % Equalization + hard demod
        bitsLS = equalizeAndDecodePUSCH(rxGrid, hLS, dataIndices, noiseVar, carrier, pusch);
        bitsMMSE = equalizeAndDecodePUSCH(rxGrid, hMMSE, dataIndices, noiseVar, carrier, pusch);
        bitsAI = equalizeAndDecodePUSCH(rxGrid, hAI, dataIndices, noiseVar, carrier, pusch);

        nBits = numel(txBits);
        totalBits = totalBits + nBits;
        errLS = errLS + sum(bitsLS(1:nBits) ~= txBits);
        errMMSE = errMMSE + sum(bitsMMSE(1:nBits) ~= txBits);
        errAI = errAI + sum(bitsAI(1:nBits) ~= txBits);
    end

    berLS(i) = errLS / totalBits;
    berMMSE(i) = errMMSE / totalBits;
    berAI(i) = errAI / totalBits;

    fprintf('SNR=%3d dB | BER LS=%.4e | BER MMSE=%.4e | BER AI=%.4e\n', ...
        snr, berLS(i), berMMSE(i), berAI(i));
end

%% Plot BER
figure;
semilogy(simParams.SNRdB, berLS, 'b-o', 'LineWidth', 2, 'DisplayName', 'LS + MMSE EQ'); hold on;
semilogy(simParams.SNRdB, berMMSE, 'g-s', 'LineWidth', 2, 'DisplayName', 'MMSE + MMSE EQ');
semilogy(simParams.SNRdB, berAI, 'r-^', 'LineWidth', 2, 'DisplayName', 'AI + MMSE EQ');
grid on;
xlabel('SNR (dB)');
ylabel('BER');
title('Uplink Receiver BER Comparison');
legend('Location', 'southwest');

% Relative gain summaries
gainAIvsMMSE = 10*log10(berMMSE ./ max(berAI, eps));
gainAIvsLS = 10*log10(berLS ./ max(berAI, eps));
fprintf('Average BER gain (AI vs MMSE): %.2f dB\n', mean(gainAIvsMMSE));
fprintf('Average BER gain (AI vs LS): %.2f dB\n', mean(gainAIvsLS));

save('UL_ReceiverCompare_BER.mat', 'simParams', 'berLS', 'berMMSE', 'berAI', ...
    'gainAIvsMMSE', 'gainAIvsLS');

function rxBits = equalizeAndDecodePUSCH(rxGrid, hEst, dataIndices, noiseVar, carrier, pusch)
    rxSymbols = rxGrid(dataIndices);
    hData = hEst(dataIndices);
    eqSymbols = conj(hData) .* rxSymbols ./ max(abs(hData).^2 + noiseVar, eps);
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
    pusch.DMRS.DMRSConfigurationType = dmrsConfig.DMRSConfigurationType;
    pusch.DMRS.DMRSTypeAPosition = dmrsConfig.DMRSTypeAPosition;
    pusch.DMRS.DMRSAdditionalPosition = dmrsConfig.DMRSAdditionalPosition;
end

