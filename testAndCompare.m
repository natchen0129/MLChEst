function evalSummary = testAndCompare(net, simParams, dmrsConfig, normStats)
%% ========== 上行信道估计 NMSE 对比 (MIMO 版) ==========
% 在不同 SNR 下比较 LS / MMSE / AI 三种信道估计的归一化 MSE。
% 支持任意 (Ntx, Nrx, Nlayers) 配置。
%
% 参数：
%   net        : 训练好的残差细化网络 (SeriesNetwork/DAGNetwork)
%   simParams  : 仿真参数结构（与 main.m 中一致）
%   dmrsConfig : DM-RS 配置
%   normStats  : 标准化统计量（与训练一致）
%
% 返回：
%   evalSummary: 汇总结构，同时保存到 UL_EvalSummary.mat

    % 测试 SNR 点
    testSNR = -10:5:30;
    numTrials = simParams.TestTrials;

    % LS 估计需要 carrier
    carrier = nrCarrierConfig;
    carrier.NSizeGrid = simParams.NRB;
    carrier.SubcarrierSpacing = simParams.SCS;
    carrier.NSlot = 0;
    carrier.NFrame = 0;

    nmseAI = zeros(size(testSNR));
    nmseLS = zeros(size(testSNR));
    nmseMMSE = zeros(size(testSNR));

    % 保留一个末次样本用于可视化
    lastTrue = []; lastLS = []; lastMMSE = []; lastAI = [];

    for i = 1:length(testSNR)
        snr = testSNR(i);
        errAI = 0; errLS = 0; errMMSE = 0;

        for t = 1:numTrials
            % 生成上行测试数据 (MIMO)
            [rxGrid, noiseVar, ~, ~, dmrsIndices, dmrsSymbols, trueChannel] = ...
                generateULSlot(simParams, dmrsConfig, snr);

            % 三种估计（均输出 [K x L x Nrx x Nl]）
            lsEst   = performLSEstimate(rxGrid, dmrsIndices, dmrsSymbols, simParams, carrier);
            mmseEst = performMMSEEstimate(lsEst, noiseVar);
            aiEst   = runAIChannelRefiner(net, lsEst, normStats);

            % 全张量 NMSE (对所有 rx/layer/RE 累加)
            trueEnergy = mean(abs(trueChannel(:)).^2);
            errLS   = errLS   + mean(abs(lsEst(:)   - trueChannel(:)).^2) / trueEnergy;
            errMMSE = errMMSE + mean(abs(mmseEst(:) - trueChannel(:)).^2) / trueEnergy;
            errAI   = errAI   + mean(abs(aiEst(:)   - trueChannel(:)).^2) / trueEnergy;
        end

        nmseAI(i)   = 10*log10(errAI   / numTrials);
        nmseLS(i)   = 10*log10(errLS   / numTrials);
        nmseMMSE(i) = 10*log10(errMMSE / numTrials);

        lastTrue = trueChannel;
        lastLS = lsEst; lastMMSE = mmseEst; lastAI = aiEst;

        fprintf('NMSE  SNR=%3d dB | LS=%6.2f dB | MMSE=%6.2f dB | AI=%6.2f dB\n', ...
            snr, nmseLS(i), nmseMMSE(i), nmseAI(i));
    end

    % 汇总增益 (dB, 越大越好)
    gainVsLS   = nmseLS   - nmseAI;
    gainVsMMSE = nmseMMSE - nmseAI;
    fprintf('平均 NMSE 增益 (AI vs LS  ): %.2f dB\n', mean(gainVsLS));
    fprintf('平均 NMSE 增益 (AI vs MMSE): %.2f dB\n', mean(gainVsMMSE));

    evalSummary.testSNR    = testSNR;
    evalSummary.nmseLS     = nmseLS;
    evalSummary.nmseMMSE   = nmseMMSE;
    evalSummary.nmseAI     = nmseAI;
    evalSummary.gainVsLS   = gainVsLS;
    evalSummary.gainVsMMSE = gainVsMMSE;
    save('UL_EvalSummary.mat', 'evalSummary');

    %% ===== 绘图 =====
    figure;
    plot(testSNR, nmseLS,   'b-o', 'LineWidth', 2, 'DisplayName', 'LS');   hold on;
    plot(testSNR, nmseMMSE, 'g-s', 'LineWidth', 2, 'DisplayName', 'MMSE');
    plot(testSNR, nmseAI,   'r-^', 'LineWidth', 2, 'DisplayName', 'AI (Proposed)');
    grid on;
    xlabel('SNR (dB)');
    ylabel('NMSE (dB)');
    Nrx = size(lastTrue, 3); Nl = size(lastTrue, 4);
    title(sprintf('NR L1 上行信道估计 NMSE (%dRx x %d layers)', Nrx, Nl));
    legend('Location', 'best');
    ylim([-25 5]);

    % 可视化：选取 (rx=1, layer=1) 平面对比
    if ~isempty(lastTrue)
        figure;
        subplot(2,2,1); imagesc(abs(lastTrue(:,:,1,1))); title('真实信道 (rx1,layer1)'); colorbar;
        subplot(2,2,2); imagesc(abs(lastLS(:,:,1,1)));   title('LS 估计');   colorbar;
        subplot(2,2,3); imagesc(abs(lastAI(:,:,1,1)));   title('AI 估计');   colorbar;
        subplot(2,2,4); imagesc(abs(lastAI(:,:,1,1) - lastTrue(:,:,1,1))); title('AI 误差幅度'); colorbar;
    end
end
