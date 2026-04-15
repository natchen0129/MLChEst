%% ========== 上行测试与对比 ==========
function testAndCompare(net, simParams, dmrsConfig, normStats)

    % 测试 SNR 点
    testSNR = -10:5:30;
    numTrials = simParams.TestTrials;
    
    nmseAI = zeros(size(testSNR));
    nmseLS = zeros(size(testSNR));
    nmseMMSE = zeros(size(testSNR));
    
    for i = 1:length(testSNR)
        snr = testSNR(i);
        errAI = 0; errLS = 0; errMMSE = 0;
        
        for t = 1:numTrials
            % 生成上行测试数据
            [rxGrid, noiseVar, ~, ~, dmrsIndices, dmrsSymbols, trueChannel] = ...
                generateULSlot(simParams, dmrsConfig, snr);
            
            % LS 估计
            lsEst = performLSEstimate(rxGrid, dmrsIndices, dmrsSymbols, simParams);
            
            % AI 估计
            inputAI = zeros(size(rxGrid,1), size(rxGrid,2), 2);
            inputAI(:,:,1) = real(lsEst);
            inputAI(:,:,2) = imag(lsEst);

            if nargin >= 4 && ~isempty(normStats)
                inputAIN = applyNormalize2D(inputAI, normStats.XMean, normStats.XStd);
                predAIN = predict(net, inputAIN);
                predAI = applyDenormalize2D(predAIN, normStats.YMean, normStats.YStd);
            else
                predAI = predict(net, inputAI);
            end

            aiEst = complex(predAI(:,:,1), predAI(:,:,2));
            
            % MMSE 估计 (简化版)
            mmseEst = performMMSEEstimate(lsEst, noiseVar, simParams);
            
            % 计算 NMSE
            errAI = errAI + mean(abs(aiEst(:) - trueChannel(:)).^2) / mean(abs(trueChannel(:)).^2);
            errLS = errLS + mean(abs(lsEst(:) - trueChannel(:)).^2) / mean(abs(trueChannel(:)).^2);
            errMMSE = errMMSE + mean(abs(mmseEst(:) - trueChannel(:)).^2) / mean(abs(trueChannel(:)).^2);
        end
        
        nmseAI(i) = 10*log10(errAI/numTrials);
        nmseLS(i) = 10*log10(errLS/numTrials);
        nmseMMSE(i) = 10*log10(errMMSE/numTrials);
    end

        % 汇总增益（越大越好）
        gainVsLS = nmseLS - nmseAI;
        gainVsMMSE = nmseMMSE - nmseAI;
        fprintf('平均增益 (AI vs LS): %.2f dB\n', mean(gainVsLS));
        fprintf('平均增益 (AI vs MMSE): %.2f dB\n', mean(gainVsMMSE));

        evalSummary.testSNR = testSNR;
        evalSummary.nmseLS = nmseLS;
        evalSummary.nmseMMSE = nmseMMSE;
        evalSummary.nmseAI = nmseAI;
        evalSummary.gainVsLS = gainVsLS;
        evalSummary.gainVsMMSE = gainVsMMSE;
        save('UL_EvalSummary.mat', 'evalSummary');
    
    % 绘图
    figure;
    plot(testSNR, nmseLS, 'b-o', 'LineWidth', 2, 'DisplayName', 'LS');
    hold on;
    plot(testSNR, nmseMMSE, 'g-s', 'LineWidth', 2, 'DisplayName', 'MMSE');
    plot(testSNR, nmseAI, 'r-^', 'LineWidth', 2, 'DisplayName', 'AI (Proposed)');
    grid on;
    xlabel('SNR (dB)');
    ylabel('NMSE (dB)');
    title('NR L1 上行信道估计性能对比');
    legend('Location', 'best');
    ylim([-25 5]);
    
    % 可视化一个例子
    figure;
    subplot(2,2,1); imagesc(abs(trueChannel)); title('真实信道'); colorbar;
    subplot(2,2,2); imagesc(abs(lsEst)); title('LS 估计'); colorbar;
    subplot(2,2,3); imagesc(abs(aiEst)); title('AI 估计'); colorbar;
    subplot(2,2,4); imagesc(abs(aiEst - trueChannel)); title('AI 误差'); colorbar;
end

%% ========== 简化的 MMSE 估计 ==========
function mmseEst = performMMSEEstimate(lsEst, noiseVar, ~)
    % 简化的 MMSE，基于频域相关
    % 实际 MMSE 需要知道信道统计特性
    [U, S, V] = svd(lsEst, 'econ');
    % 简单的维纳滤波
    sigma = sqrt(noiseVar);
    Sfilt = S .* (S.^2 ./ (S.^2 + sigma^2));
    mmseEst = U * Sfilt * V';
end

function Xn = applyNormalize2D(X, meanC, stdC)
    Xn = X;
    for c = 1:size(X,3)
        Xn(:,:,c) = (X(:,:,c) - meanC(1,1,c,1)) ./ stdC(1,1,c,1);
    end
end

function X = applyDenormalize2D(Xn, meanC, stdC)
    X = Xn;
    for c = 1:size(Xn,3)
        X(:,:,c) = Xn(:,:,c) .* stdC(1,1,c,1) + meanC(1,1,c,1);
    end
end