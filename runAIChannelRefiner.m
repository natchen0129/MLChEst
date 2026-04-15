function hAI = runAIChannelRefiner(net, hLS, normStats)
    inputAI = zeros(size(hLS,1), size(hLS,2), 2);
    inputAI(:,:,1) = real(hLS);
    inputAI(:,:,2) = imag(hLS);

    if ~isempty(normStats)
        inputAIN = applyNormalize2D(inputAI, normStats.XMean, normStats.XStd);
        predN = predict(net, inputAIN);
        pred = applyDenormalize2D(predN, normStats.YMean, normStats.YStd);
    else
        pred = predict(net, inputAI);
    end

    hAI = complex(pred(:,:,1), pred(:,:,2));
end