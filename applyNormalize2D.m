function Xn = applyNormalize2D(X, meanC, stdC)
    Xn = X;
    for c = 1:size(X,3)
        Xn(:,:,c) = (X(:,:,c) - meanC(1,1,c,1)) ./ stdC(1,1,c,1);
    end
end