function X = applyDenormalize2D(Xn, meanC, stdC)
    X = Xn;
    for c = 1:size(Xn,3)
        X(:,:,c) = Xn(:,:,c) .* stdC(1,1,c,1) + meanC(1,1,c,1);
    end
end