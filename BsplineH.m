function [iterationkl,W2,X2,errorkl] = BsplineH(data,Winit,Hinit,Sp,time)

cputime0 = tic;

m=size(data,1);

S=Sp;
S = sparse(S);  St = S';  sH = full(sum(S,2))';       % sH: 1 x q

X=Hinit;
W=Winit;

iterationkl=1;

temp = toc(cputime0);


%----------------------------------KL-NMF------------------------------------

tkl=temp;
timekl=tic;

W2=W;
X2=X;

errorTimeKL=0;

while tkl < time

    Xs = X2*S;
    Q  = data ./ (W2*Xs);
    denom = repmat(sum(Xs,2)',m,1);
    W2 = max(eps, W2 .* ( (Q*Xs') ./ denom ));

    Q  = data ./ (W2*Xs);
    X2 = max(eps, X2 .* ( ((W2'*Q)*St) ./ (sum(W2,1)'*sH) ));

    iterationkl=iterationkl+1;
    if mod(iterationkl-1,100) == 0

        t_error = tic;
        err_now = KLobj(data,W2,X2*S);
        errorTimeKL = errorTimeKL + toc(t_error);

        fprintf('KL-H | Iteration: %d | KL Error: %.6e\n', ...
            iterationkl-1, err_now);
    end

    tkl = toc(timekl) - errorTimeKL;

end

errorkl=KLobj(data,W2,X2*S);

end

