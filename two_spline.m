function [iterationf,iterationkl,W1,X1,W2,X2,errorf,errorkl] = two_spline(data,Winit,Hinit,Sp1,Sp2,time)

cputime0 = tic;

S=Sp1;
S2=Sp2;

S = sparse(S);  S2 = sparse(S2);  St = S';  S2t = S2';
SS    = sparse(St*S);          % p x p
S2S2t = sparse(S2*S2t);        % q x q
sW = full(sum(S,1))';          % p x 1
sH = full(sum(S2,2))';         % 1 x q

X=Hinit;
W=Winit;

iterationf=1;
iterationkl=1;

tf = toc(cputime0);
temp=tf;
timef=tic;

X1=X;
W1=W;

errorTimeF=0;

while tf < time

    Y  = X1*S2;                                           % r x n
    W1 = max(eps, W1 .* sqrt( (St*(data*Y')) ./ (SS*(W1*(Y*Y'))) ));

    SW = S*W1;
    X1 = max(eps, X1 .* ( ((SW'*data)*S2t) ./ ((SW'*SW)*X1*S2S2t) ));

    iterationf=iterationf+1;
    if mod(iterationf-1,100) == 0

        t_error = tic;
        err_now = KLobj(data,S*W1,X1*S2);
        errorTimeF = errorTimeF + toc(t_error);

        fprintf('Fro-WH | Iteration: %d | KL Error: %.6e\n', ...
            iterationf-1, err_now);
    end

    tf = toc(timef) - errorTimeF;

end

errorf = KLobj(data,S*W1,X1*S2);

%----------------------------------KL-NMF------------------------------------

tkl=temp;
timekl=tic;

W2=W;
X2=X;

errorTimeKL =0;

while tkl < time

    Xs = X2*S2;   A = S*W2;
    Q  = data ./ (A*Xs);
    W2 = max(eps, W2 .* ( (St*(Q*Xs')) ./ (sW*sum(Xs,2)') ));

    A  = S*W2;
    Q  = data ./ (A*Xs);
    X2 = max(eps, X2 .* ( ((A'*Q)*S2t) ./ (sum(A,1)'*sH) ));


    iterationkl=iterationkl+1;
    if mod(iterationkl-1,100) == 0

        t_error = tic;
        err_now = KLobj(data,S*W2,X2*S2);
        errorTimeKL = errorTimeKL + toc(t_error);

        fprintf('KL-WH | Iteration: %d | KL Error: %.6e\n', ...
            iterationkl-1, err_now);
    end

    tkl = toc(timekl) - errorTimeKL;

end

errorkl=KLobj(data,S*W2,X2*S2);

end