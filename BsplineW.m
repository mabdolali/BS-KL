function [iterationf,iterationkl,W1,X1,W2,X2,errorf,errorkl] = BsplineW(data,Winit,Hinit,Sp,time)

cputime0 = tic;

n=size(data,2);

S=Sp;
S  = sparse(S);  St = S';
SS = sparse(St*S);                 % p x p, banded, built ONCE (Frobenius loop)
sW = full(sum(S,1))';              % p x 1 = S'*ones(m,1)  (KL loop)

X=Hinit;
W=Winit;

iterationf=1;
iterationkl=1;


tf = toc(cputime0);

temp=tf;

timef=tic;

X1=X;
W1=W;

errorTimeF = 0;

while tf < time

    Xt = X1';
    W1 = max(eps, W1 .* sqrt( (St*(data*Xt)) ./ (SS*(W1*(X1*Xt))) ));

    SW = S*W1;
    X1 = max(eps, X1 .* ( (SW'*data) ./ ((SW'*SW)*X1) ));

    iterationf=iterationf+1;
    if mod(iterationf-1,100) == 0

        t_error = tic;
        err_now = KLobj(data,S*W1,X1);
        errorTimeF = errorTimeF + toc(t_error);

        fprintf('Fro-W | Iteration: %d | KL Error: %.6e\n', ...
            iterationf-1, err_now);
    end

    tf = toc(timef) - errorTimeF;
end

errorf=KLobj(data,S*W1,X1);

%----------------------------------KL-NMF------------------------------------

tkl=temp;
timekl=tic;

W2=W;
X2=X;

errorTimeKL = 0;

while tkl < time
    
    Ak  = S*W2;                              % m x r
    Q  = data ./ (Ak*X2);                    % (was 'exp', which shadows MATLAB's exp)
    W2 = max(eps, W2 .* ( (St*(Q*X2')) ./ (sW*sum(X2,2)') ));

    Ak  = S*W2;
    Q  = data ./ (Ak*X2);
    denom = repmat(sum(Ak,1)',1,n);
    X2 = max(eps, X2 .* ( (Ak'*Q) ./ denom ));

    iterationkl=iterationkl+1;
    if mod(iterationkl-1,100) == 0

        t_error = tic;
        err_now = KLobj(data,S*W2,X2);
        errorTimeKL = errorTimeKL + toc(t_error);

        fprintf('KL-W | Iteration: %d | KL Error: %.6e\n', ...
            iterationkl-1, err_now);
    end

    tkl = toc(timekl) - errorTimeKL;

end

errorkl=KLobj(data,S*W2,X2);

end
