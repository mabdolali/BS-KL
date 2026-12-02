function [S,Wk,Xk,Wf,Xf,Warray,Harray,results]= meanruncomparison(runofalgorithm,bsplinedegreew,bsplinedegreeh,basisScale,runtime,Wtr,Htr,rank_decom)
% MEANRUNCOMPARISON Compares B-Spline-based NMF methods over multiple runs.
% Runs different B-Spline NMF variants, evaluates their reconstruction
% performance, iteration counts, and errors, and reports mean and standard
% deviation across runs. It also visualizes representative W and H components.
%
% Inputs:
%   runofalgorithm - Number of independent runs for each method.
%   bsplinedegreew - B-Spline degree used to model the W factor.
%   bsplinedegreeh - B-Spline degree used to model the H factor.
%   basisScale     - Scaling factor used to determine the number of
%                    B-Spline basis functions relative to the data
%                    dimension (m for W and n for H). Values greater
%                    than 1 are allowed.
%   runtime        - Time budget allocated to the algorithms (seconds).
%   Wtr            - Ground-truth W factor matrix (m x r).
%   Htr            - Ground-truth H factor matrix (r x n).
%   rank_decom     - Target factorization rank r.
%
% Outputs:
%   S              - B-Spline basis matrix for W (m x N1).
%   Wk             - KL-based coefficient matrix for W-only B-Spline NMF.
%   Xk             - Corresponding H factor matrix for W-only B-Spline NMF.
%   Wf             - Frobenius-based coefficient matrix for W-only B-Spline NMF.
%   Xf             - Corresponding H factor matrix for Frobenius-based NMF.
%   Warray         - Selected true and estimated W components for visualization.
%   Harray         - Selected true and estimated H components for visualization.
%   results        - Summary table containing mean +/- std of PSNR,
%                    iteration counts, and normalized errors across runs.

Methods = ["BS-KL-WH(NEW)";"BS-Fro-WH(NEW)";"BS-KL-H(NEW)";"BS-KL-W(NEW)";"BS-Fro-W"];
nM = numel(Methods);
Psnr_W_runs=zeros(nM,runofalgorithm);
Psnr_H_runs=zeros(nM,runofalgorithm);
iteration_runs=zeros(nM,runofalgorithm);
error_runs=zeros(nM,runofalgorithm);

for run=1:runofalgorithm
m =size(Wtr,1);
n =size(Htr,2);

max_time=runtime;

r=rank_decom;

Vtrue = Htr; 
Utrue = Wtr;

X=Utrue*Vtrue;

% if you want to add possion noise: 
%X = poissrnd(X);

colX=sum(X,2)/n+eps;
nX=X.*log(X./repmat(colX,1,n)+eps);
nX=sum(nX(:));

% initialization
W= rand(m,r);
H = rand(r,n);

% scale initial point 
 WH=W*H;
 alpha=sqrt(sum(X(:))/sum(WH(:)));
 W=alpha*W; 
 H=alpha*H; 
 
 % run algorithms 


%B-Spline-NMF

%--------------------------------------------------------------
% Construct B-Spline basis matrices for W and H.
%--------------------------------------------------------------


% B-Spline degree and knot locations for W.
p=bsplinedegreew;
num_basis_func = round(basisScale * m);
num_pt = num_basis_func - p - 1;
num_j = 1:num_pt;
pt = (1 - cos((2*num_j-1)*pi/(2*num_pt)))/2;

% B-Spline degree and knot locations for H.
p2=bsplinedegreeh;
num_basis_func2 = round(basisScale * n);
num_pt2 = num_basis_func2 - p2 - 1;
j2 = 1:num_pt2;
pt2 = (1 - cos((2*j2-1)*pi/(2*num_pt2)))/2;

timeBSpline=tic;


[S,N1] = Bspline_mat(pt,m,p);
Win=rand(N1+1,r);

B_spline_time=toc(timeBSpline);
B_spline_method_time=max_time-B_spline_time;

[S2,N2] = Bspline_mat(pt2,n,p2);
S2=S2';
Hin=rand(r,N2+1);
B_spline_time2=toc(timeBSpline);
B_spline_method_time2=B_spline_method_time-B_spline_time2;
B_spline_method_timeh=max_time-B_spline_time2;

R0 = S*Win*Hin*S2;
alpha2 = sqrt(sum(X(:))/sum(R0(:)));
Win = alpha2*Win;  Hin = alpha2*Hin;

%--------------------------------------------------------------
%% B-Spline NMF with smoothness imposed on W.
%--------------------------------------------------------------
fprintf('**... BS on W ...**\n');
[iterationf,iterationkl,Wf,Xf,Wk,Xk,errorf,errorkl] = BsplineW(X,Win,H,S,B_spline_method_time);
fprintf('... BS on W done\n');
errorf = errorf/nX;
fprintf('fro updates error = %f \n',errorf);
errorkl=errorkl/nX;
fprintf('kl updates error = %f \n',errorkl);
fprintf('*******************************************************************************************\n');
%--------------------------------------------------------------
%% B-Spline NMF with smoothness imposed on both W and H.
%--------------------------------------------------------------
fprintf('**... BS on W & H ...**\n');
[iterationf2,iterationkl2,Wf2,Xf2,Wk2,Xk2,errorf2,errorkl2] = two_spline(X,Win,Hin,S,S2,B_spline_method_time2);
fprintf('... BS on W & H done\n');
errorf2 = errorf2/nX;
fprintf('fro updates error = %f \n',errorf2);
errorkl2=errorkl2/nX;
fprintf('kl updates error = %f \n',errorkl2);
fprintf('*******************************************************************************************\n');
%--------------------------------------------------------------
%% B-Spline NMF with smoothness imposed on H.
%--------------------------------------------------------------
fprintf('**... BS on H ...**\n');
[iterationkl3,Wk3,Xk3,errorkl3] = BsplineH(X,W,Hin,S2,B_spline_method_timeh);
fprintf('... BS on H done\n');
errorkl3=errorkl3/nX;
fprintf('kl updates error = %f \n',errorkl3);
fprintf('*******************************************************************************************\n');

%--------------------------------------------------------------
% Evaluate W and H reconstruction quality using PSNR.
%--------------------------------------------------------------
Psnr_W_runs(:,run) = [psnr(S*Wk2,Utrue);psnr(S*Wf2,Utrue);psnr(Wk3,Utrue);psnr(S*Wk,Utrue);psnr(S*Wf,Utrue)];
Psnr_H_runs(:,run) = [psnr(Xk2*S2,Vtrue);psnr(Xf2*S2,Vtrue);psnr(Xk3*S2,Vtrue);psnr(Xk,Vtrue);psnr(Xf,Vtrue)];
iteration_runs(:,run) = [iterationkl2;iterationf2;iterationkl3;iterationkl;iterationf];
error_runs(:,run) = [errorkl2;errorf2;errorkl3;errorkl;errorf];

end

%% ---- mean and std over runs ----
Psnr_W_mean = mean(Psnr_W_runs, 2);
Psnr_W_std  = std(Psnr_W_runs, 0, 2);
Psnr_H_mean = mean(Psnr_H_runs, 2);
Psnr_H_std  = std(Psnr_H_runs, 0, 2);   
iteration_mean = mean(iteration_runs, 2);
iteration_std  = std(iteration_runs, 0, 2);
error_mean = mean(error_runs, 2);
error_std  = std(error_runs, 0, 2);

%% ---- format as "mean +/- std" strings ----
Psnr_W_str    = compose('%.4f +/- %.4f', Psnr_W_mean, Psnr_W_std);
Psnr_H_str    = compose('%.4f +/- %.4f', Psnr_H_mean, Psnr_H_std);
iteration_str = compose('%.1f +/- %.1f', iteration_mean, iteration_std);
error_str     = compose('%.8f +/- %.8f', error_mean, error_std);

%--------------------------------------------------------------
% Create the summary table of evaluation results.
%--------------------------------------------------------------
results = table(Methods, Psnr_W_str, Psnr_H_str, iteration_str, error_str, ...
    'VariableNames', {'Method','Psnr_W','Psnr_H','Iterations','Error'});

%--------------------------------------------------------------
% Visualize selected columns of the true and estimated W factors.
%--------------------------------------------------------------
set=2;
scalar=1;

fWarray=[Utrue(:,set) S*Wk2(:,set) Wk3(:,set) S*Wk(:,set) S*Wf(:,set)];

Warray=(scalar)*fWarray;

j=3;
figure;
hold on;
wfig=[Warray(:,1) Warray(:,2) Warray(:,j)];
colors=['k';'b';'r'];
    for i=1:3
        plot(wfig(:,i),'Color',colors(i,:),'LineWidth',1.5);
    end
hold off;
legend('Wtrue','two B-Spline KL(NEW)','B-Spline KL H(NEW)');
title([num2str(set) '1st column of W']);
xlabel('entry');
ylabel('approximation*10^2');
grid on;


%--------------------------------------------------------------
% Visualize selected rows of the true and estimated H factors.
%--------------------------------------------------------------
fHarray=[Vtrue(set,:);Xk2(set,:)*S2;Xk3(set,:)*S2;Xk(set,:);Xf(set,:)];

Harray=(scalar)*fHarray;

figure;
hold on;
colors=jet(5);
    for i=1:5
        plot(Harray(i,:),'Color',colors(i,:),'LineWidth',1.5);
    end
hold off;
legend('Htrue','two B-Spline KL(NEW)','B-Spline KL H(NEW)','B-Spline KL W(NEW)','B-Spline F W');
title([num2str(set) 'th column of H']);
xlabel('entry');
ylabel('approximation*10^2');
grid on;

end
