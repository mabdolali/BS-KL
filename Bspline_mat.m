function [S,N_Bsplines] = Bspline_mat(pt,num_pt_eval,degree)
% BSPLINE_MAT Constructs a B-Spline basis matrix using specified interior knots.
% Generates a B-Spline basis over a normalized domain using the supplied
% interior knot locations and polynomial degree.
%
% Inputs:
%   pt       - Interior knot locations used to construct the B-Spline basis.
%              These are normalized to the interval [0,1].
%   num_pt_eval  - Number of data points at which the basis is evaluated.
%              The evaluation grid is generated over [0,1].
%   degree   - Polynomial degree of the B-Spline basis (p).
%
% Outputs:
%   S          - B-Spline basis matrix evaluated at the generated data points.
%   N_Bsplines - Number of B-Spline coefficients calculated from the
%                interior knot count and polynomial degree. Note that this
%                value is one less than the number of columns of S.


% Generate the data-point indices used to construct the evaluation grid.
num_points = 1:num_pt_eval;
% Construct zeros of Chebyshev polynomials.
points = (1 - cos((2*num_points-1)*pi/(2*num_pt_eval)))/2;
points = points / max(points);
pt = pt / max(pt);
p=degree;
inner_knots = pt;

num_knots = length(inner_knots);
N_Bsplines = num_knots + p - 1 - 1 + 2;

% Construct the knot vector with repeated boundary knots.
% Each boundary (0 and 1) is repeated p+1 times.
knotVector=[zeros(1, p+1), inner_knots, ones(1, p+1)];

% Evaluate the B-Spline basis functions at the data points.
% The order of the spline is p+1.
S=spcol(knotVector, p+1, points);
end