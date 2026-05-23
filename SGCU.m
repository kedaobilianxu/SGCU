function [A,obj,alpha,P,timing] = SGCU(B, reference_view, s_p, tol)
if nargin < 4, tol = 1e-6; end

maxIter = 25;
nV = numel(B);
[n, m] = size(B{1});

alpha = ones(nV,1)/nV;

% --- make reference view be the first ---
if reference_view ~= 1
    tmp = B{1}; B{1} = B{reference_view}; B{reference_view} = tmp;
end

% --- precompute transposes ONCE (big win: avoids B{k}' each iter) ---
B_T = cell(1,nV);
for v = 1:nV
    B_T{v} = B{v}.';   % m×n
end

% --- init P as sparse identity ---
P = cell(1,nV);
for v = 1:nV
    P{v} = speye(n);
end

obj = zeros(maxIter,1);

% --- timing containers ---
timing.step1 = zeros(maxIter,1);
timing.step2 = zeros(maxIter,1);
timing.step3 = zeros(maxIter,1);
timing.step3_C = zeros(maxIter,1);
timing.step3_sink = zeros(maxIter,1);
timing.total = zeros(maxIter,1);

% --- reuse buffers (reduce allocations) ---
H = zeros(n,m);
A = zeros(n,m);
G = cell(1,nV);     % reuse cell container
h = zeros(nV,1);

for iter = 1:maxIter
    t_iter = tic;

    %% Step 1: Update Pv  (split timing: C build vs Sinkhorn)
    t1 = tic; tC_sum = 0; tS_sum = 0;

    for k = 2:nV
        tC = tic;
        %C = A * B_T{k};                 % = A * B{k}'，但不再每轮转置
        %maxC = max(C(:));               % 一次扫描
        tC_sum = tC_sum + toc(tC);

        tS = tic;

        P{k} = solve_permutation_spar_sink_sampleC(A, B{k}, 1, s_p, tol, "sprand");
        %P{k} = solve_permutation_spar_sink_fast(C, maxC, s_p, tol);
        tS_sum = tS_sum + toc(tS);
    end

    timing.step1_C(iter) = tC_sum;
    timing.step1_sink(iter) = tS_sum;
    timing.step1(iter) = toc(t1);


    %% Step 2: Update A
    t = tic;
    inv_alpha = 1 ./ alpha;
    beta = sum(inv_alpha);

    % H = sum_v (P{v}*B{v}) * inv_alpha(v)
    % avoid branch in loop: handle v=1 first
    G{1} = B{1};
    H(:) = G{1} * inv_alpha(1);   % reset H cheaply

    for v = 2:nV
        G{v} = P{v} * B{v};       % sparse * dense
        H = H + G{v} * inv_alpha(v);
    end

    Hb = H ./ beta;               % divide once (cheaper than per-column)
    for i = 1:m
        A(:,i) = EProjSimplex_new(Hb(:,i), 1);
    end
    timing.step2(iter) = toc(t);

    %% Step 3: Update alpha
    t = tic;
    for v = 1:nV
        Rv = A - G{v};
        h(v) = sum(Rv(:).^2);
    end
    alpha = sqrt(h) ./ sum(sqrt(h));   
    timing.step3(iter) = toc(t);

    timing.total(iter) = toc(t_iter);
end

timing.sum.step1 = sum(timing.step1);
timing.sum.step2 = sum(timing.step2);
timing.sum.step3 = sum(timing.step3);
timing.sum.step3_C = sum(timing.step3_C);
timing.sum.step3_sink = sum(timing.step3_sink);
timing.sum.total = sum(timing.total);

fprintf('\n[Total] step1 %.3fs | step2 %.3fs | step3 %.3fs (C %.3fs + sink %.3fs) | total %.3fs\n', ...
    timing.sum.step1, timing.sum.step2, timing.sum.step3, timing.sum.step3_C, timing.sum.step3_sink, timing.sum.total);
end



