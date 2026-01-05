
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Test on the DPCP problem
% Manifold: Stiefel manifold St(n, p)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
clc; close all; clear

%% Problem Generating
D = 45; n = D; 
c = 5; p = c;
d = D - c;
trial_number = 1;
N = 100; % inlier number
M = 600;  % outlier number

% initialization
tol_norm=1e-6;
max_iter = 5000;
F_val_soc_avg = zeros([1,max_iter]);
F_val_madmm_avg = zeros([1,max_iter]);
F_val_radmm_avg = zeros([1,max_iter]);
F_val_aradmm_avg = zeros([1,max_iter]);

cpu_time_soc = zeros([trial_number,max_iter]); cpu_time_soc(1) = eps;
cpu_time_madmm = zeros([trial_number,max_iter]); cpu_time_madmm(1) = eps;
cpu_time_radmm = zeros([trial_number, max_iter]); cpu_time_radmm(1) = eps;
cpu_time_aradmm = zeros([trial_number, max_iter]); cpu_time_aradmm(1) = eps;

min_val = 0;

f_val_soc_avg = 0;
f_val_madmm_avg = 0;
f_val_radmm_avg = 0;
f_val_aradmm_avg = 0;

for k = 1:trial_number
    rng('shuffle');
    S = orth(randn(D,d));
    X_ground = S*randn(d,N);
    O = randn(D,M);
    Xtilde = [X_ground O];
    fprintf('Inlier number: %d, outlier number: %d, tiral: %d\n', N, M, k);
    Y = normc(Xtilde);
    F = @(X) sum(sum(abs(Y'*X)));

    iter_soc = max_iter; iter_madmm = max_iter; iter_radmm = max_iter; iter_aradmm = max_iter;
    
    % random initialize
    X0 = orth(randn(n, p));
    fprintf('Fval at the initial: %f\n', F(X0));
    F_val_soc(1) = F(X0) ;
    F_val_madmm(1) = F(X0) ;
    F_val_radmm(1) = F(X0) ;
    F_val_aradmm(1) = F(X0) ;
    
    %% SOC
    X = X0; W = X0;
    Lambda = zeros(size(X));
    eta = 5e-6; rho = 1e3;

    for iter=2:max_iter
        temp_F = @(X) F(X) + rho / 2 * norm(X - W + Lambda, "fro")^2;
        admm_start = tic;

        % X step, subgradient step
        for i=1:5
            subg = Y*sign(Y.'*X) + rho * (X - W + Lambda);
            if norm(subg, 'fro') < tol_norm
                break;
            end
            X = X - eta * subg;
        end

        % W step: a projection step
        [U,~,V] = svd(X + Lambda);
        W = U*eye(n,p)*V.';

        % Lambda step
        Lambda = Lambda + (X - W);

        elapsed_time = toc(admm_start);

        % Value update
        F_val_soc(iter) = F(W);
        if iter > 2 &&  abs(F_val_soc(iter-1) - F_val_soc(iter)) <= 1e-6
            break
        end

        cpu_time_soc(k,iter) = cpu_time_soc(k,iter) + elapsed_time;
        cpu_time_soc(k,iter+1) = cpu_time_soc(k,iter);

    end
    f_val_soc_avg = f_val_soc_avg + F_val_soc(iter);
    iter_soc = min(iter, iter_soc);
    min_soc = min(F_val_soc(2:end));

    %% MADMM
    X = X0; W = Y.'*X0;
    Lambda = zeros(size(W));
    eta = 1e-6; rho = 5e1;

    for iter=2:max_iter
        admm_start = tic;

        % X step: a Riemannian gradient step
        for i=1:30
            gx = rho*Y*(Y.'*X - W + Lambda);
            rgx = proj_stiefel(gx, X);
            if norm(rgx, 'fro') < tol_norm
                break;
            end
            X = retr_stiefel(-eta*rgx, X);
        end

        % W step: a l1 minimization step
        W = wthresh(Y.'*X + Lambda ,'s', 1/rho);

        % Lambda step
        Lambda = Lambda + (Y.'*X - W);

        elapsed_time = toc(admm_start);

        % Value update
        F_val_madmm(iter) = F(X);
        if iter > 2 &&  F_val_madmm(iter)<= min_soc 
            break
        end

        cpu_time_madmm(k,iter) = cpu_time_madmm(k,iter) + elapsed_time;
        cpu_time_madmm(k,iter+1) = cpu_time_madmm(k,iter);

    end
    f_val_madmm_avg = f_val_madmm_avg + F_val_madmm(iter);
    iter_madmm = min(iter, iter_madmm);
    min_madmm = min(F_val_madmm(2:end));

    
    %% RADMM
    X = X0; W = Y.'*X0; Z = W;
    Lambda = zeros(size(W));
    eta = 2e-4; rho = 5e1; gamma = 4e-9;
    
    for iter=2:max_iter
        admm_start = tic;

        % X step: a Riemannian gradient step
        for i=1:1
            gx = Y*Lambda + rho*Y*(Y.'*X - Z);
            rgx = proj_stiefel(gx, X);
            if norm(rgx, 'fro') < tol_norm
                break;
            end
            X = retr_stiefel(-eta*rgx, X);
        end

        % Z step (also update W)
        W = wthresh(Y.' * X + Lambda/rho,'s', (1 + rho * gamma)/rho);
        Z = (W/gamma + Lambda + rho * Y.' * X) / (1/gamma + rho);

        % Lambda step
        Lambda = Lambda + rho * (Y.'*X - Z);

        elapsed_time = toc(admm_start);

        % Value update
        F_val_radmm(iter) = F(X);
        if iter > 2 && F_val_radmm(iter)<=min_soc 
            break
        end

        cpu_time_radmm(k,iter) = cpu_time_radmm(k,iter) + elapsed_time;
        cpu_time_radmm(k,iter+1) = cpu_time_radmm(k,iter);
       
    end
    f_val_radmm_avg = f_val_radmm_avg + F_val_radmm(iter);
    iter_radmm = min(iter, iter_radmm);
    min_radmm=min(F_val_radmm(2:end));

    %% ARADMM
    X = X0; Z = Y.'*X0;
    Lambda = zeros(size(Z));
    etak = 1e-2; rhok = 5; beta0= 1e3; crho=1; cbeta=0.6;
    intcv=norm(Y.'*X - Z, 'fro');
    
    for iter=2:max_iter
        admm_start = tic;

        % Z step
        Z = wthresh(Y.' * X + Lambda/rhok,'s', 1/rhok);

        % X step: a Riemannian gradient step
        for i=1:1
            gx = Y*Lambda + rhok*Y*(Y.'*X - Z);
            rgx = proj_stiefel(gx, X);
            if norm(rgx, 'fro') < tol_norm
                break;
            end
            X = retr_stiefel(-etak/(iter^(1/3))*rgx, X);
        end

        % update beta and rho
        newcv=norm(Y.'*X - Z, 'fro');
        betak=min(beta0*(intcv*(log(2))^2)/(newcv*(iter+1)^2 *log(iter+2)),0.6/(iter^(1/3)*(log(iter+1))^2));
        rhok = crho*rhok*(iter^(1/3));
 
        % Lambda step
        Lambda = Lambda + betak * (Y.'*X - Z);

        elapsed_time = toc(admm_start);

        % Value update
        F_val_aradmm(iter) = F(X);
        if iter > 2 && F_val_aradmm(iter)<=min_soc 
            break
        end

        cpu_time_aradmm(k,iter) = cpu_time_aradmm(k,iter) + elapsed_time;
        cpu_time_aradmm(k,iter+1) = cpu_time_aradmm(k,iter);
       
    end
    f_val_aradmm_avg = f_val_aradmm_avg + F_val_aradmm(iter);
    iter_aradmm = min(iter, iter_aradmm);

    
    min_among_all = min([min(F_val_soc(1:iter_soc)), min(F_val_madmm(1:iter_madmm)), min(F_val_radmm(1:iter_radmm)), min(F_val_aradmm(1:iter_aradmm))]);
    min_val = min_val + min_among_all;
    F_val_soc_avg(1:iter_soc) = F_val_soc_avg(1:iter_soc) + F_val_soc(1:iter_soc);
    F_val_madmm_avg(1:iter_madmm) = F_val_madmm_avg(1:iter_madmm) + F_val_madmm(1:iter_madmm);
    F_val_radmm_avg(1:iter_radmm) = F_val_radmm_avg(1:iter_radmm) + F_val_radmm(1:iter_radmm);
    F_val_aradmm_avg(1:iter_aradmm) = F_val_aradmm_avg(1:iter_aradmm) + F_val_aradmm(1:iter_aradmm);
    
end

avg = trial_number;

min_val = min_val / avg;

F_val_soc_avg = (F_val_soc_avg/avg);
F_val_madmm_avg = (F_val_madmm_avg/avg);
F_val_radmm_avg = (F_val_radmm_avg/avg);
F_val_aradmm_avg = (F_val_aradmm_avg/avg);

cpu_time_soc = sum(cpu_time_soc,1)/avg;
cpu_time_madmm = sum(cpu_time_madmm,1)/avg;
cpu_time_radmm = sum(cpu_time_radmm,1)/avg;
cpu_time_aradmm = sum(cpu_time_aradmm,1)/avg;

disp("CPU time for SOC, MADMM, RADMM and ARADMM: ")

disp([cpu_time_soc(iter_soc - 1), cpu_time_madmm(iter_madmm - 1), cpu_time_radmm(iter_radmm - 1), cpu_time_aradmm(iter_aradmm - 1)]);

disp("function value for output SOC, MADMM, RADMM and ARADMM: ")

disp([f_val_soc_avg/avg, f_val_madmm_avg/avg, f_val_radmm_avg/avg, f_val_aradmm_avg/avg]);

%% Plots
figure0 = figure(1);
clf
semilogy(F_val_soc_avg(1:iter_soc), '-.','LineWidth',2); hold on;
semilogy(F_val_madmm_avg(1:iter_madmm), '-.','LineWidth',2); hold on;
semilogy(F_val_radmm_avg(1:iter_radmm), '-.','LineWidth',2); hold on;
semilogy(F_val_aradmm_avg(1:iter_aradmm),'LineWidth',2); hold on;
xlabel('Iteration','interpreter','latex','FontSize',18); ylabel('$f(x)$','interpreter','latex','FontSize',18);
legend('SOC', 'MADMM', 'RADMM', 'ARADMM');
legend('Location','best','FontSize',20);


figure1 = figure(2);
clf
loglog(cpu_time_soc(1:iter_soc), F_val_soc_avg(1:iter_soc), '-.','LineWidth',2); hold on;
loglog(cpu_time_madmm(1:iter_madmm), F_val_madmm_avg(1:iter_madmm), '-.','LineWidth',2); hold on;
loglog(cpu_time_radmm(1:iter_radmm), F_val_radmm_avg(1:iter_radmm), '-.','LineWidth',2); hold on;
loglog(cpu_time_aradmm(1:iter_aradmm), F_val_aradmm_avg(1:iter_aradmm),'LineWidth',2); hold on;
xlabel('CPU time','interpreter','latex','FontSize',18); ylabel('$f(x)$','interpreter','latex','FontSize',18);
legend('SOC', 'MADMM', 'RADMM', 'ARADMM');
legend('Location','best','FontSize',20);
