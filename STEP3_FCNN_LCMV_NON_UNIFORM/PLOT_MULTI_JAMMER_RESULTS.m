function [FIGURE_HANDLES, FIGURE_NAMES] = PLOT_MULTI_JAMMER_RESULTS(MODELS, ...
    MODEL_TAGS, MODEL_NAMES, TEST_SET, WEIGHTS_MODELS, METRICS, SUMMARY, ...
    X_POSITIONS_M, Y_POSITIONS_M, FREQUENCY_HZ, PHI_DEG, THETA_MIN_PLOT_DEG, ...
    THETA_MAX_PLOT_DEG, NUM_SAMPLE_THETA, MIN_PATTERN_DB, NULL_DEPTH_TARGET_DB, ...
    PATTERN_MODEL_INDEX)
% Plot the training history and the networks vs LCMV comparison on the
% test set, per number of jammers K.
%
% Figure 1: validation losses versus epoch (imitation MSE and physics term).
% Figure 2: median worst null, median SINR loss and median weight NMSE per K.
% Figure 3: cumulative distribution of the worst null, one panel per K.
% Figure 4: array responses (LCMV and networks) for one test scenario per K:
%           the scenario with the median worst null of model PATTERN_MODEL_INDEX.
%
% Responses are plotted in absolute dB, 20*log10|w' a(theta)|, so that the
% desired response (exactly 1, i.e. 0 dB) can be read directly.

FIGURE_HANDLES = gobjects(4, 1);
FIGURE_NAMES = {'TRAINING', 'METRICS_PER_K', 'NULL_CDF', 'PATTERNS'};
MAX_K = TEST_SET.MAX_NUM_JAMMERS;
NUM_MODELS = numel(MODELS);
LINE_STYLES = {'-', '-', '--', ':'};
MODEL_COLORS = [0.850 0.325 0.098; 0.494 0.184 0.556; 0.466 0.674 0.188];
MODEL_COLORS = MODEL_COLORS(1 + mod(0:NUM_MODELS-1, 3), :);   % blue is kept for LCMV

%% .. Figure 1: training history ..
FIGURE_HANDLES(1) = figure('Name', 'FCNN Training', 'Color', 'w', ...
    'Position', [100 100 1000 400]);
subplot(1, 2, 1);
for MODEL_INDEX = 1:NUM_MODELS
    semilogy(MODELS{MODEL_INDEX}.HISTORY.EPOCH, MODELS{MODEL_INDEX}.HISTORY.VALID_MSE, ...
        'LineWidth', 1.5, 'Color', MODEL_COLORS(MODEL_INDEX, :));
    hold on;
end
grid on;
xlabel('Epoch');
ylabel('Validation MSE (standardized)');
title('Imitation of LCMV');
legend(MODEL_NAMES, 'Location', 'northeast');
subplot(1, 2, 2);
for MODEL_INDEX = 1:NUM_MODELS
    semilogy(MODELS{MODEL_INDEX}.HISTORY.EPOCH, MODELS{MODEL_INDEX}.HISTORY.VALID_PHYSICS, ...
        'LineWidth', 1.5, 'Color', MODEL_COLORS(MODEL_INDEX, :));
    hold on;
end
grid on;
xlabel('Epoch');
ylabel('Mean |u^H a(\theta_j)|^2');
title('Response toward the jammers (validation)');

%% .. Figure 2: metrics per number of jammers ..
FIGURE_HANDLES(2) = figure('Name', 'Metrics per K', 'Color', 'w', ...
    'Position', [100 100 1200 380]);
K_VALUES = 1:MAX_K;
WORST_NULL = zeros(MAX_K, NUM_MODELS);
SINR_LOSS = zeros(MAX_K, NUM_MODELS);
NMSE = zeros(MAX_K, NUM_MODELS);
for MODEL_INDEX = 1:NUM_MODELS
    S = SUMMARY.(MODEL_TAGS{MODEL_INDEX});
    for K_INDEX = 1:MAX_K
        WORST_NULL(K_INDEX, MODEL_INDEX) = S(K_INDEX).WORST_NULL_DB.MEDIAN;
        SINR_LOSS(K_INDEX, MODEL_INDEX) = S(K_INDEX).SINR_LOSS_DB.MEDIAN;
        NMSE(K_INDEX, MODEL_INDEX) = S(K_INDEX).WEIGHT_NMSE_DB.MEDIAN;
    end
end
PANEL_DATA = {WORST_NULL, SINR_LOSS, NMSE};
PANEL_LABELS = {'Median worst null [dB]', 'Median SINR loss vs LCMV [dB]', ...
    'Median weight NMSE [dB]'};
for PANEL_INDEX = 1:3
    subplot(1, 3, PANEL_INDEX);
    BAR_HANDLES = bar(K_VALUES, PANEL_DATA{PANEL_INDEX});
    for MODEL_INDEX = 1:NUM_MODELS
        BAR_HANDLES(MODEL_INDEX).FaceColor = MODEL_COLORS(MODEL_INDEX, :);
    end
    if PANEL_INDEX == 1
        yline(NULL_DEPTH_TARGET_DB, '--r', 'Target', 'LabelVerticalAlignment', 'top');
        ylim([10*floor(min([WORST_NULL(:); NULL_DEPTH_TARGET_DB])/10) - 10, 0]);
    end
    grid on;
    xlabel('Number of jammers K');
    ylabel(PANEL_LABELS{PANEL_INDEX});
    if PANEL_INDEX == 1
        legend(MODEL_NAMES, 'Location', 'southwest');
    end
end

%% .. Figure 3: distribution of the worst null, per K ..
FIGURE_HANDLES(3) = figure('Name', 'Worst null distribution', 'Color', 'w', ...
    'Position', [100 100 1000 700]);
for K_INDEX = 1:MAX_K
    subplot(2, ceil(MAX_K/2), K_INDEX);
    SELECT = TEST_SET.NUM_JAMMERS == K_INDEX;
    for MODEL_INDEX = 1:NUM_MODELS
        VALUES = sort(METRICS.(MODEL_TAGS{MODEL_INDEX}).WORST_NULL_DB(SELECT));
        plot(VALUES, (1:numel(VALUES))/numel(VALUES), 'LineWidth', 1.5, ...
            'Color', MODEL_COLORS(MODEL_INDEX, :));
        hold on;
    end
    xline(NULL_DEPTH_TARGET_DB, '--r', 'Target');
    grid on;
    xlim([-90 -10]);
    xlabel('Worst null [dB]');
    ylabel('Fraction of test scenarios');
    title(sprintf('K = %d jammer%s', K_INDEX, repmat('s', 1, K_INDEX > 1)));
    if K_INDEX == 1
        legend(MODEL_NAMES, 'Location', 'southeast');
    end
end

%% .. Figure 4: array responses, one scenario per K ..
FIGURE_HANDLES(4) = figure('Name', 'Networks vs LCMV Responses', 'Color', 'w', ...
    'Position', [100 100 1100 750]);
REFERENCE_TAG = MODEL_TAGS{PATTERN_MODEL_INDEX};
for K_INDEX = 1:MAX_K
    CANDIDATES = find(TEST_SET.NUM_JAMMERS == K_INDEX);
    [~, ORDER] = sort(METRICS.(REFERENCE_TAG).WORST_NULL_DB(CANDIDATES));
    EXAMPLE = CANDIDATES(ORDER(round(end/2)));

    [THETA_DEG, RESPONSE] = COMPUTE_LCMV_PATTERN(TEST_SET.WEIGHTS(EXAMPLE, :).', ...
        X_POSITIONS_M, Y_POSITIONS_M, FREQUENCY_HZ, THETA_MIN_PLOT_DEG, ...
        THETA_MAX_PLOT_DEG, NUM_SAMPLE_THETA, PHI_DEG);
    RESPONSE_DB = 20*log10(max(abs(RESPONSE), 1e-12));

    subplot(2, ceil(MAX_K/2), K_INDEX);
    plot(THETA_DEG, RESPONSE_DB, 'LineWidth', 2, 'Color', [0 0.447 0.741]);
    hold on;
    ALL_DB = RESPONSE_DB;
    for MODEL_INDEX = 1:NUM_MODELS
        [~, RESPONSE] = COMPUTE_LCMV_PATTERN(WEIGHTS_MODELS{MODEL_INDEX}(EXAMPLE, :).', ...
            X_POSITIONS_M, Y_POSITIONS_M, FREQUENCY_HZ, THETA_MIN_PLOT_DEG, ...
            THETA_MAX_PLOT_DEG, NUM_SAMPLE_THETA, PHI_DEG);
        RESPONSE_DB = 20*log10(max(abs(RESPONSE), 1e-12));
        ALL_DB = [ALL_DB, RESPONSE_DB]; %#ok<AGROW>
        plot(THETA_DEG, RESPONSE_DB, LINE_STYLES{min(MODEL_INDEX+1, 4)}, ...
            'LineWidth', 1.4, 'Color', MODEL_COLORS(MODEL_INDEX, :));
    end
    xline(TEST_SET.THETA_DES_DEG(EXAMPLE), ':g', 'LineWidth', 1.5);
    for JAMMER_INDEX = 1:K_INDEX
        xline(TEST_SET.THETA_INT_DEG(EXAMPLE, JAMMER_INDEX), ':r', 'LineWidth', 1.5);
    end
    grid on;
    ylim([MIN_PATTERN_DB, max(5, ceil(max(ALL_DB)) + 3)]);
    xlim([THETA_MIN_PLOT_DEG THETA_MAX_PLOT_DEG]);
    xlabel('\theta [deg]');
    ylabel('|w^H a(\theta)| [dB]');
    title(sprintf('K = %d, worst null %s = %.1f dB', K_INDEX, ...
        MODEL_NAMES{PATTERN_MODEL_INDEX}, METRICS.(REFERENCE_TAG).WORST_NULL_DB(EXAMPLE)));
    if K_INDEX == 1
        legend([{'LCMV'}, MODEL_NAMES, {'Desired', 'Jammer'}], 'Location', 'southwest');
    end
end
end
