function FIGURE_HANDLE = PLOT_WEIGHT_COMPARISON(WEIGHTS_LIST, METHOD_NAMES, ...
    METHOD_COLORS, TITLE_TEXT)
% Compare the complex excitation weights of several methods for one
% scenario, element by element.
%
% WEIGHTS_LIST   {1 x M} cell, complex weight vector of each method [N x 1]
% METHOD_NAMES   {1 x M} cell, legend names (first one: the reference, LCMV)
% METHOD_COLORS  [M x 3] line colors
% TITLE_TEXT     figure title (scenario description)
%
% Panels: amplitudes |w_n|, phases angle(w_n) (on the branch of the
% reference, so values near +-180 deg are not split), and the weights in the
% complex plane (one marker per element, element number written next to
% the reference weights).

NUM_METHODS = numel(WEIGHTS_LIST);
NUM_ELEMENTS = numel(WEIGHTS_LIST{1});
MARKERS = {'o', 'x', 's', 'd'};
LINE_STYLES = {'-', '-', '--', ':'};

FIGURE_HANDLE = figure('Color', 'w', 'Position', [100 100 1300 400], ...
    'Name', 'Weights');

subplot(1, 3, 1);
AMPLITUDES = zeros(NUM_ELEMENTS, NUM_METHODS);
for METHOD_INDEX = 1:NUM_METHODS
    AMPLITUDES(:, METHOD_INDEX) = abs(WEIGHTS_LIST{METHOD_INDEX}(:));
end
BAR_HANDLES = bar(1:NUM_ELEMENTS, AMPLITUDES);
for METHOD_INDEX = 1:NUM_METHODS
    BAR_HANDLES(METHOD_INDEX).FaceColor = METHOD_COLORS(METHOD_INDEX, :);
end
grid on;
xlabel('Element n');
ylabel('|w_n|');
ylim([0, 1.5 * max(AMPLITUDES(:))]);
title('Amplitudes');
legend(METHOD_NAMES, 'Location', 'north');

subplot(1, 3, 2);
% Phases on the branch of the reference: a weight at +179 deg and one at
% -179 deg are drawn next to each other, not at opposite edges.
REFERENCE_PHASE = angle(WEIGHTS_LIST{1}(:));
for METHOD_INDEX = 1:NUM_METHODS
    PHASE = REFERENCE_PHASE + angle(WEIGHTS_LIST{METHOD_INDEX}(:) ./ WEIGHTS_LIST{1}(:));
    plot(1:NUM_ELEMENTS, rad2deg(PHASE), ...
        [LINE_STYLES{METHOD_INDEX} MARKERS{METHOD_INDEX}], 'LineWidth', 1.5, ...
        'MarkerSize', 7, 'Color', METHOD_COLORS(METHOD_INDEX, :));
    hold on;
end
grid on;
xlim([0.5, NUM_ELEMENTS + 0.5]);
ylim([-200 200]);
yticks(-180:90:180);
xlabel('Element n');
ylabel('Phase of w_n [deg]');
title('Phases');

subplot(1, 3, 3);
for METHOD_INDEX = 1:NUM_METHODS
    W = WEIGHTS_LIST{METHOD_INDEX}(:);
    plot(real(W), imag(W), MARKERS{METHOD_INDEX}, 'LineWidth', 1.5, ...
        'MarkerSize', 8, 'Color', METHOD_COLORS(METHOD_INDEX, :));
    hold on;
end
REFERENCE = WEIGHTS_LIST{1}(:);
OFFSET = 0.04 * max(abs(REFERENCE));
for ELEMENT_INDEX = 1:NUM_ELEMENTS
    text(real(REFERENCE(ELEMENT_INDEX)) + OFFSET, imag(REFERENCE(ELEMENT_INDEX)) + OFFSET, ...
        sprintf('%d', ELEMENT_INDEX), 'FontSize', 9);
end
xline(0, ':k');
yline(0, ':k');
grid on;
axis equal;
LIMIT = 1.15 * max(cellfun(@(W) max(abs(W)), WEIGHTS_LIST));
xlim([-LIMIT LIMIT]);
ylim([-LIMIT LIMIT]);
xlabel('Re(w_n)');
ylabel('Im(w_n)');
title('Complex plane');

sgtitle(TITLE_TEXT, 'FontSize', 12, 'FontWeight', 'bold');
end
