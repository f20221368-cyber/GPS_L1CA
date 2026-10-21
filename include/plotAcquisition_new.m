function plotAcquisition_new(acqResults1, acqResults2, acqResults3, acqResults4, acqResults5)
% Plots up to 5 acquisition results with distinct colors and styles
% Each result shows acquired/non-acquired signals clearly
%
% Usage:
% plotAcquisition(acqResults1, acqResults2, ...) % 1-5 inputs

figure(101);
clf; % Clear previous figure
hAxes = gca;
hold(hAxes, 'on');

% Custom color palette (RGB triplets)
colors = [
    0.00 0.45 0.74;  % Blue
    0.85 0.33 0.10;  % Orange
    0.93 0.69 0.13;  % Yellow
    0.49 0.18 0.56;  % Purple
    0.47 0.67 0.19   % Green
];

% Create lighter versions of each color for non-acquired signals
light_colors = colors + 0.4*(1-colors);
light_colors = min(light_colors, 1); % Ensure values don't exceed 1

% Bar style parameters
bar_width = 0.15;
edge_width = 1.5;

% Process each input
input_count = nargin;
max_value = 0; % For axis scaling

% Find the minimum threshold from all input results
threshold = Inf;
for i = 1:input_count
    current = eval(['acqResults' num2str(i)]);
    if isfield(current, 'threshold') && current.threshold < threshold
        threshold = current.threshold;
    end
end

% If no threshold found in any results, set a default
if threshold == Inf
    threshold = 3; % Default threshold value if none provided
end

% Method names in order (matches input order)
method_names = {'PCPS', 'DBZP', 'DBZP NCI', 'PCPS NCI', 'CESA'};

for i = 1:input_count
    current = eval(['acqResults' num2str(i)]);
    offset = (i - (input_count+1)/2) * bar_width;
    
    % Update max value for axis scaling
    max_value = max([max_value, current.peakMetric]);
    
    % Plot non-acquired (light color bars)
    non_acq = current.peakMetric;
    non_acq(current.carrFreq ~= 0) = 0;
    bar(hAxes, (1:32)+offset, non_acq, bar_width, ...
        'FaceColor', light_colors(i,:), ...
        'EdgeColor', colors(i,:), ...
        'LineWidth', edge_width);
    
    % Plot acquired (normal color bars)
    acq = current.peakMetric .* (current.carrFreq ~= 0);
    bar(hAxes, (1:32)+offset, acq, bar_width, ...
        'FaceColor', colors(i,:), ...
        'EdgeColor', colors(i,:), ...
        'LineWidth', edge_width);
end

% Draw threshold line (dotted black line)
line(hAxes, [0.5, 32.5], [threshold, threshold], ...
    'Color', 'k', ...
    'LineStyle', ':', ...
    'LineWidth', 1.5);

% Figure formatting
title(hAxes, 'Multiple Acquisition Results Comparison');
xlabel(hAxes, 'PRN Number');
ylabel(hAxes, 'Acquisition Metric');
set(hAxes, 'XTick', 1:32, 'XMinorTick', 'on', 'YGrid', 'on');
axis(hAxes, [0.5 32.5 0 max_value*1.1]);

% Create legend with method-specific names
legend_entries = {};
h = [];
for i = 1:input_count
    h(end+1) = bar(NaN, NaN, ...
        'FaceColor', colors(i,:), ...
        'EdgeColor', colors(i,:));
    h(end+1) = bar(NaN, NaN, ...
        'FaceColor', light_colors(i,:), ...
        'EdgeColor', colors(i,:));
    legend_entries{end+1} = sprintf('%s: Acquired', method_names{i});
    legend_entries{end+1} = sprintf('%s: Not acquired', method_names{i});
end
% Add threshold to legend
h(end+1) = plot(NaN, NaN, 'k:', 'LineWidth', 1.5);
legend_entries{end+1} = 'Acquisition Threshold';

legend(h, legend_entries, 'Location', 'bestoutside');
hold(hAxes, 'off');