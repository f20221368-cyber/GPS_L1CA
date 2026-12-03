function plotCAFSlices(cafCh, js, mode)
%plotCAFSlices shows how the CAF changes over time, using the code-delay
%slice (TCAF, Doppler offset = 0) and the Doppler slice (FCAF, code
%offset = 0) of each CAF.
%
%plotCAFSlices(cafCh, js, mode)
%
%   Inputs:
%       cafCh       - CAF data of ONE channel, e.g. cafResults(1) or
%                     trkResults(ch)
%       js          - CAF numbers to use (3rd index of cafCh.CAF).
%                     Optional. Default ([]): first, middle and last CAF in
%                     'lines' mode, ALL CAFs in 'map' mode
%       mode        - 'lines' (default): one 3D figure, each chosen CAF's
%                     slices drawn as lines, time as the depth axis
%                     'map'  : one figure with two images (time x code
%                     delay, time x Doppler), colour = power in dB. Best
%                     for seeing a second peak appear and move over time
%                     'both' : both figures (two windows)
%
%   Time axis = tracking time in seconds at the END of each CAF
%   (cafCh.CAFIndex / 1000), counted from the start of tracking.
%
%   Examples:
%       load cafResults.mat
%       plotCAFSlices(cafResults(1), [1 3000 6000])     % 3 CAFs as lines
%       plotCAFSlices(cafResults(1), [], 'map')         % all CAFs as images
%       plotCAFSlices(cafResults(1), 1:2:6000, 'both')  % every 2nd CAF, both

if nargin < 2
    js = [];
end
if nargin < 3 || isempty(mode)
    mode = 'lines';
end
mode = lower(mode);
if ~ismember(mode, {'lines', 'map', 'both'})
    error('plotCAFSlices: mode must be lines, map or both');
end

%--- Check inputs ---------------------------------------------------------
if ~isfield(cafCh, 'CAF') || isempty(cafCh.CAF)
    error('plotCAFSlices: this channel has no CAFs (was settings.CAF.enable = 1?)');
end
nCAF = size(cafCh.CAF, 3);
if ~isempty(js) && any(js < 1 | js > nCAF | js ~= round(js))
    error('plotCAFSlices: js must be whole numbers from 1 to %d', nCAF);
end

% Row / column of the tracking point (offset 0 chips, 0 Hz)
[~, iTau0]  = min(abs(cafCh.CAFtau));
[~, iFreq0] = min(abs(cafCh.CAFfreq));

if ismember(mode, {'lines', 'both'})
    jsLines = js;
    if isempty(jsLines)
        jsLines = unique([1 round(nCAF/2) nCAF]);
    end
    plotLines(cafCh, jsLines, iTau0, iFreq0);
end

if ismember(mode, {'map', 'both'})
    jsMap = js;
    if isempty(jsMap)
        jsMap = 1:nCAF;
    end
    plotMaps(cafCh, jsMap, iTau0, iFreq0);
end
end

%==========================================================================
function plotLines(cafCh, js, iTau0, iFreq0)
%plotLines draws each chosen CAF's slices as lines in 3D (time = depth)

tSec = cafCh.CAFIndex(js) / 1000;      % tracking time of each CAF [s]
nJ   = numel(js);
cols = parula(max(nJ, 2));             % one colour per time instant

figure('Name', sprintf('CAF slices over time: PRN %d', cafCh.PRN));
tl = tiledlayout(1, 2);
title(tl, sprintf('PRN %d,  %d CAFs between %.2f s and %.2f s', ...
                  cafCh.PRN, nJ, tSec(1), tSec(end)));

% Code-delay slices (Doppler offset = 0)
nexttile;  hold on;
for k = 1:nJ
    p = double(cafCh.CAF(:, iFreq0, js(k)));
    plot3(cafCh.CAFtau, tSec(k) * ones(size(p)), p, 'Color', cols(k, :), ...
          'LineWidth', 1.2);
end
hold off;  grid on;  view(-35, 30);
xlim([cafCh.CAFtau(1) cafCh.CAFtau(end)]);
xlabel('Code delay offset (chips)');  ylabel('Time (s)');  zlabel('Power');
title('Code slices (Doppler offset = 0)');

% Doppler slices (code offset = 0)
nexttile;  hold on;
for k = 1:nJ
    p = double(cafCh.CAF(iTau0, :, js(k)));
    plot3(cafCh.CAFfreq, tSec(k) * ones(size(p)), p, 'Color', cols(k, :), ...
          'LineWidth', 1.2);
end
hold off;  grid on;  view(-35, 30);
xlim([cafCh.CAFfreq(1) cafCh.CAFfreq(end)]);
xlabel('Doppler offset (Hz)');  ylabel('Time (s)');  zlabel('Power');
title('Doppler slices (code offset = 0)');
end

%==========================================================================
function plotMaps(cafCh, js, iTau0, iFreq0)
%plotMaps draws the slices of all chosen CAFs as images: time on the
%x axis, offset on the y axis, colour = power in dB relative to the
%median power of the centre cell. A dB scale makes weak second peaks
%visible next to the strong main peak.

tSec = cafCh.CAFIndex(js) / 1000;      % tracking time of each CAF [s]

% Slices of all chosen CAFs: one column per CAF
codeMap = double(reshape(cafCh.CAF(:, iFreq0, js), [], numel(js)));  % nTau  x nJ
dopMap  = double(reshape(cafCh.CAF(iTau0, :, js),  [], numel(js)));  % nFreq x nJ

% Power in dB relative to the median centre-cell power
ref     = median(double(reshape(cafCh.CAF(iTau0, iFreq0, js), 1, [])));
codeMap = 10 * log10(max(codeMap, eps) / ref);
dopMap  = 10 * log10(max(dopMap,  eps) / ref);

% Colour range: main peak near 0 dB; the clean noise floor and sidelobes
% sit roughly 15-25 dB below it. Change with clim([low high]) if needed.
cRange = [-25 3];

figure('Name', sprintf('CAF slice maps over time: PRN %d', cafCh.PRN));
tl = tiledlayout(2, 1);
title(tl, sprintf('PRN %d,  %d CAFs,  %.2f s to %.2f s  (colour: dB rel. median centre power)', ...
                  cafCh.PRN, numel(js), tSec(1), tSec(end)));

ax1 = nexttile;
imagesc(tSec, cafCh.CAFtau, codeMap);
set(gca, 'YDir', 'normal');            % negative offsets at the bottom
clim(cRange);  colorbar;
ylabel('Code delay offset (chips)');
title('Code slice (Doppler offset = 0) over time');

ax2 = nexttile;
imagesc(tSec, cafCh.CAFfreq, dopMap);
set(gca, 'YDir', 'normal');
clim(cRange);  colorbar;
ylabel('Doppler offset (Hz)');  xlabel('Time (s)');
title('Doppler slice (code offset = 0) over time');

linkaxes([ax1 ax2], 'x');              % zooming in time zooms both
end
