function plotCAFPeak(cafCh, useDB)
%plotCAFPeak plots how the CAF peak behaves over time for one channel:
%   top    - power of the centre cell (tracking point) and of the highest
%            cell of each CAF, plus a 1-s moving average of the centre cell
%   middle - code-delay offset of the highest cell
%   bottom - Doppler offset of the highest cell
%For clean data the highest cell is the centre cell (0 chips, 0 Hz) and
%both offsets stay at 0. A spoofing peak can make them move.
%
%plotCAFPeak(cafCh, useDB)
%
%   Inputs:
%       cafCh       - CAF data of ONE channel, e.g. cafResults(1) or
%                     trkResults(ch)
%       useDB       - 1: power in dB relative to the median centre-cell
%                     power; 0: linear power. Optional, default 0
%
%   Time axis = tracking time in seconds at the END of each CAF
%   (cafCh.CAFIndex / 1000), counted from the start of tracking.
%
%   Example:
%       load cafResults.mat
%       plotCAFPeak(cafResults(1))
%       plotCAFPeak(cafResults(1), 1)     % in dB

if nargin < 2
    useDB = 0;
end

%--- Check inputs ---------------------------------------------------------
if ~isfield(cafCh, 'CAF') || isempty(cafCh.CAF)
    error('plotCAFPeak: this channel has no CAFs (was settings.CAF.enable = 1?)');
end

[nTau, nFreq, nCAF] = size(cafCh.CAF);
tSec = cafCh.CAFIndex / 1000;          % tracking time of each CAF [s]

% Row / column of the tracking point (offset 0 chips, 0 Hz)
[~, iTau0]  = min(abs(cafCh.CAFtau));
[~, iFreq0] = min(abs(cafCh.CAFfreq));

%--- Centre cell and highest cell of every CAF ----------------------------
centrePow = double(squeeze(cafCh.CAF(iTau0, iFreq0, :))).';   % 1 x nCAF

% Treat each CAF as one long column, find its maximum, then convert the
% position of that maximum back to (row, column) = (code, Doppler)
allCells          = reshape(cafCh.CAF, nTau * nFreq, nCAF);
[maxPow, maxIdx]  = max(allCells, [], 1);
maxPow            = double(maxPow);
[iTauMax, iFreqMax] = ind2sub([nTau nFreq], maxIdx);
tauMax  = cafCh.CAFtau(iTauMax);       % code offset of the highest cell
freqMax = cafCh.CAFfreq(iFreqMax);     % Doppler offset of the highest cell

% 1-s moving average of the centre cell (to show slow changes)
if nCAF > 1
    cafSpacingMs = median(diff(cafCh.CAFIndex));   % e.g. 10 ms
else
    cafSpacingMs = 1;
end
win       = max(1, round(1000 / cafSpacingMs));    % CAFs per second
centreAvg = movmean(centrePow, win);

%--- Power scale ----------------------------------------------------------
if useDB
    ref       = median(centrePow);
    centrePow = 10 * log10(centrePow / ref);
    maxPow    = 10 * log10(maxPow    / ref);
    centreAvg = 10 * log10(centreAvg / ref);
    powLabel  = 'Power (dB, rel. median)';
else
    powLabel  = 'Power';
end

%--- Plot -----------------------------------------------------------------
figure('Name', sprintf('CAF peak over time: PRN %d', cafCh.PRN));
tl = tiledlayout(3, 1);
title(tl, sprintf('PRN %d,  %d CAFs,  %.2f s to %.2f s', ...
                  cafCh.PRN, nCAF, tSec(1), tSec(end)));

ax1 = nexttile;
plot(tSec, centrePow, 'Color', [0.3 0.6 1.0]);  hold on;
plot(tSec, maxPow,    'Color', [1.0 0.6 0.2]);
plot(tSec, centreAvg, 'Color', [1.0 1.0 0.3], 'LineWidth', 1.5);  hold off;
grid on;  ylabel(powLabel);
legend('centre cell', 'highest cell', 'centre cell, 1-s average', ...
       'Location', 'best');
title('Peak power');

ax2 = nexttile;
plot(tSec, tauMax, '.', 'MarkerSize', 4);
grid on;  ylabel('Code offset (chips)');
ylim([cafCh.CAFtau(1) cafCh.CAFtau(end)]);
title('Code-delay position of the highest cell');

ax3 = nexttile;
plot(tSec, freqMax, '.', 'MarkerSize', 4);
grid on;  ylabel('Doppler offset (Hz)');  xlabel('Time (s)');
ylim([cafCh.CAFfreq(1) cafCh.CAFfreq(end)]);
title('Doppler position of the highest cell');

linkaxes([ax1 ax2 ax3], 'x');          % zooming in time zooms all three
