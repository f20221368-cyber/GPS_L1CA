function plotCAF(cafCh, j)
%plotCAF plots one CAF as a 3D surface, together with its code-delay slice
%(TCAF) and Doppler slice (FCAF) through the tracking point.
%
%plotCAF(cafCh, j)
%
%   Inputs:
%       cafCh       - CAF data of ONE channel. Either an element of
%                     cafResults (from cafResults.mat), e.g. cafResults(1),
%                     or a tracking channel, e.g. trkResults(ch)
%       j           - CAF number to plot (3rd index of cafCh.CAF).
%                     Optional, default 1
%
%   Example:
%       load cafResults.mat
%       plotCAF(cafResults(1), 100)

if nargin < 2
    j = 1;
end

%--- Check inputs ---------------------------------------------------------
if ~isfield(cafCh, 'CAF') || isempty(cafCh.CAF)
    error('plotCAF: this channel has no CAFs (was settings.CAF.enable = 1?)');
end
nCAF = size(cafCh.CAF, 3);
if j < 1 || j > nCAF || j ~= round(j)
    error('plotCAF: j must be a whole number from 1 to %d', nCAF);
end

caf = double(cafCh.CAF(:, :, j));     % nTau x nFreq

% Row / column of the tracking point (offset 0 chips, 0 Hz)
[~, iTau0]  = min(abs(cafCh.CAFtau));
[~, iFreq0] = min(abs(cafCh.CAFfreq));

%--- Plot -----------------------------------------------------------------
figure('Name', sprintf('CAF: PRN %d, CAF %d', cafCh.PRN, j));
tl = tiledlayout(2, 2);
title(tl, sprintf('PRN %d,  CAF %d of %d  (ends at ms %d)', ...
                  cafCh.PRN, j, nCAF, cafCh.CAFIndex(j)));

% 3D surface: rows = code delay, columns = Doppler
nexttile([2 1]);
surf(cafCh.CAFfreq, cafCh.CAFtau, caf);
shading interp;
% Fit the axes to the CAF grid (MATLAB otherwise rounds the limits outwards)
xlim([cafCh.CAFfreq(1) cafCh.CAFfreq(end)]);
ylim([cafCh.CAFtau(1)  cafCh.CAFtau(end)]);
xlabel('Doppler offset (Hz)');
ylabel('Code delay offset (chips)');
zlabel('Power (I^2 + Q^2)');
title('CAF');

% Code-delay slice at 0 Hz offset (TCAF)
nexttile;
plot(cafCh.CAFtau, caf(:, iFreq0), '.-');
grid on;
xlabel('Code delay offset (chips)');
ylabel('Power');
title('Code slice (Doppler offset = 0)');

% Doppler slice at 0 chip offset (FCAF)
nexttile;
plot(cafCh.CAFfreq, caf(iTau0, :), '.-');
grid on;
xlabel('Doppler offset (Hz)');
ylabel('Power');
title('Doppler slice (code offset = 0)');
