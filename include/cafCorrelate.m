function cafPower = cafCorrelate(rawSignal, carrsig, tcode, cafCfg)
%cafCorrelate computes the correlation power on the code-delay x Doppler
%grid for ONE 1-ms block of data. Called every ms inside the tracking loop.
%
%cafPower = cafCorrelate(rawSignal, carrsig, tcode, cafCfg)
%
%   Inputs:
%       rawSignal   - 1 x N complex samples of this code period
%       carrsig     - 1 x N local carrier at the tracked frequency
%                     (the same carrsig the tracking loop uses)
%       tcode       - 1 x N prompt code phase of each sample [chips]
%                     (the same tcode the tracking loop uses for prompt)
%       cafCfg      - structure from cafSetup
%   Outputs:
%       cafPower    - nTau x nFreq matrix of I^2 + Q^2
%                     row i -> code offset cafCfg.tauOff(i)
%                     col k -> Doppler offset cafCfg.fOff(k)
%
%Sanity check: the element at (tau = 0, f = 0) equals I_P^2 + Q_P^2 of
%the tracking loop, and (tau = -0.5, f = 0) / (tau = +0.5, f = 0) equal
%the Early / Late powers.

N = numel(rawSignal);

%--- 1) Remove the carrier at the tracked frequency (same as tracking) ----
base = carrsig .* rawSignal;                       % 1 x N

%--- 2) Apply the extra Doppler offsets -----------------------------------
if N <= size(cafCfg.dopTable, 1)
    dop = cafCfg.dopTable(1:N, :);                 % N x nFreq
else
    % Block longer than the pre-computed table (should not normally happen)
    t   = (0:N-1).' / cafCfg.fs;
    dop = exp(-1i * 2 * pi * t * cafCfg.fOff);
end
% NOTE: .' is a plain transpose. ' would also conjugate the signal.
B = base.' .* dop;                                 % N x nFreq

%--- 3) Replica codes for every code offset -------------------------------
% tcode (1 x N) + tauOff (nTau x 1) expands to an nTau x N matrix of code
% phases. ceil(.) + pad turns code phase into an index of the padded code,
% exactly like "ceil(tcode) + 1" does in tracking (where the pad is 1).
C = cafCfg.caW(ceil(tcode + cafCfg.tauOff) + cafCfg.pad);   % nTau x N

%--- 4) All correlations at once ------------------------------------------
% Y(i,k) = sum over samples of code_i(n) * signal_k(n) = I + jQ
Y = C * B;                                         % nTau x nFreq complex

cafPower = real(Y).^2 + imag(Y).^2;
