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
%
%   If cafCfg.decimation = D > 1, every D consecutive baseband samples are
%   summed into one before correlating, so the correlation uses about N/D
%   samples instead of N (D times faster).
%   Outputs:
%       cafPower    - nTau x nFreq matrix of I^2 + Q^2
%                     row i -> code offset cafCfg.tauOff(i)
%                     col k -> Doppler offset cafCfg.fOff(k)
%
%Sanity check (only exact for decimation = 1): the element at
%(tau = 0, f = 0) equals I_P^2 + Q_P^2 of the tracking loop, and
%(tau = -0.5, f = 0) / (tau = +0.5, f = 0) equal the Early / Late powers.

N = numel(rawSignal);

%--- 1) Remove the carrier at the tracked frequency (same as tracking) ----
base = carrsig .* rawSignal;                       % 1 x N
% Carrier removal is done in double (exactly as in tracking); only the
% result is converted. With single, B, C, Y and cafPower all become single.
% tcode stays double: ceil(tcode + tauOff) needs precise code phases near
% chip boundaries.
if cafCfg.useSingle
    base = single(base);
end

%--- 1b) Decimate: sum every D samples into one ("integrate-and-dump") ----
% Summing (not just keeping every D-th sample) acts as a low-pass filter,
% so the out-of-band noise is averaged down instead of folding onto the
% signal (aliasing). Summing (not averaging) keeps the CAF values on about
% the same scale as at full rate. The replica code phase of each group is
% the mean code phase of its D samples, i.e. the group centre.
D = cafCfg.decimation;
if D > 1
    Nd    = floor(N / D);                % whole groups (drops < D samples)
    base  = sum(reshape(base(1:Nd*D),  D, Nd), 1);   % 1 x Nd
    tcode = mean(reshape(tcode(1:Nd*D), D, Nd), 1);  % 1 x Nd
    N     = Nd;
end

%--- 2) Apply the extra Doppler offsets -----------------------------------
if N <= size(cafCfg.dopTable, 1)
    dop = cafCfg.dopTable(1:N, :);                 % N x nFreq
else
    % Block longer than the pre-computed table (should not normally happen)
    % cafCfg.fs is the CAF sample rate (after decimation)
    t   = (0:N-1).' / cafCfg.fs;
    dop = exp(-1i * 2 * pi * t * cafCfg.fOff);
end
% NOTE: .' is a plain transpose. ' would also conjugate the signal.
B = base.' .* dop;                                 % N x nFreq

%--- 3) Replica codes for every code offset -------------------------------
% (tcode is the decimated code phase when D > 1)
% tcode (1 x N) + tauOff (nTau x 1) expands to an nTau x N matrix of code
% phases. ceil(.) + pad turns code phase into an index of the padded code,
% exactly like "ceil(tcode) + 1" does in tracking (where the pad is 1).
C = cafCfg.caW(ceil(tcode + cafCfg.tauOff) + cafCfg.pad);   % nTau x N

%--- 4) All correlations at once ------------------------------------------
% Y(i,k) = sum over samples of code_i(n) * signal_k(n) = I + jQ
Y = C * B;                                         % nTau x nFreq complex

cafPower = real(Y).^2 + imag(Y).^2;
