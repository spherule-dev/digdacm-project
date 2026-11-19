function tx_syms = sim_adaptive_tx(bits)
snr = evalin('base', 'test_snr');
key = evalin('base', 'scrambler_seq');
bits = double(xor(bits, key));

% Select modulation order M and type based on SNR
if snr < 6
    M = 2;   is_psk = true;  % BPSK
elseif snr < 10
    M = 4;   is_psk = true;  % QPSK
elseif snr < 14
    M = 8;   is_psk = true;  % 8-PSK
elseif snr < 18
    M = 16;  is_psk = false; % 16-QAM
elseif snr < 22
    M = 32;  is_psk = false; % 32-QAM
elseif snr < 26
    M = 64;  is_psk = false; % 64-QAM
elseif snr < 34
    M = 128; is_psk = false; % 128-QAM (30 to 33 dB)
else
    M = 256; is_psk = false; % 256-QAM (34+ dB)
end

% Pad bits so length is divisible by k = log2(M)
k = log2(M);
rem_bits = mod(length(bits), k);
if rem_bits ~= 0
    bits = [bits; zeros(k - rem_bits, 1)];
end

% Modulate (rotate PSK by 23.02 deg to match dataset; keep QAM upright)
tx_syms = complex(zeros(131072, 1));
if is_psk
    syms = pskmod(bits, M, 'InputType', 'bit') * exp(1i * 0.4018);
else
    syms = qammod(bits, M, 'InputType', 'bit', 'UnitAveragePower', true);
end
tx_syms(1:length(syms)) = syms;
end