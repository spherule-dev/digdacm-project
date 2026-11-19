function rx_bits = sim_adaptive_rx(u)
rx_syms = u(1:131072);
class_idx = round(real(u(131073)));
fprintf('Simulink ResNet predicted class_idx = %d\n', class_idx);

% Compensate for RRC TX + RX combined filter delay (10 symbols)
delay = 10; 
aligned_syms = [rx_syms(delay+1:end); complex(zeros(delay, 1))];

% Map ResNet class_idx (alphabetical folder order)
switch class_idx
    case 1, M = 2;   is_psk = true;  % psk_2
    case 2, M = 4;   is_psk = true;  % psk_4
    case 3, M = 8;   is_psk = true;  % psk_8
    case 4, M = 128; is_psk = false; % qam_128
    case 5, M = 16;  is_psk = false; % qam_16
    case 6, M = 256; is_psk = false; % qam_256
    case 7, M = 32;  is_psk = false; % qam_32
    case 8, M = 64;  is_psk = false; % qam_64
    otherwise, M = 16; is_psk = false;
end

% Only de-rotate PSK signals
if is_psk
    aligned_syms = aligned_syms * exp(-1i * 0.4018);
end

% Demodulate active symbols
k = log2(M);
num_syms = ceil(131072 / k);
if is_psk
    tmp = double(pskdemod(aligned_syms(1:num_syms), M, 'OutputType', 'bit'));
else
    tmp = double(qamdemod(aligned_syms(1:num_syms), M, 'OutputType', 'bit', 'UnitAveragePower', true));
end

% Trim padding bits and unscramble
rx_bits = tmp(1:131072);
key = evalin('base', 'scrambler_seq');
rx_bits = double(xor(rx_bits, key));
end