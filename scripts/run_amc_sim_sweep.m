%% 1. Setup Paths & Initialize Workspace
project_root = fileparts(fileparts(mfilename('fullpath')));
addpath(genpath(project_root));
clear functions;

init_simulink; % Loads orig_img, tx_bits, scrambler_seq, sps, filter_span

out_dir = fullfile(project_root, 'results', 'simulink_sweeps');
if ~exist(out_dir, 'dir'), mkdir(out_dir); end

model_name = 'file_transmission_model';

% One SNR per modulation tier (BPSK -> 256-QAM)
snr_sweep  = [-10:4:34];
mod_labels = {'BPSK', 'QPSK', '8-PSK', '128-QAM', '16-QAM', '256-QAM', '32-QAM', '64-QAM'};

num_pts = length(snr_sweep);
fig = figure('Name', 'Simulink AMC Sweep', 'Color', 'w', 'Position', [50, 50, 1600, 520]);

fprintf('=== STARTING SIMULINK AMC SWEEP ===\n');

%% 2. Run Sweep
for i = 1:num_pts
    test_snr = snr_sweep(i);
    assignin('base', 'test_snr', test_snr);

    out = sim(model_name);

    % Extract RX bits & compute BER
    if isa(out.rx_bits_out, 'timeseries')
        raw_data = out.rx_bits_out.Data(:);
    else
        raw_data = out.rx_bits_out(:);
    end
    rx_bits = raw_data(end - 131071 : end);
    [~, ber] = biterr(tx_bits, rx_bits);

    % Reconstruct 128x128 image
    rx_bin = char(reshape(rx_bits, 8, []).' + '0');
    rx_img = reshape(uint8(bin2dec(rx_bin)), 128, 128);

    % Grab constellation symbols (skip 10-symbol RRC delay, plot 2000 active symbols)
    rx_syms = evalin('base', 'last_rx_syms');
    pred_idx = evalin('base', 'last_class_idx');
    syms_plot = rx_syms(11 : 2010);

    fprintf('SNR = %2d dB | Predicted: %-7s | BER: %.5f\n', test_snr, mod_labels{pred_idx}, ber);

    % Top Row: Constellation Diagram
    subplot(2, num_pts, i);
    plot(real(syms_plot), imag(syms_plot), '.', 'MarkerSize', 3);
    axis equal; grid on;
    xlim([-1.6 1.6]); ylim([-1.6 1.6]);
    title(sprintf('%d dB\n(%s)', test_snr, mod_labels{pred_idx}), 'FontSize', 10, 'FontWeight', 'bold');
    if i == 1, ylabel('Quadrature (Q)'); end

    % Bottom Row: Reconstructed Image
    subplot(2, num_pts, num_pts + i);
    imshow(rx_img);
    title(sprintf('BER: %.4f', ber), 'FontSize', 10);
end

%% 3. Export Figure
out_file = fullfile(out_dir, 'Simulink_AMC_Sweep.png');
exportgraphics(fig, out_file, 'Resolution', 300);
fprintf('=== SWEEP COMPLETE! Saved to %s ===\n', out_file);