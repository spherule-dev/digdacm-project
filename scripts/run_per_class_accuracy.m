clear;
clc;
close all;

fprintf('=== GENERATING PER-CLASS ACCURACY VS SNR ===\n');

project_root = fileparts(fileparts(mfilename('fullpath')));
mat_path     = fullfile(project_root, 'models', 'matlab_resnet.mat');
test_dir     = fullfile(project_root, 'dataset', 'test');
out_dir      = fullfile(project_root, 'results');
if ~exist(out_dir, 'dir'), mkdir(out_dir); end

if ~exist(mat_path, 'file')
    error('matlab_resnet.mat not found in models/!');
end
load(mat_path, 'net');
mod_names = {'psk_2', 'psk_4', 'psk_8', 'qam_128', 'qam_16', 'qam_256', 'qam_32', 'qam_64'};
display_names = {'PSK-2', 'PSK-4', 'PSK-8', 'QAM-128', 'QAM-16', 'QAM-256', 'QAM-32', 'QAM-64'};
snr_range = -10:1:35; 

% Matrix to hold accuracy: [8 classes x 10 SNR points]
class_accuracies = zeros(length(mod_names), length(snr_range));

fprintf('Evaluating classes across SNR range [-10 to 35 dB]...\n');

for s = 1:length(snr_range)
    current_snr = snr_range(s);
    fprintf('Processing SNR %2d dB...\n', current_snr);

    for m = 1:length(mod_names)
        snr_folder = fullfile(test_dir, mod_names{m}, sprintf('snr_%d', current_snr));
        if ~exist(snr_folder, 'dir')
            class_accuracies(m, s) = NaN;
            continue; 
        end

        files = dir(fullfile(snr_folder, '*.csv'));
        correct_count = 0;
        sample_count = 0;

        for f = 1:length(files)
            data = readmatrix(fullfile(snr_folder, files(f).name));

            if size(data, 2) ~= 3
                if size(data, 1) == 3, data = data'; 
                elseif mod(numel(data), 3) == 0, data = reshape(data, [], 3); 
                else, continue; end
            end

            actual_snr = data(1, 1); 
            iq_signal = data(:, 2:3); 
            N = size(iq_signal, 1);
            if N < 1050, continue; end

            raw_tensor = zeros(3, 1, N);
            raw_tensor(1, 1, :) = actual_snr;
            raw_tensor(2, 1, :) = iq_signal(:, 1)';        
            raw_tensor(3, 1, :) = iq_signal(:, 2)';        

            tensor_input = dlarray(raw_tensor, 'CBT');

            preds = predict(net, tensor_input, 'Acceleration', 'none');
            [~, pred_idx] = max(extractdata(preds));

            if pred_idx == m
                correct_count = correct_count + 1;
            end
            sample_count = sample_count + 1;
        end

        if sample_count > 0
            class_accuracies(m, s) = (correct_count / sample_count) * 100;
        else
            class_accuracies(m, s) = NaN;
        end
    end
end

% Generate the Plot
fig = figure('Name', 'Per-Class Accuracy', 'Color', 'w', 'Position', [150, 150, 900, 600]);

% Plot each class with a distinct marker and line style
markers = {'-o', '-s', '-d', '-^', '-v', '-p', '-h', '-*'};
hold on;
for m = 1:length(mod_names)
    plot(snr_range, class_accuracies(m, :), markers{m}, 'LineWidth', 2, 'MarkerSize', 7, 'DisplayName', display_names{m});
end

% Formatting
grid on;
set(gca, 'FontSize', 12, 'GridAlpha', 0.3);
xlabel('Signal-to-Noise Ratio (dB)', 'FontSize', 14, 'FontWeight', 'bold');
ylabel('Classification Accuracy (%)', 'FontSize', 14, 'FontWeight', 'bold');
title('Per-Class Modulation Accuracy vs. SNR', 'FontSize', 16, 'FontWeight', 'bold');
ylim([0 105]);
xlim([min(snr_range)-1 max(snr_range)+1]);
xticks(snr_range);

% Add legend outside the plot
legend('Location', 'eastoutside', 'FontSize', 11);

% Save high-res image
out_file = fullfile(out_dir, 'Per_Class_Accuracy.png');
exportgraphics(fig, out_file, 'Resolution', 300);
fprintf('\nSUCCESS! Saved publication figure as "%s".\n', out_file);