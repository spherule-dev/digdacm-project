clear;
clc;
close all;

fprintf('=== GENERATING t-SNE FEATURE VISUALIZATION ===\n');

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

% We'll use a clean SNR (20 dB) to show the ideal clustering behavior
target_snr = 20; 
samples_per_class = 60; % Enough for good clustering, small enough to run quickly

features = [];
labels = [];

fprintf('Extracting network activations at %d dB...\n', target_snr);

% We will extract the output of the layer right before the final classification
% to see the raw, deep feature representations.
target_layer = net.Layers(end-1).Name; 
fprintf('Extracting features from layer: %s\n', target_layer);

for m = 1:length(mod_names)
    snr_folder = fullfile(test_dir, mod_names{m}, sprintf('snr_%d', target_snr));
    if ~exist(snr_folder, 'dir'), continue; end

    files = dir(fullfile(snr_folder, '*.csv'));

    for f = 1:min(samples_per_class, length(files))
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

        % Extract deep features instead of final predictions
        layer_output = predict(net, tensor_input, 'Outputs', target_layer, 'Acceleration', 'none');

        % Flatten and store
        feat_vector = extractdata(layer_output);
        features = [features; feat_vector(:)'];
        labels = [labels; categorical({display_names{m}})];
    end
end

if isempty(features)
    error('No data processed. Check dataset paths.');
end

fprintf('Computing t-SNE dimensionality reduction (this may take a few seconds)...\n');
rng('default'); % For reproducibility
Y = tsne(features, 'NumDimensions', 2, 'Perplexity', 30);

% Plotting
fig = figure('Name', 't-SNE Clustering', 'Color', 'w', 'Position', [150, 150, 850, 650]);
gscatter(Y(:,1), Y(:,2), labels, lines(8), '.', 20);

title(sprintf('t-SNE Visualization of ResNet Features (SNR = %d dB)', target_snr), 'FontSize', 16, 'FontWeight', 'bold');
xlabel('t-SNE Dimension 1', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('t-SNE Dimension 2', 'FontSize', 12, 'FontWeight', 'bold');
grid on;
set(gca, 'FontSize', 12, 'GridAlpha', 0.2);

% Enhance legend
leg = legend('Location', 'eastoutside');
title(leg, 'Modulation Scheme');
leg.FontSize = 12;

% Save publication-quality figure
out_file = fullfile(out_dir, 'tSNE_Feature_Clusters.png');
exportgraphics(fig, out_file, 'Resolution', 300);
fprintf('SUCCESS! Saved publication figure as "%s".\n', out_file);