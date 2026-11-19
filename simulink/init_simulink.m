clear; clc;
rng(42, 'twister');

project_root = fileparts(fileparts(mfilename('fullpath')));

% 1. Load or generate 128x128 image
image_filename = fullfile(project_root, 'assets', 'kasane-teto.jpeg');
if exist(image_filename, 'file')
    orig_img = imread(image_filename);
    if size(orig_img, 3) == 3, orig_img = rgb2gray(orig_img); end
    orig_img = imresize(orig_img, [128, 128]);
else
    [X, Y] = meshgrid(1:128, 1:128);
    orig_img = uint8(mod(floor(X/16) + floor(Y/16), 2) * 255);
end

img_bin = dec2bin(orig_img(:), 8);
tx_bits = double(reshape(img_bin.' - '0', [], 1)); % 131072 x 1

% 2. Set Channel & Filter Parameters
sps = 4;                % Samples per symbol (match your Simulink training data)
filter_span = 10;       % Filter span in symbols

scrambler_seq = randi([0 1], length(tx_bits), 1);