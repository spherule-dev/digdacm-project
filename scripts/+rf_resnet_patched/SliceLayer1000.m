classdef SliceLayer1000 < nnet.layer.Layer & nnet.layer.Formattable
    % A custom layer auto-generated while importing an ONNX network.

    %#ok<*PROPLC>
    %#ok<*NBRAK>
    %#ok<*INUSL>
    %#ok<*VARARG>
    properties (Learnable)
    end

    properties (State)
    end

    properties
        Vars
        NumDims
    end


    methods(Static, Hidden)
        % Specify the path to the class that will be used for codegen
        function name = matlabCodegenRedirect(~)
            name = 'rf_resnet_patched.coder.SliceLayer1000';
        end
    end


    methods
        function this = SliceLayer1000(name)
            this.Name = name;
            this.OutputNames = {'slice_1'};
        end

        function [slice_1] = predict(this, rf_signal)
            if isdlarray(rf_signal)
                rf_signal = stripdims(rf_signal);
            end
            rf_signalNumDims = 3;
            rf_signal = rf_resnet_patched.ops.permuteInputVar(rf_signal, [2 1 3], 3);

            [slice_1, slice_1NumDims] = SliceGraph1000(this, rf_signal, rf_signalNumDims, false);
            slice_1 = rf_resnet_patched.ops.permuteOutputVar(slice_1, [2 1 3], 3);

            slice_1 = dlarray(single(slice_1), 'CBT');
        end

        function [slice_1] = forward(this, rf_signal)
            if isdlarray(rf_signal)
                rf_signal = stripdims(rf_signal);
            end
            rf_signalNumDims = 3;
            rf_signal = rf_resnet_patched.ops.permuteInputVar(rf_signal, [2 1 3], 3);

            [slice_1, slice_1NumDims] = SliceGraph1000(this, rf_signal, rf_signalNumDims, true);
            slice_1 = rf_resnet_patched.ops.permuteOutputVar(slice_1, [2 1 3], 3);

            slice_1 = dlarray(single(slice_1), 'CBT');
        end

        function [slice_1, slice_1NumDims1001] = SliceGraph1000(this, rf_signal, rf_signalNumDims, Training)

            % Execute the operators:
            % Slice:
            [Indices, slice_1NumDims] = rf_resnet_patched.ops.prepareSliceArgs(rf_signal, this.Vars.val_6, this.Vars.val_10, this.Vars.val_6, this.Vars.val_6, rf_signalNumDims);
            slice_1 = rf_signal(Indices{:});

            % Set graph output arguments
            slice_1NumDims1001 = slice_1NumDims;

        end

    end

end