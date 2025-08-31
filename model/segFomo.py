# Taken and lightly modified from:
# CUT (https://github.com/taesungp/contrastive-unpaired-translation)

from functools import partial
import torch
from torch import nn, Tensor
from torch.nn import functional as F
import torch.nn as nn
from monai.networks.blocks import UnetOutBlock
from model.UNet import get_actvn_layer, get_norm_layer, Unet

  
class LayerNorm3d(nn.LayerNorm):
    def forward(self, x: Tensor) -> Tensor:
        x = x.permute(0, 2, 3, 4, 1)
        x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        x = x.permute(0, 4, 1, 2, 3)
        return x

class SSF3D(nn.Module):
    def __init__(self, C, num_tasks, init_scale=1.0, init_shift=0.0, std=0.02):
        super().__init__()
        self.num_tasks = num_tasks
        self.C = C

        # global default scale/shift
        self.scale = nn.Parameter(torch.ones(C) * init_scale)
        self.shift = nn.Parameter(torch.ones(C) * init_shift)
        nn.init.normal_(self.scale, mean=init_scale, std=std)
        nn.init.normal_(self.shift, mean=init_shift, std=std)

        # task-specific SSF
        self.ssf_scale = nn.ParameterDict({
            str(t): nn.Parameter(torch.ones(1, C, 1, 1, 1)) for t in range(num_tasks)
        })
        self.ssf_shift = nn.ParameterDict({
            str(t): nn.Parameter(torch.zeros(1, C, 1, 1, 1)) for t in range(num_tasks)
        })
        
        # initialize task-specific params with normal distribution
        for t in range(num_tasks):
            nn.init.normal_(self.ssf_scale[str(t)], mean=init_scale, std=std)
            nn.init.normal_(self.ssf_shift[str(t)], mean=init_shift, std=std)

    def forward(self, x, task_id=None):
        """
        x: [B, C, D, H, W]
        task_id: int or None
            - None: apply global scale/shift
            - int: apply task-specific scale/shift
        """
        if task_id is None:
            return x * self.scale.view(1, -1, 1, 1, 1) + self.shift.view(1, -1, 1, 1, 1)
        else:
            scale = self.ssf_scale[str(task_id)]
            shift = self.ssf_shift[str(task_id)]
            return x * scale + shift


class ConvBlock(nn.Module):
    def __init__(
        self, ndims, input_dim, output_dim, kernel_size, stride, bias,
        padding=0, norm='none', activation='relu', pad_type='zeros', use_ssf=False, num_tasks=1
    ):
        """
        Initialize the ConvBlock with convolution, normalization, and 
        activation layers.

        Parameters are described in the class docstring.
        """
        super(ConvBlock, self).__init__()
        self.use_bias = bias
        self.use_ssf = use_ssf
        assert ndims in [1, 2, 3], 'ndims in 1--3. found: %d' % ndims
        Conv = getattr(nn, 'Conv%dd' % ndims)

        # initialize convolution
        self.conv = Conv(
            input_dim, output_dim, kernel_size, stride, bias=self.use_bias,
            padding=padding, padding_mode=pad_type
        )
        
        if self.use_ssf:
            self.ssf_after_conv = SSF3D(output_dim, num_tasks)


    def forward(self, x, task_id=None):
        x = self.conv(x)
        if self.use_ssf:
            x = self.ssf_after_conv(x, task_id)   # Conv 출력에 SSF
        return x

class NormBlock(nn.Module):
    def __init__(self, ndims, output_dim, norm='batch', use_ssf=False, num_tasks=1):
        super(NormBlock, self).__init__()
        self.use_ssf = use_ssf
        if norm == 'batch':
            Norm = getattr(nn, 'BatchNorm%dd' % ndims)
        elif norm == 'instance':
            Norm = getattr(nn, 'InstanceNorm%dd' % ndims)
        elif norm == 'none':
            Norm = None
        else:
            assert 0, "Unsupported normalization: {}".format(norm)
        
        self.norm = Norm(output_dim)
        if self.use_ssf:
            self.ssf_after_norm = SSF3D(output_dim, num_tasks)
            
    def forward(self, x, task_id=None):
        if self.norm:
            x = self.norm(x)
        if self.use_ssf:
            x = self.ssf_after_norm(x, task_id)
        return x
        
def get_norm_layer(ndims, norm='batch'):
    """
    Get the normalization layer based on the number of dimensions and type of
    normalization.

    Parameters
    ----------
    ndims : int
        The number of dimensions for the normalization layer (1--3).
    norm : str, optional
        The type of normalization to use. 
        Options are 'batch', 'instance', or 'none'. 
        Default is 'batch'.

    Returns
    -------
    Norm : torch.nn.Module or None
        The corresponding PyTorch normalization layer, or None if 'none'.
    """

    if norm == 'batch':
        Norm = getattr(nn, 'BatchNorm%dd' % ndims)
    elif norm == 'instance':
        Norm = getattr(nn, 'InstanceNorm%dd' % ndims)
    elif norm == 'none':
        Norm = None
    else:
        assert 0, "Unsupported normalization: {}".format(norm)
    return Norm




def get_actvn_layer(activation='relu'):
    """
    Get the activation function layer based on the provided activation type.

    Parameters
    ----------
    activation : str, optional
        The type of activation function to use. 
        Options are 'relu', 'lrelu', 'elu',  'prelu', 'selu', 'tanh', or 'none'
        Default is 'relu'.

    Returns
    -------
    Activation : torch.nn.Module or None
        The corresponding PyTorch activation layer, or None if 'none'.
    """

    if activation == 'relu':
        Activation = nn.ReLU(inplace=False)
    elif activation == 'lrelu':
        Activation = nn.LeakyReLU(0.3, inplace=False)
    elif activation == 'elu':
        Activation = nn.ELU()
    elif activation == 'prelu':
        Activation = nn.PReLU()
    elif activation == 'selu':
        Activation = nn.SELU(inplace=False)
    elif activation == 'tanh':
        Activation = nn.Tanh()
    elif activation == 'none':
        Activation = None
    else:
        assert 0, "Unsupported activation: {}".format(activation)
    return Activation


class Unet_encoder(nn.Module):
    """
    U-Net architecture for image-to-image translation.

    This class constructs a U-Net with configurable depth, filter sizes, 
    normalization, and activation layers.

    Parameters
    ----------
    dimension : int
        The number of dimensions (1, 2, or 3) for the input and convolution 
        operations.
    input_nc : int
        Number of channels in the input image.
    output_nc : int
        Number of channels in the output image.
    num_downs : int
        Number of downsampling operations in the U-Net architecture.
        For example, if `num_downs == 7`, an input image of size 128x128 
        becomes 1x1 at the bottleneck.
    ngf : int, optional
        Number of filters in the last convolutional layer, by default 24.
    norm : str, optional
        Type of normalization to use ('batch', 'instance', or 'none'), 
        by default 'batch'.
    final_act : str, optional
        Activation function to apply at the output layer, by default 'none'.
    activation : str, optional
        Activation function to use in hidden layers ('relu', 'lrelu', 
        'elu', etc.), by default 'relu'.
    pad_type : str, optional
        Padding type to use in convolution layers ('reflect', 'zero', etc.), 
        by default 'reflect'.
    doubleconv : bool, optional
        Whether to apply double convolution in each block, default True.
    residual_connection : bool, optional
        Whether to add residual connections within the network, default False.
    pooling : str, optional
        Pooling type to use ('Max' or 'Avg'), by default 'Max'.
    interp : str, optional
        Upsampling method for the decoder ('nearest' or 'trilinear'), 
        by default 'nearest'.
    use_skip_connection : bool, optional
        Whether to use skip connections between corresponding encoder and 
        decoder layers, by default True.

    """

    def __init__(
        self,
        dimension,
        input_nc,
        output_nc,
        num_downs,
        ngf=24,
        norm="batch",
        final_act="none",
        activation="relu",
        pad_type="reflect",
        doubleconv=True,
        residual_connection=False,
        pooling="Max",
        interp="nearest",
        use_skip_connection=True,
        use_ssf=False,
        num_tasks=1
    ):
        """
        Initialize the U-Net model by constructing the architecture from the
        innermost to the outermost layers.

        Parameters are described in the class docstring.
        """
        super(Unet_encoder, self).__init__()
        # Check dims
        ndims = dimension
        assert ndims in [1, 2, 3], 'ndims should be 1--3. found: %d' % ndims
        
        # Decide whether to use bias based on normalization type
        use_bias = norm == 'instance'
        self.use_bias = use_bias
            
        # Get the appropriate convolution and pooling layers for the given dim
        Conv = getattr(nn, 'Conv%dd' % ndims)
        Pool = getattr(nn, '%sPool%dd' % (pooling,ndims))
        # Initialize normalization, activation, and final activation layers
        Norm = get_norm_layer(ndims, norm)
        Activation = get_actvn_layer(activation)
        FinalActivation = get_actvn_layer(final_act)

        self.residual_connection = residual_connection
        self.res_dest = []  # List to track destination layers for residuals
        self.res_source  = []  # List to track source layers for residuals

        # Start creating the model
        model = [
            ConvBlock(ndims=ndims,
                      input_dim=input_nc,
                      output_dim=ngf,
                      kernel_size=3,
                      stride=1,
                      bias=use_bias,
                      padding='same',
                      pad_type=pad_type,
                      use_ssf=use_ssf, num_tasks=num_tasks) if use_ssf else
            Conv(
                input_nc,
                ngf,
                3,
                stride=1,
                bias=use_bias,
                padding='same',
                padding_mode=pad_type,
                # use_ssf=use_ssf, num_tasks=num_tasks
            )
        ]
        self.res_source += [len(model)-1]
        if Norm is not None:
            model += [
                NormBlock(ndims=ndims, output_dim=ngf, norm=norm, use_ssf=use_ssf, num_tasks=num_tasks) if use_ssf else Norm(ngf)
                if use_ssf else
                Norm(ngf)
                ]            
        if Activation is not None:
            model += [Activation]
        self.res_dest += [len(model) - 1]

        # Initialize encoder-related variables
        self.use_skip_connection = use_skip_connection
        self.encoder_idx = []
        in_ngf = ngf
        
        # Create the downsampling (encoder) blocks
        for i in range(num_downs):
            if i == 0:
                mult = 1
            else:
                mult = 2
            model += [
                
                ConvBlock(ndims=ndims,
                      input_dim=in_ngf,
                      output_dim=in_ngf * mult,
                      kernel_size=3,
                      stride=1,
                      bias=use_bias,
                      padding='same',
                      pad_type=pad_type,
                      use_ssf=use_ssf, num_tasks=num_tasks) if use_ssf else 
                Conv(
                    in_ngf, in_ngf * mult, kernel_size=3, stride=1,
                    bias=use_bias, padding='same', padding_mode=pad_type,
                    # use_ssf=use_ssf, num_tasks=num_tasks
                )
            ]
            self.res_source += [len(model) - 1]
            if Norm is not None:
                model += [
                    # Norm(in_ngf * mult)
                    NormBlock(ndims=ndims, output_dim=in_ngf * mult, norm=norm, use_ssf=use_ssf, num_tasks=num_tasks) 
                    if use_ssf else Norm(in_ngf * mult)
                    ]

            if Activation is not None:
                model += [Activation]
            self.res_dest += [len(model) - 1]

            if doubleconv:
                model += [
                    
                    ConvBlock(ndims=ndims,
                      input_dim=in_ngf * mult,
                      output_dim=in_ngf * mult,
                      kernel_size=3,
                      stride=1,
                      bias=use_bias,
                      padding='same',
                      pad_type=pad_type,
                      use_ssf=use_ssf, num_tasks=num_tasks) if use_ssf else
                    Conv(
                        in_ngf * mult, in_ngf * mult, kernel_size=3, stride=1,
                        bias=use_bias, padding='same', padding_mode=pad_type,
                        # use_ssf=use_ssf, num_tasks=num_tasks
                    )
                ]
                self.res_source += [len(model) - 1]
                if Norm is not None:
                    model += [
                        NormBlock(ndims=ndims, output_dim=in_ngf * mult, norm=norm, use_ssf=use_ssf, num_tasks=num_tasks)
                        if use_ssf else
                        Norm(in_ngf * mult)
                        ]
                if Activation is not None:
                    model += [Activation]
                self.res_dest += [len(model) - 1]

            self.encoder_idx += [len(model) - 1]
            model += [Pool(2)]
            in_ngf = in_ngf * mult


        model += [
            
            ConvBlock(ndims=ndims,
                      input_dim=in_ngf,
                      output_dim=in_ngf * 2,
                      kernel_size=3,
                      stride=1,
                      bias=use_bias,
                      padding='same',
                      pad_type=pad_type,
                      use_ssf=use_ssf, num_tasks=num_tasks)
            if use_ssf else
            Conv(
                in_ngf, in_ngf * 2, kernel_size=3, stride=1, bias=use_bias,
                padding='same', padding_mode=pad_type,
                # use_ssf=use_ssf, num_tasks=num_tasks
            )
        ]
        self.res_source += [len(model) - 1]
        if Norm is not None:
            model += [
                NormBlock(ndims=ndims, output_dim=in_ngf * 2, norm=norm, use_ssf=use_ssf, num_tasks=num_tasks)
                if use_ssf else
                Norm(in_ngf * 2)
                ]

        if Activation is not None:
            model += [Activation]
        self.res_dest += [len(model) - 1]

        if doubleconv:
            #self.conv_id += [len(model)]
            model += [
                
                ConvBlock(ndims=ndims,
                      input_dim=in_ngf * 2,
                      output_dim=in_ngf * 2,
                      kernel_size=3,
                      stride=1,
                      bias=use_bias,
                      padding='same',
                      pad_type=pad_type,
                      use_ssf=use_ssf,
                      num_tasks=num_tasks)
                if use_ssf else
                Conv(
                    in_ngf * 2, in_ngf * 2, kernel_size=3, stride=1,
                    bias=use_bias, padding='same', padding_mode=pad_type,
                    # use_ssf=use_ssf
                )
            ]
            self.res_source += [len(model) - 1]
            if Norm is not None:
                model += [
                    NormBlock(ndims=ndims, output_dim=in_ngf * 2, norm=norm, use_ssf=use_ssf,
                              num_tasks=num_tasks)
                    if use_ssf else
                    Norm(in_ngf * 2)
                    ]
    
            if Activation is not None:
                model += [Activation]
            self.res_dest += [len(model) - 1]

        self.model = nn.Sequential(*model)

    def forward(self, input, layers=[], encode_only=False, verbose=False, task_id=0):
        if len(layers) > 0:
            feat = input
            feats = []
            enc_feats = []
            feat_tmp = dict()
            for layer_id, layer in enumerate(self.model):
                if hasattr(layer, "ssf_after_conv") or hasattr(layer, "ssf_after_norm"):
                    feat = layer(feat, task_id=task_id)
                else:
                    feat = layer(feat)
                # print(layer_id, layer)

                if verbose:
                    print(layer_id, layer.__class__.__name__, feat.size())

                if self.residual_connection and layer_id in self.res_source:
                    feat_tmp = feat
                    if verbose:
                        print("Record skip connection input from %d" % layer_id)

                if self.residual_connection and layer_id in self.res_dest:
                    assert feat_tmp.size() == feat.size()
                    feat = feat + 0.1 * feat_tmp
                    if verbose:
                        print("Add skip connection input for %d" % layer_id)

                if self.use_skip_connection:  # use encoder/decoder concat
                    if layer_id in self.encoder_idx:
                        enc_feats.append(feat)
                    if layer_id in self.decoder_idx:
                        feat = torch.cat((enc_feats.pop(), feat), dim=1)

                if layer_id in layers:
                    if verbose:
                        print(
                            "%d: adding the output of %s %d"
                            % (
                                layer_id,
                                layer.__class__.__name__,
                                feat.size(1),
                            ),
                            feat.size(),
                        )
                    feats.append(feat)
                else:
                    if verbose:
                        print(
                            "%d: skipping %s"
                            % (layer_id, layer.__class__.__name__),
                            feat.size(),
                        )
                    pass
                if layer_id == layers[-1] and encode_only:
                    if verbose:
                        print("encoder only return features")
                    return feats  # return intermediate features alone; stop in the last layers

            return feat, feats  # return both output and intermediate features
        else:
            """Standard forward"""
            enc_feats = []
            feat = input
            for layer_id, layer in enumerate(self.model):
                if hasattr(layer, "ssf_after_conv") or hasattr(layer, "ssf_after_norm"):
                    feat = layer(feat, task_id=task_id)
                else:
                    feat = layer(feat)
                if self.residual_connection and layer_id in self.res_source:
                    feat_tmp = feat
                if self.residual_connection and layer_id in self.res_dest:
                    assert feat_tmp.size() == feat.size()
                    feat = feat + 0.1 * feat_tmp
                
                if self.use_skip_connection:
                    if layer_id in self.encoder_idx:
                        enc_feats.append(feat)
            return feat, enc_feats  # return both output and intermediate features

class Unet_decoder(nn.Module):
    """
    U-Net architecture for image-to-image translation.

    This class constructs a U-Net with configurable depth, filter sizes, 
    normalization, and activation layers.

    Parameters
    ----------
    dimension : int
        The number of dimensions (1, 2, or 3) for the input and convolution 
        operations.
    input_nc : int
        Number of channels in the input image.
    output_nc : int
        Number of channels in the output image.
    num_downs : int
        Number of downsampling operations in the U-Net architecture.
        For example, if `num_downs == 7`, an input image of size 128x128 
        becomes 1x1 at the bottleneck.
    ngf : int, optional
        Number of filters in the last convolutional layer, by default 24.
    norm : str, optional
        Type of normalization to use ('batch', 'instance', or 'none'), 
        by default 'batch'.
    final_act : str, optional
        Activation function to apply at the output layer, by default 'none'.
    activation : str, optional
        Activation function to use in hidden layers ('relu', 'lrelu', 
        'elu', etc.), by default 'relu'.
    pad_type : str, optional
        Padding type to use in convolution layers ('reflect', 'zero', etc.), 
        by default 'reflect'.
    doubleconv : bool, optional
        Whether to apply double convolution in each block, default True.
    residual_connection : bool, optional
        Whether to add residual connections within the network, default False.
    pooling : str, optional
        Pooling type to use ('Max' or 'Avg'), by default 'Max'.
    interp : str, optional
        Upsampling method for the decoder ('nearest' or 'trilinear'), 
        by default 'nearest'.
    use_skip_connection : bool, optional
        Whether to use skip connections between corresponding encoder and 
        decoder layers, by default True.

    """

    def __init__(
        self,
        dimension,
        input_nc,
        output_nc,
        num_downs,
        ngf=24,
        norm="batch",
        final_act="none",
        activation="relu",
        pad_type="reflect",
        doubleconv=True,
        residual_connection=False,
        pooling="Max",
        interp="nearest",
        use_skip_connection=True,
        use_ssf = False
    ):
        """
        Initialize the U-Net model by constructing the architecture from the
        innermost to the outermost layers.

        Parameters are described in the class docstring.
        """
        super(Unet_decoder, self).__init__()
        # Check dims
        ndims = dimension
        assert ndims in [1, 2, 3], 'ndims should be 1--3. found: %d' % ndims
        
        # Decide whether to use bias based on normalization type
        use_bias = norm == 'instance'
        self.use_bias = use_bias

        # Get the appropriate convolution and pooling layers for the given dim
        Conv = getattr(nn, 'Conv%dd' % ndims)
        Pool = getattr(nn, '%sPool%dd' % (pooling,ndims))

        # Initialize normalization, activation, and final activation layers
        Norm = get_norm_layer(ndims, norm)
        Activation = get_actvn_layer(activation)
        FinalActivation = get_actvn_layer(final_act)

        self.residual_connection = residual_connection
        self.res_dest = []  # List to track destination layers for residuals
        self.res_source  = []  # List to track source layers for residuals

        # Start creating the model
        model = [

        ]

        # Initialize encoder-related variables
        self.use_skip_connection = use_skip_connection

        # Create the upsampling (decoder) blocks
        self.decoder_idx = []
        mult = 2 ** (num_downs)
        for i in range(num_downs):
            self.decoder_idx += [len(model)]
            model += [nn.Upsample(scale_factor=2, mode=interp)]
            if self.use_skip_connection:  # concatenate encoder/decoder feature
                m = mult + mult // 2
            else:
                m = mult
            model += [
                ConvBlock(ndims=3, input_dim=ngf*m, output_dim=ngf * (mult // 2),
                          kernel_size=3, stride=1, bias=use_bias,
                          padding='same', pad_type=pad_type, use_ssf=use_ssf
                ) if use_ssf else Conv(
                    ngf * m, ngf * (mult // 2), kernel_size=3, stride=1,
                    bias=use_bias, padding='same', padding_mode=pad_type,
                )
            ]
            self.res_source += [len(model) - 1]
            if Norm is not None:
                model += [
                    NormBlock(ndims=ndims, output_dim=ngf*(mult//2),
                              norm=norm, use_ssf=use_ssf) if use_ssf else 
                    Norm(ngf * (mult // 2))]
            if Activation is not None:
                model += [Activation]
            self.res_dest += [len(model) - 1]

            if doubleconv:
                model += [
                    ConvBlock(ndims=3, input_dim=ngf*(mult//2), output_dim=ngf * (mult // 2),
                          kernel_size=3, stride=1, bias=use_bias,
                          padding='same', pad_type=pad_type, use_ssf=use_ssf
                ) if use_ssf else Conv(
                        ngf * (mult // 2),
                        ngf * (mult // 2),
                        kernel_size=3,
                        stride=1,
                        bias=use_bias,
                        padding='same',
                        padding_mode=pad_type,
                    )
                ]
                self.res_source += [len(model) - 1]
                if Norm is not None:
                    model += [
                        NormBlock(ndims=ndims, output_dim=ngf*(mult//2),
                              norm=norm, use_ssf=use_ssf) if use_ssf else 
                        Norm(ngf * (mult // 2))]
   
                if Activation is not None:
                    model += [Activation]
                self.res_dest += [len(model) - 1]

            mult = mult // 2

        print('Decoder skip connect id', self.decoder_idx)

        Conv = getattr(nn, 'Conv%dd' % ndims)
        # final conv w/o normalization layer
        model += [
            ConvBlock(ndims=3, input_dim=ngf*(mult//2), output_dim=ngf * (mult // 2),
                          kernel_size=3, stride=1, bias=use_bias,
                          padding='same', pad_type=pad_type, use_ssf=use_ssf
                ) if use_ssf else Conv(
                ngf * mult,
                output_nc,
                kernel_size=3,
                stride=1,
                bias=use_bias,
                padding='same',
                padding_mode=pad_type,
            )
        ]
        if FinalActivation is not None:
            model += [FinalActivation]
        self.model = nn.Sequential(*model)

    def forward(self, input, enc_feats=[]):
        """Standard forward"""
        assert len(enc_feats) > 0, "Encoder features must be provided for decoder"
        feat = input
        for layer_id, layer in enumerate(self.model):
            # print(layer_id, layer.__class__.__name__, self.res_source, self.res_dest)
            feat = layer(feat)
            if self.residual_connection and layer_id in self.res_source:
                feat_tmp = feat
            if self.residual_connection and layer_id in self.res_dest:
                assert feat_tmp.size() == feat.size()
                feat = feat + 0.1 * feat_tmp
            
            if self.use_skip_connection:
                if layer_id in self.decoder_idx:
                    feat = torch.cat((enc_feats.pop(), feat), dim=1)
        return feat
    
    
class GeM3D(nn.Module):
    def __init__(self, p=3.0, eps=1e-6, output_size=(1,1,1)):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)   # learnable p
        self.eps = eps
        self.output_size = output_size             # (1,1,1) for global pooling

    def forward(self, x, output_size=None):
        # x: [B, C, D, H, W]
        if output_size is None:
            output_size = self.output_size
        return self.gem3d(x, self.p, self.eps, output_size)

    @staticmethod
    def gem3d(x, p, eps, output_size):
        x = x.clamp(min=eps).pow(p)
        # AdaptiveAvgPool3d으로 원하는 크기까지 평균
        x = F.adaptive_avg_pool3d(x, output_size)
        x = x.pow(1.0 / p)
        return x

    def __repr__(self):
        p_val = self.p.data.tolist()[0] if self.p.requires_grad else float(self.p)
        return f"{self.__class__.__name__}(p={p_val:.4f}, eps={self.eps}, output_size={self.output_size})"
    

def init_ssf_scale_shift(dim):
    scale = nn.Parameter(torch.ones(dim))
    shift = nn.Parameter(torch.zeros(dim))

    nn.init.normal_(scale, mean=1, std=.02)
    nn.init.normal_(shift, std=.02)

    return scale, shift


def ssf_ada(x, scale, shift):
    assert scale.shape == shift.shape
    if x.shape[-1] == scale.shape[0]:
        return x * scale + shift
    elif x.shape[1] == scale.shape[0]:
        return x * scale.view(1, -1, 1, 1) + shift.view(1, -1, 1, 1)
    else:
        raise ValueError('the input tensor shape does not match the shape of the scale factor.')
    
class multimodal_mixer(nn.Module):
    """
    Multimodal mixer that combines features from different modalities.

    This class extends the U-Net architecture and allows for mixing features
    from multiple modalities.

    Parameters
    ----------
    Same as Unet, but with additional functionality for multimodal mixing.
    """
    def __init__(self, num_modality, num_channels, num_groups):
        assert num_modality > 0 and num_channels, "Number of modalities must be greater than 0"
        self.num_modality = num_modality
        super(multimodal_mixer, self).__init__()
        
        self.mixer = nn.Sequential(
            nn.Conv3d(num_modality * num_channels, num_channels,
                      kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(num_groups, num_channels),
            nn.ReLU(inplace=True)
        )
        # nn.Sequential(nn.Conv3d(in_channels= 2 * ngf * (2 ** num_downs), out_channels=ngf * (2 ** num_downs), kernel_size=3, stride=1, padding=1, bias=False),
        #                                nn.GroupNorm(num_groups=ngf, num_channels=ngf * (2**num_downs)),
        #                                nn.ReLU())
    def forward(self, input):
        return self.mixer(input)


        
class Unet_mixer_seg(nn.Module):
    def __init__(        
        self,
        dimension,
        input_nc,
        output_nc,
        num_downs,
        ngf=24,
        num_modality=3, # flair, dwi (t2s, swi)
        norm="batch",
        final_act="none",
        activation="relu",
        pad_type="reflect",
        doubleconv=True,
        residual_connection=False,
        pooling="Max",
        interp="nearest",
        use_skip_connection=True
        ):
        super(Unet_mixer_seg, self).__init__()
        self.num_modality = num_modality
        self.ngf = ngf
        # from monai.networks.nets import unet
        
        self.encoder = Unet_encoder(
            dimension=dimension,
            input_nc=input_nc,
            output_nc=output_nc,
            num_downs=num_downs,
            ngf=ngf)
        
        self.decoder = Unet_decoder(
            dimension=dimension,
            input_nc=input_nc,
            output_nc=output_nc,
            num_downs=num_downs,
            ngf=ngf)
        
        
        

        self.seg_head = UnetOutBlock(
            spatial_dims=3,
            in_channels=16,
            out_channels=2,
        )

        
        # seperately mix
        self.dwi_mixer = multimodal_mixer(num_modality=2, num_channels=ngf * (2 ** num_downs), num_groups=ngf)
        self.add_mixer = multimodal_mixer(num_modality=2, num_channels=ngf * (2 ** num_downs), num_groups=ngf)
        self.both_mixer= multimodal_mixer(num_modality=2, num_channels=ngf * (2 ** num_downs), num_groups=ngf)
        # for i in range(num_downs+1):
        #     self.skip_mixers.append(
        #         multimodal_mixer(
        #             num_modality=num_modality,  # Assuming two modalities for mixing
        #             num_channels=ngf * (2 ** i)  # Number of channels at each level
        #         )
        #     )
        
        # Init head weights
        for m in self.seg_head.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    
    def extract_enc_features(self, input_image):
        
        feat, enc_feats = self.encoder(input_image)
        return feat, enc_feats
        
        
    def semantic_mixer(self, input_image:torch.Tensor):
        B, C, D, H, W = input_image.shape
        
        flair, dwi, add = input_image.chunk(3, dim=1)
        # for enc_feat in enc_feats: # [256, 8^3], [[16, 128^3], [32, 64^3], [64, 32^3], [128, 16^3]]
        flair_enc, flair_features = self.extract_enc_features(flair)
        dwi_enc, dwi_features = self.extract_enc_features(dwi)
        add_enc, add_features = self.extract_enc_features(add) # here add means additional such as t2s and swi
        

        mixed_dwi = self.dwi_mixer(torch.concat([flair_enc,dwi_enc], dim=1))
        # mixed_dwi += dwi_enc
        
        mixed_add = self.add_mixer(torch.concat([flair_enc,add_enc], dim=1))
        # mixed_add += add_enc
        
        mixed_both = self.both_mixer(torch.concat([mixed_dwi,mixed_add], dim=1))
        # mixed_both += flair_enc
        
        dec_out = self.decoder(mixed_both, flair_features) # flair_features for skip connections 
        pred = self.seg_head(dec_out)
        return pred

    def forward(self, input):
        return self.semantic_mixer(input)
    
    
    def load_weight_from_state_dict(self, path, offset=37):
        """
        Load weights from a state dictionary into the encoder and decoder.

        Parameters
        ----------
        state_dict : dict
            The state dictionary containing the model weights.
        """
        trained_unet_state_dict = torch.load(path, weights_only=True)
        encoder_state_dict = {k: v for k, v in trained_unet_state_dict.items() if 'model' in k and int(k.split('.')[2]) < offset }
        encoder_state_dict = {k.replace('module.', ''): v for k, v in encoder_state_dict.items()}

        decoder_state_dict = {k: v for k, v in trained_unet_state_dict.items() if 'model' in k and int(k.split('.')[2]) > offset }
        decoder_state_dict = {k.replace('module.', ''): v for k, v in decoder_state_dict.items()}
        
        new_dec_d = {}
        for k, v in decoder_state_dict.items():
            prefix, idx, *postfix = k.split('.')
            
            new_idx = str(int(idx)-offset)
            new_k = '.'.join([prefix, new_idx, *postfix])
            new_dec_d[new_k] = v

        # if self.use_ssf:
        #     new_enc_d = {}
        #     for k, v in encoder_state_dict.items():
        #         prefix, idx, *postfix = k.split('.')
                
        #         if int(idx) in [0, 3, 6, 10, 13, 17, 20, 24, 27, 31, 34]: # Conv index
        #             new_k = '.'.join([prefix, idx, 'conv', *postfix])
        #         elif int(idx) in [1, 4, 7, 11, 14, 18, 21, 25, 28, 32, 35]: # Norm index
        #             new_k = '.'.join([prefix, idx, 'norm', *postfix])
        #         else:
        #             new_k = k
        #         new_enc_d[new_k] = v
        #     self.encoder.load_state_dict(new_enc_d, strict=False)
        # else:
        self.encoder.load_state_dict(encoder_state_dict, strict=True)
            
        self.decoder.load_state_dict(new_dec_d, strict=True) # since 
        
        for m in self.encoder.modules(): # frozen trained encoder weight
            if isinstance(m, nn.Module):
                m.train()
                for param in m.parameters():
                    param.requires_grad = True
                    
        for m in self.decoder.modules(): # frozen trained encoder weight
            if isinstance(m, nn.Module):
                m.train()
                for param in m.parameters():
                    param.requires_grad = True
                    
                    
class Unet_mixer2(nn.Module):
    def __init__(        
        self,
        dimension,
        input_nc,
        output_nc,
        num_downs,
        ngf=24,
        num_modality=3, # flair, dwi (t2s, swi)
        norm="batch",
        final_act="none",
        activation="relu",
        pad_type="reflect",
        doubleconv=True,
        residual_connection=False,
        pooling="Max",
        interp="nearest",
        use_skip_connection=True
        ):
        super(Unet_mixer2, self).__init__()
        self.num_modality = num_modality
        self.ngf = ngf
        # from monai.networks.nets import unet
        
        self.encoder = Unet_encoder(
            dimension=dimension,
            input_nc=input_nc,
            output_nc=output_nc,
            num_downs=num_downs,
            ngf=ngf)
        
        self.decoder = Unet_decoder(
            dimension=dimension,
            input_nc=input_nc,
            output_nc=output_nc,
            num_downs=num_downs,
            ngf=ngf)
        
        
        

        self.seg_head = UnetOutBlock(
            spatial_dims=3,
            in_channels=16,
            out_channels=2,
        )

        
        # seperately mix
        self.dwi_mixer5  = multimodal_mixer(num_modality=2, num_channels=ngf * (2 ** num_downs), num_groups=ngf)
        self.add_mixer5  = multimodal_mixer(num_modality=2, num_channels=ngf * (2 ** num_downs), num_groups=ngf)
        self.both_mixer5 = multimodal_mixer(num_modality=2, num_channels=ngf * (2 ** num_downs), num_groups=ngf)
        
        self.dwi_mixer4  = multimodal_mixer(num_modality=2, num_channels=ngf * (2 ** (num_downs-1)), num_groups=ngf)
        self.add_mixer4  = multimodal_mixer(num_modality=2, num_channels=ngf * (2 ** (num_downs-1)), num_groups=ngf)
        self.both_mixer4 = multimodal_mixer(num_modality=2, num_channels=ngf * (2 ** (num_downs-1)), num_groups=ngf)
        # for i in range(num_downs+1):
        #     self.skip_mixers.append(
        #         multimodal_mixer(
        #             num_modality=num_modality,  # Assuming two modalities for mixing
        #             num_channels=ngf * (2 ** i)  # Number of channels at each level
        #         )
        #     )
        
        # Init head weights
        for m in self.seg_head.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    
    def extract_enc_features(self, input_image):
        
        feat, enc_feats = self.encoder(input_image)
        return feat, enc_feats
        
        
    def semantic_mixer(self, input_image:torch.Tensor):
        B, C, D, H, W = input_image.shape
        
        flair, dwi, add = input_image.chunk(3, dim=1)
        # for enc_feat in enc_feats: # [256, 8^3], [[16, 128^3], [32, 64^3], [64, 32^3], [128, 16^3]]
        flair_enc, flair_features = self.extract_enc_features(flair)
        dwi_enc, dwi_features = self.extract_enc_features(dwi)
        add_enc, add_features = self.extract_enc_features(add) # here add means additional such as t2s and swi
        

        mixed_dwi5 = self.dwi_mixer5(torch.concat([flair_enc,dwi_enc], dim=1))
        mixed_add5 = self.add_mixer5(torch.concat([flair_enc,add_enc], dim=1))
        mixed_both5 = self.both_mixer5(torch.concat([mixed_dwi5,mixed_add5], dim=1))
        mixed_both5 = flair_enc + mixed_both5
        
        mixed_dwi4 = self.dwi_mixer4(torch.concat([flair_features[-1],dwi_features[-1]], dim=1))
        # mixed_dwi += dwi_enc
        mixed_add4 = self.add_mixer4(torch.concat([flair_features[-1],add_features[-1]], dim=1))
        # mixed_add += add_enc
        mixed_both4 = self.both_mixer4(torch.concat([mixed_dwi4,mixed_add4], dim=1))
        mixed_both4 = flair_features[-1] + mixed_both4
        flair_features[-1] = mixed_both4
        
        dec_out = self.decoder(mixed_both5, flair_features) # flair_features for skip connections 
        pred = self.seg_head(dec_out)
        return pred

    def forward(self, input):
        return self.semantic_mixer(input)
    
    
    def load_weight_from_state_dict(self, path, offset=37):
        """
        Load weights from a state dictionary into the encoder and decoder.

        Parameters
        ----------
        state_dict : dict
            The state dictionary containing the model weights.
        """
        trained_unet_state_dict = torch.load(path, weights_only=True)
        encoder_state_dict = {k: v for k, v in trained_unet_state_dict.items() if 'model' in k and int(k.split('.')[2]) < offset }
        encoder_state_dict = {k.replace('module.', ''): v for k, v in encoder_state_dict.items()}

        decoder_state_dict = {k: v for k, v in trained_unet_state_dict.items() if 'model' in k and int(k.split('.')[2]) > offset }
        decoder_state_dict = {k.replace('module.', ''): v for k, v in decoder_state_dict.items()}
        
        new_dec_d = {}
        for k, v in decoder_state_dict.items():
            prefix, idx, *postfix = k.split('.')
            
            new_idx = str(int(idx)-offset)
            new_k = '.'.join([prefix, new_idx, *postfix])
            new_dec_d[new_k] = v

        # if self.use_ssf:
        #     new_enc_d = {}
        #     for k, v in encoder_state_dict.items():
        #         prefix, idx, *postfix = k.split('.')
                
        #         if int(idx) in [0, 3, 6, 10, 13, 17, 20, 24, 27, 31, 34]: # Conv index
        #             new_k = '.'.join([prefix, idx, 'conv', *postfix])
        #         elif int(idx) in [1, 4, 7, 11, 14, 18, 21, 25, 28, 32, 35]: # Norm index
        #             new_k = '.'.join([prefix, idx, 'norm', *postfix])
        #         else:
        #             new_k = k
        #         new_enc_d[new_k] = v
        #     self.encoder.load_state_dict(new_enc_d, strict=False)
        # else:
        self.encoder.load_state_dict(encoder_state_dict, strict=True)
            
        self.decoder.load_state_dict(new_dec_d, strict=True) # since 
        
        for m in self.encoder.modules(): # frozen trained encoder weight
            if isinstance(m, nn.Module):
                m.train()
                for param in m.parameters():
                    param.requires_grad = True
                    
        for m in self.decoder.modules(): # frozen trained encoder weight
            if isinstance(m, nn.Module):
                m.train()
                for param in m.parameters():
                    param.requires_grad = True
                    


class Unet_mixer3(nn.Module):
    def __init__(        
        self,
        dimension,
        input_nc,
        output_nc,
        num_downs,
        ngf=24,
        num_modality=3, # flair, dwi (t2s, swi)
        norm="batch",
        final_act="none",
        activation="relu",
        pad_type="reflect",
        doubleconv=True,
        residual_connection=False,
        pooling="Max",
        interp="nearest",
        use_skip_connection=True
        ):
        super(Unet_mixer3, self).__init__()
        self.num_modality = num_modality
        self.ngf = ngf
        # from monai.networks.nets import unet
        
        self.encoder = Unet_encoder(
            dimension=dimension,
            input_nc=input_nc,
            output_nc=output_nc,
            num_downs=num_downs,
            ngf=ngf)
        
        self.decoder = Unet_decoder(
            dimension=dimension,
            input_nc=input_nc,
            output_nc=output_nc,
            num_downs=num_downs,
            ngf=ngf)
        
        
        

        self.seg_head = UnetOutBlock(
            spatial_dims=3,
            in_channels=16,
            out_channels=2,
        )

        
        # seperately mix
        self.dwi_mixer5  = multimodal_mixer(num_modality=2, num_channels=ngf * (2 ** num_downs), num_groups=ngf)
        self.add_mixer5  = multimodal_mixer(num_modality=2, num_channels=ngf * (2 ** num_downs), num_groups=ngf)
        self.both_mixer5 = multimodal_mixer(num_modality=2, num_channels=ngf * (2 ** num_downs), num_groups=ngf)
        
        self.dwi_mixer4  = multimodal_mixer(num_modality=2, num_channels=ngf * (2 ** (num_downs-1)), num_groups=ngf)
        self.add_mixer4  = multimodal_mixer(num_modality=2, num_channels=ngf * (2 ** (num_downs-1)), num_groups=ngf)
        self.both_mixer4 = multimodal_mixer(num_modality=2, num_channels=ngf * (2 ** (num_downs-1)), num_groups=ngf)
        
        self.dwi_mixer3  = multimodal_mixer(num_modality=2, num_channels=ngf * (2 ** (num_downs-2)), num_groups=ngf)
        self.add_mixer3  = multimodal_mixer(num_modality=2, num_channels=ngf * (2 ** (num_downs-2)), num_groups=ngf)
        self.both_mixer3 = multimodal_mixer(num_modality=2, num_channels=ngf * (2 ** (num_downs-2)), num_groups=ngf)
        # for i in range(num_downs+1):
        #     self.skip_mixers.append(
        #         multimodal_mixer(
        #             num_modality=num_modality,  # Assuming two modalities for mixing
        #             num_channels=ngf * (2 ** i)  # Number of channels at each level
        #         )
        #     )
        
        # Init head weights
        for m in self.seg_head.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    
    def extract_enc_features(self, input_image):
        
        feat, enc_feats = self.encoder(input_image)
        return feat, enc_feats
        
        
    def semantic_mixer(self, input_image:torch.Tensor):
        B, C, D, H, W = input_image.shape
        
        flair, dwi, add = input_image.chunk(3, dim=1)
        # for enc_feat in enc_feats: # [256, 8^3], [[16, 128^3], [32, 64^3], [64, 32^3], [128, 16^3]]
        flair_enc, flair_features = self.extract_enc_features(flair)
        dwi_enc, dwi_features = self.extract_enc_features(dwi)
        add_enc, add_features = self.extract_enc_features(add) # here add means additional such as t2s and swi
        

        mixed_dwi5 = self.dwi_mixer5(torch.concat([flair_enc,dwi_enc], dim=1))
        # mixed_dwi += dwi_enc
        mixed_add5 = self.add_mixer5(torch.concat([flair_enc,add_enc], dim=1))
        # mixed_add += add_enc
        mixed_both5 = self.both_mixer5(torch.concat([mixed_dwi5,mixed_add5], dim=1))
        # mixed_both += flair_enc
        
        mixed_dwi4 = self.dwi_mixer4(torch.concat([flair_features[-1],dwi_features[-1]], dim=1))
        # mixed_dwi += dwi_enc
        mixed_add4 = self.add_mixer4(torch.concat([flair_features[-1],add_features[-1]], dim=1))
        # mixed_add += add_enc
        mixed_both4 = self.both_mixer4(torch.concat([mixed_dwi4,mixed_add4], dim=1))
        # mixed_both += flair_enc
        flair_features[-1] = mixed_both4
        
        mixed_dwi3 = self.dwi_mixer3(torch.concat([flair_features[-2],dwi_features[-2]], dim=1))
        # mixed_dwi += dwi_enc
        mixed_add3 = self.add_mixer3(torch.concat([flair_features[-2],add_features[-2]], dim=1))
        # mixed_add += add_enc
        mixed_both3 = self.both_mixer3(torch.concat([mixed_dwi3,mixed_add3], dim=1))
        # mixed_both += flair_enc
        flair_features[-2] = mixed_both3
        
        dec_out = self.decoder(mixed_both5, flair_features) # flair_features for skip connections 
        pred = self.seg_head(dec_out)
        return pred

    def forward(self, input):
        return self.semantic_mixer(input)
    
    
    def load_weight_from_state_dict(self, path, offset=37):
        """
        Load weights from a state dictionary into the encoder and decoder.

        Parameters
        ----------
        state_dict : dict
            The state dictionary containing the model weights.
        """
        trained_unet_state_dict = torch.load(path, weights_only=True)
        encoder_state_dict = {k: v for k, v in trained_unet_state_dict.items() if 'model' in k and int(k.split('.')[2]) < offset }
        encoder_state_dict = {k.replace('module.', ''): v for k, v in encoder_state_dict.items()}

        decoder_state_dict = {k: v for k, v in trained_unet_state_dict.items() if 'model' in k and int(k.split('.')[2]) > offset }
        decoder_state_dict = {k.replace('module.', ''): v for k, v in decoder_state_dict.items()}
        
        new_dec_d = {}
        for k, v in decoder_state_dict.items():
            prefix, idx, *postfix = k.split('.')
            
            new_idx = str(int(idx)-offset)
            new_k = '.'.join([prefix, new_idx, *postfix])
            new_dec_d[new_k] = v

        # if self.use_ssf:
        #     new_enc_d = {}
        #     for k, v in encoder_state_dict.items():
        #         prefix, idx, *postfix = k.split('.')
                
        #         if int(idx) in [0, 3, 6, 10, 13, 17, 20, 24, 27, 31, 34]: # Conv index
        #             new_k = '.'.join([prefix, idx, 'conv', *postfix])
        #         elif int(idx) in [1, 4, 7, 11, 14, 18, 21, 25, 28, 32, 35]: # Norm index
        #             new_k = '.'.join([prefix, idx, 'norm', *postfix])
        #         else:
        #             new_k = k
        #         new_enc_d[new_k] = v
        #     self.encoder.load_state_dict(new_enc_d, strict=False)
        # else:
        self.encoder.load_state_dict(encoder_state_dict, strict=True)
            
        self.decoder.load_state_dict(new_dec_d, strict=True) # since 
        
        for m in self.encoder.modules(): # frozen trained encoder weight
            if isinstance(m, nn.Module):
                m.train()
                for param in m.parameters():
                    param.requires_grad = True
                    
        for m in self.decoder.modules(): # frozen trained encoder weight
            if isinstance(m, nn.Module):
                m.train()
                for param in m.parameters():
                    param.requires_grad = True
    

