# Taken and lightly modified from:
# CUT (https://github.com/taesungp/contrastive-unpaired-translation)

from functools import partial
import torch
from torch import nn, Tensor
from torch.nn import functional as F
import torch.nn as nn
from monai.networks.blocks import UnetOutBlock

  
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
    def __init__(self, num_modality, num_channels):
        assert num_modality > 0 and num_channels, "Number of modalities must be greater than 0"
        self.num_modality = num_modality
        super(multimodal_mixer, self).__init__()
        
        self.mixer = nn.Sequential(
            nn.Conv3d(num_modality * num_channels, num_channels,
                      kernel_size=1, stride=1, padding=0, bias=False),
            # nn.GroupNorm(num_channels // 4, num_channels),
            # nn.ReLU(inplace=True)
        )
        

    def forward(self, input):
        return self.mixer(input)
    
    
class Unet_mixer_classifier(nn.Module):
    def __init__(        
        self,
        dimension,
        input_nc,
        output_nc,
        num_downs,
        ngf=24,
        num_modality=2,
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
        super(Unet_mixer_classifier, self).__init__()
        self.num_modality = num_modality
        self.ngf = ngf
        
        self.encoder = Unet_encoder(
            dimension=dimension,
            input_nc=input_nc,
            output_nc=output_nc,
            num_downs=num_downs,
            ngf=ngf)
        
        self.skip_mixers = nn.ModuleList()
        for i in range(num_downs+1):
            self.skip_mixers.append(
                multimodal_mixer(
                    num_modality=num_modality,  # Assuming two modalities for mixing
                    num_channels=ngf * (2 ** i)  # Number of channels at each level
                )
            )
            
        # self.pool = nn.AdaptiveAvgPool3d(1)
        # self.pool = nn.AdaptiveMaxPool3d(1)
        self.pool = GeM3D()
        norm_layer = partial(LayerNorm3d, eps=1e-6)
        self.classifier = nn.Sequential(
            norm_layer(ngf*(1+2+4+8+16)), 
            nn.Flatten(1),
            nn.Dropout1d(p=0.3),
            nn.Linear(ngf*(1+2+4+8+16), 2)
        )
        # self.classifier = nn.Sequential(
        #     norm_layer(ngf*(16)), 
        #     nn.Flatten(1),
        #     nn.Dropout1d(p=0.3),
        #     nn.Linear(ngf*(16), 2)
        # )
        
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.Linear)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
                    
        # for m in self.encoder.modules(): # frozen trained encoder weight
        #     if isinstance(m, nn.Module):
        #         m.eval()
        #         for param in m.parameters():
        #             param.requires_grad = False
        
    def load_weight_from_state_dict(self, path, offset=36):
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
        self.encoder.load_state_dict(encoder_state_dict, strict=False)
    
    @torch.no_grad()
    def extract_enc_features(self, input_image):
        
        feat, enc_feats = self.encoder(input_image)
        return feat, enc_feats
        
        
    def forward(self, input, layers=[], encode_only=False, verbose=False):
        """
        Forward pass through the U-Net mixer.

        Parameters
        ----------
        input : torch.Tensor
            Input tensor to the U-Net.
        layers : list, optional
            List of layer indices to return outputs from, by default [].
        encode_only : bool, optional
            If True, only return features from the encoder, by default False.
        verbose : bool, optional
            If True, print detailed information about each layer, by default False.

        Returns
        -------
        torch.Tensor or list of torch.Tensor
            Output tensor or list of tensors from specified layers.
        """
        B, C, D, H, W = input.shape
        assert C == self.num_modality, f"Input channels {C} must match number of modalities {self.num_modality}"
        
        stage1_outputs = []
        stage2_outputs = []
        stage3_outputs = []
        stage4_outputs = []
        enc_outputs = []
        
        for iter in range(self.num_modality):
            # Process each modality separately
            input_modality = input[:, iter:iter+1, :, :, :]
            feat, enc_feats = self.encoder(input_modality, layers=layers, encode_only=encode_only, verbose=verbose)
            stage1_outputs.append(enc_feats[0])
            stage2_outputs.append(enc_feats[1])
            stage3_outputs.append(enc_feats[2])
            stage4_outputs.append(enc_feats[3])
            enc_outputs.append(feat)
            
        stage1_outputs = torch.concat(stage1_outputs, dim=1) # channel dim
        stage2_outputs = torch.concat(stage2_outputs, dim=1) # channel dim
        stage3_outputs = torch.concat(stage3_outputs, dim=1) # channel dim
        stage4_outputs = torch.concat(stage4_outputs, dim=1) # channel dim
        enc_outputs = torch.concat(enc_outputs, dim=1) # channel dim
        
        # print("Encoder output shape:", feat.shape)
        # for enc_feat in enc_feats: # [256, 8^3], [[16, 128^3], [32, 64^3], [64, 32^3], [128, 16^3]]
        #         print("Encoder feature shape:", enc_feat.shape)
        mixed_stage1 = self.skip_mixers[0](stage1_outputs)
        mixed_stage2 = self.skip_mixers[1](stage2_outputs)
        mixed_stage3 = self.skip_mixers[2](stage3_outputs)
        mixed_stage4 = self.skip_mixers[3](stage4_outputs)
        mixed_encout = self.skip_mixers[4](enc_outputs)
        
        target_size = mixed_encout.shape[-3:]
        mixed_stage1 = F.interpolate(mixed_stage1, size=target_size, mode='trilinear', align_corners=False)
        mixed_stage2 = F.interpolate(mixed_stage2, size=target_size, mode='trilinear', align_corners=False)
        mixed_stage3 = F.interpolate(mixed_stage3, size=target_size, mode='trilinear', align_corners=False)
        mixed_stage4 = F.interpolate(mixed_stage4, size=target_size, mode='trilinear', align_corners=False)
        # print(mixed_encout.shape, mixed_stage1.shape, mixed_stage2.shape, mixed_stage3.shape, mixed_stage4.shape)
        enc_out = torch.concat([mixed_encout, mixed_stage1, mixed_stage2, mixed_stage3, mixed_stage4], dim=1)
        enc_out = self.pool(enc_out)
        # enc_out = self.pool(mixed_encout)
        pred = self.classifier(enc_out)
        
        return pred

    
class Unet_mixer_classifier(nn.Module):
    def __init__(        
        self,
        dimension,
        input_nc,
        output_nc,
        num_downs,
        ngf=24,
        num_modality=2,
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
        super(Unet_mixer_classifier, self).__init__()
        self.num_modality = num_modality
        self.ngf = ngf
        
        self.encoder = Unet_encoder(
            dimension=dimension,
            input_nc=input_nc,
            output_nc=output_nc,
            num_downs=num_downs,
            ngf=ngf)
        
        self.skip_mixers = nn.ModuleList()
        for i in range(num_downs+1):
            self.skip_mixers.append(
                multimodal_mixer(
                    num_modality=num_modality,  # Assuming two modalities for mixing
                    num_channels=ngf * (2 ** i)  # Number of channels at each level
                )
            )
            
        # self.pool = nn.AdaptiveAvgPool3d(1)
        # self.pool = nn.AdaptiveMaxPool3d(1)
        self.pool = GeM3D()
        norm_layer = partial(LayerNorm3d, eps=1e-6)
        self.classifier = nn.Sequential(
            norm_layer(ngf*(1+2+4+8+16)), 
            nn.Flatten(1),
            nn.Dropout1d(p=0.3),
            nn.Linear(ngf*(1+2+4+8+16), 2)
        )
        # self.classifier = nn.Sequential(
        #     norm_layer(ngf*(16)), 
        #     nn.Flatten(1),
        #     nn.Dropout1d(p=0.3),
        #     nn.Linear(ngf*(16), 2)
        # )
        
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.Linear)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
                    
        # for m in self.encoder.modules(): # frozen trained encoder weight
        #     if isinstance(m, nn.Module):
        #         m.eval()
        #         for param in m.parameters():
        #             param.requires_grad = False
        
    def load_weight_from_state_dict(self, path, offset=36):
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
        self.encoder.load_state_dict(encoder_state_dict, strict=False)
    
    @torch.no_grad()
    def extract_enc_features(self, input_image):
        
        feat, enc_feats = self.encoder(input_image)
        return feat, enc_feats
        
        
    def forward(self, input, layers=[], encode_only=False, verbose=False):
        """
        Forward pass through the U-Net mixer.

        Parameters
        ----------
        input : torch.Tensor
            Input tensor to the U-Net.
        layers : list, optional
            List of layer indices to return outputs from, by default [].
        encode_only : bool, optional
            If True, only return features from the encoder, by default False.
        verbose : bool, optional
            If True, print detailed information about each layer, by default False.

        Returns
        -------
        torch.Tensor or list of torch.Tensor
            Output tensor or list of tensors from specified layers.
        """
        B, C, D, H, W = input.shape
        assert C == self.num_modality, f"Input channels {C} must match number of modalities {self.num_modality}"
        
        stage1_outputs = []
        stage2_outputs = []
        stage3_outputs = []
        stage4_outputs = []
        enc_outputs = []
        
        for iter in range(self.num_modality):
            # Process each modality separately
            input_modality = input[:, iter:iter+1, :, :, :]
            feat, enc_feats = self.encoder(input_modality, layers=layers, encode_only=encode_only, verbose=verbose)
            stage1_outputs.append(enc_feats[0])
            stage2_outputs.append(enc_feats[1])
            stage3_outputs.append(enc_feats[2])
            stage4_outputs.append(enc_feats[3])
            enc_outputs.append(feat)
            
        stage1_outputs = torch.concat(stage1_outputs, dim=1) # channel dim
        stage2_outputs = torch.concat(stage2_outputs, dim=1) # channel dim
        stage3_outputs = torch.concat(stage3_outputs, dim=1) # channel dim
        stage4_outputs = torch.concat(stage4_outputs, dim=1) # channel dim
        enc_outputs = torch.concat(enc_outputs, dim=1) # channel dim
        
        # print("Encoder output shape:", feat.shape)
        # for enc_feat in enc_feats: # [256, 8^3], [[16, 128^3], [32, 64^3], [64, 32^3], [128, 16^3]]
        #         print("Encoder feature shape:", enc_feat.shape)
        mixed_stage1 = self.skip_mixers[0](stage1_outputs)
        mixed_stage2 = self.skip_mixers[1](stage2_outputs)
        mixed_stage3 = self.skip_mixers[2](stage3_outputs)
        mixed_stage4 = self.skip_mixers[3](stage4_outputs)
        mixed_encout = self.skip_mixers[4](enc_outputs)
        
        target_size = mixed_encout.shape[-3:]
        mixed_stage1 = F.interpolate(mixed_stage1, size=target_size, mode='trilinear', align_corners=False)
        mixed_stage2 = F.interpolate(mixed_stage2, size=target_size, mode='trilinear', align_corners=False)
        mixed_stage3 = F.interpolate(mixed_stage3, size=target_size, mode='trilinear', align_corners=False)
        mixed_stage4 = F.interpolate(mixed_stage4, size=target_size, mode='trilinear', align_corners=False)
        # print(mixed_encout.shape, mixed_stage1.shape, mixed_stage2.shape, mixed_stage3.shape, mixed_stage4.shape)
        enc_out = torch.concat([mixed_encout, mixed_stage1, mixed_stage2, mixed_stage3, mixed_stage4], dim=1)
        enc_out = self.pool(enc_out)
        # enc_out = self.pool(mixed_encout)
        pred = self.classifier(enc_out)
        
        return pred
    
    
class Unet_mixer_reg(nn.Module):
    def __init__(        
        self,
        dimension,
        input_nc,
        output_nc,
        num_downs,
        ngf=24,
        num_modality=2,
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
        super(Unet_mixer_reg, self).__init__()
        self.num_modality = num_modality
        self.ngf = ngf
        
        self.encoder = Unet_encoder(
            dimension=dimension,
            input_nc=input_nc,
            output_nc=output_nc,
            num_downs=num_downs,
            ngf=ngf)
        
        self.skip_mixers = nn.ModuleList()
        for i in range(num_downs+1):
            self.skip_mixers.append(
                multimodal_mixer(
                    num_modality=num_modality,  # Assuming two modalities for mixing
                    num_channels=ngf * (2 ** i)  # Number of channels at each level
                )
            )
            
        # self.pool = nn.AdaptiveAvgPool3d(1)
        # self.pool = nn.AdaptiveMaxPool3d(1)
        self.pool = GeM3D()
        norm_layer = partial(LayerNorm3d, eps=1e-6)
        self.classifier = nn.Sequential(
            norm_layer(ngf*(1+2+4+8+16)), 
            nn.Flatten(1),
            nn.Dropout1d(p=0.3),
            nn.Linear(ngf*(1+2+4+8+16), 1)
        )
        # self.classifier = nn.Sequential(
        #     norm_layer(ngf*(16)), 
        #     nn.Flatten(1),
        #     nn.Dropout1d(p=0.3),
        #     nn.Linear(ngf*(16), 2)
        # )
        
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.Linear)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
                    
        # for m in self.encoder.modules(): # frozen trained encoder weight
        #     if isinstance(m, nn.Module):
        #         m.eval()
        #         for param in m.parameters():
        #             param.requires_grad = False
        
    def load_weight_from_state_dict(self, path, offset=36):

        trained_unet_state_dict = torch.load(path, weights_only=True)
        encoder_state_dict = {k: v for k, v in trained_unet_state_dict.items() if 'model' in k and int(k.split('.')[2]) < offset }
        encoder_state_dict = {k.replace('module.', ''): v for k, v in encoder_state_dict.items()}
        self.encoder.load_state_dict(encoder_state_dict, strict=False)
    
    @torch.no_grad()
    def extract_enc_features(self, input_image):
        
        feat, enc_feats = self.encoder(input_image)
        return feat, enc_feats
        
        
    def forward(self, input, layers=[], encode_only=False, verbose=False):

        B, C, D, H, W = input.shape
        assert C == self.num_modality, f"Input channels {C} must match number of modalities {self.num_modality}"
        
        stage1_outputs = []
        stage2_outputs = []
        stage3_outputs = []
        stage4_outputs = []
        enc_outputs = []
        
        for iter in range(self.num_modality):
            # Process each modality separately
            input_modality = input[:, iter:iter+1, :, :, :]
            feat, enc_feats = self.encoder(input_modality, layers=layers, encode_only=encode_only, verbose=verbose)
            stage1_outputs.append(enc_feats[0])
            stage2_outputs.append(enc_feats[1])
            stage3_outputs.append(enc_feats[2])
            stage4_outputs.append(enc_feats[3])
            enc_outputs.append(feat)
            
        stage1_outputs = torch.concat(stage1_outputs, dim=1) # channel dim
        stage2_outputs = torch.concat(stage2_outputs, dim=1) # channel dim
        stage3_outputs = torch.concat(stage3_outputs, dim=1) # channel dim
        stage4_outputs = torch.concat(stage4_outputs, dim=1) # channel dim
        enc_outputs = torch.concat(enc_outputs, dim=1) # channel dim
        
        # print("Encoder output shape:", feat.shape)
        # for enc_feat in enc_feats: # [256, 8^3], [[16, 128^3], [32, 64^3], [64, 32^3], [128, 16^3]]
        #         print("Encoder feature shape:", enc_feat.shape)
        mixed_stage1 = self.skip_mixers[0](stage1_outputs)
        mixed_stage2 = self.skip_mixers[1](stage2_outputs)
        mixed_stage3 = self.skip_mixers[2](stage3_outputs)
        mixed_stage4 = self.skip_mixers[3](stage4_outputs)
        mixed_encout = self.skip_mixers[4](enc_outputs)
        
        target_size = mixed_encout.shape[-3:]
        mixed_stage1 = F.interpolate(mixed_stage1, size=target_size, mode='trilinear', align_corners=False)
        mixed_stage2 = F.interpolate(mixed_stage2, size=target_size, mode='trilinear', align_corners=False)
        mixed_stage3 = F.interpolate(mixed_stage3, size=target_size, mode='trilinear', align_corners=False)
        mixed_stage4 = F.interpolate(mixed_stage4, size=target_size, mode='trilinear', align_corners=False)
        # print(mixed_encout.shape, mixed_stage1.shape, mixed_stage2.shape, mixed_stage3.shape, mixed_stage4.shape)
        enc_out = torch.concat([mixed_encout, mixed_stage1, mixed_stage2, mixed_stage3, mixed_stage4], dim=1)
        enc_out = self.pool(enc_out)
        # enc_out = self.pool(mixed_encout)
        pred = self.classifier(enc_out)
        
        return pred
    
    
class Unet_mixer_matching(nn.Module):
    def __init__(        
        self,
        dimension,
        input_nc,
        output_nc,
        num_downs,
        ngf=24,
        num_modality=2,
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
        super(Unet_mixer_matching, self).__init__()
        self.num_modality = num_modality
        self.ngf = ngf
        
        self.encoder = Unet_encoder(
            dimension=dimension,
            input_nc=input_nc,
            output_nc=output_nc,
            num_downs=num_downs,
            ngf=ngf,
            use_ssf=False
            )
        
        self.skip_mixers = nn.ModuleList()
        for i in range(num_downs+1):
            self.skip_mixers.append(
                multimodal_mixer(
                    num_modality=num_modality,  # Assuming two modalities for mixing
                    num_channels=ngf * (2 ** i)  # Number of channels at each level
                )
            )
            
        # self.pool = nn.AdaptiveMaxPool3d(1)
        self.pool = GeM3D()
        
        norm_layer = partial(LayerNorm3d, eps=1e-6)
        self.classifier = nn.Sequential(
            norm_layer(ngf*(1+2+4+8+16)), 
            nn.Flatten(1),
            # nn.Dropout1d(p=0.3),
            # nn.Linear(ngf*(1+2+4+8+16), 2) # we do not use this head in matching the features 
        )
        
        # Yes we have
        # use proto:  True torch.Size([1, 2, 496])
        # use proto:  True torch.Size([1, 2, 2])
        # self.register_buffer('encoded_supports', torch.ones((1,2,496)))
        # self.register_buffer('support_set_labels_one_hot', torch.ones((1,2,2)))
        
        self.register_buffer('encoded_supports', torch.ones((1,21,496)))
        self.register_buffer('support_set_labels_one_hot', torch.ones((1,21,2)))
        
        # self.g = nn.Sequential(
        #     nn.Conv3d(in_channels=496, out_channels=512, kernel_size=3, stride=1, padding=1),
        #     nn.InstanceNorm3d(512),
        #     nn.ReLU6(inplace=False)
        # )
        # self.attn = Attention
        
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.Linear)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
                    
        # for m in self.encoder.modules(): # frozen trained encoder weight
        #     if isinstance(m, nn.Module):
        #         m.eval()
        #         for param in m.parameters():
        #             param.requires_grad = False
        
    def load_weight_from_state_dict(self, path, offset=36):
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
        self.encoder.load_state_dict(encoder_state_dict, strict=True)
        
    
    @torch.no_grad() # using pre-trained features for classification, to produce task aware features 
    def extract_encoder_features(self, input):
        B, C, D, H, W = input.shape
        assert C == self.num_modality, f"Input channels {C} must match number of modalities {self.num_modality}"
        
        stage1_outputs = []
        stage2_outputs = []
        stage3_outputs = []
        stage4_outputs = []
        enc_outputs = []
        
        for iter in range(self.num_modality):
            # Process each modality separately
            input_modality = input[:, iter:iter+1, :, :, :]
            feat, enc_feats = self.encoder(input_modality) # , layers=layers, encode_only=encode_only, verbose=verbose)
            stage1_outputs.append(enc_feats[0])
            stage2_outputs.append(enc_feats[1])
            stage3_outputs.append(enc_feats[2])
            stage4_outputs.append(enc_feats[3])
            enc_outputs.append(feat)
            
        stage1_outputs = torch.concat(stage1_outputs, dim=1) # channel dim
        stage2_outputs = torch.concat(stage2_outputs, dim=1) # channel dim
        stage3_outputs = torch.concat(stage3_outputs, dim=1) # channel dim
        stage4_outputs = torch.concat(stage4_outputs, dim=1) # channel dim
        enc_outputs = torch.concat(enc_outputs, dim=1) # channel dim
        
        # print("Encoder output shape:", feat.shape)
        # for enc_feat in enc_feats: # [256, 8^3], [[16, 128^3], [32, 64^3], [64, 32^3], [128, 16^3]]
        #         print("Encoder feature shape:", enc_feat.shape)
        mixed_stage1 = self.skip_mixers[0](stage1_outputs)
        mixed_stage2 = self.skip_mixers[1](stage2_outputs)
        mixed_stage3 = self.skip_mixers[2](stage3_outputs)
        mixed_stage4 = self.skip_mixers[3](stage4_outputs)
        mixed_encout = self.skip_mixers[4](enc_outputs)
        
        target_size = mixed_encout.shape[-3:]
        mixed_stage1 = F.interpolate(mixed_stage1, size=target_size, mode='trilinear', align_corners=False)
        mixed_stage2 = F.interpolate(mixed_stage2, size=target_size, mode='trilinear', align_corners=False)
        mixed_stage3 = F.interpolate(mixed_stage3, size=target_size, mode='trilinear', align_corners=False)
        mixed_stage4 = F.interpolate(mixed_stage4, size=target_size, mode='trilinear', align_corners=False)
        # print(mixed_encout.shape, mixed_stage1.shape, mixed_stage2.shape, mixed_stage3.shape, mixed_stage4.shape)
        enc_out = torch.concat([mixed_encout, mixed_stage1, mixed_stage2, mixed_stage3, mixed_stage4], dim=1)
        enc_out = self.pool(enc_out)
        normalized = self.classifier(enc_out)
        return normalized
        
    def calc_attention(self, support_set, target_image):
        # Marching Network version 
        eps = 1e-10
        similarities = []
        for support_image in support_set:
            sum_support = torch.sum(torch.pow(support_image, 2), 1)
            support_magnitude = sum_support.clamp(eps, float("inf")).rsqrt()
            dot_product = target_image.unsqueeze(1).bmm(support_image.unsqueeze(2)).squeeze()
            cosine_similarity = dot_product * support_magnitude
            similarities.append(cosine_similarity)
        similarities = torch.stack(similarities)
        return similarities
    
    def train_with_support_sets(self, support_set_images, support_set_labels_one_hot, target_image, use_prototype=False):
        encoded_target = self.extract_encoder_features(target_image)  # [BZ, C, 1, 1, 1]
    
        encoded_supports = []
        for i in range(support_set_images.size(1)):
            support_enc = self.extract_encoder_features(support_set_images[:, i, ...])  # [BZ, C, 1, 1, 1]
            encoded_supports.append(support_enc)
        encoded_supports = torch.stack(encoded_supports, dim=1)  # [BZ, L, C, 1, 1, 1]
        
        if use_prototype:
            prototype_supports, prototype_labels_one_hot = self.prototyping_supports(encoded_supports=encoded_supports,
                                                                                     support_set_labels_one_hot=support_set_labels_one_hot)
            encoded_supports = prototype_supports
            support_set_labels_one_hot = prototype_labels_one_hot
        
        # 기존 attention 방식
        similarities = self.calc_attention(support_set=encoded_supports.transpose(0,1), target_image=encoded_target)
        similarities = F.softmax(similarities.t(), dim=1)
        preds = similarities.unsqueeze(1).bmm(support_set_labels_one_hot).squeeze(1)
        return preds
    
    def forward(self, target_image, support_set_images=None, support_set_labels_one_hot=None, use_prototype=False,
                train=True, memory_supports=False, inference=False):
        
        if train:
            return self.train_with_support_sets(support_set_images, support_set_labels_one_hot, target_image, use_prototype)
        
        if memory_supports:
            try:
                self.regist_supports(support_set_images, support_set_labels_one_hot, use_prototype=use_prototype)
            except:
                return False
            return True
            
        if inference:
            return self.pred_with_supports(target_image, support_set_images, support_set_labels_one_hot, use_prototype)
        
    
    def regist_supports(self, support_set_images, support_set_labels_one_hot, use_prototype=False):
        
        encoded_supports = []
        for i in range(support_set_images.size(1)):
            support_enc = self.extract_encoder_features(support_set_images[:, i, ...])  # [BZ, C]
            encoded_supports.append(support_enc)
        encoded_supports = torch.stack(encoded_supports, dim=1)  # [BZ, N, C]
        
        if use_prototype:
            # class별 prototype 계산, support_set_labels_one_hot.shape = [BZ, N, num_class]
            prototype_supports, prototype_labels_one_hot = self.prototyping_supports(encoded_supports=encoded_supports,
                                                                                     support_set_labels_one_hot=support_set_labels_one_hot)
            self.register_buffer('encoded_supports', prototype_supports)
            self.register_buffer('support_set_labels_one_hot', prototype_labels_one_hot)
            print('use proto: ', use_prototype, prototype_supports.shape)
            print('use proto: ', use_prototype, prototype_labels_one_hot.shape)
        else:
        # self.encoded_supports = encoded_supports if hasattr(self, 'encoded_supports') else 
            self.register_buffer('encoded_supports', encoded_supports)
            # self.support_set_labels_one_hot = support_set_labels_one_hot if hasattr(self, 'support_set_labels_one_hot') else 
            self.register_buffer('support_set_labels_one_hot', support_set_labels_one_hot)
            print(encoded_supports.shape, support_set_labels_one_hot.shape)
            print(encoded_supports, support_set_labels_one_hot)
            
    def prototyping_supports(self, encoded_supports, support_set_labels_one_hot):
        # class별 prototype 계산, support_set_labels_one_hot.shape = [BZ, N, num_class]
        num_classes = support_set_labels_one_hot.size(-1)
        prototypes = []
        for cls in range(num_classes):
            mask = support_set_labels_one_hot[:, :, cls].unsqueeze(2)  # [BZ, N, 1] # batch2 must be a 3D tensor for bmm 
            proto_feat = encoded_supports.transpose(1,2).bmm(mask).transpose(1,2) # [BZ, N, C] @ [BZ, N, 1] --> [BZ, C, 1]
            denom = mask.sum(1).clamp(min=1e-6) # [BZ, 1]
            proto = proto_feat / denom # proto [BZ, 1, C]
            prototypes.append(proto)
        prototype_supports = torch.concat(prototypes, dim=1)  # [BZ, num_classes, C]
        prototype_labels_one_hot = torch.eye(n=num_classes, device=support_set_labels_one_hot.device).unsqueeze(0) # shold be [BZ, n_cls, n_cls] --> correct
        
        return prototype_supports, prototype_labels_one_hot
        
    def pred_with_supports(self, target_image, support_set_images, support_set_labels_one_hot, use_prototype):
        if hasattr(self, 'encoded_supports') and hasattr(self, 'support_set_labels_one_hot'):
            print('Yes we have')
            encoded_supports = self.encoded_supports
            support_set_labels_one_hot = self.support_set_labels_one_hot
            
        elif support_set_images is not None and support_set_labels_one_hot is not None:
            encoded_supports = []
            for i in range(support_set_images.size(1)):
                support_enc = self.extract_encoder_features(support_set_images[:, i, ...])  # [BZ, C, 1, 1, 1]
                encoded_supports.append(support_enc)
            encoded_supports = torch.stack(encoded_supports, dim=1)  # [BZ, L, C, 1, 1, 1]
        else:
            raise RuntimeError("No support set registered. Please run with memory_supports=True first.")
        
        # target encoding
        encoded_target = self.extract_encoder_features(target_image)  # [B, C, 1, 1, 1]
        
        if use_prototype:
            prototype_supports, prototype_labels_one_hot = self.prototyping_supports(encoded_supports=encoded_supports,
                                                                                     support_set_labels_one_hot=support_set_labels_one_hot)
            encoded_supports = prototype_supports
            support_set_labels_one_hot = prototype_labels_one_hot
        
        # 기존 attention 방식
        similarities = self.calc_attention(support_set=encoded_supports.transpose(0,1), target_image=encoded_target)
        similarities = F.softmax(similarities.t(), dim=1)

        preds = similarities.unsqueeze(1).bmm(support_set_labels_one_hot).squeeze(1)
        return preds
    

class Attention(nn.Module):
    def __init__(self, dim, num_heads=1, qk_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads # dim 496
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.q = nn.Linear(dim, dim, bias=qk_bias)
        self.k = nn.Linear(dim, dim, bias=qk_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, query, key):
        ''
        B, N, C = query.shape
        q = self.q(query).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3) # BZ, head, N, channel
        # qk = self.qk(x).reshape(B, N, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        B, N, C = key.shape
        k = self.k(key).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3) # BZ, head, M, channel
        # q, k = qk.unbind(0)   # make torchscript happy (cannot use tensor as tuple)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        # x = (attn @ value).transpose(1, 2).reshape(B, N, C)
        # x = self.proj(x)
        # x = self.proj_drop(x)
        return attn
class Unet_mixer_matching_attn(nn.Module):
    def __init__(        
        self,
        dimension,
        input_nc,
        output_nc,
        num_downs,
        ngf=24,
        num_modality=2,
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
        super(Unet_mixer_matching_attn, self).__init__()
        self.num_modality = num_modality
        self.ngf = ngf
        
        self.encoder = Unet_encoder(
            dimension=dimension,
            input_nc=input_nc,
            output_nc=output_nc,
            num_downs=num_downs,
            ngf=ngf,
            use_ssf=False
            )
        
        self.skip_mixers = nn.ModuleList()
        for i in range(num_downs+1):
            self.skip_mixers.append(
                multimodal_mixer(
                    num_modality=num_modality,  # Assuming two modalities for mixing
                    num_channels=ngf * (2 ** i)  # Number of channels at each level
                )
            )
            
        self.pool = nn.AdaptiveMaxPool3d(1)
        # torch.Size([1, 21, 496]) torch.Size([1, 21, 2])
        self.register_buffer('encoded_supports', torch.ones((1,21,512)))
        # # self.support_set_labels_one_hot = support_set_labels_one_hot if hasattr(self, 'support_set_labels_one_hot') else 
        self.register_buffer('support_set_labels_one_hot', torch.ones((1,21,2)))
        
        self.g = nn.Sequential(
            nn.Conv3d(in_channels=496, out_channels=512, kernel_size=3, stride=1, padding=1),
            nn.InstanceNorm3d(512, affine=True),
            nn.ReLU6(inplace=False)
        )
        self.attn = Attention(512)
        
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.Linear)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
                    
        for m in self.encoder.modules(): # frozen trained encoder weight
            if isinstance(m, nn.Module):
                m.eval()
                for param in m.parameters():
                    param.requires_grad = False
        
    def load_weight_from_state_dict(self, path, offset=36):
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
        self.encoder.load_state_dict(encoder_state_dict, strict=True)
        
    
    @torch.no_grad()
    def extract_encoder_features(self, input):
        feat, enc_feats = self.encoder(input)
        target_size = feat.shape[-3:]
        enc_feats[0] = F.interpolate(enc_feats[0], size=target_size, mode='trilinear', align_corners=False)
        enc_feats[1] = F.interpolate(enc_feats[1], size=target_size, mode='trilinear', align_corners=False)
        enc_feats[2] = F.interpolate(enc_feats[2], size=target_size, mode='trilinear', align_corners=False)
        enc_feats[3] = F.interpolate(enc_feats[3], size=target_size, mode='trilinear', align_corners=False)
        return feat, enc_feats
        
    def encode_images(self, input):
        """
        Forward pass through the U-Net mixer.

        Parameters
        ----------
        input : torch.Tensor
            Input tensor to the U-Net.
        layers : list, optional
            List of layer indices to return outputs from, by default [].
        encode_only : bool, optional
            If True, only return features from the encoder, by default False.
        verbose : bool, optional
            If True, print detailed information about each layer, by default False.

        Returns
        -------
        torch.Tensor or list of torch.Tensor
            Output tensor or list of tensors from specified layers.
        """
        B, C, D, H, W = input.shape
        assert C == self.num_modality, f"Input channels {C} must match number of modalities {self.num_modality}"
        
        stage1_outputs = []
        stage2_outputs = []
        stage3_outputs = []
        stage4_outputs = []
        enc_outputs = []
        
        for iter in range(self.num_modality):
            # Process each modality separately
            input_modality = input[:, iter:iter+1, :, :, :]
            feat, enc_feats = self.extract_encoder_features(input_modality)
            stage1_outputs.append(enc_feats[0])
            stage2_outputs.append(enc_feats[1])
            stage3_outputs.append(enc_feats[2])
            stage4_outputs.append(enc_feats[3])
            enc_outputs.append(feat)
            
        stage1_outputs = torch.concat(stage1_outputs, dim=1) # channel dim
        stage2_outputs = torch.concat(stage2_outputs, dim=1) # channel dim
        stage3_outputs = torch.concat(stage3_outputs, dim=1) # channel dim
        stage4_outputs = torch.concat(stage4_outputs, dim=1) # channel dim
        enc_outputs = torch.concat(enc_outputs, dim=1) # channel dim
        
        # print("Encoder output shape:", feat.shape)
        # for enc_feat in enc_feats: # [256, 8^3], [[16, 128^3], [32, 64^3], [64, 32^3], [128, 16^3]]
        #         print("Encoder feature shape:", enc_feat.shape)
        mixed_stage1 = self.skip_mixers[0](stage1_outputs)
        mixed_stage2 = self.skip_mixers[1](stage2_outputs)
        mixed_stage3 = self.skip_mixers[2](stage3_outputs)
        mixed_stage4 = self.skip_mixers[3](stage4_outputs)
        mixed_encout = self.skip_mixers[4](enc_outputs)
        
        # target_size = mixed_encout.shape[-3:]
        # mixed_stage1 = F.interpolate(mixed_stage1, size=target_size, mode='trilinear', align_corners=False)
        # mixed_stage2 = F.interpolate(mixed_stage2, size=target_size, mode='trilinear', align_corners=False)
        # mixed_stage3 = F.interpolate(mixed_stage3, size=target_size, mode='trilinear', align_corners=False)
        # mixed_stage4 = F.interpolate(mixed_stage4, size=target_size, mode='trilinear', align_corners=False)
        # print(mixed_encout.shape, mixed_stage1.shape, mixed_stage2.shape, mixed_stage3.shape, mixed_stage4.shape)
        enc_out = torch.concat([mixed_encout, mixed_stage1, mixed_stage2, mixed_stage3, mixed_stage4], dim=1)
        enc_out = self.g(enc_out)
        enc_out = self.pool(enc_out).flatten(2).transpose(1,2)
        
        return enc_out
    
    def calc_attention(self, support_set, target_image):
        # Marching Network version 
        # print(support_set.shape, target_image.shape)
        attention = self.attn(query=target_image, key=support_set)
        print(attention)
        # torch.Size([2, 1, 512]) torch.Size([1, 1, 512])
        # torch.Size([2, 4, 1, 1])
        return attention.flatten(1).t()
    
    def train_with_support_sets(self, support_set_images, support_set_labels_one_hot, target_image, use_prototype=False):
        encoded_target = self.encode_images(target_image)  # [BZ, C, 1, 1, 1]
    
        encoded_supports = []
        for i in range(support_set_images.size(1)):
            support_enc = self.encode_images(support_set_images[:, i, ...])  # [BZ, C, 1, 1, 1]
            encoded_supports.append(support_enc)
        encoded_supports = torch.concat(encoded_supports, dim=1)  # [BZ, L, C, 1, 1, 1]
        
        if use_prototype:
            # class별 prototype 계산
            num_classes = support_set_labels_one_hot.size(-1)
            prototypes = []
            for cls in range(num_classes):
                mask = support_set_labels_one_hot[:, :, cls].unsqueeze(2)  # [BZ, L, 1]
                proto = (encoded_supports * mask.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)).sum(1)
                denom = mask.sum(1).clamp(min=1e-6)
                proto = proto / denom.view(-1, 1, 1, 1, 1)
                prototypes.append(proto)
            prototypes = torch.concat(prototypes, dim=1)  # [BZ, num_classes, C, 1, 1, 1]
            
            # cosine similarity: target vs class prototype
            eps = 1e-10
            target_norm = encoded_target.pow(2).sum(1, keepdim=True).clamp(eps, float("inf")).sqrt()
            proto_norm = prototypes.pow(2).sum(2, keepdim=True).clamp(eps, float("inf")).sqrt()
            dot = (encoded_target.unsqueeze(1) * prototypes).sum(2, keepdim=False)
            cosine_sim = dot / (target_norm * proto_norm.squeeze(2))
            similarities = F.softmax(cosine_sim, dim=1)  # [BZ, num_classes]
            
            # class probabilities 그대로 반환
            preds = similarities
        
        else:
            # 기존 attention 방식
            similarities = self.calc_attention(support_set=encoded_supports.transpose(0,1), target_image=encoded_target)
            # similarities = F.softmax(similarities.t(), dim=1)
            # print(similarities.shape, support_set_labels_one_hot.shape)
            # matchingNet -> [1,2], [1,2,2] --> current torch.Size([2, 4]) torch.Size([1, 2, 2])
            preds = similarities.unsqueeze(1).bmm(support_set_labels_one_hot).squeeze(1)
        return preds
    
    def forward(self, target_image, support_set_images=None, support_set_labels_one_hot=None, use_prototype=False,
                train=True, memory_supports=False, inference=False):
        
        if train:
            return self.train_with_support_sets(support_set_images, support_set_labels_one_hot, target_image, use_prototype)
        
        if memory_supports:
            try:
                self.regist_supports(support_set_images, support_set_labels_one_hot)
            except:
                return False
            return True
            
        if inference:
            return self.pred_with_supports(target_image, support_set_images, support_set_labels_one_hot, use_prototype)
        
    
    def regist_supports(self, support_set_images, support_set_labels_one_hot):
        encoded_supports = []
        for i in range(support_set_images.size(1)):
            support_enc = self.encode_images(support_set_images[:, i, ...])  # [BZ, C, 1, 1, 1]
            encoded_supports.append(support_enc)
        encoded_supports = torch.concat(encoded_supports, dim=1)  # [BZ, L, C, 1, 1, 1]
        
        
        # self.encoded_supports = encoded_supports if hasattr(self, 'encoded_supports') else 
        self.register_buffer('encoded_supports', encoded_supports)
        # self.support_set_labels_one_hot = support_set_labels_one_hot if hasattr(self, 'support_set_labels_one_hot') else 
        self.register_buffer('support_set_labels_one_hot', support_set_labels_one_hot)
        print(encoded_supports.shape, support_set_labels_one_hot.shape)
        print(encoded_supports, support_set_labels_one_hot)
        
        
    def pred_with_supports(self, target_image, support_set_images, support_set_labels_one_hot, use_prototype):
        if hasattr(self, 'encoded_supports') and hasattr(self, 'support_set_labels_one_hot'):
            print('Yes we have')
            encoded_supports = self.encoded_supports
            support_set_labels_one_hot = self.support_set_labels_one_hot
            
        elif support_set_images is not None and support_set_labels_one_hot is not None:
            encoded_supports = []
            for i in range(support_set_images.size(1)):
                support_enc = self.encode_images(support_set_images[:, i, ...])  # [BZ, C, 1, 1, 1]
                encoded_supports.append(support_enc)
            encoded_supports = torch.concat(encoded_supports, dim=1)  # [BZ, L, C, 1, 1, 1]
        else:
            raise RuntimeError("No support set registered. Please run with memory_supports=True first.")
        
        # target encoding
        encoded_target = self.encode_images(target_image)  # [B, C, 1, 1, 1]
        
        if use_prototype:
            # class별 prototype 계산
            num_classes = support_set_labels_one_hot.size(-1)
            prototypes = []
            for cls in range(num_classes):
                mask = support_set_labels_one_hot[:, :, cls].unsqueeze(2)  # [BZ, L, 1]
                proto = (encoded_supports * mask.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)).sum(1)
                denom = mask.sum(1).clamp(min=1e-6)
                proto = proto / denom.view(-1, 1, 1, 1, 1)
                prototypes.append(proto)
            prototypes = torch.stack(prototypes, dim=1)  # [BZ, num_classes, C, 1, 1, 1]
            
            # cosine similarity: target vs class prototype
            eps = 1e-10
            target_norm = encoded_target.pow(2).sum(1, keepdim=True).clamp(eps, float("inf")).sqrt()
            proto_norm = prototypes.pow(2).sum(2, keepdim=True).clamp(eps, float("inf")).sqrt()
            dot = (encoded_target.unsqueeze(1) * prototypes).sum(2, keepdim=False)
            cosine_sim = dot / (target_norm * proto_norm.squeeze(2))
            similarities = F.softmax(cosine_sim, dim=1)  # [BZ, num_classes]
            
            # class probabilities 그대로 반환
            preds = similarities
        
        else:
            # 기존 attention 방식
            similarities = self.calc_attention(support_set=encoded_supports.transpose(0,1), target_image=encoded_target)
            # similarities = similarities
            preds = similarities.unsqueeze(1).bmm(support_set_labels_one_hot).squeeze(1)
        return preds
    
# class Unet_mixer_ssf(nn.Module):
#     def __init__(        
#         self,
#         dimension,
#         input_nc,
#         output_nc,
#         num_downs,
#         ngf=24,
#         num_modality=2,
#         norm="batch",
#         final_act="none",
#         activation="relu",
#         pad_type="reflect",
#         doubleconv=True,
#         residual_connection=False,
#         pooling="Max",
#         interp="nearest",
#         use_skip_connection=True,
#         use_ssf=True
#         ):
#         super(Unet_mixer_ssf, self).__init__()
#         self.num_modality = num_modality
#         self.ngf = ngf
#         self.use_ssf = use_ssf
        
#         self.encoder = Unet_encoder(
#             dimension=dimension,
#             input_nc=input_nc,
#             output_nc=output_nc,
#             num_downs=num_downs,
#             ngf=ngf,
#             use_ssf=use_ssf)
        
#         self.skip_mixers = nn.ModuleList()
#         for i in range(num_downs+1):
#             self.skip_mixers.append(
#                 multimodal_mixer(
#                     num_modality=num_modality,  # Assuming two modalities for mixing
#                     num_channels=ngf * (2 ** i)  # Number of channels at each level
#                 )
#             )
            
#         # self.pool = nn.AdaptiveAvgPool3d(1)
#         self.pool = nn.AdaptiveMaxPool3d(1)
#         # self.pool = GeM3D()
#         norm_layer = partial(LayerNorm3d, eps=1e-6)
#         self.classifier = nn.Sequential(
#             norm_layer(ngf*(1+2+4+8+16)), 
#             nn.Flatten(1),
#             nn.Dropout1d(p=0.3),
#             nn.Linear(ngf*(1+2+4+8+16), 2)
#         )
#         # self.classifier = nn.Sequential(
#         #     norm_layer(ngf*(16)), 
#         #     nn.Flatten(1),
#         #     nn.Dropout1d(p=0.3),
#         #     nn.Linear(ngf*(16), 2)
#         # )
        
#         for m in self.modules():
#             if isinstance(m, (nn.Conv3d, nn.Linear)):
#                 nn.init.trunc_normal_(m.weight, std=0.02)
#                 if m.bias is not None:
#                     nn.init.zeros_(m.bias)
                    
#         # 5) Freezing policy 적용
#         self.apply_freezing()

#     def apply_freezing(
#         self,
#         freeze_encoder=True,
#         freeze_bn=True,
#         train_classifier=True,
#         train_mixers=True,
#         train_ssf_only=True,
#     ):
#         # # (a) Encoder 전체 freeze
#         # if freeze_encoder:
#         #     self.encoder.eval()
#         #     for p in self.encoder.parameters():
#         #         p.requires_grad = False

#         # (b) BN류 eval 고정
#         if freeze_bn:
#             for m in self.modules():
#                 if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
#                     m.eval()
#                     for p in m.parameters():
#                         p.requires_grad = False

#         # (c) mixer / classifier 학습 여부
#         if not train_mixers:
#             for p in self.skip_mixers.parameters():
#                 p.requires_grad = False

#         if not train_classifier:
#             for p in self.classifier.parameters():
#                 p.requires_grad = False

#         # (d) SSF만 학습하고 나머지 conv/norm 고정 (ConvBlock에 SSF가 들어가 있다는 전제)
#         # SSF 모듈 명명 규칙: 'ssf_after_conv', 'ssf_after_norm' 같은 이름을 사용한다고 가정
#         if train_ssf_only:
#             for n, m in self.named_modules():
#                 # Conv/Norm 파라미터는 기본적으로 고정
#                 if isinstance(m, (nn.Conv3d, nn.InstanceNorm3d, nn.GroupNorm, nn.LayerNorm)):
#                     for p in m.parameters():
#                         p.requires_grad = False

#             # SSF만 학습 가능하게 열기
#             for n, p in self.named_parameters():
#                 if ("ssf_after_conv" in n) or ("ssf_after_norm" in n) or ("ssf" in n and "after" in n):
#                     p.requires_grad = True
#                 # mixer/ classifier는 위 옵션에 따라 이미 제어됨
        
#     def load_weight_from_state_dict(self, path, offset=36):
#         """
#         Load weights from a state dictionary into the encoder and decoder.

#         Parameters
#         ----------
#         state_dict : dict
#             The state dictionary containing the model weights.
#         """
#         trained_unet_state_dict = torch.load(path, weights_only=True)
#         encoder_state_dict = {k: v for k, v in trained_unet_state_dict.items() if 'model' in k and int(k.split('.')[2]) < offset }
#         encoder_state_dict = {k.replace('module.', ''): v for k, v in encoder_state_dict.items()}
#         if self.use_ssf:
#             new_d = {}
#             for k, v in encoder_state_dict.items():
#                 prefix, idx, *postfix = k.split('.')
                
#                 if int(idx) in [0, 3, 6, 10, 13, 17, 20, 24, 27, 31, 34]: # Conv index
#                     new_k = '.'.join([prefix, idx, 'conv', *postfix])
#                 elif int(idx) in [1, 4, 7, 11, 14, 18, 21, 25, 28, 32, 35]: # Norm index
#                     new_k = '.'.join([prefix, idx, 'norm', *postfix])
#                 else:
#                     new_k = k
#                 new_d[new_k] = v
#             self.encoder.load_state_dict(new_d, strict=False)
#         else:
#             self.encoder.load_state_dict(encoder_state_dict, strict=False)
        
#     def forward(self, input, train=True):
#         """
#         Forward pass through the U-Net mixer.

#         Parameters
#         ----------
#         input : torch.Tensor
#             Input tensor to the U-Net.
#         layers : list, optional
#             List of layer indices to return outputs from, by default [].
#         encode_only : bool, optional
#             If True, only return features from the encoder, by default False.
#         verbose : bool, optional
#             If True, print detailed information about each layer, by default False.

#         Returns
#         -------
#         torch.Tensor or list of torch.Tensor
#             Output tensor or list of tensors from specified layers.
#         """
#         B, C, D, H, W = input.shape
#         assert C == self.num_modality, f"Input channels {C} must match number of modalities {self.num_modality}"
        
#         stage1_outputs = []
#         stage2_outputs = []
#         stage3_outputs = []
#         stage4_outputs = []
#         enc_outputs = []
        
#         for iter in range(self.num_modality):
#             # Process each modality separately
#             input_modality = input[:, iter:iter+1, :, :, :]
#             feat, enc_feats = self.encoder(input_modality, layers=layers, encode_only=encode_only, verbose=verbose)
#             stage1_outputs.append(enc_feats[0])
#             stage2_outputs.append(enc_feats[1])
#             stage3_outputs.append(enc_feats[2])
#             stage4_outputs.append(enc_feats[3])
#             enc_outputs.append(feat)
            
#         stage1_outputs = torch.concat(stage1_outputs, dim=1) # channel dim
#         stage2_outputs = torch.concat(stage2_outputs, dim=1) # channel dim
#         stage3_outputs = torch.concat(stage3_outputs, dim=1) # channel dim
#         stage4_outputs = torch.concat(stage4_outputs, dim=1) # channel dim
#         enc_outputs = torch.concat(enc_outputs, dim=1) # channel dim
        
#         # print("Encoder output shape:", feat.shape)
#         # for enc_feat in enc_feats: # [256, 8^3], [[16, 128^3], [32, 64^3], [64, 32^3], [128, 16^3]]
#         #         print("Encoder feature shape:", enc_feat.shape)
#         mixed_stage1 = self.skip_mixers[0](stage1_outputs)
#         mixed_stage2 = self.skip_mixers[1](stage2_outputs)
#         mixed_stage3 = self.skip_mixers[2](stage3_outputs)
#         mixed_stage4 = self.skip_mixers[3](stage4_outputs)
#         mixed_encout = self.skip_mixers[4](enc_outputs)
        
#         target_size = mixed_encout.shape[-3:]
#         mixed_stage1 = F.interpolate(mixed_stage1, size=target_size, mode='trilinear', align_corners=False)
#         mixed_stage2 = F.interpolate(mixed_stage2, size=target_size, mode='trilinear', align_corners=False)
#         mixed_stage3 = F.interpolate(mixed_stage3, size=target_size, mode='trilinear', align_corners=False)
#         mixed_stage4 = F.interpolate(mixed_stage4, size=target_size, mode='trilinear', align_corners=False)
#         # print(mixed_encout.shape, mixed_stage1.shape, mixed_stage2.shape, mixed_stage3.shape, mixed_stage4.shape)
#         enc_out = torch.concat([mixed_encout, mixed_stage1, mixed_stage2, mixed_stage3, mixed_stage4], dim=1)
#         enc_out = self.pool(enc_out)
#         # enc_out = self.pool(mixed_encout)
#         pred = self.classifier(enc_out)
        
#         return pred
    
class UNet_forMAE(Unet):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)


        # Add fine output head
        self.fine = UnetOutBlock(
            spatial_dims=3,
            in_channels=16,
            out_channels=1,
        )

        # Init head weights
        for m in self.fine.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

        
    def forward(self, input, layers=[], encode_only=False, feature_only=False, verbose=False):
        feat = super().forward(input, layers, encode_only, verbose)
        
        if feature_only:
            return feat
        
        # Apply fine output head
        pred = self.fine(feat)
        return pred
    
class UNet_stem_adapt(Unet):

    def __init__(self, num_modality=1, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Add fine output head
        self.fine = UnetOutBlock(
            spatial_dims=3,
            in_channels=16,
            out_channels=num_modality,
        )

        # Init head weights
        for m in self.fine.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    @torch.no_grad()
    def expand_stem_with_noisy_channels(self, in_channels_new: int, noise_scale=0.2):
        """
        old_conv: in_channels=1인 pretrained stem conv3d (bias=False 가정)
        in_channels_new: 새 입력 채널 수 (예: 4)
        noise_scale: base weight 표준편차 대비 노이즈 크기 배수 (0.1~0.3 권장)
        """
        # assert old_conv.in_channels == 1, "pretrained stem must have 1 input channel"
        old_conv = self.model[0]

        # 기존 가중치: (C_out, 1, kD, kH, kW)
        W_base = old_conv.weight.data.clone()
        Cout, _, kD, kH, kW = W_base.shape

        # 새 stem conv
        new_conv = nn.Conv3d(in_channels=in_channels_new, out_channels=Cout,
                            kernel_size=old_conv.kernel_size, stride=old_conv.stride,
                            padding=old_conv.padding, dilation=old_conv.dilation,
                            bias=(old_conv.bias is not None), groups=old_conv.groups)

        with torch.no_grad():
            W_new = torch.empty(Cout, in_channels_new, kD, kH, kW, device=W_base.device, dtype=W_base.dtype)
            W_new[:, 0:1] = W_base
            base_std = W_base.std().clamp_min(1e-8)

            # 채널 1..C-1: base + noise (projection-out + rescale)
            for c in range(1, in_channels_new):
                noise = torch.randn_like(W_base)

                proj = (noise * W_base).mean(dim=(0,1,2,3), keepdim=True)
                denom = (W_base.pow(2).mean(dim=(0,1,2,3), keepdim=True) + 1e-8)
                noise = noise - proj/denom * W_base

                sigma = noise_scale * base_std
                W_c = W_base + sigma * noise / (noise.std().clamp_min(1e-8))

                W_c = W_c * (base_std / W_c.std().clamp_min(1e-8))

                W_new[:, c:c+1] = W_c

            new_conv.weight = nn.Parameter(W_new)
            if new_conv.bias is not None and old_conv.bias is not None:
                new_conv.bias.data.copy_(old_conv.bias.data)

        self.model[0] = new_conv
        print(f'modified stem shape for input channel {in_channels_new}={self.model[0].weight.shape}')

    def forward(self, input, layers=[], encode_only=False, feature_only=False, verbose=False):
        feat = super().forward(input, layers, encode_only, verbose)
        
        if feature_only:
            return feat
        
        pred = self.fine(feat)
        return pred
    
    
class Unet_ada_ssf(nn.Module):
    def __init__(        
        self,
        dimension,
        input_nc,
        output_nc,
        num_downs,
        ngf=24,
        num_modality=2,
        norm="batch",
        final_act="none",
        activation="relu",
        pad_type="reflect",
        doubleconv=True,
        residual_connection=False,
        pooling="Max",
        interp="nearest",
        use_skip_connection=True,
        use_ssf=True,
        num_tasks=1
        ):
        super(Unet_ada_ssf, self).__init__()
        self.num_modality = num_modality
        self.ngf = ngf
        self.use_ssf = use_ssf
        
        self.encoder = Unet_encoder(
            dimension=dimension,
            input_nc=input_nc,
            output_nc=output_nc,
            num_downs=num_downs,
            ngf=ngf,
            use_ssf=use_ssf,
            num_tasks=num_tasks)
        self.decoder = Unet_decoder(
            dimension=dimension,
            input_nc=input_nc,
            output_nc=output_nc,
            num_downs=num_downs,
            ngf=ngf,
            use_ssf=False
        )

            
        self.pool = nn.AdaptiveMaxPool3d(1)
        # self.pool = GeM3D()

        self.projector = nn.Sequential(
            nn.Flatten(1),
            nn.Linear(ngf*(1+2+4+8+16), 512, bias=False), # 
            nn.LayerNorm(512),
            nn.ReLU(inplace=False),
            nn.Linear(512, 2)
        )
        self.seg_head = nn.Conv3d(in_channels=16, out_channels=2, kernel_size=1, stride=1)
        self.recon_head = nn.Conv3d(in_channels=16, out_channels=self.num_modality, kernel_size=1)
    
        
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.Linear)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
                    
        # 5) Freezing policy 적용
    #     self.apply_freezing()

    # def apply_freezing(
    #     self,
    #     freeze_decoder=True,
    #     freeze_bn=True,
    #     train_classifier=True,
    #     train_mixers=True,
    #     train_ssf_only=True,
    # ):
        # (a) Encoder 전체 freeze
        # if freeze_decoder:
        #     self.decoder.eval()
        #     for p in self.decoder.parameters():
        #         p.requires_grad = False

        # # (b) BN류 eval 고정
        # if freeze_bn:
            for m in self.modules():
                if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                    m.eval()
                    for p in m.parameters():
                        p.requires_grad = True

        # for n, m in self.named_modules():
        #         # Conv/Norm 파라미터는 기본적으로 고정
        #         if isinstance(m, (nn.Conv3d, nn.InstanceNorm3d, nn.GroupNorm, nn.LayerNorm)):
        #             for p in m.parameters():
        #                 p.requires_grad = False

        # # SSF만 학습 가능하게 열기
        # for n, p in self.named_parameters():
        #     if ("ssf_after_conv" in n) or ("ssf_after_norm" in n) or ("ssf" in n and "after" in n):
        #         p.requires_grad = True
        #     # mixer/ classifier는 위 옵션에 따라 이미 제어됨
        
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


        if self.use_ssf:
            new_enc_d = {}
            for k, v in encoder_state_dict.items():
                prefix, idx, *postfix = k.split('.')
                
                if int(idx) in [0, 3, 6, 10, 13, 17, 20, 24, 27, 31, 34]: # Conv index
                    new_k = '.'.join([prefix, idx, 'conv', *postfix])
                elif int(idx) in [1, 4, 7, 11, 14, 18, 21, 25, 28, 32, 35]: # Norm index
                    new_k = '.'.join([prefix, idx, 'norm', *postfix])
                else:
                    new_k = k
                new_enc_d[new_k] = v
            self.encoder.load_state_dict(new_enc_d, strict=False)
        else:
            self.encoder.load_state_dict(encoder_state_dict, strict=False)
            
        self.decoder.load_state_dict(new_dec_d, strict=True) # since 
        
    def forward(self, input, task_id=0):
        """
        Forward pass through the U-Net mixer.

        Parameters
        ----------
        input : torch.Tensor
            Input tensor to the U-Net.
        layers : list, optional
            List of layer indices to return outputs from, by default [].
        encode_only : bool, optional
            If True, only return features from the encoder, by default False.
        verbose : bool, optional
            If True, print detailed information about each layer, by default False.

        Returns
        -------
        torch.Tensor or list of torch.Tensor
            Output tensor or list of tensors from specified layers.
        """
        B, C, D, H, W = input.shape

        feat, enc_feats = self.encoder(input, task_id=task_id)
    
        # print(mixed_encout.shape, mixed_stage1.shape, mixed_stage2.shape, mixed_stage3.shape, mixed_stage4.shape)
        
        
        if task_id == 0 : # contrastive 
            all_features = torch.concat([self.pool(feat), self.pool(enc_feats[0]), self.pool(enc_feats[1]), self.pool(enc_feats[2]), self.pool(enc_feats[3])], dim=1).flatten(1)
            projected = self.projector(all_features)
            return projected

        dec_out = self.decoder(feat, enc_feats)
        if task_id == 1 : # seg
            return self.seg_head(dec_out)
        
        if task_id == 2 : # image recon like translation 
            return self.recon_head(dec_out)
            
class Unet_ada_matching_t1(nn.Module):
    def __init__(        
        self,
        dimension,
        input_nc,
        output_nc,
        num_downs,
        ngf=24,
        num_modality=2,
        norm="batch",
        final_act="none",
        activation="relu",
        pad_type="reflect",
        doubleconv=True,
        residual_connection=False,
        pooling="Max",
        interp="nearest",
        use_skip_connection=True,
        use_ssf=True,
        num_tasks=1
        ):
        super(Unet_ada_matching_t1, self).__init__()
        self.num_modality = num_modality
        self.ngf = ngf
        self.use_ssf = use_ssf
        
        self.encoder = Unet_encoder(
            dimension=dimension,
            input_nc=input_nc,
            output_nc=output_nc,
            num_downs=num_downs,
            ngf=ngf,
            use_ssf=use_ssf,
            num_tasks=num_tasks)
            
        self.pool = nn.AdaptiveMaxPool3d(1)
        # self.pool = GeM3D()
        self.register_buffer('encoded_supports', torch.ones((1,21,496)))
        # # self.support_set_labels_one_hot = support_set_labels_one_hot if hasattr(self, 'support_set_labels_one_hot') else 
        self.register_buffer('support_set_labels_one_hot', torch.ones((1,21,2)))


    def apply_freezing( # 외부에서 적재한 후에 한 번 더 호출할 것
        self,
        freeze_encoder=True,
        freeze_bn=True,
        train_classifier=True,
        train_mixers=True,
        train_ssf_only=True,
    ):
        # (a) Encoder 전체 freeze
        if freeze_encoder:
            self.encoder.eval()
            for p in self.encoder.parameters():
                p.requires_grad = False

        # # (b) BN류 eval 고정
        # if freeze_bn:
            for m in self.modules():
                if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                    m.eval()
                    for p in m.parameters():
                        p.requires_grad = False
        
  
    def calc_attention(self, support_set, target_image):
        # Marching Network version 
        eps = 1e-10
        similarities = []
        for support_image in support_set:
            sum_support = torch.sum(torch.pow(support_image, 2), 1)
            support_magnitude = sum_support.clamp(eps, float("inf")).rsqrt()
            dot_product = target_image.unsqueeze(1).bmm(support_image.unsqueeze(2)).squeeze()
            cosine_similarity = dot_product * support_magnitude
            similarities.append(cosine_similarity)
        similarities = torch.stack(similarities)
        return similarities
    
    def encode_images(self, input_images, task_id=0):
        B, C, D, H, W = input_images.shape

        feat, enc_feats = self.encoder(input_images, task_id=task_id)
        all_features = torch.concat([self.pool(feat), self.pool(enc_feats[0]), self.pool(enc_feats[1]), self.pool(enc_feats[2]),
                                         self.pool(enc_feats[3])], dim=1).flatten(1)
        
        return all_features
        
    
    def train_with_support_sets(self, support_set_images, support_set_labels_one_hot, target_image, use_prototype=False):
        encoded_target = self.encode_images(target_image)  # [BZ, C, 1, 1, 1]
    
        encoded_supports = []
        for i in range(support_set_images.size(1)):
            support_enc = self.encode_images(support_set_images[:, i, ...])  # [BZ, C, 1, 1, 1]
            encoded_supports.append(support_enc)
        encoded_supports = torch.stack(encoded_supports, dim=1)  # [BZ, L, C, 1, 1, 1]
        
        if use_prototype:
            # class별 prototype 계산
            num_classes = support_set_labels_one_hot.size(-1)
            prototypes = []
            for cls in range(num_classes):
                mask = support_set_labels_one_hot[:, :, cls].unsqueeze(2)  # [BZ, L, 1]
                proto = (encoded_supports * mask.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)).sum(1)
                denom = mask.sum(1).clamp(min=1e-6)
                proto = proto / denom.view(-1, 1, 1, 1, 1)
                prototypes.append(proto)
            prototypes = torch.stack(prototypes, dim=1)  # [BZ, num_classes, C, 1, 1, 1]
            
            # cosine similarity: target vs class prototype
            eps = 1e-10
            target_norm = encoded_target.pow(2).sum(1, keepdim=True).clamp(eps, float("inf")).sqrt()
            proto_norm = prototypes.pow(2).sum(2, keepdim=True).clamp(eps, float("inf")).sqrt()
            dot = (encoded_target.unsqueeze(1) * prototypes).sum(2, keepdim=False)
            cosine_sim = dot / (target_norm * proto_norm.squeeze(2))
            similarities = F.softmax(cosine_sim, dim=1)  # [BZ, num_classes]
            
            # class probabilities 그대로 반환
            preds = similarities
        
        else:
            # 기존 attention 방식
            similarities = self.calc_attention(support_set=encoded_supports.transpose(0,1), target_image=encoded_target)
            similarities = F.softmax(similarities.t(), dim=1)
            preds = similarities.unsqueeze(1).bmm(support_set_labels_one_hot).squeeze(1)
        return preds
    
    def forward(self, target_image, support_set_images=None, support_set_labels_one_hot=None, use_prototype=False,
                train=True, memory_supports=False, inference=False):
        
        if train:
            return self.train_with_support_sets(support_set_images, support_set_labels_one_hot, target_image, use_prototype)
        
        if memory_supports:
            try:
                self.regist_supports(support_set_images, support_set_labels_one_hot)
            except:
                return False
            return True
            
        if inference:
            return self.pred_with_supports(target_image, support_set_images, support_set_labels_one_hot, use_prototype)
    
    
    
    def regist_supports(self, support_set_images, support_set_labels_one_hot):
        encoded_supports = []
        for i in range(support_set_images.size(1)):
            support_enc = self.encode_images(support_set_images[:, i, ...])  # [BZ, C, 1, 1, 1]
            encoded_supports.append(support_enc)
        encoded_supports = torch.stack(encoded_supports, dim=1)  # [BZ, L, C, 1, 1, 1]
        
        
        # self.encoded_supports = encoded_supports if hasattr(self, 'encoded_supports') else 
        self.register_buffer('encoded_supports', encoded_supports)
        # self.support_set_labels_one_hot = support_set_labels_one_hot if hasattr(self, 'support_set_labels_one_hot') else 
        self.register_buffer('support_set_labels_one_hot', support_set_labels_one_hot)
        print(encoded_supports.shape, support_set_labels_one_hot.shape)
        
    def pred_with_supports(self, target_image, support_set_images, support_set_labels_one_hot, use_prototype):
        if hasattr(self, 'encoded_supports') and hasattr(self, 'support_set_labels_one_hot'):
            print('Yes we have')
            encoded_supports = self.encoded_supports
            support_set_labels_one_hot = self.support_set_labels_one_hot
            
        elif support_set_images is not None and support_set_labels_one_hot is not None:
            encoded_supports = []
            for i in range(support_set_images.size(1)):
                support_enc = self.encode_images(support_set_images[:, i, ...])  # [BZ, C, 1, 1, 1]
                encoded_supports.append(support_enc)
            encoded_supports = torch.stack(encoded_supports, dim=1)  # [BZ, L, C, 1, 1, 1]
        else:
            raise RuntimeError("No support set registered. Please run with memory_supports=True first.")
        
        # target encoding
        encoded_target = self.encode_images(target_image)  # [B, C, 1, 1, 1]
        
        if use_prototype:
            # class별 prototype 계산
            num_classes = support_set_labels_one_hot.size(-1)
            prototypes = []
            for cls in range(num_classes):
                mask = support_set_labels_one_hot[:, :, cls].unsqueeze(2)  # [BZ, L, 1]
                proto = (encoded_supports * mask.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)).sum(1)
                denom = mask.sum(1).clamp(min=1e-6)
                proto = proto / denom.view(-1, 1, 1, 1, 1)
                prototypes.append(proto)
            prototypes = torch.stack(prototypes, dim=1)  # [BZ, num_classes, C, 1, 1, 1]
            
            # cosine similarity: target vs class prototype
            eps = 1e-10
            target_norm = encoded_target.pow(2).sum(1, keepdim=True).clamp(eps, float("inf")).sqrt()
            proto_norm = prototypes.pow(2).sum(2, keepdim=True).clamp(eps, float("inf")).sqrt()
            dot = (encoded_target.unsqueeze(1) * prototypes).sum(2, keepdim=False)
            cosine_sim = dot / (target_norm * proto_norm.squeeze(2))
            similarities = F.softmax(cosine_sim, dim=1)  # [BZ, num_classes]
            
            # class probabilities 그대로 반환
            preds = similarities
        
        else:
            # 기존 attention 방식
            similarities = self.calc_attention(support_set=encoded_supports.transpose(0,1), target_image=encoded_target)
            similarities = F.softmax(similarities.t(), dim=1)
            preds = similarities.unsqueeze(1).bmm(support_set_labels_one_hot).squeeze(1)
        return preds


class Unet_ada_matching_t1_linear(nn.Module):
    def __init__(        
        self,
        dimension,
        input_nc,
        output_nc,
        num_downs,
        ngf=24,
        num_modality=2,
        norm="batch",
        final_act="none",
        activation="relu",
        pad_type="reflect",
        doubleconv=True,
        residual_connection=False,
        pooling="Max",
        interp="nearest",
        use_skip_connection=True,
        use_ssf=True,
        num_tasks=1
        ):
        super(Unet_ada_matching_t1_linear, self).__init__()
        self.num_modality = num_modality
        self.ngf = ngf
        self.use_ssf = use_ssf
        
        self.encoder = Unet_encoder(
            dimension=dimension,
            input_nc=input_nc,
            output_nc=output_nc,
            num_downs=num_downs,
            ngf=ngf,
            use_ssf=use_ssf,
            num_tasks=num_tasks)
            
        self.pool = nn.AdaptiveMaxPool3d(1)
        # self.pool = GeM3D()
        self.shared_projector = nn.Sequential(
            nn.Flatten(1),
            nn.Linear(ngf*(1+2+4+8+16), 512, bias=False), # 
            nn.LayerNorm(512),
            nn.ReLU(inplace=False),
            nn.Dropout1d(0.1),
            nn.Linear(512, 2)
        )
        # self.register_buffer('encoded_supports', torch.ones((1,21,496)))
        # self.register_buffer('support_set_labels_one_hot', torch.ones((1,21,2)))

    # def apply_freezing( # 외부에서 적재한 후에 한 번 더 호출할 것
    #     self,
    #     freeze_encoder=True,
    #     freeze_bn=True,
    #     train_classifier=True,
    #     train_mixers=True,
    #     train_ssf_only=True,
    # ):
        # (a) Encoder 전체 freeze
        # if freeze_encoder:
        #     self.encoder.eval()
        #     for p in self.encoder.parameters():
        #         p.requires_grad = False

        # # (b) BN류 eval 고정
        # if freeze_bn:
            # for m in self.modules():
            #     if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            #         m.eval()
            #         for p in m.parameters():
            #             p.requires_grad = False
                        
        # # SSF만 학습 가능하게 열기
        #     for n, p in self.named_parameters():
        #         if ("ssf_after_conv" in n) or ("ssf_after_norm" in n) or ("ssf" in n and "after" in n):
        #             p.requires_grad = True
        
  
    def calc_attention(self, support_set, target_image):
        # Marching Network version 
        eps = 1e-10
        similarities = []
        for support_image in support_set:
            sum_support = torch.sum(torch.pow(support_image, 2), 1)
            support_magnitude = sum_support.clamp(eps, float("inf")).rsqrt()
            dot_product = target_image.unsqueeze(1).bmm(support_image.unsqueeze(2)).squeeze()
            cosine_similarity = dot_product * support_magnitude
            similarities.append(cosine_similarity)
        similarities = torch.stack(similarities)
        return similarities
    
    @torch.no_grad()
    def encode_images(self, input_images, task_id=0):
        B, C, D, H, W = input_images.shape

        feat, enc_feats = self.encoder(input_images, task_id=task_id)
        all_features = torch.concat([self.pool(feat), self.pool(enc_feats[0]), self.pool(enc_feats[1]), self.pool(enc_feats[2]),
                                        self.pool(enc_feats[3])], dim=1).flatten(1)
        return all_features
        
        # target_size = mixed_encout.shape[-3:]
        # mixed_stage1 = F.interpolate(mixed_stage1, size=target_size, mode='trilinear', align_corners=False)
        # mixed_stage2 = F.interpolate(mixed_stage2, size=target_size, mode='trilinear', align_corners=False)
        # mixed_stage3 = F.interpolate(mixed_stage3, size=target_size, mode='trilinear', align_corners=False)
        # mixed_stage4 = F.interpolate(mixed_stage4, size=target_size, mode='trilinear', align_corners=False)
        # # print(mixed_encout.shape, mixed_stage1.shape, mixed_stage2.shape, mixed_stage3.shape, mixed_stage4.shape)
        # enc_out = torch.concat([mixed_encout, mixed_stage1, mixed_stage2, mixed_stage3, mixed_stage4], dim=1)
            
        
    
    def train_with_support_sets(self, support_set_images, support_set_labels_one_hot, target_image, use_prototype=False):
        encoded_target = self.encode_images(target_image)  # [BZ, C, 1, 1, 1]
        encoded_target = self.shared_projector(encoded_target)
    
        encoded_supports = []
        for i in range(support_set_images.size(1)):
            support_enc = self.encode_images(support_set_images[:, i, ...])  # [BZ, C, 1, 1, 1]
            support_enc = self.shared_projector(support_enc)
            encoded_supports.append(support_enc)
        encoded_supports = torch.stack(encoded_supports, dim=1)  # [BZ, L, C, 1, 1, 1]
        
        if use_prototype:
            # class별 prototype 계산
            num_classes = support_set_labels_one_hot.size(-1)
            prototypes = []
            for cls in range(num_classes):
                mask = support_set_labels_one_hot[:, :, cls].unsqueeze(2)  # [BZ, L, 1]
                proto = (encoded_supports * mask.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)).sum(1)
                denom = mask.sum(1).clamp(min=1e-6)
                proto = proto / denom.view(-1, 1, 1, 1, 1)
                prototypes.append(proto)
            prototypes = torch.stack(prototypes, dim=1)  # [BZ, num_classes, C, 1, 1, 1]
            
            # cosine similarity: target vs class prototype
            eps = 1e-10
            target_norm = encoded_target.pow(2).sum(1, keepdim=True).clamp(eps, float("inf")).sqrt()
            proto_norm = prototypes.pow(2).sum(2, keepdim=True).clamp(eps, float("inf")).sqrt()
            dot = (encoded_target.unsqueeze(1) * prototypes).sum(2, keepdim=False)
            cosine_sim = dot / (target_norm * proto_norm.squeeze(2))
            similarities = F.softmax(cosine_sim, dim=1)  # [BZ, num_classes]
            
            # class probabilities 그대로 반환
            preds = similarities
        
        else:
            # 기존 attention 방식
            similarities = self.calc_attention(support_set=encoded_supports.transpose(0,1), target_image=encoded_target)
            similarities = F.softmax(similarities.t(), dim=1)
            preds = similarities.unsqueeze(1).bmm(support_set_labels_one_hot).squeeze(1)
        return preds
    
    def forward(self, target_image, support_set_images=None, support_set_labels_one_hot=None, use_prototype=False,
                train=True, memory_supports=False, inference=False):
        
        if train:
            # return self.train_with_support_sets(support_set_images, support_set_labels_one_hot, target_image, use_prototype)
            all_features = self.encode_images(target_image)
            return self.shared_projector(all_features)
        
        if memory_supports:
            try:
                self.regist_supports(support_set_images, support_set_labels_one_hot)
            except:
                return False
            return True
            
        if inference:
            return self.pred_with_supports(target_image, support_set_images, support_set_labels_one_hot, use_prototype)
    
    
    
    def regist_supports(self, support_set_images, support_set_labels_one_hot):
        encoded_supports = []
        for i in range(support_set_images.size(1)):
            support_enc = self.encode_images(support_set_images[:, i, ...])  # [BZ, C, 1, 1, 1]
            encoded_supports.append(support_enc)
        encoded_supports = torch.stack(encoded_supports, dim=1)  # [BZ, L, C, 1, 1, 1]
        
        
        # self.encoded_supports = encoded_supports if hasattr(self, 'encoded_supports') else 
        self.register_buffer('encoded_supports', encoded_supports)
        # self.support_set_labels_one_hot = support_set_labels_one_hot if hasattr(self, 'support_set_labels_one_hot') else 
        self.register_buffer('support_set_labels_one_hot', support_set_labels_one_hot)
        print(encoded_supports.shape, support_set_labels_one_hot.shape)
        
    def pred_with_supports(self, target_image, support_set_images, support_set_labels_one_hot, use_prototype):
        if hasattr(self, 'encoded_supports') and hasattr(self, 'support_set_labels_one_hot'):
            print('Yes we have')
            encoded_supports = self.encoded_supports
            support_set_labels_one_hot = self.support_set_labels_one_hot
            
        elif support_set_images is not None and support_set_labels_one_hot is not None:
            encoded_supports = []
            for i in range(support_set_images.size(1)):
                support_enc = self.encode_images(support_set_images[:, i, ...])  # [BZ, C, 1, 1, 1]
                encoded_supports.append(support_enc)
            encoded_supports = torch.stack(encoded_supports, dim=1)  # [BZ, L, C, 1, 1, 1]
        else:
            raise RuntimeError("No support set registered. Please run with memory_supports=True first.")
        
        # target encoding
        encoded_target = self.encode_images(target_image)  # [B, C, 1, 1, 1]
        
        if use_prototype:
            # class별 prototype 계산
            num_classes = support_set_labels_one_hot.size(-1)
            prototypes = []
            for cls in range(num_classes):
                mask = support_set_labels_one_hot[:, :, cls].unsqueeze(2)  # [BZ, L, 1]
                proto = (encoded_supports * mask.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)).sum(1)
                denom = mask.sum(1).clamp(min=1e-6)
                proto = proto / denom.view(-1, 1, 1, 1, 1)
                prototypes.append(proto)
            prototypes = torch.stack(prototypes, dim=1)  # [BZ, num_classes, C, 1, 1, 1]
            
            # cosine similarity: target vs class prototype
            eps = 1e-10
            target_norm = encoded_target.pow(2).sum(1, keepdim=True).clamp(eps, float("inf")).sqrt()
            proto_norm = prototypes.pow(2).sum(2, keepdim=True).clamp(eps, float("inf")).sqrt()
            dot = (encoded_target.unsqueeze(1) * prototypes).sum(2, keepdim=False)
            cosine_sim = dot / (target_norm * proto_norm.squeeze(2))
            similarities = F.softmax(cosine_sim, dim=1)  # [BZ, num_classes]
            
            # class probabilities 그대로 반환
            preds = similarities
        
        else:
            # 기존 attention 방식
            similarities = self.calc_attention(support_set=encoded_supports.transpose(0,1), target_image=encoded_target)
            similarities = F.softmax(similarities.t(), dim=1)
            preds = similarities.unsqueeze(1).bmm(support_set_labels_one_hot).squeeze(1)
        return preds

