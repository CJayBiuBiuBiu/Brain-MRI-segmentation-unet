"""
Attention U-Net implementation.
Integrates Attention Gates into the standard U-Net decoder path.
"""

from typing import Tuple
from keras.models import Model
from keras.layers import Conv2D, Conv2DTranspose, concatenate, Input
from keras.layers import MaxPooling2D, BatchNormalization, ReLU, Activation, add, multiply

def double_conv(inputs, filters: int = 32):
    conv_settings = {
        "filters": filters,
        "kernel_size": 3,
        "padding": "same",
        "kernel_initializer": "he_normal",
        "use_bias": False
    }

    conv_layer = Conv2D(**conv_settings)(inputs)
    conv_layer = BatchNormalization()(conv_layer)
    conv_layer = ReLU()(conv_layer)
    conv_layer = Conv2D(**conv_settings)(conv_layer)
    conv_layer = BatchNormalization()(conv_layer)
    conv_layer = ReLU()(conv_layer)

    return conv_layer

def encoder_block(inputs, filters: int = 32):
    conv_layer = double_conv(inputs, filters)
    output = MaxPooling2D(pool_size=(2, 2))(conv_layer)
    return output, conv_layer

def attention_gate(x, g, inter_shape):
    """
    x: Skip connection features from encoder
    g: Gating signal from decoder (upsampled)
    """
    theta_x = Conv2D(inter_shape, 1, padding='same', use_bias=False)(x)
    phi_g = Conv2D(inter_shape, 1, padding='same', use_bias=False)(g)
    
    add_xg = add([theta_x, phi_g])
    relu_xg = Activation('relu')(add_xg)
    psi = Conv2D(1, 1, padding='same', use_bias=False)(relu_xg)
    sigmoid_psi = Activation('sigmoid')(psi)
    
    return multiply([x, sigmoid_psi])

def decoder_block_attention(inputs, skip_layer_input, filters: int = 32):
    upscale = Conv2DTranspose(
        filters=filters,
        kernel_size=(2, 2),
        strides=2,
        padding="same"
    )(inputs)
    
    # Apply attention gate
    # inter_shape is usually half the filters to save computation
    inter_shape = filters // 2 if filters // 2 > 0 else 1
    gated_skip = attention_gate(skip_layer_input, upscale, inter_shape)
    
    merge = concatenate([upscale, gated_skip], axis=3)
    return double_conv(merge, filters)

def attention_unet_model(input_size: Tuple[int, int, int] = (224, 224, 3), starting_filters: int = 32):
    """
    Attention U-Net Architecture (symmetric).
    """
    inputs = Input(input_size)
    
    filters_list = [
        starting_filters, 
        starting_filters * 2, 
        starting_filters * 4, 
        starting_filters * 8, 
        starting_filters * 16
    ]

    # Encoding path
    encoder_1 = encoder_block(inputs, filters_list[0])
    encoder_2 = encoder_block(encoder_1[0], filters_list[1])
    encoder_3 = encoder_block(encoder_2[0], filters_list[2])
    encoder_4 = encoder_block(encoder_3[0], filters_list[3])

    # Bridge
    bridge1 = double_conv(encoder_4[0], filters_list[4])

    # Decoding path with Attention
    decoder_1 = decoder_block_attention(bridge1, encoder_4[1], filters_list[3])
    decoder_2 = decoder_block_attention(decoder_1, encoder_3[1], filters_list[2])
    decoder_3 = decoder_block_attention(decoder_2, encoder_2[1], filters_list[1])
    decoder_4 = decoder_block_attention(decoder_3, encoder_1[1], filters_list[0])

    outputs = Conv2D(1, (1, 1), activation='sigmoid')(decoder_4)

    model = Model(inputs=[inputs], outputs=[outputs])

    return model
