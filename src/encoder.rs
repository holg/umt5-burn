//! UMT5 Encoder implementation

use burn::module::Module;
use burn::nn::{Dropout, DropoutConfig};
use burn::prelude::*;

use crate::attention::{RmsNorm, UMT5Attention};
use crate::config::UMT5Config;
use crate::embedding::UMT5Embedding;
use crate::feed_forward::UMT5FeedForward;

/// Single encoder block (layer)
#[derive(Module, Debug)]
pub struct UMT5Block<B: Backend> {
    /// Layer normalization before self-attention
    layer_norm: RmsNorm<B>,
    /// Self-attention
    self_attn: UMT5Attention<B>,
    /// Layer normalization before feed-forward
    ff_layer_norm: RmsNorm<B>,
    /// Feed-forward network
    feed_forward: UMT5FeedForward<B>,
    /// Dropout
    dropout: Dropout,
}

impl UMT5Config {
    /// Initialize a single encoder block
    pub fn init_block<B: Backend>(&self, device: &B::Device, has_relative_bias: bool) -> UMT5Block<B> {
        let layer_norm = RmsNorm::new(self.d_model, self.layer_norm_epsilon, device);
        let self_attn = self.init_attention(device, has_relative_bias);
        let ff_layer_norm = RmsNorm::new(self.d_model, self.layer_norm_epsilon, device);
        let feed_forward = self.init_feed_forward(device);
        let dropout = DropoutConfig::new(self.dropout_rate).init();

        UMT5Block {
            layer_norm,
            self_attn,
            ff_layer_norm,
            feed_forward,
            dropout,
        }
    }
}

impl<B: Backend> UMT5Block<B> {
    /// Forward pass for encoder block
    ///
    /// # Arguments
    /// * `hidden_states` - Input [batch, seq_len, d_model]
    /// * `attention_mask` - Optional mask [batch, seq_len]
    /// * `position_bias` - Optional pre-computed position bias
    ///
    /// # Returns
    /// * Output hidden states
    /// * Position bias (for next layer)
    pub fn forward(
        &self,
        hidden_states: Tensor<B, 3>,
        attention_mask: Option<Tensor<B, 2>>,
        position_bias: Option<Tensor<B, 4>>,
    ) -> (Tensor<B, 3>, Tensor<B, 4>) {
        // Self-attention with pre-norm
        let normed = self.layer_norm.forward(hidden_states.clone());
        let (attn_output, position_bias) = self.self_attn.forward(normed, attention_mask, position_bias);
        let hidden_states = hidden_states + self.dropout.forward(attn_output);

        // Feed-forward with pre-norm
        let normed = self.ff_layer_norm.forward(hidden_states.clone());
        let ff_output = self.feed_forward.forward(normed);
        let hidden_states = hidden_states + self.dropout.forward(ff_output);

        (hidden_states, position_bias)
    }
}

/// Output of UMT5 encoder
#[derive(Debug)]
pub struct UMT5EncoderOutput<B: Backend> {
    /// Last hidden state [batch, seq_len, d_model]
    pub last_hidden_state: Tensor<B, 3>,
}

/// UMT5 Encoder model
///
/// Processes input tokens through embedding and transformer layers
/// to produce contextual text representations.
#[derive(Module, Debug)]
pub struct UMT5Encoder<B: Backend> {
    /// Token embeddings
    embed_tokens: UMT5Embedding<B>,
    /// Encoder blocks (layers)
    blocks: Vec<UMT5Block<B>>,
    /// Final layer normalization
    final_layer_norm: RmsNorm<B>,
    /// Embedding dropout
    dropout: Dropout,
    /// Model dimension (for config access)
    d_model: usize,
}

impl UMT5Config {
    /// Initialize the full UMT5 encoder
    ///
    /// This is an alias for `init_encoder` for consistency with other Burn models.
    pub fn init<B: Backend>(&self, device: &B::Device) -> UMT5Encoder<B> {
        self.init_encoder(device)
    }

    /// Initialize the full UMT5 encoder
    pub fn init_encoder<B: Backend>(&self, device: &B::Device) -> UMT5Encoder<B> {
        let embed_tokens = self.init_embedding(device);

        // Create encoder blocks
        // Only first block needs relative position bias (others reuse it)
        let blocks: Vec<UMT5Block<B>> = (0..self.num_layers)
            .map(|i| self.init_block(device, i == 0))
            .collect();

        let final_layer_norm = RmsNorm::new(self.d_model, self.layer_norm_epsilon, device);
        let dropout = DropoutConfig::new(self.dropout_rate).init();

        UMT5Encoder {
            embed_tokens,
            blocks,
            final_layer_norm,
            dropout,
            d_model: self.d_model,
        }
    }
}

impl<B: Backend> UMT5Encoder<B> {
    /// Get the model dimension (d_model)
    pub fn d_model(&self) -> usize {
        self.d_model
    }

    /// Forward pass
    ///
    /// # Arguments
    /// * `input_ids` - Token IDs [batch, seq_len]
    /// * `attention_mask` - Optional attention mask [batch, seq_len] (1 = attend, 0 = ignore)
    ///
    /// # Returns
    /// UMT5EncoderOutput containing the last hidden state
    pub fn forward(
        &self,
        input_ids: Tensor<B, 2, Int>,
        attention_mask: Option<Tensor<B, 2>>,
    ) -> UMT5EncoderOutput<B> {
        // Embed tokens
        let mut hidden_states = self.embed_tokens.forward(input_ids);
        hidden_states = self.dropout.forward(hidden_states);

        // Pass through encoder blocks
        let mut position_bias: Option<Tensor<B, 4>> = None;
        for block in &self.blocks {
            let (new_hidden, new_bias) = block.forward(
                hidden_states,
                attention_mask.clone(),
                position_bias,
            );
            hidden_states = new_hidden;
            position_bias = Some(new_bias);
        }

        // Final layer norm
        hidden_states = self.final_layer_norm.forward(hidden_states);

        UMT5EncoderOutput {
            last_hidden_state: hidden_states,
        }
    }
}
