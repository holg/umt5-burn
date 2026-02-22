//! Gated feed-forward layer for UMT5

use burn::module::Module;
use burn::nn::{Dropout, DropoutConfig, Linear, LinearConfig, Gelu};
use burn::prelude::*;

use crate::UMT5Config;

/// Gated feed-forward layer (Gated-GELU variant)
///
/// UMT5 uses a gated feed-forward network:
/// output = dropout(gelu(x @ W_gate) * (x @ W_expand)) @ W_contract
///
/// This is more expressive than standard FFN while maintaining similar parameter count.
#[derive(Module, Debug)]
pub struct UMT5FeedForward<B: Backend> {
    /// Gate projection (d_model -> d_ff)
    wi_0: Linear<B>,
    /// Expand projection (d_model -> d_ff)
    wi_1: Linear<B>,
    /// Contract projection (d_ff -> d_model)
    wo: Linear<B>,
    /// GELU activation
    gelu: Gelu,
    /// Dropout
    dropout: Dropout,
}

impl UMT5Config {
    /// Initialize feed-forward layer
    pub fn init_feed_forward<B: Backend>(&self, device: &B::Device) -> UMT5FeedForward<B> {
        let wi_0 = LinearConfig::new(self.d_model, self.d_ff)
            .with_bias(false)
            .init(device);
        let wi_1 = LinearConfig::new(self.d_model, self.d_ff)
            .with_bias(false)
            .init(device);
        let wo = LinearConfig::new(self.d_ff, self.d_model)
            .with_bias(false)
            .init(device);

        let gelu = Gelu::new();
        let dropout = DropoutConfig::new(self.dropout_rate).init();

        UMT5FeedForward {
            wi_0,
            wi_1,
            wo,
            gelu,
            dropout,
        }
    }
}

impl<B: Backend> UMT5FeedForward<B> {
    /// Forward pass
    ///
    /// # Arguments
    /// * `hidden_states` - Input tensor [batch, seq_len, d_model]
    ///
    /// # Returns
    /// Output tensor [batch, seq_len, d_model]
    pub fn forward(&self, hidden_states: Tensor<B, 3>) -> Tensor<B, 3> {
        // Gated activation: gelu(gate) * expand
        let gate = self.wi_0.forward(hidden_states.clone());
        let gate = self.gelu.forward(gate);

        let expand = self.wi_1.forward(hidden_states);

        let hidden = gate * expand;
        let hidden = self.dropout.forward(hidden);

        self.wo.forward(hidden)
    }
}
