//! Token embedding layer for UMT5

use burn::module::Module;
use burn::nn::{Embedding, EmbeddingConfig};
use burn::prelude::*;

use crate::UMT5Config;

/// Token embedding layer
///
/// UMT5 uses learned token embeddings without position embeddings.
/// Position information comes from relative position bias in attention.
#[derive(Module, Debug)]
pub struct UMT5Embedding<B: Backend> {
    /// Token embedding table
    pub embed_tokens: Embedding<B>,
}

impl UMT5Config {
    /// Initialize the embedding layer
    pub fn init_embedding<B: Backend>(&self, device: &B::Device) -> UMT5Embedding<B> {
        let embed_tokens = EmbeddingConfig::new(self.vocab_size, self.d_model).init(device);

        UMT5Embedding { embed_tokens }
    }
}

impl<B: Backend> UMT5Embedding<B> {
    /// Forward pass: convert token IDs to embeddings
    ///
    /// # Arguments
    /// * `input_ids` - Token IDs tensor of shape [batch_size, seq_len]
    ///
    /// # Returns
    /// Embedding tensor of shape [batch_size, seq_len, d_model]
    pub fn forward(&self, input_ids: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        self.embed_tokens.forward(input_ids)
    }
}
