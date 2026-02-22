//! Self-attention with relative position bias for UMT5

use burn::module::Module;
use burn::nn::{Dropout, DropoutConfig, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation::softmax;

use crate::UMT5Config;

/// Relative position bias for T5-style attention
///
/// T5 uses learned relative position biases instead of absolute position embeddings.
/// The bias is computed based on relative distances between query and key positions.
#[derive(Module, Debug)]
pub struct RelativePositionBias<B: Backend> {
    /// Learned bias embeddings [num_buckets, num_heads]
    relative_attention_bias: Tensor<B, 2>,
    /// Number of buckets for relative positions
    num_buckets: usize,
    /// Maximum distance for relative positions
    max_distance: usize,
    /// Whether this is bidirectional (encoder) or causal (decoder)
    bidirectional: bool,
}

impl<B: Backend> RelativePositionBias<B> {
    /// Create a new relative position bias module
    pub fn new(
        num_heads: usize,
        num_buckets: usize,
        max_distance: usize,
        bidirectional: bool,
        device: &B::Device,
    ) -> Self {
        // Initialize with zeros, will be loaded from weights
        let relative_attention_bias =
            Tensor::zeros([num_buckets, num_heads], device);

        Self {
            relative_attention_bias,
            num_buckets,
            max_distance,
            bidirectional,
        }
    }

    /// Compute relative position bucket indices on CPU
    ///
    /// Based on T5's _relative_position_bucket function.
    /// Computed entirely on CPU to avoid Metal i64 issues.
    fn relative_position_bucket_cpu(
        &self,
        query_length: usize,
        key_length: usize,
    ) -> Vec<i64> {
        let num_buckets = self.num_buckets as i64;
        let max_distance = self.max_distance as i64;

        let mut buckets = Vec::with_capacity(query_length * key_length);

        for q in 0..query_length {
            for k in 0..key_length {
                let relative_position = k as i64 - q as i64;

                let bucket = if self.bidirectional {
                    let half_buckets = num_buckets / 2;
                    let max_exact = half_buckets / 2;

                    let is_negative = relative_position < 0;
                    let abs_pos = relative_position.abs();

                    let max_exact_f = max_exact as f64;
                    let scale = ((half_buckets - max_exact) as f64)
                        / (max_distance as f64 / max_exact_f).ln();

                    let bucket_val = if abs_pos < max_exact {
                        abs_pos
                    } else {
                        let log_bucket = ((abs_pos as f64 / max_exact_f).ln() * scale + max_exact_f)
                            .min((half_buckets - 1) as f64);
                        log_bucket as i64
                    };

                    if is_negative {
                        bucket_val
                    } else {
                        bucket_val + half_buckets
                    }
                } else {
                    // Causal attention (decoder)
                    let n = (-relative_position).max(0);
                    let max_exact = num_buckets / 2;
                    let max_exact_f = max_exact as f64;
                    let scale = ((num_buckets - max_exact) as f64)
                        / (max_distance as f64 / max_exact_f).ln();

                    if n < max_exact {
                        n
                    } else {
                        let log_bucket = ((n as f64 / max_exact_f).ln() * scale + max_exact_f)
                            .min((num_buckets - 1) as f64);
                        log_bucket as i64
                    }
                };

                buckets.push(bucket);
            }
        }

        buckets
    }

    /// Compute position bias for given query and key lengths
    ///
    /// # Arguments
    /// * `query_length` - Length of query sequence
    /// * `key_length` - Length of key sequence
    ///
    /// # Returns
    /// Bias tensor of shape [1, num_heads, query_length, key_length]
    pub fn forward(&self, query_length: usize, key_length: usize) -> Tensor<B, 4> {
        let device = self.relative_attention_bias.device();

        // Compute bucket indices on CPU to avoid Metal i64 issues
        let bucket_indices = self.relative_position_bucket_cpu(query_length, key_length);

        // Transfer indices to GPU
        let buckets = Tensor::<B, 1, Int>::from_data(bucket_indices.as_slice(), &device);

        // Gather biases from embedding table
        // Shape: [query_length * key_length, num_heads]
        let values = self.relative_attention_bias.clone()
            .select(0, buckets)
            .reshape([query_length, key_length, self.relative_attention_bias.dims()[1]]);

        // Permute to [num_heads, query_length, key_length] then add batch dim
        values.permute([2, 0, 1]).unsqueeze_dim(0)
    }
}

/// RMS Layer Normalization (used in T5/UMT5)
#[derive(Module, Debug)]
pub struct RmsNorm<B: Backend> {
    /// Scale parameter (gamma)
    weight: Tensor<B, 1>,
    /// Epsilon for numerical stability
    eps: f64,
}

impl<B: Backend> RmsNorm<B> {
    /// Create a new RMS normalization layer
    pub fn new(size: usize, eps: f64, device: &B::Device) -> Self {
        let weight = Tensor::ones([size], device);
        Self { weight, eps }
    }

    /// Forward pass
    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let variance = x.clone().powf_scalar(2.0).mean_dim(2);
        let x_norm = x / (variance + self.eps).sqrt();
        x_norm * self.weight.clone().unsqueeze_dims(&[0, 1])
    }
}

/// Multi-head self-attention for UMT5
#[derive(Module, Debug)]
pub struct UMT5Attention<B: Backend> {
    /// Query projection
    q: Linear<B>,
    /// Key projection
    k: Linear<B>,
    /// Value projection
    v: Linear<B>,
    /// Output projection
    o: Linear<B>,
    /// Relative position bias
    relative_attention_bias: RelativePositionBias<B>,
    /// Number of attention heads
    num_heads: usize,
    /// Dimension per head
    d_kv: usize,
    /// Dropout
    dropout: Dropout,
}

impl UMT5Config {
    /// Initialize attention layer
    pub fn init_attention<B: Backend>(&self, device: &B::Device, has_relative_bias: bool) -> UMT5Attention<B> {
        let inner_dim = self.num_heads * self.d_kv;

        let q = LinearConfig::new(self.d_model, inner_dim)
            .with_bias(false)
            .init(device);
        let k = LinearConfig::new(self.d_model, inner_dim)
            .with_bias(false)
            .init(device);
        let v = LinearConfig::new(self.d_model, inner_dim)
            .with_bias(false)
            .init(device);
        let o = LinearConfig::new(inner_dim, self.d_model)
            .with_bias(false)
            .init(device);

        let relative_attention_bias = RelativePositionBias::new(
            self.num_heads,
            self.relative_attention_num_buckets,
            self.relative_attention_max_distance,
            true, // bidirectional for encoder
            device,
        );

        let dropout = DropoutConfig::new(self.dropout_rate).init();

        UMT5Attention {
            q,
            k,
            v,
            o,
            relative_attention_bias,
            num_heads: self.num_heads,
            d_kv: self.d_kv,
            dropout,
        }
    }
}

impl<B: Backend> UMT5Attention<B> {
    /// Forward pass for self-attention
    ///
    /// # Arguments
    /// * `hidden_states` - Input tensor [batch, seq_len, d_model]
    /// * `attention_mask` - Optional attention mask [batch, seq_len]
    /// * `position_bias` - Optional pre-computed position bias
    ///
    /// # Returns
    /// * Output tensor [batch, seq_len, d_model]
    /// * Position bias [1, num_heads, seq_len, seq_len] (for caching)
    pub fn forward(
        &self,
        hidden_states: Tensor<B, 3>,
        attention_mask: Option<Tensor<B, 2>>,
        position_bias: Option<Tensor<B, 4>>,
    ) -> (Tensor<B, 3>, Tensor<B, 4>) {
        let [batch_size, seq_len, _] = hidden_states.dims();

        // Project to Q, K, V
        let q = self.q.forward(hidden_states.clone());
        let k = self.k.forward(hidden_states.clone());
        let v = self.v.forward(hidden_states);

        // Reshape to [batch, num_heads, seq_len, d_kv]
        let q = q
            .reshape([batch_size, seq_len, self.num_heads, self.d_kv])
            .swap_dims(1, 2);
        let k = k
            .reshape([batch_size, seq_len, self.num_heads, self.d_kv])
            .swap_dims(1, 2);
        let v = v
            .reshape([batch_size, seq_len, self.num_heads, self.d_kv])
            .swap_dims(1, 2);

        // Compute attention scores: [batch, num_heads, seq_len, seq_len]
        let scale = (self.d_kv as f64).sqrt();
        let scores = q.matmul(k.transpose()) / scale;

        // Add position bias
        let position_bias = position_bias.unwrap_or_else(|| {
            self.relative_attention_bias.forward(seq_len, seq_len)
        });
        let scores = scores + position_bias.clone();

        // Apply attention mask if provided
        let scores = if let Some(mask) = attention_mask {
            // Expand mask from [batch, seq_len] to [batch, 1, 1, seq_len]
            let mask = mask.unsqueeze_dims(&[1, 2]);
            // Convert to additive mask (0 for attend, -inf for ignore)
            let mask = (Tensor::ones_like(&mask) - mask) * -1e9;
            scores + mask
        } else {
            scores
        };

        // Softmax and dropout
        let attn_weights = softmax(scores, 3);
        let attn_weights = self.dropout.forward(attn_weights);

        // Apply attention to values
        let output = attn_weights.matmul(v);

        // Reshape back to [batch, seq_len, d_model]
        let output = output
            .swap_dims(1, 2)
            .reshape([batch_size, seq_len, self.num_heads * self.d_kv]);

        // Output projection
        let output = self.o.forward(output);

        (output, position_bias)
    }
}
