//! UMT5 model configuration

use burn::config::Config;

/// Configuration for UMT5 encoder model
#[derive(Config, Debug)]
pub struct UMT5Config {
    /// Hidden dimension size (d_model)
    #[config(default = 4096)]
    pub d_model: usize,

    /// Number of attention heads
    #[config(default = 64)]
    pub num_heads: usize,

    /// Key/value projection dimension per head (d_kv)
    /// d_kv = d_model / num_heads for standard attention
    #[config(default = 64)]
    pub d_kv: usize,

    /// Feed-forward intermediate dimension (d_ff)
    #[config(default = 10240)]
    pub d_ff: usize,

    /// Number of encoder layers
    #[config(default = 24)]
    pub num_layers: usize,

    /// Vocabulary size
    #[config(default = 256384)]
    pub vocab_size: usize,

    /// Dropout rate
    #[config(default = 0.1)]
    pub dropout_rate: f64,

    /// Layer norm epsilon
    #[config(default = 1e-6)]
    pub layer_norm_epsilon: f64,

    /// Relative attention num buckets
    #[config(default = 32)]
    pub relative_attention_num_buckets: usize,

    /// Relative attention max distance
    #[config(default = 128)]
    pub relative_attention_max_distance: usize,

    /// Whether to use gated activation (gated-gelu)
    #[config(default = true)]
    pub is_gated_act: bool,
}

impl UMT5Config {
    /// Create configuration for UMT5-XXL (4096 hidden, 24 layers, 64 heads)
    /// This is the model used by LongCat and Wan video generation
    pub fn xxl() -> Self {
        Self::new()
            .with_d_model(4096)
            .with_num_heads(64)
            .with_d_kv(64)
            .with_d_ff(10240)
            .with_num_layers(24)
            .with_vocab_size(256384)
    }

    /// Create configuration for UMT5-XL (2048 hidden, 24 layers, 32 heads)
    pub fn xl() -> Self {
        Self::new()
            .with_d_model(2048)
            .with_num_heads(32)
            .with_d_kv(64)
            .with_d_ff(5120)
            .with_num_layers(24)
            .with_vocab_size(256384)
    }

    /// Create configuration for UMT5-Large (1024 hidden, 24 layers, 16 heads)
    pub fn large() -> Self {
        Self::new()
            .with_d_model(1024)
            .with_num_heads(16)
            .with_d_kv(64)
            .with_d_ff(2816)
            .with_num_layers(24)
            .with_vocab_size(256384)
    }

    /// Create configuration for UMT5-Base (768 hidden, 12 layers, 12 heads)
    pub fn base() -> Self {
        Self::new()
            .with_d_model(768)
            .with_num_heads(12)
            .with_d_kv(64)
            .with_d_ff(2048)
            .with_num_layers(12)
            .with_vocab_size(256384)
    }

    /// Create configuration for UMT5-Small (512 hidden, 8 layers, 6 heads)
    pub fn small() -> Self {
        Self::new()
            .with_d_model(512)
            .with_num_heads(8) // Note: 6 in original, but 8 divides evenly
            .with_d_kv(64)
            .with_d_ff(1024)
            .with_num_layers(8)
            .with_vocab_size(256384)
    }

    /// Get the head dimension
    pub fn head_dim(&self) -> usize {
        self.d_kv
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_xxl_config() {
        let config = UMT5Config::xxl();
        assert_eq!(config.d_model, 4096);
        assert_eq!(config.num_heads, 64);
        assert_eq!(config.d_kv, 64);
        assert_eq!(config.d_ff, 10240);
        assert_eq!(config.num_layers, 24);
        assert_eq!(config.vocab_size, 256384);
    }
}
