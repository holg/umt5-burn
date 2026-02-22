//! UMT5 Encoder implementation in Burn
//!
//! UMT5 (Unified Multilingual T5) is a multilingual encoder-decoder model
//! trained on the mC4 corpus. This crate implements only the encoder portion,
//! which is used for text encoding in video generation models like LongCat.
//!
//! ## Architecture
//!
//! UMT5 uses a standard transformer encoder with:
//! - Relative position bias (not absolute positional embeddings)
//! - Gated GELU activation in feed-forward layers
//! - RMS normalization (pre-norm architecture)
//! - Bidirectional self-attention
//!
//! ## Usage
//!
//! ```rust,ignore
//! use umt5_burn::{UMT5Config, UMT5Encoder};
//!
//! let config = UMT5Config::xxl();
//! let encoder = config.init::<Backend>(&device);
//! let embeddings = encoder.forward(input_ids, attention_mask);
//! ```

mod config;
mod encoder;
mod attention;
mod feed_forward;
mod embedding;
mod load;

pub use config::UMT5Config;
pub use encoder::{UMT5Encoder, UMT5EncoderOutput};
pub use load::ModelLoadError;

// Re-export tokenizer utilities
pub mod tokenizer;
