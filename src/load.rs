//! Weight loading utilities for UMT5 models.

use std::path::PathBuf;

use burn::{
    prelude::Backend,
    store::{BurnpackStore, ModuleStore, PyTorchToBurnAdapter, SafetensorsStore},
};
use thiserror::Error;

use crate::UMT5Encoder;

#[derive(Error, Debug)]
pub enum ModelLoadError {
    #[error("Error while loading weights: {0}")]
    LoadError(String),
    #[error("Unrecognised file extension")]
    UnknownExtension,
}

/// Create a SafetensorsStore with Kijai/ComfyUI-to-Burn key remapping.
///
/// Kijai format (from umt5-xxl-enc-bf16.safetensors):
/// - `token_embedding.weight` -> `embed_tokens.embed_tokens.weight`
/// - `norm.weight` -> `final_layer_norm.weight`
/// - `blocks.{i}.norm1.weight` -> `blocks.{i}.layer_norm.weight`
/// - `blocks.{i}.norm2.weight` -> `blocks.{i}.ff_layer_norm.weight`
/// - `blocks.{i}.attn.{q,k,v,o}.weight` -> `blocks.{i}.self_attn.{q,k,v,o}.weight`
/// - `blocks.{i}.pos_embedding.embedding.weight` -> `blocks.{i}.self_attn.relative_attention_bias.relative_attention_bias`
/// - `blocks.{i}.ffn.gate.0.weight` -> `blocks.{i}.feed_forward.wi_0.weight`
/// - `blocks.{i}.ffn.fc1.weight` -> `blocks.{i}.feed_forward.wi_1.weight`
/// - `blocks.{i}.ffn.fc2.weight` -> `blocks.{i}.feed_forward.wo.weight`
fn create_safetensors_store_kijai(path: PathBuf) -> SafetensorsStore {
    SafetensorsStore::from_file(path)
        .with_from_adapter(PyTorchToBurnAdapter::default())
        // Global mappings
        .with_key_remapping(r"^token_embedding\.weight$", "embed_tokens.embed_tokens.weight")
        .with_key_remapping(r"^norm\.weight$", "final_layer_norm.weight")
        // Layer norms (RmsNorm uses gamma in burn)
        .with_key_remapping(r"\.norm1\.weight$", ".layer_norm.gamma")
        .with_key_remapping(r"\.norm2\.weight$", ".ff_layer_norm.gamma")
        // Attention
        .with_key_remapping(r"\.attn\.q\.", ".self_attn.q.")
        .with_key_remapping(r"\.attn\.k\.", ".self_attn.k.")
        .with_key_remapping(r"\.attn\.v\.", ".self_attn.v.")
        .with_key_remapping(r"\.attn\.o\.", ".self_attn.o.")
        // Position bias
        .with_key_remapping(
            r"\.pos_embedding\.embedding\.weight$",
            ".self_attn.relative_attention_bias.relative_attention_bias"
        )
        // Feed-forward (gated)
        .with_key_remapping(r"\.ffn\.gate\.0\.weight$", ".feed_forward.wi_0.weight")
        .with_key_remapping(r"\.ffn\.fc1\.weight$", ".feed_forward.wi_1.weight")
        .with_key_remapping(r"\.ffn\.fc2\.weight$", ".feed_forward.wo.weight")
}

/// Create a SafetensorsStore with HuggingFace UMT5 key remapping.
///
/// HuggingFace format:
/// - `encoder.embed_tokens.weight` -> `embed_tokens.embed_tokens.weight`
/// - `encoder.final_layer_norm.weight` -> `final_layer_norm.weight`
/// - `encoder.block.{i}.layer.0.layer_norm.weight` -> `blocks.{i}.layer_norm.weight`
/// - `encoder.block.{i}.layer.0.SelfAttention.{q,k,v,o}.weight` -> `blocks.{i}.self_attn.{q,k,v,o}.weight`
/// - `encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight` -> position bias
/// - `encoder.block.{i}.layer.1.layer_norm.weight` -> `blocks.{i}.ff_layer_norm.weight`
/// - `encoder.block.{i}.layer.1.DenseReluDense.wi_{0,1}.weight` -> feed forward
/// - `encoder.block.{i}.layer.1.DenseReluDense.wo.weight` -> feed forward
fn create_safetensors_store_huggingface(path: PathBuf) -> SafetensorsStore {
    SafetensorsStore::from_file(path)
        .with_from_adapter(PyTorchToBurnAdapter::default())
        // Strip encoder prefix
        .with_key_remapping(r"^encoder\.", "")
        // Embedding
        .with_key_remapping(r"^embed_tokens\.weight$", "embed_tokens.embed_tokens.weight")
        // Final layer norm
        .with_key_remapping(r"^final_layer_norm\.weight$", "final_layer_norm.gamma")
        // Block numbering
        .with_key_remapping(r"^block\.", "blocks.")
        // Layer norms
        .with_key_remapping(r"\.layer\.0\.layer_norm\.weight$", ".layer_norm.gamma")
        .with_key_remapping(r"\.layer\.1\.layer_norm\.weight$", ".ff_layer_norm.gamma")
        // Attention
        .with_key_remapping(r"\.layer\.0\.SelfAttention\.", ".self_attn.")
        .with_key_remapping(
            r"\.relative_attention_bias\.weight$",
            ".relative_attention_bias.relative_attention_bias"
        )
        // Feed-forward
        .with_key_remapping(r"\.layer\.1\.DenseReluDense\.", ".feed_forward.")
        .with_key_remapping(r"\.wi_0\.", ".wi_0.")
        .with_key_remapping(r"\.wi_1\.", ".wi_1.")
        .with_key_remapping(r"\.wo\.", ".wo.")
}

/// Detect the weight format from the file
fn detect_format(path: &PathBuf) -> WeightFormat {
    // Check filename for hints
    let filename = path.file_name()
        .map(|s| s.to_string_lossy().to_lowercase())
        .unwrap_or_default();

    if filename.contains("kijai") || filename.contains("comfy") || filename.contains("enc-bf16") || filename.contains("enc-fp16") || filename.contains("enc-f32") || filename.contains("umt5-xxl-enc") {
        WeightFormat::Kijai
    } else {
        // Default to HuggingFace format
        WeightFormat::HuggingFace
    }
}

#[derive(Debug, Clone, Copy)]
enum WeightFormat {
    Kijai,
    HuggingFace,
}

impl<B: Backend> UMT5Encoder<B> {
    /// Load weights and return self (builder pattern).
    pub fn with_weights(
        mut self,
        path: impl Into<PathBuf>,
    ) -> Result<Self, ModelLoadError> {
        self.load_weights(path)?;
        Ok(self)
    }

    /// Load weights from a file.
    ///
    /// Supports:
    /// - `.safetensors` - Kijai/ComfyUI format (auto-detected) or HuggingFace format
    /// - `.bpk` - Burn native format
    pub fn load_weights(&mut self, path: impl Into<PathBuf>) -> Result<(), ModelLoadError> {
        let path = path.into();
        let extension = path.extension().map(|s| s.to_string_lossy().to_lowercase());

        match extension.as_deref() {
            Some("safetensors") => {
                let format = detect_format(&path);
                eprintln!("[umt5] Detected weight format: {:?}", format);

                let mut weights = match format {
                    WeightFormat::Kijai => create_safetensors_store_kijai(path),
                    WeightFormat::HuggingFace => create_safetensors_store_huggingface(path),
                };

                weights.apply_to(self)
                    .map_err(|e| ModelLoadError::LoadError(e.to_string()))?;
            }
            Some("bpk") | None => {
                let mut weights = BurnpackStore::from_file(path)
                    .auto_extension(false);
                weights.apply_to(self)
                    .map_err(|e| ModelLoadError::LoadError(e.to_string()))?;
            }
            _ => {
                return Err(ModelLoadError::UnknownExtension);
            }
        }

        Ok(())
    }
}
