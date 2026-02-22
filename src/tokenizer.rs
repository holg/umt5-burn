//! Tokenizer utilities for UMT5
//!
//! UMT5 uses a SentencePiece tokenizer with a multilingual vocabulary.

use std::path::Path;
use tokenizers::Tokenizer;

/// UMT5 Tokenizer wrapper
pub struct UMT5Tokenizer {
    tokenizer: Tokenizer,
}

impl UMT5Tokenizer {
    /// Load tokenizer from a file
    ///
    /// # Arguments
    /// * `path` - Path to tokenizer.json or spiece.model file
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let tokenizer = Tokenizer::from_file(path)
            .map_err(|e| format!("Failed to load tokenizer: {}", e))?;

        Ok(Self { tokenizer })
    }

    // Note: from_pretrained is not available in tokenizers crate directly.
    // Users should download the tokenizer.json file and use from_file instead.

    /// Encode text to token IDs
    ///
    /// # Arguments
    /// * `text` - Input text to encode
    /// * `max_length` - Maximum sequence length (will truncate if exceeded)
    /// * `padding` - Whether to pad to max_length
    ///
    /// # Returns
    /// * Token IDs as Vec<i64>
    /// * Attention mask as Vec<i64> (1 = real token, 0 = padding)
    pub fn encode(
        &self,
        text: &str,
        max_length: Option<usize>,
        padding: bool,
    ) -> Result<(Vec<i64>, Vec<i64>), String> {
        let encoding = self.tokenizer
            .encode(text, true)
            .map_err(|e| format!("Encoding failed: {}", e))?;

        let mut ids: Vec<i64> = encoding.get_ids().iter().map(|&x| x as i64).collect();
        let mut mask: Vec<i64> = vec![1; ids.len()];

        // Truncate if needed
        if let Some(max_len) = max_length {
            if ids.len() > max_len {
                ids.truncate(max_len);
                mask.truncate(max_len);
            }

            // Pad if needed
            if padding && ids.len() < max_len {
                let pad_len = max_len - ids.len();
                ids.extend(vec![0i64; pad_len]); // 0 is typically the pad token
                mask.extend(vec![0i64; pad_len]);
            }
        }

        Ok((ids, mask))
    }

    /// Encode a batch of texts
    ///
    /// # Arguments
    /// * `texts` - Batch of input texts
    /// * `max_length` - Maximum sequence length
    /// * `padding` - Whether to pad to max_length
    ///
    /// # Returns
    /// * Token IDs as Vec<Vec<i64>>
    /// * Attention masks as Vec<Vec<i64>>
    pub fn encode_batch(
        &self,
        texts: &[&str],
        max_length: Option<usize>,
        padding: bool,
    ) -> Result<(Vec<Vec<i64>>, Vec<Vec<i64>>), String> {
        let mut all_ids = Vec::with_capacity(texts.len());
        let mut all_masks = Vec::with_capacity(texts.len());

        for text in texts {
            let (ids, mask) = self.encode(text, max_length, padding)?;
            all_ids.push(ids);
            all_masks.push(mask);
        }

        Ok((all_ids, all_masks))
    }

    /// Get the vocabulary size
    pub fn vocab_size(&self) -> usize {
        self.tokenizer.get_vocab_size(true)
    }

    /// Get the pad token ID
    pub fn pad_token_id(&self) -> Option<u32> {
        self.tokenizer.token_to_id("<pad>")
            .or_else(|| self.tokenizer.token_to_id("[PAD]"))
            .or_else(|| Some(0)) // Default to 0
    }
}

#[cfg(test)]
mod tests {
    // Tests require tokenizer files to be present
}
