//! Test UMT5 encoder - verify it loads and produces correct output shapes
//!
//! Usage:
//!   cargo run --example test_encoder --release --features metal
//!   cargo run --example test_encoder --release --features cpu -- --cpu

use burn::backend::candle::{Candle, CandleDevice};
use burn::prelude::*;
use burn::tensor::DType;
use umt5_burn::{UMT5Config, UMT5Encoder};

fn main() {
    if let Err(e) = run() {
        eprintln!("Error: {}", e);
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();

    // Check for --cpu flag
    let use_cpu = args.iter().any(|a| a == "--cpu");

    // Get weights path from --weights argument
    let weights_path = args.iter()
        .position(|x| x == "--weights")
        .and_then(|i| args.get(i + 1).cloned())
        .unwrap_or_else(|| {
            // Use f32 weights for CPU, bf16 for GPU
            if use_cpu {
                "/tmp/umt5-xxl/umt5-xxl-enc-f32.safetensors".to_string()
            } else {
                "/tmp/umt5-xxl/umt5-xxl-enc-bf16.safetensors".to_string()
            }
        });

    println!("=== UMT5 Encoder Test ===\n");

    if use_cpu {
        println!("[INFO] Running on CPU with f32 backend");
        run_test::<Candle<f32>>(CandleDevice::Cpu, &weights_path)
    } else {
        println!("[INFO] Running on Metal GPU with bf16 backend + u32 int type");
        // Use u32 instead of i64 to avoid Metal I64 issues
        run_test::<Candle<half::bf16, u32>>(CandleDevice::metal(0), &weights_path)
    }
}

fn run_test<B: Backend>(device: B::Device, weights_path: &str) -> Result<(), String> {
    println!("\n[1/4] Using device: {:?}", device);

    // Initialize model
    println!("[2/4] Initializing UMT5-XXL model...");
    let config = UMT5Config::xxl();
    println!("       Config: d_model={}, layers={}, heads={}, vocab={}",
        config.d_model, config.num_layers, config.num_heads, config.vocab_size);

    let mut encoder: UMT5Encoder<B> = config.init(&device);

    // Load weights
    println!("[3/4] Loading weights from {}...", weights_path);
    encoder.load_weights(weights_path)
        .map_err(|e| format!("Failed to load weights: {:?}", e))?;
    println!("       Weights loaded successfully!");

    // Test inference
    println!("[4/4] Running inference test...\n");

    // Create dummy input tokens (batch=1, seq_len=16)
    let batch_size = 1;
    let seq_len = 16;

    // Simple token sequence (these are arbitrary valid token IDs)
    let input_ids: Vec<i64> = (1..=seq_len as i64).collect();
    let input_tensor = Tensor::<B, 1, Int>::from_ints(
        input_ids.as_slice(),
        &device
    ).reshape([batch_size, seq_len]);

    println!("Input shape: [{}, {}]", batch_size, seq_len);
    println!("Input tokens: {:?}", &input_ids[..8.min(input_ids.len())]);

    // Run encoder
    let start = std::time::Instant::now();
    let output = encoder.forward(input_tensor, None);
    let elapsed = start.elapsed();

    // Check output shape
    let output_dims = output.last_hidden_state.dims();
    println!("\nOutput shape: {:?}", output_dims);
    println!("Expected:     [{}, {}, {}]", batch_size, seq_len, config.d_model);

    // Verify dimensions
    let expected = [batch_size, seq_len, config.d_model];
    if output_dims[0] == expected[0] && output_dims[1] == expected[1] && output_dims[2] == expected[2] {
        println!("\n[OK] Output shape matches expected!");
    } else {
        return Err(format!("Shape mismatch! Got {:?}, expected {:?}", output_dims, expected));
    }

    // Check for NaN/Inf
    let output_f32: Tensor<B, 3> = output.last_hidden_state.clone().cast(DType::F32);
    let output_data = output_f32.to_data();
    let values: Vec<f32> = output_data.to_vec().unwrap();

    let has_nan = values.iter().any(|x| x.is_nan());
    let has_inf = values.iter().any(|x| x.is_infinite());

    if has_nan {
        return Err("Output contains NaN values!".to_string());
    }
    if has_inf {
        return Err("Output contains Inf values!".to_string());
    }
    println!("[OK] No NaN or Inf values in output");

    // Print some statistics
    let sum: f32 = values.iter().sum();
    let mean = sum / values.len() as f32;
    let min = values.iter().cloned().fold(f32::INFINITY, f32::min);
    let max = values.iter().cloned().fold(f32::NEG_INFINITY, f32::max);

    println!("\nOutput statistics:");
    println!("  Mean: {:.6}", mean);
    println!("  Min:  {:.6}", min);
    println!("  Max:  {:.6}", max);
    println!("  Inference time: {:?}", elapsed);

    // Test with longer sequence
    println!("\n--- Testing longer sequence (128 tokens) ---");
    let seq_len_long = 128;
    let input_ids_long: Vec<i64> = (1..=seq_len_long as i64).collect();
    let input_tensor_long = Tensor::<B, 1, Int>::from_ints(
        input_ids_long.as_slice(),
        &device
    ).reshape([batch_size, seq_len_long]);

    let start = std::time::Instant::now();
    let output_long = encoder.forward(input_tensor_long, None);
    let elapsed_long = start.elapsed();

    let output_dims_long = output_long.last_hidden_state.dims();
    println!("Output shape: {:?}", output_dims_long);
    println!("Inference time: {:?}", elapsed_long);

    if output_dims_long[1] == seq_len_long {
        println!("[OK] Longer sequence processed correctly!");
    } else {
        return Err(format!("Long sequence shape mismatch!"));
    }

    println!("\n=== All tests passed! ===");

    Ok(())
}
