//! Convert UMT5 weights from safetensors to Burn's bpk format
//!
//! Usage:
//!   cargo run --example convert_to_bpk --release --features metal -- \
//!     --input /path/to/umt5-xxl-enc-bf16.safetensors \
//!     --output /path/to/umt5-xxl-enc-bf16.bpk

use std::path::PathBuf;

use burn::backend::candle::{Candle, CandleDevice};
use burn::store::{BurnpackStore, ModuleStore};
use half::bf16;
use umt5_burn::{UMT5Config, UMT5Encoder};

// Use Candle with BF16 to match the model weights
type Backend = Candle<bf16, i64>;

fn main() {
    if let Err(e) = run() {
        eprintln!("Error: {}", e);
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();

    // Default paths for convenience
    let mut input_path = PathBuf::from("/tmp/umt5-xxl/umt5-xxl-enc-bf16.safetensors");
    let mut output_path = PathBuf::from("/tmp/umt5-xxl/umt5-xxl-enc-bf16.bpk");

    // Parse arguments
    if let Some(i) = args.iter().position(|x| x == "--input" || x == "-i") {
        if i + 1 < args.len() {
            input_path = PathBuf::from(&args[i + 1]);
        }
    }

    if let Some(i) = args.iter().position(|x| x == "--output" || x == "-o") {
        if i + 1 < args.len() {
            output_path = PathBuf::from(&args[i + 1]);
        }
    }

    if args.iter().any(|x| x == "--help" || x == "-h") {
        eprintln!("Convert UMT5 weights from safetensors to bpk format");
        eprintln!();
        eprintln!("Usage: convert_to_bpk [OPTIONS]");
        eprintln!();
        eprintln!("Options:");
        eprintln!("  -i, --input <PATH>   Input safetensors file (default: /tmp/umt5-xxl/umt5-xxl-enc-bf16.safetensors)");
        eprintln!("  -o, --output <PATH>  Output bpk file (default: /tmp/umt5-xxl/umt5-xxl-enc-bf16.bpk)");
        eprintln!("  -h, --help           Show this help");
        return Ok(());
    }

    // Determine config from filename
    let filename = input_path.to_string_lossy().to_lowercase();
    let config = if filename.contains("xxl") {
        println!("Using UMT5-XXL configuration");
        UMT5Config::xxl()
    } else if filename.contains("xl") {
        println!("Using UMT5-XL configuration");
        UMT5Config::xl()
    } else if filename.contains("large") {
        println!("Using UMT5-Large configuration");
        UMT5Config::large()
    } else if filename.contains("base") {
        println!("Using UMT5-Base configuration");
        UMT5Config::base()
    } else if filename.contains("small") {
        println!("Using UMT5-Small configuration");
        UMT5Config::small()
    } else {
        println!("Using default UMT5-XXL configuration");
        UMT5Config::xxl()
    };

    println!("Config: d_model={}, num_layers={}, num_heads={}, d_ff={}",
        config.d_model,
        config.num_layers,
        config.num_heads,
        config.d_ff);

    println!("\nInput: {:?}", input_path);
    println!("Output: {:?}", output_path);

    println!("\nInitializing model...");
    let device = CandleDevice::Cpu;
    let mut encoder: UMT5Encoder<Backend> = config.init(&device);

    println!("Loading weights from safetensors...");
    encoder.load_weights(&input_path)
        .map_err(|e| format!("Failed to load weights: {e:?}"))?;

    println!("Saving to bpk format...");
    let mut store = BurnpackStore::from_file(&output_path)
        .auto_extension(false);
    store.collect_from(&encoder)
        .map_err(|e| format!("Failed to save: {e:?}"))?;

    // Print file sizes
    if let Ok(meta) = std::fs::metadata(&input_path) {
        println!("\nInput size: {:.2} GB", meta.len() as f64 / 1e9);
    }
    if let Ok(meta) = std::fs::metadata(&output_path) {
        println!("Output size: {:.2} GB", meta.len() as f64 / 1e9);
    }

    println!("\nConversion complete!");

    Ok(())
}
