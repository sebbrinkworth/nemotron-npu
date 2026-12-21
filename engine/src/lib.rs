#![allow(dead_code)]
//! Ultra-minimal bare-metal Intel NPU 4 (Lunar Lake, /dev/accel/accel0)
//! core for Nemotron Cascade-3 matmuls: per-OC INT4/INT8, 4/6-tile
//! streamed DPU blobs, resident KG tables, dual DDR DMA engines, DMA_OO and
//! <1 µs dynamic src_word patching. No OpenVINO/UMD/SHAVE, only libc.

pub mod chat;
pub mod cpu_ops;
pub mod state;
pub mod model;
pub mod dpu;
pub mod drm;
pub mod elf_writer;
pub mod fw;
pub mod grammar;
pub mod hud;
pub mod igpu;
pub mod igpu_spv;
pub mod json;
pub mod kg;
pub mod loader;
pub mod nnpu_format;
pub mod nvme_cache;
pub mod op;
pub mod power;
pub mod server;
pub mod spec;
pub mod stream;
pub mod tokenizer;
pub mod uapi;
